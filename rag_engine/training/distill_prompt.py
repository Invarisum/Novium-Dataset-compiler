"""Prompt distillation — engram knowledge into soft prompts (Plan P5).

Self-distillation recipe (arXiv:2412.14964, reaches RAG performance with zero
runtime retrieval): teacher = base model WITH engram recall in context; student
= same model with a small trainable prefix embedding (soft prompt). Optimize
the prefix to match the teacher.

Backends:
- ``TorchDistillBackend`` — real: frozen HF causal LM, trainable prefix embeddings,
  KL(teacher || student) on answer tokens (lazy torch/transformers).
- ``LinearSurrogateBackend`` — numpy reference implementation of the same loop
  (frozen linear readout head), used to validate optimization + persistence
  without torch. Clearly labeled a surrogate.

Artifacts: ``soft_prompts/<domain>.npz`` (prefix [n_tokens, dim] + metadata) —
opt-in consumers load the prefix and prepend it to embeddings (P-GGUF shard
carries references).
"""
import json, hashlib, pathlib, logging, time
import numpy as np

logger = logging.getLogger("rag_engine")

DISTILL_VERSION = "1.0"
_SOFTMAX_EPS = 1e-12


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = x - x.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / (e.sum(axis=axis, keepdims=True) + _SOFTMAX_EPS)


def _kl(teacher: np.ndarray, student: np.ndarray) -> float:
    p = np.clip(_softmax(teacher), _SOFTMAX_EPS, 1.0)
    q = np.clip(_softmax(student), _SOFTMAX_EPS, 1.0)
    return float(np.sum(p * (np.log(p) - np.log(q))))


class LinearSurrogateBackend:
    """Numpy reference loop: frozen readout W [V, d], student logits = W @ mean(P).

    Teacher targets are provided per batch by the caller (in production these
    come from the base model run WITH engram context; here they are whatever
    distribution the test/caller supplies). Gradient of KL wrt P is analytic.
    """

    def __init__(self, vocab_size: int, dim: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W = (rng.standard_normal((vocab_size, dim)) / np.sqrt(dim)).astype("float64")
        self.dim, self.vocab_size = dim, vocab_size

    def student_logits(self, prefix: np.ndarray) -> np.ndarray:
        pooled = prefix.mean(axis=0)  # [d]
        return self.W @ pooled

    def optimize(self, prefix: np.ndarray, teacher_targets: list[np.ndarray], steps: int = 300,
                 lr: float = 0.5) -> tuple[np.ndarray, list[float]]:
        prefix = np.asarray(prefix, dtype="float64").copy()
        kl_hist = []
        for step in range(steps):
            total_kl = 0.0
            g_pooled = np.zeros(prefix.shape[1])
            for t in teacher_targets:
                s = self.student_logits(prefix)
                total_kl += _kl(t, s)
                d_kl = _softmax(s) - _softmax(t)           # dKL/ds
                g_pooled += self.W.T @ d_kl                 # [d] — gradient wrt the pooled vector
            kl_hist.append(total_kl / len(teacher_targets))
            # all rows receive the same update (logits depend on the mean), so the
            # pooled vector moves by exactly the row update: grad = g_pooled, no dilution
            prefix -= (lr * g_pooled / len(teacher_targets))[np.newaxis, :]
        return prefix, kl_hist


class TorchDistillBackend:
    """Real self-distillation on a frozen HF causal LM (lazy torch/transformers)."""

    def __init__(self, base_model: str, device: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(base_model)
        self.model = AutoModelForCausalLM.from_pretrained(base_model)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        if device:
            self.model.to(device)
        self.dim = self.model.config.hidden_size
        self.vocab_size = self.model.config.vocab_size

    def _teacher_logits(self, prompt: str, context: str) -> np.ndarray:
        enc = self.tok(context + "\n\n" + prompt, return_tensors="pt", truncation=True, max_length=1024).to(self.model.device)
        with self.torch.no_grad():
            out = self.model(**enc).logits[0, -1, :].float().cpu().numpy()
        return out

    def optimize(self, prefix: np.ndarray, qa_batches: list[dict], steps: int = 200, lr: float = 0.05) -> tuple[np.ndarray, list[float]]:
        """qa_batches: [{'prompt','context','target_ids'}]; prefix = trainable embedding params."""
        self.torch.manual_seed(0)
        P = self.torch.tensor(np.asarray(prefix, dtype="float32"), requires_grad=True)
        opt = self.torch.optim.Adam([P], lr=lr)
        kl_hist = []
        for step in range(steps):
            total_kl = 0.0
            opt.zero_grad()
            for b in qa_batches:
                ids = self.torch.tensor(b["input_ids"]).unsqueeze(0)
                embeds = self.model.get_input_embeddings()(ids)          # [1, T, d]
                full = self.torch.cat([P.unsqueeze(0).to(embeds.dtype), embeds], dim=1)
                out = self.model(inputs_embeds=full).logits[0, P.shape[0]:, :]
                tgt = self.torch.tensor(b["teacher_logits"])
                total_kl = total_kl + self.torch.nn.functional.kl_div(
                    self.torch.log_softmax(out, dim=-1), self.torch.log_softmax(tgt, dim=-1),
                    reduction="batchmean", log_target=True)
            total_kl.backward()
            opt.step()
            kl_hist.append(float(total_kl.detach()))
        return P.detach().float().cpu().numpy(), kl_hist


def distill_domain(pack_path, out_dir, backend=None, domain: str = "default", n_tokens: int = 10,
                   dim: int = 64, steps: int = 300, lr: float = 0.5, max_pairs: int = 24) -> dict:
    """pack → distilled soft prompt for a domain. Saves soft_prompts/<domain>.npz + registry."""
    from ..engram.retriever import EngramRetriever
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    r = EngramRetriever(pack_path)
    engrams = [e for e in r.engrams if len(e.get("text", "")) > 40][:max_pairs]
    if not engrams:
        raise ValueError("no substantial engrams to distill")
    # teacher targets = the "with context" distribution; in the surrogate we derive
    # them from engram token mass (the thing recall would have injected)
    texts = [e.get("text", "") for e in engrams]
    vocab_hint = sorted({w.lower() for t in texts for w in __import__("re").findall(r"[a-z]{4,}", " ".join(texts))})
    if backend is None:
        # square, full-rank surrogate: every teacher target is reachable, so the
        # measured KL reduction reflects the optimization, not a rank floor
        v = max(8, min(64, len(vocab_hint)))
        backend = LinearSurrogateBackend(vocab_size=v, dim=v)
        vocab_hint = vocab_hint[:v]
    idx = {w: i for i, w in enumerate(vocab_hint)}
    teacher_targets = []
    for t in texts:
        tgt = np.zeros(backend.vocab_size)
        for w in __import__("re").findall(r"[a-z]+", t.lower()):
            if w in idx:
                tgt[idx[w]] += 1.0
        s = tgt.sum()
        teacher_targets.append((tgt / (s + 1e-9) * 8.0) if s else tgt)  # logit-scale mass
    prefix0 = np.random.default_rng(0).standard_normal((n_tokens, backend.dim)) * 0.05
    prefix, kl_hist = backend.optimize(prefix0, teacher_targets, steps=steps, lr=lr)
    fid = hashlib.sha1((domain + json.dumps(vocab_hint[:20])).encode()).hexdigest()[:12]
    art = out_dir / f"{domain}.npz"
    np.savez_compressed(
        art, prefix=prefix.astype("float32"),
        meta=np.array(json.dumps({
            "version": DISTILL_VERSION, "domain": domain, "id": f"sp-{fid}",
            "n_tokens": n_tokens, "dim": int(prefix.shape[1]),
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "pack": str(pack_path), "n_pairs": len(teacher_targets),
            "backend": type(backend).__name__, "kl_first": kl_hist[0], "kl_last": kl_hist[-1],
        })),
    )
    stats = {"artifact": str(art), "domain": domain, "n_tokens": n_tokens, "dim": int(prefix.shape[1]),
             "kl_first": kl_hist[0], "kl_last": kl_hist[-1],
             "reduction": round(kl_hist[0] / max(kl_hist[-1], 1e-9), 2)}
    logger.info(f"Soft prompt '{domain}' -> {art} (KL {stats['kl_first']:.4f} -> {stats['kl_last']:.4f})")
    return stats


def load_soft_prompt(path) -> tuple[np.ndarray, dict]:
    z = np.load(path, allow_pickle=True)
    return z["prefix"].astype("float32"), json.loads(str(z["meta"]))
