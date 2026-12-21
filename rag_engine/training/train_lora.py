"""Skill packs — Gekhman-filtered LoRA/DoRA/QLoRA training (Plan P4).

Rule from the research (Gekhman et al., EMNLP 2024): fine-tuning on facts the
base model does NOT know teaches hallucination. So `train_skill_pack`:

1. builds QA rows from the engram pack (training/qa.py)
2. optionally probes the base model (`probe_fn(question) -> bool is_known`)
   and **drops unknown-fact rows** — only behavior/format skill is trained
3. fits a small adapter via an injectable trainer (TransformersTrainer wraps
   peft/transformers lazily; tests inject a mock)
4. writes `skill_pack.json` (id, fingerprint, provenance) next to the adapter

Convert to a runtime-loadable GGUF adapter afterwards:
`python convert_lora_to_gguf.py <adapter_dir> <out>.gguf` (llama.cpp),
then `llama-server --model base.gguf --lora skill.gguf` / per-request scales.
"""
import json, hashlib, pathlib, logging, time
import numpy as np

logger = logging.getLogger("rag_engine")

SKILL_VERSION = "1.0"


def gekhman_filter(rows: list[dict], probe_fn=None, keep_behavior: bool = True) -> tuple[list[dict], dict]:
    """Drop fact rows the base model doesn't know. probe_fn(question)->bool is_known.

    With no probe, ALL fact rows are dropped (fail-safe default: training on
    unknown facts is what creates hallucination).
    """
    kept, stats = [], {"in": len(rows), "dropped_unknown_facts": 0, "kept_fact": 0, "kept_behavior": 0}
    for row in rows:
        kind = row.get("meta", {}).get("kind", "behavior")
        if kind == "fact":
            if probe_fn is not None and probe_fn(row["question"]):
                kept.append(row)
                stats["kept_fact"] += 1
            else:
                stats["dropped_unknown_facts"] += 1
        elif keep_behavior:
            kept.append(row)
            stats["kept_behavior"] += 1
    stats["out"] = len(kept)
    if stats["dropped_unknown_facts"]:
        logger.info(f"Gekhman filter: dropped {stats['dropped_unknown_facts']} unknown-fact rows "
                    f"(kept {stats['kept_fact']} known facts, {stats['kept_behavior']} behavior)")
    return kept, stats


class TransformersTrainer:
    """Real trainer: peft LoRA/DoRA (+optional 4-bit QLoRA) on a HF causal LM. Lazy imports."""

    def __init__(self, base_model: str, device_map: str = "auto", load_in_4bit: bool = False):
        import torch
        self.torch = torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        kwargs = {"device_map": device_map}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
            kwargs["torch_dtype"] = torch.float16
        self.tok = AutoTokenizer.from_pretrained(base_model)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(base_model, **kwargs)
        self.device_map = device_map

    def fit(self, rows: list[dict], cfg: "LoRATrainConfig", out_dir: pathlib.Path) -> dict:
        from peft import LoraConfig, get_peft_model
        from torch.utils.data import DataLoader
        lcfg = LoraConfig(
            r=cfg.r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
            target_modules=cfg.target_modules, use_dora=cfg.use_dora, bias="none", task_type="CAUSAL_LM",
        )
        model = get_peft_model(self.model, lcfg)
        model.train()
        model.print_trainable_parameters()
        opt = self.torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)

        def encode(row):
            prompt = f"### Question:\n{row['question']}\n\n### Answer:\n{row['answer']}"
            enc = self.tok(prompt, truncation=True, max_length=cfg.max_seq_len, return_tensors="pt")
            enc["labels"] = enc["input_ids"].clone()
            return {k: v.squeeze(0) for k, v in enc.items()}

        dl = DataLoader([encode(r) for r in rows], batch_size=cfg.batch_size, shuffle=True)
        losses = []
        for epoch in range(cfg.epochs):
            for batch in dl:
                batch = {k: v.to(model.device) for k, v in batch.items()}
                out = model(**batch)
                out.loss.backward()
                opt.step()
                opt.zero_grad()
                losses.append(float(out.loss))
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(out_dir))
        return {"losses": losses, "steps": len(losses), "adapter": str(out_dir),
                "mean_loss": float(np.mean(losses)) if losses else None}


class MockTrainer:
    """Test double: records rows, writes a valid-looking adapter dir, deterministic 'loss'."""

    def __init__(self, fail: bool = False):
        self.rows_seen: list[dict] = []
        self.fail = fail

    def fit(self, rows: list[dict], cfg: "LoRATrainConfig", out_dir: pathlib.Path) -> dict:
        if self.fail:
            raise RuntimeError("mock training failure")
        self.rows_seen = list(rows)
        out_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(0)
        rng.standard_normal((cfg.r, 8)).astype("float32").tofile(out_dir / "adapter_A.bin")
        rng.standard_normal((8, cfg.r)).astype("float32").tofile(out_dir / "adapter_B.bin")
        (out_dir / "adapter_config.json").write_text(json.dumps(
            {"r": cfg.r, "lora_alpha": cfg.lora_alpha, "use_dora": cfg.use_dora,
             "target_modules": cfg.target_modules}), encoding="utf-8")
        losses = [1.0 / (i + 1) for i in range(cfg.epochs * max(1, len(rows)))]
        return {"losses": losses, "steps": len(losses), "adapter": str(out_dir), "mean_loss": float(np.mean(losses))}


class LoRATrainConfig:
    def __init__(self, base_model: str = "Qwen/Qwen2.5-3B-Instruct", r: int = 16, lora_alpha: int = 32,
                 lora_dropout: float = 0.05, target_modules: list | None = None, use_dora: bool = True,
                 qlora_4bit: bool = False, epochs: int = 3, lr: float = 2e-4, batch_size: int = 4,
                 max_seq_len: int = 1024, gekhman_filter: bool = True, skill_name: str = "novium_skill"):
        self.base_model = base_model
        self.r = r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.target_modules = target_modules or ["q_proj", "v_proj"]
        self.use_dora = use_dora
        self.qlora_4bit = qlora_4bit
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.gekhman_filter = gekhman_filter
        self.skill_name = skill_name


def train_skill_pack(qa_rows: list[dict] | str, out_dir, cfg: LoRATrainConfig | None = None,
                     trainer=None, probe_fn=None, fingerprint: dict | None = None) -> dict:
    """QA rows (list) or path to qa.jsonl -> trained adapter dir + skill_pack.json."""
    cfg = cfg or LoRATrainConfig()
    out_dir = pathlib.Path(out_dir)
    if isinstance(qa_rows, (str, pathlib.Path)):
        rows = [json.loads(l) for l in pathlib.Path(qa_rows).read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        rows = list(qa_rows)
    if not rows:
        raise ValueError("no QA rows to train on")
    filt_stats = None
    if cfg.gekhman_filter:
        rows, filt_stats = gekhman_filter(rows, probe_fn=probe_fn)
        if not rows:
            raise ValueError("Gekhman filter dropped every row — base model knows none of these facts; "
                             "keep them in the engram (retrieval), don't fine-tune on them")
    trainer = trainer  # injectable for tests
    if trainer is None:
        trainer = TransformersTrainer(cfg.base_model, load_in_4bit=cfg.qlora_4bit)
    result = trainer.fit(rows, cfg, out_dir)
    pack_id = "skill-" + hashlib.sha1(
        (cfg.skill_name + json.dumps(sorted(r["question"] for r in rows))).encode()).hexdigest()[:12]
    meta = {
        "version": SKILL_VERSION, "id": pack_id, "skill": cfg.skill_name,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_model": cfg.base_model, "fingerprint": fingerprint or {"model_family": cfg.base_model},
        "config": {"r": cfg.r, "lora_alpha": cfg.lora_alpha, "use_dora": cfg.use_dora,
                   "target_modules": cfg.target_modules, "epochs": cfg.epochs, "lr": cfg.lr},
        "rows": len(rows), "gekhman": filt_stats,
        "train": {"steps": result["steps"], "mean_loss": result["mean_loss"]},
        "gguf_hint": "python convert_lora_to_gguf.py <adapter_dir> skill.gguf  # then --lora skill.gguf",
    }
    (out_dir / "skill_pack.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info(f"Skill pack {pack_id} -> {out_dir} ({meta['rows']} rows, mean_loss={meta['train']['mean_loss']})")
    return meta
