# SMALL_WEIGHTS — Adding Knowledge to a Model After Training, Without Post-Training

**Research doc + Novium plan — 2026-12-21.** How to give a frozen model new knowledge/skills by
attaching *small weights* (or weightless vectors), instead of full post-training. Complements the
engram pipeline (`rag_engine/engram/`) — this doc is the map from "memory outside the model" to
"memory inside the model".

---

## 0. TL;DR

| You want to add... | Use | New weights | Trained? |
|---|---|---|---|
| Fresh / private / volatile **facts** | RAG + engram memory (you have this) | 0 | no |
| **Behavior**: style, format, task skill | LoRA/DoRA skill pack (served multi-LoRA) | ~0.1–1% | yes, small |
| Concepts/moods as a **bias** | Steering (control) vectors | 0 (activations) | no — captured |
| Domain **knowledge, no retrieval at runtime** | Prompt distillation into soft prompts | ~0.01% (prefix) | yes, tiny |
| A handful of **fact fixes** | Knowledge editing (AlphaEdit/MEMIT) | edits existing weights | no — solved update |
| Raw **capacity** (research) | Memory layers, MoE upcycling | millions–billions | partial |
| **Speed** | Medusa/EAGLE speculative heads | ~0.5–1% | yes, small |

**The governing rule from the literature:** *retrieval/memory for knowledge, small weights for
behavior, editing for surgical fixes.* Fine-tuning on **new facts** actively teaches hallucination
(Gekhman et al., EMNLP 2024) — so the engram stays the fact store, and small weights carry skill.

---

## 1. The spectrum

```
no weights ────────────────────────────────────────────────────────► full post-training
  │ RAG/memory        activation          tiny trained        surgical        structural
  │ (your engram)     steering            weights (PEFT)      edits           additions
  │ 0 params          0 params            0.01–1% params      ~0 (edits)      +M/+B params
```

---

## 2. Tier A — Zero-weight knowledge (inference-time memory)

What the Novium stack already does, plus the frontier around it.

| Technique | Idea | Status vs Novium |
|---|---|---|
| **RAG** | Retrieve docs → stuff context | ✅ done (`rag_engine/`, hybrid search) |
| **Agent memory** (MemGPT/Letta, Mem0, Zep/Graphiti) | Persistent memory with importance/recency/decay, graph links | ✅ **engram pack = this**: importance, strength, RL decay, associations, brain graph |
| **A-MEM** (NeurIPS 2025, arXiv:2502.12110) | Zettelkasten notes: LLM generates keywords/tags, links evolve as memories arrive | ⚠️ engram compiler is rule-based (tf·idf keywords, regex entities) — LLM-assisted keyword/link generation is a cheap upgrade |
| **HippoRAG / HippoRAG 2** (arXiv:2405.14831) | Hippocampal indexing: OpenIE triple graph + Personalized PageRank over entities for multi-hop recall | ⚠️ `brain.json` has concepts+edges — add PPR-based multi-hop retrieval to be at parity |
| **kNN-LM** (Khandelwal et al.) | Interpolate base LM's next-token distribution with a kNN lookup over a (hidden-state → token) datastore | 🔲 engram pack + FAISS is a ready datastore — see Plan P3 |
| **Titans / test-time training** (Google, arXiv:2501.00663) | A neural long-term memory (MLP) updated by gradient *at inference*; "memorize at test time" | 🔲 research track — no post-training needed but new architecture |

**Limits of Tier A** (from research): kNN-LM helps factual/verbatim domains but *not* open-ended
generation quality ("Great Memory, Shallow Reasoning", arXiv:2408.11815); RAG adds latency + context
bill and doesn't change behavior.

---

## 3. Tier B — Weightless weight: activation & prompt vectors

No weights are added; vectors modify activations or input embeddings. Reversible, composable,
near-zero latency.

- **Steering / control vectors** (ActAdd, CAA; IBM's ICLR-2025 `activation-steering` lib;
  survey arXiv:2502.17601): capture `act(with-concept) − act(without-concept)` at chosen layers,
  add `α·v` during inference. Steers honesty, style, topic focus. Weakness: behavior-level, not
  fact-level; steering datasets are an attack surface (arXiv:2606.05958).
- **Soft prompts / prefix tuning** (Lester et al.; ICLR 2024 analysis): a few trainable tokens'
  embeddings prepended to input. ~0.01% params. Less expressive than full FT (ICLR 2024) but
  **"Knowledge Injection via Prompt Distillation"** (arXiv:2412.14964) closes the gap: generate
  QA pairs about the knowledge, self-distill RAG-with-context into a soft prompt → **reaches RAG
  performance with zero runtime retrieval**.
- **LLaMA-Adapter-style zero-init attention prefixes**: learnable prefix gates, zero-init so the
  frozen model starts untouched.
- **In-context vectors / function vectors**: mean-pooled activation differences from few-shot demos,
  applied at test time.

**Novium angle:** the engram pack can *generate* steering sets — a concept's engrams (with) vs
irrelevant engrams (without) → contrastive capture → one control vector per brain concept. See P2.

---

## 4. Tier C — Tiny trained weights (PEFT)

Small tensors trained and attached (or merged). This is "small weights" in the purest sense.

| Method | Params | Notes |
|---|---|---|
| **LoRA** | ~0.1–1% | low-rank ΔW = BA; mergeable into base weights |
| **QLoRA** | same | train big models on 1 GPU via 4-bit base |
| **DoRA** (NVIDIA 2024) | same | decomposes magnitude/direction; beats LoRA esp. under RLVR (arXiv:2512.23165) |
| **VeRA** | ~10× smaller than LoRA | frozen random bases, train 2 scaling vectors |
| **rsLoRA / AdaLoRA / OSoRA / RidgeLoRA** | varies | rank/scaling refinements (2024–2025) |
| **IA³ / BitFit** | <0.1% | per-channel scales / bias-only |
| **(M)ixture-of-LoRA-Experts** | per-task | route among adapters |

**Critical caveat — knowledge vs behavior:** Gekhman et al. (EMNLP 2024, arXiv:2405.05904):
SFT on facts the model doesn't know ("Unknown") → *slower fitting, and when it fits, test accuracy
falls linearly* = trained hallucination. Models acquire facts in pretraining; SFT teaches **use**,
not **facts**. Corroborated by 2026 multi-domain factuality studies (fine-tuning on scientific data
increases hallucination when new facts interact poorly with pretrained knowledge).

**Serving small weights at scale:** S-LoRA / Punica (SGMV kernels) / dLoRA / vLLM+SGLang —
thousands of adapters per base model, CPU-paged, ~4× naive throughput. Adapters become a
**runtime resource**, like your engram pack.

**Composition:** task vectors (ΔW per skill) add/subtract via task arithmetic; **TIES-Merging**
(elect signs, trim) and **DARE** (drop 99%, rescale) make many-vector merges stable — mergekit's
`dare_ties`. "Personality vectors" (EMNLP 2025) apply this to persona. Skills become artifacts you
can add, remove, and merge — the weight-world version of your engram pack.

---

## 5. Tier D — Surgical weight edits (knowledge editing)

Change specific facts *inside* the weights with a solved update, no training loop.

- **ROME** (single fact, causal-tracing located MLP edit) → **MEMIT** (batch, thousands of facts) →
  **AlphaEdit** (ICLR 2025 oral: projects edits into the **null space** of preserved knowledge —
  minimizes collateral damage) → **r-ROME/EMMET** (faster/broader).
- **WISE** (RNN-style memory routing between old/new weights), **GRACE** (codebook adapter —
  discrete, reversible), **SERAC** (wrapper memory; the model itself untouched).

**Hard warnings from 2025 literature — treat as experimental:**
- *Position: Editing LLMs Poses Serious Safety Risks* (ICML 2025, arXiv:2502.02958): edits are
  covert, batch edits degrade models, and KE vs PEFT tradeoffs are worse than advertised.
- *Can Fine-Tuning Erase Your Edits?* (arXiv:2511.05852): edits are fragile — later fine-tuning
  either erases them or silently preserves malicious ones. Edits and adapters don't compose cleanly.

---

## 6. Tier E — Structural additions (research track)

- **Memory Layers at Scale** (Meta FAIR, ICML 2025, arXiv:2412.09764): sparse trainable key-value
  memory (product-key lookup, FAISS-like) bolted alongside FFNs — **+capacity at ~constant FLOPs**;
  scaled to 128B memory params / 1T tokens; biggest gains exactly on factual tasks. Conceptually the
  "inside-the-model engram". Normally needs continued pretraining, but product-key layers can be
  added and trained on a new corpus for far less than a full run.
- **Sparse upcycling → MoE** (Google; Qwen3 upcycling lineage): copy dense FFN into N expert banks +
  train a tiny router — capacity added with brief continued training; SIMoE / cluster-aware variants
  improve expert diversity (2025).
- **Speculative heads** (speed, not knowledge): **Medusa** (~0.5% params, one linear head per
  future position), **EAGLE-2/3** (one decoder layer, <1B params even for a 70B target, reusing
  frozen embedding+LM head) — 2–4× decode speedup, output-identical to the base model.
- **Side-tuning / LiT / model stitching**: freeze base, train a small parallel branch, blend outputs.

---

## 7. Decision matrix

| Symptom | Fix | Tier |
|---|---|---|
| "It doesn't know X" (fact, changes often) | engram/RAG recall | A |
| "It doesn't know X" (fact, stable, high-value) | prompt distillation → soft prompt | B |
| "It knows X but answers in the wrong format/style" | LoRA/DoRA skill pack | C |
| "It drifts from persona/policy" | steering vectors | B |
| "One fact is wrong and dangerous" | AlphaEdit/MEMIT edit (with eval + rollback) | D |
| "Model is out of capacity for a domain" | memory layers / MoE upcycling | E |
| "Too slow" | Medusa/EAGLE heads | E |
| "Multi-user, many skills" | multi-LoRA serving + task-vector composition | C |

---

## 8. NOVIUM PLAN

Everything builds on what exists: engram pack (`engram_pack.jsonl`), `brain.json` concepts/edges,
FAISS index, hybrid retrieval, RL scheduler. Base model suggestion: a small open weights model
(Qwen2.5-3B/7B or Llama-3.2-3B) so every tier is runnable locally.

### P0 — DONE ✅
Engram pack + brain + hybrid retrieval + FAISS + RL decay/reinforcement (`rag_engine/engram/`,
`rag_engine/retrieval/`).

### P1 — Engram-in-context (polish, ~1–2 days)
Activation-weighted context assembly: `recall()` hits → budgeted system-prompt block (activation ×
strength ordering, dedup via associations). Add `engram/context.py` + `/api/context?q=` endpoint.
*Value: makes every engram consumer (Novium Agent) consistent.*

### P2 — Cortex vectors: steering from memory (~3–5 days) — the novel one
Compile each brain concept into a **control vector**: contrastive activation capture
(engrams-about-concept vs unrelated engrams) with hooks on a small base model.
- New: `engram/steering.py` (capture, store `cortex_vectors.json`, apply wrapper)
- Deps: `torch`, `transformers` (already implied by sentence-transformers path)
- Eval: A/B on held-out engram QA — does steering toward concept X improve recall-of-X without
  hurting others?
*Caveat from research: steering moves behavior, not facts — position as bias/mode control.*

### P3 — kNN-LM over the engram pack (~3–4 days)
Hidden-state → FAISS lookup → next-token distribution interpolation (λ ≈ 0.2–0.5).
- New: `engram/knnlm.py`; store hidden states at build time (one pass)
- **Scope it**: factual/verbatim domains (code, docs, tables) per the "Great Memory, Shallow
  Reasoning" limits — skip open-ended chat.

### P4 — Skill packs: DoRA/QLoRA trained from the dataset compiler (~1 week) — highest practical value
The compiler already exports QA/parquet datasets. Add a training leg:
- New: `training/train_lora.py` (peft + transformers + QLoRA), **behavior-only data filter**:
  probe base model first, drop "unknown facts" rows (Gekhman filter) → train format/skill only
- Serve: vLLM multi-LoRA (S-LoRA/Punica semantics) — one base model, many Novium skill packs
- Compose: TIES/DARE (`mergekit`-style) to merge packs; store packs like engrams (id, source, hash)
*Rule: facts stay in the engram; skills go in the pack.*

### P5 — Prompt distillation of engram domains (~4–6 days)
Per-domain soft prompts via self-distillation (arXiv:2412.14964 recipe): engram → QA gen →
distill RAG-with-context into prefix embeddings. Result: domain knowledge *inside* a ~50KB
prefix, no retrieval at runtime; re-distill when the engram pack changes (scheduler already knows
when memory moved).
- New: `training/distill_prompt.py`, artifacts: `soft_prompts/<domain>.bin`

### P6 — Surgical fact edits (experimental, gated)
AlphaEdit-style edits from a curated fact ledger derived from `brain.json` concepts
(subject–relation–object). Only behind: eval harness (paraphrase + neighborhood + untouched-domain
checks), weight snapshot + rollback, and the safety-position caveats documented. Use for "one wrong
dangerous fact", never bulk.

### P7 — Research track (watchlist)
Memory layers (product-key KV trained on the Novium corpus — the true "engram inside the model"),
MoE sparse upcycling of a small base model, Titans/MIRAS-style test-time memory for the Novium
Runtime, A-MEM-style LLM-generated engram keywords/links (cheap upgrade to the compiler).

### P-GGUF — The Novium substrate: dataset-as-weights for llama.cpp (~1–2 weeks, see §9)
The compiler's endgame artifact: a shard that plugs into **any matching GGUF** at runtime and acts
as weights — via llama.cpp's two native small-weight hooks (control vectors, LoRA GGUF) plus a
kNN-LM decode shim, stored SSD-first with optional RAM/VRAM tiering.

### Sequencing & validation
```
P1 → P2 → P-GGUF (context + cvec tiers) → P4 → P5 → P-GGUF (kNN leg) → (P6, P7)
```
P-GGUF splits in two: the runtime shim ships with context injection + control-vector GGUF export
first (native hooks, no shim decode changes), and the kNN-LM decode leg lands after P3's datastore
exists. Every phase ships with the same harness: `novium stress` tiers + a facts-vs-behavior eval set
(recall@k for memory tiers, format-adherence for skill packs, hallucination-rate for anything that
touches weights — per Gekhman). Engram pack versioning (`manifest.json` already tracks builds)
gives clean before/after comparisons.

---

## 9. THE GGUF SUBSTRATE — dataset-as-weights at runtime

**Goal restated:** the compiler emits an artifact that sits mostly on **SSD**, optionally pages into
**RAM/VRAM**, plugs into a running **GGUF** model, and improves output *as if* weights were added —
no post-training of the base model.

### 9.1 What llama.cpp natively accepts today (verified)

| Hook | Flag / API | Artifact format | Dataset-derived? |
|---|---|---|---|
| **Control vectors** | `--control-vector f.gguf`, `--control-vector-scaled f:s`, `--control-vector-layer-range a b`; `llama_control_vector_load/apply` C API | GGUF, `general.architecture=controlvector`, F32 `direction.N` per layer + `controlvector.model_hint` | **YES** — PCA over activation pairs captured on dataset prompts (repeng / built-in `cvector-generator`; ~60s for 7B on a 4090) |
| **LoRA adapters** | `--lora f.gguf:s`, per-request `"lora": [{"name":..., "scale":...}]` on llama-server (hot-adjustable) | GGUF with `*.lora_a`/`*.lora_b` F32/F16/BF16 + `adapter.lora.alpha` (PEFT→GGUF via `convert_lora_to_gguf.py`, HF "GGUF-my-LoRA") | only via training (P4 skill packs) |
| **Context injection** | prompt / `/api/recall` above the model | engram pack + brain.json | ✅ already built |
| *(no native kNN-LM)* | needs a decode shim (see 9.3) | datastore of (hidden state → next-token distribution) | **YES** — the literal "dataset acts as weights" path |

Cortex vectors (P2) therefore export **directly to llama.cpp control-vector GGUF** — that's the
cheapest true "weights-like" plug-in and requires zero training of the base model. Known caveat:
control vectors are currently re-read from KV cache across turns (llama.cpp issue #32341) — multi-turn
steering semantics are still settling upstream.

### 9.2 The honest compatibility truth

Nothing dataset-shaped is **universally** plug-compatible across arbitrary GGUFs — activation spaces,
hidden dims, and tokenizers differ per model. Every artifact must carry a **fingerprint**:
`{model_family, n_embd, n_layer, capture_layer(s), tokenizer_hash, quant-insensitive flag}`. The
control-vector GGUF format already has `model_hint` for exactly this. So the real contract is:
*"compile once per model family → plug into any GGUF of that family (any quant)".* Quantization
tolerance is good in practice (vectors validated across Q4–Q8 and fp16 of the same base), but verify
per pair. This is why the compiler, not a hand-made file, must own artifact generation.

### 9.3 The kNN-LM shim — where the dataset literally becomes a weight contribution

At decode step t, with the base GGUF producing logits from hidden state `h_t` (capture at the embed
output or a mid layer):

```
p_final = (1−λ)·p_GGUF + λ·p_kNN        λ ∈ [0.1, 0.5]
p_kNN   = softmax over next-token counts of the k nearest datastore keys to h_t
```

- llama.cpp has no native hook for this → wrap via **llama-cpp-python** (full logits access, Python
  loop) or a llama-server proxy that consumes `logits` + `embeddings` endpoints. 
- **Entropy-gate it**: query the datastore only when the base model is uncertain (low top-prob /
  high entropy). Typical uncertainty fraction ≪ 1 of tokens → SSD round-trips become rare, and
  quality keeps the kNN-LM gains where they matter (factual/verbatim spans).
- Research-backed limits stand (§2): great for code/docs/tables recall, neutral-to-negative for
  open-ended creative text — make λ domain-conditional (per doc_type of the winning engrams).

### 9.4 Storage tiering — SSD first, RAM/VRAM optional (the design that works)

```
VRAM (optional)   centroids / top-level quantizer only, or a small hot shard (~10–100 MB)
RAM (page cache)  hot partitions + LRU engram pages; OS mmap does most of the work
SSD (home)        immutable shards: PQ-compressed keys, sparse top-k token distributions,
                  engram metadata (importance/strength/associations), FAISS OnDiskInvertedLists
                  or DiskANN/SPANN for billion-key scale
```

- **LSM-style lifecycle** — this is where your RL scheduler becomes infrastructure: reinforced
  engrams accumulate in a small **hot tier** (RAM, like a memtable); a background **compaction**
  merges them into new immutable SSD shards periodically (prune + `r_ema`-ordered packing). Decay
  prunes; restore re-imports from archive shards.
- **Size math**: 1M engram keys × 384-dim PQ16 (24 bytes/key) ≈ **24 MB of SSD** + sparse token
  distributions (~50–200 B/key) → a 100k-doc corpus fits in well under 1 GB, cold, on SSD.
- Control vectors and soft prompts are **tiny** (KBs–MBs): they can even ride **inside the shard
  header** — a single `.nengram` file that is itself a valid GGUF (control-vector GGUFs already
  are), carrying kNN-shard references + engram metadata in GGUF metadata KV pairs.

### 9.5 Shard format proposal — `.nengram` (v0)

```
nengram.gguf (GGUF container)
├─ metadata: schema_version, base_fingerprint, tokenizer_hash, built_at, RL state (r_ema totals)
├─ control_vectors: per-concept direction.N tensors (llama.cpp-loadable directly)
├─ knn_shard_refs: [{path, pq_config, n_keys, layer}]
├─ engram_index: id → {offset, importance, strength, r_ema, associations}  (mmap-able)
└─ soft_prompts: optional distilled prefixes (P5), consumers opt-in
```

Runtime contract: `novium_runtime --model base.Q4_K_M.gguf --nengram domain.nengram.gguf --tier ssd|ram|vram`

### 9.6 Latency budget (SSD path)

| Step | Cost |
|---|---|
| entropy check (top-logprob) | ~0 (already computed) |
| FAISS PQ scan over 1M keys (SIMD, SSD mmap warm) | 1–10 ms |
| cold shard fault (NVMe) | 50–200 µs/page; amortized by LRU |
| distribution blend | negligible |

Gate + warm cache ⇒ datastore touches only a few % of tokens; worst-case added latency per
affected token stays in the low tens of ms — imperceptible at token cadence.

### 9.7 Updating the "any GGUF" claim into the contract

The marketing sentence — *"natively plugs into any GGUF"* — becomes an engineering contract:

1. **Context injection (Tier A)**: works with literally any GGUF, any quant, today.
2. **Control vectors**: any GGUF of the captured architecture+family (llama.cpp enforces the
   `controlvector` arch; `model_hint` warns on mismatch) — any quant of that family.
3. **LoRA GGUF**: same family + compatible arch (llama.cpp validates shapes at load).
4. **kNN shim**: same family + same tokenizer + capture-layer dims (fingerprint-enforced).
5. **Cross-family transfer**: only via the compiler — re-capture/re-compile per family. The
   compiler automates this; artifacts stay small (KBs–MBs + shard GBs at most).

---

## 10. Key references

- Gekhman et al., *Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?* — arXiv:2405.05904
- Khandelwal et al., *kNN-LM* — arXiv:1911.00172; limits: arXiv:2408.11815, arXiv:2305.14625; efficient NN-LM (PQ/pruning) — arXiv:2109.04212
- *Knowledge Injection via Prompt Distillation* — arXiv:2412.14964 (reaches RAG perf, no runtime retrieval)
- Zou et al., *Representation Engineering*; IBM activation-steering (ICLR 2025); survey arXiv:2502.17601
- llama.cpp control vectors — PR #5970 (repeng, vgel); `cvector-generator` tool; KV-cache steering caveat — issue #32341
- Hu et al., *LoRA* — arXiv:2106.09685; DoRA — arXiv:2402.09353; VeRA — arXiv:2310.11454; llama.cpp LoRA-GGUF — PR #8332, HF "GGUF-my-LoRA"
- Meng et al., *ROME* — arXiv:2202.05262; *MEMIT* — arXiv:2210.07229; *AlphaEdit* (ICLR 2025) — arXiv:2410.02355
- *Position: Editing LLMs Poses Serious Safety Risks* (ICML 2025) — arXiv:2502.02958; edit/FT fragility — arXiv:2511.05852
- Ilharco et al., *Task Vectors*; *TIES-Merging* — arXiv:2306.01708; *DARE* — arXiv:2311.03099
- Berges et al., *Memory Layers at Scale* (Meta, ICML 2025) — arXiv:2412.09764
- *Titans: Learning to Memorize at Test Time* (Google) — arXiv:2501.00663
- *A-MEM: Agentic Memory* (NeurIPS 2025) — arXiv:2502.12110; HippoRAG — arXiv:2405.14831
- *S-LoRA* — arXiv:2311.03285; Punica — arXiv:2310.18547
- *Medusa* — arXiv:2401.10774; *EAGLE* — arXiv:2401.15077
- Sparse upcycling — arXiv:2410.07524; *Sparse Upcycling* (Google) — Komatsuzaki et al.

---

## 11. The "engram" landscape in AI (digest, 2026-12-22)

Independent validation + upgrade paths discovered while researching the term:

**Memory systems (our lane — validated).** **ENGRAM** (arXiv:2511.12960, Nov 2025): typed memory
(episodic/semantic/procedural — our exact taxonomy) via one router+retriever → SOTA on LoCoMo,
+15 pts over full-context on LongMemEval at ~1% of tokens. **ENGRAM-R** (arXiv:2511.12987): fact
cards + typed retrieval for reasoning models → −85% input, −75% reasoning tokens at equal accuracy.
Ecosystem: several OSS "engram" agent-memory projects (one 8.6k★ Go+SQLite+MCP; ACT-R activation
decay + Hebbian association designs mirror our RL scheduler). Lesson: typed stores + simple dense
retrieval beat complex knowledge-graph pipelines.

**Weight engrams (the P6/P4 upgrade path).** **"AI Engram: In Search of Memory Traces in AI"**
(ICML 2026, arXiv:2606.14997): isolates the causal per-concept weight trace from a trained model in
closed form — `W⁺ = ΔW · Σ⁺(Σ⁺ + Σ⁻)†` where Σ± are uncentered covariances of target vs reference
inputs (the four neuroscience criteria → algebraic constraints). Enables **composable
inject/erase by linear arithmetic, no iterative optimization** — demonstrated MLP→LLM. This is the
principled replacement for our P6 heuristic ledger: the engram pack could compile into *actual
per-concept weight traces*. Also **Grafting** (Panigrahi et al. 2023): grafting **0.01%** of
fine-tuned ΔW recovers **95%** of fine-tuned performance — the ICLR-2025 blogpost
("In Search of the Engram in LLMs") names such parameter subsets *synaptic engrams*; validates
extreme sparsity in our skill packs / task vectors.

**Architectures.** Engram Neural Network (arXiv:2507.21474): RNN + explicit differentiable engram
matrix with Hebbian plasticity, LSTM-competitive on WikiText-103 with interpretable traces.
Neuroscience anchor: Semon (1921); Josselyn & Tonegawa 2020; dynamic engram consolidation
(nature/PMC 2024).

---

## 12. Capacity math — can 0.6B + 1 GB ≈ 3–7B? (2026-12-22)

**Storage axis — yes, the physics says so.** Allen-Zhu & Li (ICLR 2025, arXiv:2404.05405):
LLMs store **~2 bits/param** of factual knowledge (preserved under int8, 1000 exposures/fact). Therefore:

| Model | Parametric knowledge capacity |
|---|---|
| 0.6B | ~1.2 Gbit ≈ **150 MB** |
| 3B | ~6 Gbit ≈ **750 MB** |
| 7B | ~14 Gbit ≈ **1.75 GB** (“all English Wikipedia + textbooks”) |

A **1 GB substrate ≈ 250M tokens of indexed, deduplicated knowledge — 7× the 0.6B’s total
parametric capacity, between 3B and 7B capacity.** Bonus: parametric knowledge is only
~10–40% *extractable* (99% memorized, 9.7% extractable without augmentation — same paper);
retrieved engrams are ~100% extractable. Junk data cuts parametric capacity 20× —
the compiler’s dedup/quality filters are the retrieval-side equivalent.

**Behavioral axis — three papers agree retrieval ≈ 10–25× parameter equivalence, on covered knowledge:**
- kNN-LM (ICLR 2020): 100M-token model + 3B-token datastore **beats the model trained on all 3B tokens** (13.73 vs 15.17 ppl).
- RETRO (ICML 2022): 7.5B + 2T-token DB ≈ GPT-3 175B / Jurassic-1 178B (25× fewer params), beats 178B/280B on 10/16 Pile subsets; “gains similar to a 10× larger model”, constant across 172M–7.5B.
- Follow-up (EMNLP 2023): RETRO “largely outperforms GPT on knowledge-intensive tasks, **on par on other tasks**”.

**Verdict:** “0.6B + 1 GB ≈ 3–7B” holds for **factuality on the compiled corpus, grounded
citation, domain verbatim recall**; breaks for reasoning, math, out-of-corpus world knowledge,
and generation polish (the 0.6B’s verbalization is the weak link, not the knowledge).
Measured, not asserted: ag_engine/evaluation/knowledge_eval.py\ — mock-model proof:
**bare 0.0 → substrate 1.0 (lift 1.0) at a 71-token context bill.**


---

## 13. Hardware reality — average VRAM of the target user (2026-12-22)

**Steam Hardware Survey (Nov 2026, general PC population):** 8 GB = 35.0% (largest bucket),
12 GB = 20.8%, 16 GB = 17.1%, 24 GB = 2.3%. Cumulative: ≥8 GB = 78%, ≥12 GB = 41%,
≥16 GB = 20%. Top cards: RTX 5070 (12 GB), RTX 3060 (12 GB), RTX 4060 (8 GB).

**r/LocalLLaMA poll (n≈2,180):** 0–8 GB = 718 (~33%), 12–24 GB = ~1.1K (~50%),
32–48 GB = 348, 48 GB+ = ~23%. Community caveat: visible rigs (multi-3090, 128 GB Macs,
one 48-rig survey averaging 82.6 GB) are selection bias — “most hobbyists are still running
8–16GB VRAM cards.”

**Design point: 12–16 GB VRAM, 16–32 GB RAM; floor 8 GB; prosumer ceiling 24–32 GB.**

| VRAM | Model Q4_K_M | Free for substrate hot tier | Notes |
|---|---|---|---|
| 8 GB | 0.6B–8B (0.4–4.9 GB) | ~2–3 GB | full engram + kNN hot tier |
| 12 GB | 14B (~8.4 GB) | ~1–3 GB | full engram experience |
| 16 GB | 20–23B | ~2–5 GB | everything |
| 24 GB | 32–36B | ~3–6 GB | + resident kNN index |

Architecture validation: engram recall is CPU-side (0.002 MB measured) and context injection
is 0 VRAM — the heavy knowledge lives on SSD + RAM page cache, so the 12 GB user gets the
full substrate without ever needing >100–500 MB of VRAM. Resource modes map: tiny/low →
8–12 GB, balanced → 16 GB, full → 24 GB+.


---

## 14. What the community actually runs (Dec 2026) — model fingerprint targets

**Daily drivers by VRAM tier:** 8 GB → Qwen3.5-4B / Gemma 4 E4B; 12 GB → Gemma 4 12B /
Qwen3.5-9B; 16 GB → gpt-oss-20b; 24 GB → Qwen3.8-27B (dense) / Gemma 4 26B-A4B (MoE);
32 GB → Qwen3.6-35B-A3B; 64 GB+ → Qwen4 35B-A3B / Mistral 5 Nano 95B-A7B / gpt-oss-120b.

**The moment’s model: Qwen4 35B-A3B** (35B MoE, 3B active, 1M context, vision) — #1 downloads
(34.5M/30d), community Model-of-the-Year nominee, “huge win for VRAM-poor.” Qwen3.8-27B is the
dense fallback; Qwen3.8-Flash-Next (176.9B MoE) the 64 GB+ quality king; Inkling 2 Mini (26.4B,
1M ctx) the agent specialist; gpt-oss-20b the 16 GB pick.

**Structural trends that shape the substrate:**
1. **MoE dominance** — huge total params, small active compute (A3B/A4B/A7B). Users offload
   experts to system RAM (Qwen4 35B-A3B on RTX 4060 8GB @ 29 tok/s). Our SSD-first tiering
   mirrors the same pattern for knowledge.
2. **Qwen3-0.6B is the #1 most-downloaded open model of 2026 (201.9M)** — the 0.6B+substrate
   target is the most popular size class on earth; 12 of the top 15 downloads are <10B params.
3. **Context windows exploding** (256K–1M standard) while users complain about long-session
   coherence — our pitch is exactly “more knowledge, less context.”
4. **RAG embedders are standardized**: nomic-embed-text, mxbai-embed-large, bge-m3 (Ollama
   all-time #2/#15/#20) — first-class entries for the .bpack/shard fingerprint table so
   substrate stores interop with what users already embed with.

**Fingerprint priority list for cortex vectors / kNN stores / skill packs:**
Qwen3 (0.6B/1.7B/4B/8B/14B/32B), Qwen3.5 (4B/9B), Qwen3.8-27B, Qwen4-35B-A3B,
Gemma 4 (E4B/12B/26B-A4B), gpt-oss-20b, Inkling-2-Mini.


---

## 15. Context utilization — findings → countermeasures (2026-12-22)

The “go deeper on context” thread, grounded in community measurements:

| Finding (source) | Novium countermeasure (shipped) |
|---|---|
| Lost in the middle: facts found 50/73/5 across start/middle/end thirds (Gemma 4 E2B, measured) | **u-shape ordering** — best engram first, second-best last (primacy + recency); \uild_context(order=”u-shape”)\ |
| Context rot: 52→14→7→4 facts at 16k→32k→64k→98k | **sentence compression** — per-engram query-relevant extraction; 139→93 tokens measured |
| Small models copy example values (230M: 28/30 answered the example) | **minimal template** — terse framing, no concrete examples (280→97 chars) |
| Silent truncation drops 53% of long notes (Ollama middle-out) | **position map in stats** — exactly what got billed, at which slot |
| Loops/degeneration scale with context (512K loops end at 256K cap) | tiny context bills by design; entropy-gated kNN leg |

**Harness**: ag_engine/evaluation/context_eval.py\ — plant facts at start/middle/end among
distractors, measure per-position utilization with any generate_fn.
**Head-to-head (windowed-reader mock, 15-line attention budget):** novium regime
**utilization 1.0 @ 110 tokens** vs stuffed regime **0.33 @ 569 tokens** — the thesis in one number.
Real-model runs queue behind the llama-cpp-python build (compiling from source, no cp313 wheel).
