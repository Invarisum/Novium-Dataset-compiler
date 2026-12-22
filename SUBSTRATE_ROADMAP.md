# SUBSTRATE_ROADMAP — agent-skill-side features for the Knowledge Substrate

**Provenance:** pre-ship audit of sibling repo `Novium-Agent-skill` v1.1-b1 (commit `a0b5584`). Items **D2, D3, D5, E1, E2** from that audit are substrate-side by nature — they live here. Skill-side counterparts already shipped (D1 entry format, D4 injection rule, D6 merge strategy, E4/T14-T15 harness checks, E5 `--gate`, E3 local-tier docs): do not rebuild them here.

**Contract constraints (hard):**
- `novium.json` (skill repo) declares `agent_bridge: ">=1.0"` — every addition stays backward-compatible: v1 packs must keep loading, new fields optional. Handshake: `agent_bridge/recall.py:25` `check_compat()`.
- CLI output contracts are shared with the skill repo — keep byte-compatible where noted.
- Resource goal unchanged: engram recall at 0.23 ms / 46 ctx tokens (tiny mode) — no feature may blow the context bill.

**Existing hooks to build on (verified):**
- `agent_bridge/compile_agent.py:35` `compile_agent_memory()` · `:83` `is_stale()` · `:101` `run_cycle()`
- `agent_bridge/recall.py:45` `recall()` · `:63` `recall_hits()` · `:69` `record_outcome()` (writes `rewards.jsonl`)
- `agent_bridge/ingest.py:38` `_split_md_entries()` (parses dated memory entries) · `:59` `iter_agent_chunks()`
- `agent_bridge/federate.py:81` `federated_recall()` (cross-project)
- `engram/compiler.py` pack+brain · `engram/retriever.py` activation/touch · `engram/scheduler.py` decay/RL + `engram_schedule_report.json` · `engram/binary_pack.py` `.bpack`
- `embeddings/embedder.py` bge/minilm aliases + `.emb_cache.json` · `retrieval/strategies.py` 14-strategy registry

---

## D2 — Core memory blocks (Letta-style) · effort S-M

**What:** a small always-hot tier — `persona`, `active_decisions`, `current_context` — emitted by the compiler and **always prepended** to recall output regardless of query similarity; long tail stays semantic.
**Why:** similarity recall misses always-relevant state (current task, pinned decisions). Letta/MemGPT core-memory pattern: always-in-context blocks vs append-only archive.
**How:**
1. `ingest.py:38` `_split_md_entries()` — surface the skill-side entry fields (`.skill/memory.md` format: `- id:`, `- tags:`, `- source:`, `- status: active | superseded-by <id>`) into chunk metadata; `block: core` marker convention for entries to pin.
2. `compile_agent.py:35` — emit `core_blocks.json` beside `engram_pack.jsonl` / `.bpack` meta (block name, text, `budget_tokens ≤ 300`, sources).
3. `recall.py:45` `recall()` — prepend core blocks to the context block; total cap ~450 tokens, degrade to retrieval-only on overflow. Flag `--no-core` to opt out.
**Acceptance:** (1) any query's output starts with core blocks + citations; (2) core tier ≤ 300 tokens; (3) v1 packs without `core_blocks.json` load unchanged; (4) test: core blocks always present + overflow degradation.

## D3 — Temporal edges / supersession (Zep-Graphiti-style) · effort M

**What:** `supersedes` / `superseded_by` edges + validity intervals on engrams; recall hides superseded engrams unless the query is historical.
**Why:** half-life decay is a lossy proxy for explicit supersession. The skill-side memory format **already writes** `status: superseded-by <id>` — the substrate currently drops it.
**How:**
1. `ingest.py:38` — parse `status: superseded-by <id>` into entry metadata.
2. `engram/compiler.py` — carry optional `supersedes: <engram_id>` on pack rows; verify `.bpack` (binary_pack.py) tolerates the extra field (meta section) — backward-compat rule.
3. `engram/retriever.py` — activation ×0 for superseded engrams unless historical intent ("history", "old", "previous", "why did we switch") or the id is named explicitly; collapse chains to the newest.
4. `engram/scheduler.py` `cycle()` — prune dead chains (superseded + never rewarded) instead of relying on decay alone.
**Acceptance:** (1) "current decision on X" returns only chain-latest; (2) historical queries still find old entries, annotated; (3) cycle prunes dead chains; (4) test: 3-entry supersession-chain fixture.

## D5 — Outcomes dashboard · effort S

**What:** aggregate `rewards.jsonl` (`record_outcome()` rows: `{"engram_id", "reward"}`) + route outcomes into a report.
**How:** new `agent_bridge/outcomes.py` + CLI `novium-ks outcomes-agent <agent_root> [--json] [--since 30d]`: recall hit rate, mean reward per engram (top/bottom 10), decay candidates (strength ↓ & reward ≈ 0 — join `engram_schedule_report.json`), memory growth/week.
**Acceptance:** (1) table + `--json` machine mode (skill repo's `--self-improve`/cut-list can consume it later); (2) exit 0 on empty rewards; (3) test: synthetic rewards fixture → correct means.

## E1 — Embedding-based routing · effort M

**What:** route by cosine similarity of the request against **skill descriptions** (the Agent Skills frontmatter `description` = discovery layer), not just keyword overlap. Keyword scorer stays as fast path/fallback.
**Why:** `route-score.py` misses paraphrases; the substrate already embeds everything (bge/minilm + `.emb_cache.json`).
**How:** new `agent_bridge/route.py` + CLI `novium-ks route-agent <agent_root> "query"`: read `.skill/skills/*/SKILL.md` frontmatter + `router.md` rows; embed query (cached); cosine → calibrated confidence; **print `SKILL<TAB>CONFIDENCE` — byte-compatible with `route-score.py`** so it's a drop-in.
**Acceptance:** (1) identical CLI contract; (2) skill repo golden set (`Novium-Agent-skill/.skill/bin/test-route-score.py` CASES) routes at parity or better; (3) no substrate → exit 2 (caller falls back to keywords); (4) ≤ 50 ms warm-cache.

## E2 — Gray-zone LLM router + local tier · effort M (needs E1)

**What:** when confidence lands in the gray zone (0.25–0.45), one cheap model call picks the skill; result cached in the pack.
**Why:** resolves router ambiguity without stacking specialists; local tier keeps it $0.
**How:** `novium-ks route-agent <agent_root> "query" --llm local|openrouter:<model>|none`; `local` = Qwen3-0.6B GGUF via llama-cpp-python — **measured on the audit machine: 378 MB Q4_K_M, 1.3 s load, ~40 tok/s CPU, fully offline**; prompt = skill names + one-line descriptions + query → JSON `{skill, why}`; cache by query hash in `.novium/engrams/route_cache.jsonl` (TTL 7 d).
**Acceptance:** (1) cache hit → no model call (hit-rate logged); (2) local tier works offline; (3) malformed model output → fall back to E1/keyword top; (4) test: mock model fixture + cache round-trip.

---

## Suggested order

1. **D5** (smallest; rewards already recorded) → 2. **D3** (format already written skill-side) → 3. **D2** → 4. **E1** → 5. **E2**.

Target: substrate **v1.2** alongside skill v1.1-b1. Every item: test in `tests/`, `FEATURES.md` reference, TODO.md checkbox (per HOW TO CONTRIBUTE).