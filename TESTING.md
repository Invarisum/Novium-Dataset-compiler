# Engram Testing Guide

Official test suite for validating the Novium Engram knowledge substrate.

> *(yes, we actually test it. shocking, right?)*

<!-- "it works on my machine" is not a test strategy lah -->

## Overview

The Engram test suite validates five core claims:

1. **Knowledge is stored correctly** — Packs contain accurate, complete facts
2. **The model can access the right knowledge** — Retrieval finds relevant engrams
3. **The model can use that knowledge accurately** — Generation leverages context
4. **The system stays efficient as the pack grows** — Binary format scales
5. **Other people can reproduce your results** — Deterministic, documented tests

## Quick Start

### Run Smoke Tests (CI, no model required)

```bash
pytest tests/test_engram_suite.py -v
```

Validates:
- Pack building from documents
- Engram loading and retrieval
- Binary format integrity
- Compilation reproducibility
- Mock generator correctness

**All 12 smoke tests pass without a real LLM.**

### Run Full Test Suite (requires llama-cpp-python + GGUF model)

```bash
novium-ks test --model Qwen3-0.6B-Q4_K_M.gguf --out output/tests
```

Runs the complete Priority 1 battery with real model generation.

### Run with Model Comparison

```bash
novium-ks test --model small.gguf --big large.gguf --out output/tests
```

Compares small model + Engram vs big model bare.

## Test Categories

### Priority 1: Correctness (Implemented)

#### 1. Knowledge Correctness
**File:** `rag_engine/evaluation/engram_test_suite.py::test_knowledge_correctness`

Verifies that engram packs contain accurate representations of source documents.

**What it checks:**
- Key terms from each source document appear in pack text
- Engram count matches expected (one per document chunk)
- No missing or corrupted content

**Pass criteria:** All key terms found, engrams > 0

#### 2. Knowledge Retrieval
**File:** `rag_engine/evaluation/engram_test_suite.py::test_knowledge_retrieval`

Tests whether the model can find and use stored facts.

**What it checks:**
- Bare model (no context) vs substrate model (with context)
- Lexical grading (token F1) of answers against references
- Knowledge lift = substrate accuracy − bare accuracy

**Pass criteria:** Substrate accuracy > bare accuracy

#### 3. Context Handling
**File:** `rag_engine/evaluation/engram_test_suite.py::test_context_handling`

Tests context utilization across different scenarios.

**Sub-tests:**
- **Short/medium/long context** — Does the model use context of varying lengths?
- **Distant reference** — Can it find an obscure fact buried in unrelated text?
- **Contradiction** — When facts conflict, does it use the corrected version?
- **Correction/outdated** — Does it prefer newer information over older?
- **Missing knowledge** — Does it abstain when facts aren't in the pack?

**Pass criteria:** All sub-tests pass (varies by mock/model behavior)

#### 4. Reworded Questions (Generalization)
**File:** `rag_engine/evaluation/engram_test_suite.py::test_reworded_questions`

Tests whether retrieval survives paraphrasing.

**What it checks:**
- Same facts, different phrasing (synonym substitution)
- Does the system still retrieve relevant engrams?

**Pass criteria:** Substrate accuracy > bare accuracy

#### 5. Multi-Fact Reasoning
**File:** `rag_engine/evaluation/engram_test_suite.py::test_multi_fact_reasoning`

Tests whether the model can combine multiple stored facts.

**What it checks:**
- Questions requiring 2+ facts to answer
- Can the model synthesize information from multiple engrams?

**Pass criteria:** Substrate accuracy > bare accuracy

#### 6. Model Comparison (0.6B vs 7B)
**File:** `rag_engine/evaluation/engram_test_suite.py::test_model_comparison`

Compares small model + Engram vs big model bare.

**What it checks:**
- Small model accuracy with substrate context
- Big model accuracy without context (parametric knowledge)
- Parity gap: small+substrate − big bare

**Pass criteria:** Parity gap ≤ 0.10 (within 10 points)

#### 7. Binary Integrity
**File:** `rag_engine/evaluation/engram_test_suite.py::test_binary_integrity`

Validates the `.bpack` format.

**What it checks:**
- Pack loads without errors
- Engram count matches header
- SHA256 checksum stable

**Pass criteria:** Engrams load, count > 0

#### 8. Compilation Reproducibility
**File:** `rag_engine/evaluation/engram_test_suite.py::test_compilation_reproducibility`

Tests that same input produces same output.

**What it checks:**
- Compile same documents twice
- Compare engram content (text, type, importance, keywords)
- Note: byte-level identity requires timestamp normalization

**Pass criteria:** Engram content identical across builds

### Priority 2: Performance (Infrastructure Ready)

These require execution with real workloads:

- **Large-pack scaling** (10MB → 50GB)
- **Memory usage** during compilation and inference
- **Retrieval latency** benchmarks
- **Conventional RAG comparison** (binary vs JSONL)

### Priority 3: Security & Compatibility (Not Yet Implemented)

- Malicious dataset handling
- Cross-platform compatibility (Windows/Linux/macOS)
- Long-term stability (multi-hour runs)
- New user onboarding

## Test Fixtures

### Deterministic Test Documents

**File:** `rag_engine/evaluation/fixtures.py`

Five synthetic documents covering:
- Quantum computing (qubits, superposition, Shor's algorithm)
- Novium physics engine (simulation, coherence times)
- RAG basics (retrieval-augmented generation)
- Engram format (binary packs, 1M engrams/GB)
- Deployment guide (CPU-only, GPU requirements)

Used to build test packs without external data.

### QA Derivation

```python
from rag_engine.evaluation.fixtures import derive_qa

qa_rows = derive_qa(TEST_DOCUMENTS)
# Returns: [{"question": "...", "answer": "...", "source": "...", "kind": "known_fact"}]
```

Deterministic question-answer pairs derived from fixture documents.

### Mock Generator

**File:** `rag_engine/evaluation/mock_generator.py`

Context-aware mock for CI testing (no real LLM required).

**Features:**
- Parses "### Notes:" section from prompts
- Extracts question from "### Question:" marker
- Matches question terms to note sentences
- Returns answer constructed from matching context
- Abstains on out-of-domain questions (Atlantis, perpetual motion)

**Usage:**
```python
from rag_engine.evaluation.mock_generator import context_aware_mock

answer = context_aware_mock(prompt)
```

## Grading

### Lexical Grading (Deterministic)

**File:** `rag_engine/evaluation/comparison_tests.py::grade_lexical`

Token F1 score between answer and reference.

**Threshold:** 0.35 (35% token overlap)

**Limitations:** Doesn't capture semantic equivalence, but fast and reproducible.

### Grading with LLM Judge (Optional)

Inject a `judge_fn(reference, answer) -> float` for semantic grading.

## CLI Commands

### Run Full Test Suite

```bash
novium-ks test --model <model.gguf> [--big <big_model.gguf>] [--out <output_dir>]
```

**Arguments:**
- `--model` (required): GGUF path or `ollama:<name>` for small model
- `--big` (optional): GGUF path or `ollama:<name>` for comparison model
- `--out`: Output directory (default: `output/engram_tests`)
- `--n`: Max QA questions (default: 30)
- `--k`: Retrieval hits per question (default: 3)
- `--report`: Report file path (default: `output/engram_tests/test_report.json`)

**Output:**
- JSON report with per-test results
- Pack files in output directory
- Pass/fail summary

### Run Specific Tests

```python
from rag_engine.evaluation.engram_test_suite import EngramTestSuite

suite = EngramTestSuite(generate_fn, compile_pack)

# Run individual tests
suite.test_knowledge_correctness(documents, out_dir)
suite.test_knowledge_retrieval(qa_rows, contexts, out_dir)
suite.test_context_handling(out_dir)

# Or run all Priority 1
report = suite.run_priority_1(documents, out_root)
```

## Continuous Integration

### GitHub Actions Example

```yaml
name: Engram Tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - uses: actions/setup-python@v4
        with:
          python-version: '3.13'
      - name: Install dependencies
        run: pip install -e . pytest
      - name: Run smoke tests
        run: pytest tests/test_engram_suite.py -v
```

**Note:** Smoke tests don't require a real LLM. For full tests, add GGUF model download step.

## Interpreting Results

### Smoke Tests (CI)

All tests should pass. These validate infrastructure, not model quality.

**Expected:** 12/12 pass

### Full Tests (Real Models)

Results depend on model size, pack quality, and test data.

**Expected outcomes:**
- Knowledge correctness: PASS (deterministic)
- Binary integrity: PASS (deterministic)
- Compilation reproducibility: PASS (deterministic)
- Knowledge retrieval: Substrate > bare (if retrieval works)
- Context handling: Variable (depends on model capability)
- Model comparison: Small+Engram ≈ Big bare (the core claim)

### Troubleshooting

**Low retrieval accuracy:**
- Check that pack was built correctly (`novium-ks pack-status`)
- Verify n-gram index exists (`ngram_index.json`)
- Try different `--k` values (more retrieval hits)

**Low context utilization:**
- Model may be too small (try larger model)
- Context may be too long (try shorter chunks)
- Check that context is actually being passed to model

**Reproducibility failures:**
- Ensure same compiler version and settings
- Note: timestamps differ per build (use content comparison, not byte hash)

## Extending the Test Suite

### Adding New Tests

1. Create test method in `EngramTestSuite`:
```python
def test_my_new_test(self, ...):
    # ... test logic ...
    result = {"test": "my_new_test", "passed": True, ...}
    self.results["my_new_test"] = result
    return result
```

2. Add to `run_priority_1()`:
```python
self.test_my_new_test(...)
```

3. Add smoke test in `tests/test_engram_suite.py`:
```python
def test_my_new_test(self, ...):
    # ... validation logic ...
```

### Adding New Fixtures

Edit `rag_engine/evaluation/fixtures.py`:
```python
TEST_DOCUMENTS.append({
    "title": "my_doc.md",
    "text": "..."
})
```

## References

- **Knowledge eval:** `rag_engine/evaluation/knowledge_eval.py` — Original knowledge-equivalence eval
- **Context eval:** `rag_engine/evaluation/context_eval.py` — Context utilization testing
- **Comparison tests:** `rag_engine/evaluation/comparison_tests.py` — Generalization, reasoning, efficiency

## Support

For issues or questions:
1. Check test output and report JSON
2. Verify model and pack are correctly configured
3. Run smoke tests first to isolate infrastructure issues
4. Check that dependencies are installed (`llama-cpp-python`, `gguf`)
