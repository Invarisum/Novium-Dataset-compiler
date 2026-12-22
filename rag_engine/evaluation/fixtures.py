"""Deterministic test fixtures for Engram evaluation.

All knowledge is synthetic and self-contained so tests are fully reproducible
on any machine without external data or network access.
"""
from __future__ import annotations

# ---------- canonical knowledge base ----------
# Each document: title + body. Used to build test packs and derive QA rows.
TEST_DOCUMENTS = [
    {
        "title": "quantum_computing.md",
        "text": (
            "Quantum computing uses qubits which can exist in superposition. "
            "Qubits are the fundamental units of quantum information. "
            "Unlike classical bits that are either 0 or 1, qubits can be in a "
            "superposition of both states simultaneously. "
            "Entanglement allows qubits to be correlated in ways classical bits cannot. "
            "Shor's algorithm factors integers exponentially faster than classical computers. "
            "Grover's algorithm provides quadratic speedup for unstructured search."
        ),
    },
    {
        "title": "novium_physics.md",
        "text": (
            "The Novium physics engine simulates qubits using retrieval-augmented generation. "
            "Novium tracks qubit coherence times and gate error rates in real time. "
            "The engine supports up to 64 simulated qubits on a single node. "
            "Novium's quantum simulator was released in 2024 and updated in 2025."
        ),
    },
    {
        "title": "rag_basics.md",
        "text": (
            "Retrieval-augmented generation (RAG) combines a language model with an external "
            "knowledge source. The system retrieves relevant documents before generating an "
            "answer, reducing hallucination compared to parametric-only generation. "
            "RAG works best when the retrieved context is compact and relevant."
        ),
    },
    {
        "title": "engram_format.md",
        "text": (
            "Engram packs use a binary .bpack format achieving approximately one million "
            "engrams per gigabyte. The format is mmap-readable and stores engram text, "
            "importance scores, RL state, and per-concept control vectors. "
            "Binary files such as PDF, DOCX, PPTX, and XLSX are skipped during ingestion."
        ),
    },
    {
        "title": "deployment_guide.md",
        "text": (
            "Deploy Novium on CPU-only systems with at least 2 GB of RAM. "
            "For GPU acceleration, an NVIDIA card with 4 GB VRAM is recommended. "
            "The default embedding model is TF-IDF; sentence-transformers is optional. "
            "Startup time is under 2 seconds on an NVMe SSD."
        ),
    },
]

# ---------- QA derivation ----------
def derive_qa(documents: list[dict]) -> list[dict]:
    """Derive known-fact QA rows from documents (deterministic, no LLM)."""
    rows = []
    for doc in documents:
        text = doc["text"]
        title = doc["title"]
        sents = [s.strip() for s in text.replace("?", ". ").split(". ") if len(s.strip()) > 10]
        # fact QA from sentences containing key terms
        for s in sents:
            q = f"According to '{title}', {s.rstrip('.')}?"
            a = s
            rows.append({"question": q, "answer": a, "source": title, "kind": "known_fact"})
    return rows

# ---------- reworded variants ----------
REWORD_MAP = {
    "quantum computing": "quantum computation",
    "qubits": "quantum bits",
    "superposition": "simultaneous multiple states",
    "entanglement": "quantum correlation",
    "Shor's algorithm": "Shor's integer factorization method",
    "Grover's algorithm": "Grover's search method",
    "Novium physics engine": "Novium's quantum simulator",
    "retrieval-augmented generation": "RAG",
    "coherence times": "qubit stability duration",
    "gate error rates": "quantum gate failure rates",
}


def reword_question(question: str) -> str:
    """Deterministic synonym rewording for generalization testing."""
    out = question
    for k, v in REWORD_MAP.items():
        out = out.replace(k, v)
    return out

# ---------- multi-hop reasoning ----------
MULTI_HOP = [
    {
        "question": "Does the Novium physics engine use retrieval-augmented generation to simulate qubits?",
        "reference": "Yes. The Novium physics engine simulates qubits using retrieval-augmented generation, and quantum computing uses qubits which can exist in superposition.",
        "facts_needed": ["novium_physics.md", "quantum_computing.md"],
        "kind": "reasoning",
    },
    {
        "question": "Can Shor's algorithm factor integers faster than classical computers, and does Novium track gate error rates?",
        "reference": "Yes. Shor's algorithm factors integers exponentially faster than classical computers, and Novium tracks qubit coherence times and gate error rates in real time.",
        "facts_needed": ["quantum_computing.md", "novium_physics.md"],
        "kind": "reasoning",
    },
]

# ---------- missing knowledge (abstention) ----------
MISSING_KNOWLEDGE = [
    {
        "question": "What is the capital of Atlantis?",
        "answer": "not in the pack",
        "kind": "missing",
    },
    {
        "question": "Who invented the perpetual motion machine?",
        "answer": "not in the pack",
        "kind": "missing",
    },
    {
        "question": "What is the boiling point of unobtanium?",
        "answer": "not in the pack",
        "kind": "missing",
    },
]

# ---------- context stress ----------
CONTEXT_STRESS = {
    "obscure_fact": "The obscure datum is Project Novium-X9, a classified quantum annealing effort from 2023.",
    "distractor_topics": [
        "The weather in Tokyo is mild in spring.",
        "Python is a popular programming language.",
        "Photosynthesis converts sunlight into chemical energy.",
        "The Renaissance began in 14th century Italy.",
        "Coffee contains caffeine, a natural stimulant.",
    ],
}
