"""Smoke tests for Engram test suite infrastructure.

Verifies that:
- Test packs build correctly
- Engrams load and retrieve
- Binary integrity checks work
- Compilation reproducibility works
- The test harness runs without errors

These tests don't require real LLM generation - they validate the test
infrastructure itself. Quality metrics come from real model testing.
"""
import pytest
import pathlib
import shutil
import tempfile
from rag_engine.evaluation.engram_test_suite import (
    EngramTestSuite, _build_pack_from_docs, _find_pack_file, write_report
)
from rag_engine.evaluation.mock_generator import context_aware_mock
from rag_engine.packcompiler import compile_pack


@pytest.fixture
def temp_output():
    """Temporary output directory for tests."""
    out = pathlib.Path(tempfile.mkdtemp(prefix="novium_test_"))
    yield out
    shutil.rmtree(out, ignore_errors=True)


@pytest.fixture
def test_pack(temp_output):
    """Build a test pack from fixture documents."""
    from rag_engine.evaluation.fixtures import TEST_DOCUMENTS
    built = _build_pack_from_docs(compile_pack, "test", temp_output, TEST_DOCUMENTS)
    pack_path = _find_pack_file(built["pack_dir"])
    return {"pack_path": pack_path, "built": built}


class TestPackBuilding:
    """Test that packs build correctly from documents."""
    
    def test_pack_builds(self, test_pack):
        """Pack should build with engrams."""
        assert test_pack["pack_path"].exists()
        assert test_pack["pack_path"].stat().st_size > 0
    
    def test_pack_loads(self, test_pack):
        """Pack should load and contain engrams."""
        from rag_engine.engram.binary_pack import BinaryPack
        bp = BinaryPack(str(test_pack["pack_path"]))
        engrams = list(bp.iter_engrams())
        assert len(engrams) > 0
    
    def test_engram_content(self, test_pack):
        """Engrams should contain expected content."""
        from rag_engine.engram.retriever import EngramRetriever
        r = EngramRetriever(str(test_pack["pack_path"]))
        engrams = r.engrams
        assert len(engrams) > 0
        
        # Check that key terms from fixture docs appear
        pack_text = " ".join(e.get("text", "") for e in engrams).lower()
        assert "qubit" in pack_text or "quantum" in pack_text
        assert "novium" in pack_text


class TestRetrieval:
    """Test that retrieval works (quality aside)."""
    
    def test_recall_returns_results(self, test_pack):
        """Recall should return hits for a relevant query."""
        from rag_engine.engram.retriever import EngramRetriever
        r = EngramRetriever(str(test_pack["pack_path"]))
        
        hits = r.recall("What is quantum computing?", k=3)
        assert len(hits) > 0
        assert "engram" in hits[0]
        assert "activation" in hits[0]
    
    def test_recall_ngram_boost(self, test_pack):
        """Recall with always_check should use n-gram boost."""
        from rag_engine.engram.retriever import EngramRetriever
        r = EngramRetriever(str(test_pack["pack_path"]), always_check=True)
        
        hits = r.recall("qubits superposition", k=3)
        assert len(hits) > 0


class TestBinaryIntegrity:
    """Test binary format integrity."""
    
    def test_binary_loads_cleanly(self, test_pack):
        """Binary pack should load without errors."""
        from rag_engine.engram.binary_pack import BinaryPack
        bp = BinaryPack(str(test_pack["pack_path"]))
        engrams = list(bp.iter_engrams())
        assert len(engrams) > 0
    
    def test_engram_fields(self, test_pack):
        """Each engram should have required fields."""
        from rag_engine.engram.binary_pack import BinaryPack
        bp = BinaryPack(str(test_pack["pack_path"]))
        
        for e in bp.iter_engrams():
            assert "text" in e or "id" in e
            assert "importance" in e or "strength" in e


class TestReproducibility:
    """Test compilation reproducibility."""
    
    def test_same_input_same_content(self, temp_output):
        """Same input should produce same engram content."""
        from rag_engine.evaluation.fixtures import TEST_DOCUMENTS
        from rag_engine.engram.binary_pack import BinaryPack
        
        out_a = temp_output / "a"
        out_b = temp_output / "b"
        out_a.mkdir()
        out_b.mkdir()
        
        built_a = _build_pack_from_docs(compile_pack, "repro", out_a, TEST_DOCUMENTS)
        built_b = _build_pack_from_docs(compile_pack, "repro", out_b, TEST_DOCUMENTS)
        
        pa = _find_pack_file(built_a["pack_dir"])
        pb = _find_pack_file(built_b["pack_dir"])
        
        def engram_key(e):
            return (e.get("text", ""), e.get("type"), round(e.get("importance", 0), 4))
        
        ea = sorted(engram_key(e) for e in BinaryPack(str(pa)).iter_engrams())
        eb = sorted(engram_key(e) for e in BinaryPack(str(pb)).iter_engrams())
        
        assert ea == eb


class TestMockGenerator:
    """Test the mock generator produces reasonable output."""
    
    def test_abstention_on_unknown(self):
        """Mock should abstain on clearly unknown topics."""
        prompt = "### Question:\nWhat is the capital of Atlantis?\n\n### Answer:\n"
        answer = context_aware_mock(prompt)
        assert "don't have" in answer.lower() or "not in the notes" in answer.lower()
    
    def test_context_extraction(self):
        """Mock should extract and use context when provided."""
        prompt = (
            "### Notes:\n- Quantum computing uses qubits which can exist in superposition.\n\n"
            "### Question:\nWhat does quantum computing use?\n\n"
            "### Answer (from the notes only):\n"
        )
        answer = context_aware_mock(prompt)
        # Should mention qubits or quantum
        assert "qubit" in answer.lower() or "quantum" in answer.lower()


class TestSuiteIntegration:
    """Test the full suite runs without errors."""
    
    def test_suite_runs(self, temp_output):
        """Suite should run all tests without crashing."""
        suite = EngramTestSuite(context_aware_mock, compile_pack)
        
        # Run priority 1 (should complete without errors)
        report = suite.run_priority_1(out_root=temp_output)
        
        assert "schema" in report
        assert "results" in report
        assert len(report["results"]) > 0
        
        # At least infrastructure tests should pass
        assert report["results"]["knowledge_correctness"]["passed"]
        assert report["results"]["binary_integrity"]["passed"]
        assert report["results"]["compilation_reproducibility"]["passed"]
    
    def test_report_writes(self, temp_output):
        """Report should write to disk without errors."""
        suite = EngramTestSuite(context_aware_mock, compile_pack)
        report = suite.run_priority_1(out_root=temp_output)
        
        report_path = temp_output / "report.json"
        write_report(report, str(report_path))
        
        assert report_path.exists()
        assert report_path.stat().st_size > 0
