"""Tests for the Searcher module."""

import os
import json

import numpy as np
import pytest

from w2v.searcher import Searcher
from w2v.indexer import build_index, INDEX_DIR


# ---------------------------------------------------------------------------
# Helper to build a searchable index in a temp dir
# ---------------------------------------------------------------------------

@pytest.fixture
def indexed_dir(tmp_doc_dir):
    """tmp_doc_dir with a built index, ready for searching."""
    build_index(tmp_doc_dir, embed_dim=32, epochs=3, seed=42)
    return tmp_doc_dir


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------

class TestSearcherInit:
    def test_loads_from_indexed_dir(self, indexed_dir):
        s = Searcher(indexed_dir)
        assert len(s.doc_names) == 3
        assert s.doc_vectors.shape[0] == 3
        assert s.doc_vectors.shape[1] == 32

    def test_raises_if_no_index(self, tmp_dir):
        with pytest.raises(FileNotFoundError, match="No index found"):
            Searcher(tmp_dir)

    def test_raises_if_bad_model_path(self, indexed_dir):
        with pytest.raises(FileNotFoundError, match="Model path not found"):
            Searcher(indexed_dir, model_path="/nonexistent/path")


# ---------------------------------------------------------------------------
# vectorize_query
# ---------------------------------------------------------------------------

class TestVectorizeQuery:
    def test_returns_vector(self, indexed_dir):
        s = Searcher(indexed_dir)
        vec = s.vectorize_query("machine learning")
        assert vec is not None
        assert vec.shape == (32,)

    def test_normalized(self, indexed_dir):
        s = Searcher(indexed_dir)
        vec = s.vectorize_query("neural networks")
        norm = np.linalg.norm(vec)
        assert np.isclose(norm, 1.0, atol=1e-6)

    def test_unknown_query_returns_none(self, indexed_dir):
        s = Searcher(indexed_dir)
        vec = s.vectorize_query("xyzzynonexistent qqqqq")
        assert vec is None

    def test_different_queries_different_vectors(self, indexed_dir):
        s = Searcher(indexed_dir)
        v1 = s.vectorize_query("machine learning")
        v2 = s.vectorize_query("baking bread")
        assert not np.allclose(v1, v2)

    def test_punctuation_ignored(self, indexed_dir):
        s = Searcher(indexed_dir)
        v1 = s.vectorize_query("machine learning")
        v2 = s.vectorize_query("machine! learning?")
        assert np.allclose(v1, v2)

    def test_case_insensitive(self, indexed_dir):
        s = Searcher(indexed_dir)
        v1 = s.vectorize_query("Machine Learning")
        v2 = s.vectorize_query("machine learning")
        assert np.allclose(v1, v2)


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------

class TestSearch:
    def test_returns_results(self, indexed_dir):
        s = Searcher(indexed_dir)
        results = s.search("machine learning")
        assert len(results) > 0

    def test_result_format(self, indexed_dir):
        s = Searcher(indexed_dir)
        results = s.search("learning", top_k=2)
        assert len(results) <= 2
        for score, name in results:
            assert isinstance(score, float)
            assert isinstance(name, str)
            assert name.endswith(".txt")

    def test_scores_descending(self, indexed_dir):
        s = Searcher(indexed_dir)
        results = s.search("data", top_k=3)
        scores = [score for score, _ in results]
        assert scores == sorted(scores, reverse=True)

    def test_top_k_limits(self, indexed_dir):
        s = Searcher(indexed_dir)
        results = s.search("the", top_k=1)
        assert len(results) == 1

    def test_top_k_exceeds_docs(self, indexed_dir):
        s = Searcher(indexed_dir)
        results = s.search("the", top_k=100)
        assert len(results) == 3  # only 3 docs

    def test_unknown_query_empty(self, indexed_dir):
        s = Searcher(indexed_dir)
        results = s.search("xyzzynonexistent qqqqq")
        assert results == []

    def test_science_query_ranks_science_first(self, indexed_dir):
        s = Searcher(indexed_dir)
        results = s.search("neural networks deep learning")
        top_name = results[0][1]
        assert top_name == "science.txt"

    def test_cooking_query_ranks_cooking_first(self, indexed_dir):
        s = Searcher(indexed_dir)
        results = s.search("baking bread flour recipe")
        top_name = results[0][1]
        assert top_name == "cooking.txt"

    def test_sports_query_ranks_sports_first(self, indexed_dir):
        s = Searcher(indexed_dir)
        results = s.search("basketball dribble pass shoot")
        top_name = results[0][1]
        assert top_name == "sports.txt"

    def test_empty_query(self, indexed_dir):
        s = Searcher(indexed_dir)
        results = s.search("")
        assert results == []

    def test_scores_between_neg1_and_1(self, indexed_dir):
        s = Searcher(indexed_dir)
        results = s.search("learning data patterns")
        for score, _ in results:
            assert -1.0 <= score <= 1.0 + 1e-6


# ---------------------------------------------------------------------------
# _resolve_model_path
# ---------------------------------------------------------------------------

class TestResolveModelPath:
    def test_explicit_path_wins(self, indexed_dir, tmp_dir):
        # Create a fake model dir
        model_dir = os.path.join(tmp_dir, "model")
        os.makedirs(model_dir)
        result = Searcher._resolve_model_path("/unused", model_dir, {})
        assert result == model_dir

    def test_falls_back_to_config(self, indexed_dir, tmp_dir):
        model_dir = os.path.join(tmp_dir, "model")
        os.makedirs(model_dir)
        config = {"model_path": model_dir}
        result = Searcher._resolve_model_path("/unused", None, config)
        assert result == model_dir

    def test_falls_back_to_index_path(self):
        result = Searcher._resolve_model_path(
            "/some/index", None, {"model_path": "/nonexistent"}
        )
        assert result == "/some/index"

    def test_falls_back_to_index_path_no_config(self):
        result = Searcher._resolve_model_path("/some/index", None, {})
        assert result == "/some/index"
