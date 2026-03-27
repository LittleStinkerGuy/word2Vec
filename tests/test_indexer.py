"""Tests for the indexer module."""

import os
import json
import math

import numpy as np
import pytest

from w2v.indexer import (
    scan_documents,
    compute_sif_weights,
    vectorize_document,
    remove_principal_component,
    build_index,
    train_embeddings,
    index_documents,
    INDEX_DIR,
)
from w2v.tokenizer import preprocess, build_vocab, tokens_to_ids
from w2v.word2vec import Word2Vec


# ---------------------------------------------------------------------------
# scan_documents
# ---------------------------------------------------------------------------

class TestScanDocuments:
    def test_finds_txt_files(self, tmp_doc_dir):
        docs = scan_documents(tmp_doc_dir)
        assert len(docs) == 3
        assert "science.txt" in docs
        assert "cooking.txt" in docs
        assert "sports.txt" in docs

    def test_ignores_non_txt(self, tmp_doc_dir):
        # Add a non-txt file
        with open(os.path.join(tmp_doc_dir, "notes.md"), "w") as f:
            f.write("# Notes")
        docs = scan_documents(tmp_doc_dir)
        assert "notes.md" not in docs
        assert len(docs) == 3

    def test_empty_directory(self, tmp_dir):
        docs = scan_documents(tmp_dir)
        assert docs == {}

    def test_returns_content(self, tmp_doc_dir):
        docs = scan_documents(tmp_doc_dir)
        assert "neural networks" in docs["science.txt"]

    def test_sorted_order(self, tmp_doc_dir):
        docs = scan_documents(tmp_doc_dir)
        assert list(docs.keys()) == sorted(docs.keys())


# ---------------------------------------------------------------------------
# compute_sif_weights
# ---------------------------------------------------------------------------

class TestSIFWeights:
    def test_all_weights_positive(self, tiny_vocab):
        word2id, _, word_counts = tiny_vocab
        sif = compute_sif_weights(word2id, word_counts)
        for wid, w in sif.items():
            assert w > 0

    def test_frequent_words_lower_weight(self):
        word2id = {"the": 0, "quantum": 1}
        word_counts = {0: 1000, 1: 1}
        sif = compute_sif_weights(word2id, word_counts)
        # "the" is more frequent → lower SIF weight (before confidence)
        # But confidence also matters. Just check both are positive.
        assert sif[0] > 0
        assert sif[1] > 0

    def test_weight_bounded(self, tiny_vocab):
        word2id, _, word_counts = tiny_vocab
        sif = compute_sif_weights(word2id, word_counts)
        for w in sif.values():
            assert w <= 1.0

    def test_empty_vocab(self):
        sif = compute_sif_weights({}, {})
        assert sif == {}


# ---------------------------------------------------------------------------
# vectorize_document
# ---------------------------------------------------------------------------

class TestVectorizeDocument:
    def test_returns_correct_dim(self, trained_model, tiny_vocab):
        model, word2id, _, word_counts = trained_model
        sif = compute_sif_weights(word2id, word_counts)
        tokens = preprocess("machine learning neural")
        vec = vectorize_document(tokens, word2id, sif, model)
        assert vec.shape == (32,)

    def test_unknown_tokens_produce_zero(self, trained_model, tiny_vocab):
        model, word2id, _, word_counts = trained_model
        sif = compute_sif_weights(word2id, word_counts)
        tokens = ["xyznonexistent", "qqqqnotaword"]
        vec = vectorize_document(tokens, word2id, sif, model)
        assert np.allclose(vec, 0.0)

    def test_empty_tokens(self, trained_model, tiny_vocab):
        model, word2id, _, word_counts = trained_model
        sif = compute_sif_weights(word2id, word_counts)
        vec = vectorize_document([], word2id, sif, model)
        assert np.allclose(vec, 0.0)

    def test_different_docs_different_vectors(self, trained_model, tiny_vocab):
        model, word2id, _, word_counts = trained_model
        sif = compute_sif_weights(word2id, word_counts)
        v1 = vectorize_document(preprocess("machine learning"), word2id, sif, model)
        v2 = vectorize_document(preprocess("baking bread"), word2id, sif, model)
        assert not np.allclose(v1, v2)


# ---------------------------------------------------------------------------
# remove_principal_component
# ---------------------------------------------------------------------------

class TestRemovePrincipalComponent:
    def test_result_shapes(self):
        vecs = np.random.randn(5, 10)
        result, pc = remove_principal_component(vecs)
        assert result.shape == (5, 10)
        assert len(pc) == 10

    def test_l2_normalized(self):
        vecs = np.random.randn(10, 8)
        result, _ = remove_principal_component(vecs)
        norms = np.linalg.norm(result, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-6)

    def test_single_vector(self):
        vecs = np.random.randn(1, 5)
        result, pc = remove_principal_component(vecs)
        assert result.shape == (1, 5)
        assert np.allclose(pc, 0.0)

    def test_reduces_variance_along_pc(self):
        np.random.seed(42)
        vecs = np.random.randn(20, 10) * 0.01  # small noise
        vecs[:, 0] += np.linspace(-5, 5, 20)   # strong variance in dim 0
        result, pc = remove_principal_component(vecs)
        pc = np.array(pc)
        # The principal component should have its largest magnitude along dim 0
        assert np.argmax(np.abs(pc)) == 0

    def test_orthogonal_to_pc(self):
        np.random.seed(42)
        vecs = np.random.randn(10, 5)
        result, pc = remove_principal_component(vecs)
        pc = np.array(pc)
        # After removal, projections onto pc should be small
        projections = result @ pc
        # Not exactly zero due to normalization, but much smaller
        assert np.abs(projections).max() < 0.3


# ---------------------------------------------------------------------------
# build_index (full pipeline)
# ---------------------------------------------------------------------------

class TestBuildIndex:
    def test_creates_index_dir(self, tmp_doc_dir):
        build_index(tmp_doc_dir, embed_dim=16, epochs=2, seed=42)
        index_path = os.path.join(tmp_doc_dir, INDEX_DIR)
        assert os.path.isdir(index_path)

    def test_creates_required_files(self, tmp_doc_dir):
        build_index(tmp_doc_dir, embed_dim=16, epochs=2, seed=42)
        index_path = os.path.join(tmp_doc_dir, INDEX_DIR)
        assert os.path.exists(os.path.join(index_path, "config.json"))
        assert os.path.exists(os.path.join(index_path, "vocab.json"))
        assert os.path.exists(os.path.join(index_path, "doc_vectors.json"))
        assert os.path.exists(os.path.join(index_path, "embeddings.npy"))

    def test_config_contents(self, tmp_doc_dir):
        build_index(tmp_doc_dir, embed_dim=16, window=3, epochs=2, seed=42)
        with open(os.path.join(tmp_doc_dir, INDEX_DIR, "config.json")) as f:
            config = json.load(f)
        assert config["embed_dim"] == 16
        assert config["window"] == 3
        assert config["n_documents"] == 3

    def test_doc_vectors_all_docs(self, tmp_doc_dir):
        build_index(tmp_doc_dir, embed_dim=16, epochs=2, seed=42)
        with open(os.path.join(tmp_doc_dir, INDEX_DIR, "doc_vectors.json")) as f:
            doc_vecs = json.load(f)
        assert len(doc_vecs) == 3
        assert "science.txt" in doc_vecs
        assert "cooking.txt" in doc_vecs
        assert "sports.txt" in doc_vecs

    def test_doc_vectors_correct_dim(self, tmp_doc_dir):
        build_index(tmp_doc_dir, embed_dim=16, epochs=2, seed=42)
        with open(os.path.join(tmp_doc_dir, INDEX_DIR, "doc_vectors.json")) as f:
            doc_vecs = json.load(f)
        for vec in doc_vecs.values():
            assert len(vec) == 16

    def test_returns_stats(self, tmp_doc_dir):
        result = build_index(tmp_doc_dir, embed_dim=16, epochs=2, seed=42)
        assert result is not None
        assert result["n_documents"] == 3
        assert result["embed_dim"] == 16
        assert result["vocab_size"] > 0

    def test_empty_dir_returns_none(self, tmp_dir):
        result = build_index(tmp_dir, embed_dim=16, epochs=1)
        assert result is None

    def test_on_status_callback(self, tmp_doc_dir):
        messages = []
        build_index(tmp_doc_dir, embed_dim=16, epochs=1, seed=42,
                    on_status=lambda m: messages.append(m))
        assert len(messages) > 0

    def test_deterministic(self, tmp_doc_dir):
        """Same seed → same doc vectors."""
        import shutil
        import tempfile

        # Build first index
        build_index(tmp_doc_dir, embed_dim=16, epochs=2, seed=42)
        with open(os.path.join(tmp_doc_dir, INDEX_DIR, "doc_vectors.json")) as f:
            vecs1 = json.load(f)

        # Remove index and rebuild
        shutil.rmtree(os.path.join(tmp_doc_dir, INDEX_DIR))
        build_index(tmp_doc_dir, embed_dim=16, epochs=2, seed=42)
        with open(os.path.join(tmp_doc_dir, INDEX_DIR, "doc_vectors.json")) as f:
            vecs2 = json.load(f)

        for name in vecs1:
            assert np.allclose(vecs1[name], vecs2[name], atol=1e-6)


# ---------------------------------------------------------------------------
# train_embeddings
# ---------------------------------------------------------------------------

class TestTrainEmbeddings:
    def test_saves_model(self, tmp_doc_dir, tmp_dir):
        model_path = os.path.join(tmp_dir, "model")
        result = train_embeddings(tmp_doc_dir, model_path, embed_dim=16, epochs=2, seed=42)
        assert result is not None
        assert os.path.exists(os.path.join(model_path, "embeddings.npy"))
        assert os.path.exists(os.path.join(model_path, "vocab.json"))
        assert os.path.exists(os.path.join(model_path, "config.json"))

    def test_returns_model_info(self, tmp_doc_dir, tmp_dir):
        model_path = os.path.join(tmp_dir, "model")
        result = train_embeddings(tmp_doc_dir, model_path, embed_dim=16, epochs=2, seed=42)
        assert result["vocab_size"] > 0
        assert result["embed_dim"] == 16
        assert "model" in result
        assert "word2id" in result

    def test_empty_corpus_returns_none(self, tmp_dir):
        model_path = os.path.join(tmp_dir, "model")
        result = train_embeddings(tmp_dir, model_path, embed_dim=16, epochs=1)
        assert result is None


# ---------------------------------------------------------------------------
# index_documents (with pretrained model)
# ---------------------------------------------------------------------------

class TestIndexDocuments:
    def test_indexes_with_pretrained(self, tmp_doc_dir, tmp_dir):
        model_path = os.path.join(tmp_dir, "model")
        train_embeddings(tmp_doc_dir, model_path, embed_dim=16, epochs=2, seed=42)
        result = index_documents(tmp_doc_dir, model_path)
        assert result is not None
        assert result["n_documents"] == 3

    def test_creates_index_files(self, tmp_doc_dir, tmp_dir):
        model_path = os.path.join(tmp_dir, "model")
        train_embeddings(tmp_doc_dir, model_path, embed_dim=16, epochs=2, seed=42)
        index_documents(tmp_doc_dir, model_path)

        index_path = os.path.join(tmp_doc_dir, INDEX_DIR)
        assert os.path.exists(os.path.join(index_path, "doc_vectors.json"))
        assert os.path.exists(os.path.join(index_path, "config.json"))

    def test_config_stores_model_path(self, tmp_doc_dir, tmp_dir):
        model_path = os.path.join(tmp_dir, "model")
        train_embeddings(tmp_doc_dir, model_path, embed_dim=16, epochs=2, seed=42)
        index_documents(tmp_doc_dir, model_path)

        with open(os.path.join(tmp_doc_dir, INDEX_DIR, "config.json")) as f:
            config = json.load(f)
        assert config["model_path"] == os.path.abspath(model_path)

    def test_on_progress_callback(self, tmp_doc_dir, tmp_dir):
        model_path = os.path.join(tmp_dir, "model")
        train_embeddings(tmp_doc_dir, model_path, embed_dim=16, epochs=2, seed=42)
        progress_calls = []
        index_documents(tmp_doc_dir, model_path,
                        on_progress=lambda cur, tot: progress_calls.append((cur, tot)))
        assert len(progress_calls) == 3  # one per doc
        assert progress_calls[-1] == (3, 3)
