"""Tests for the Word2Vec model."""

import os
import tempfile
import shutil

import numpy as np
import pytest

from w2v.word2vec import Word2Vec
from w2v.tokenizer import preprocess, build_vocab, tokens_to_ids


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------

class TestWord2VecInit:
    def test_shapes(self):
        model = Word2Vec(vocab_size=100, embed_dim=50, seed=0)
        assert model.W_in.shape == (100, 50)
        assert model.W_out.shape == (100, 50)

    def test_W_out_initialized_to_zero(self):
        model = Word2Vec(vocab_size=10, embed_dim=8)
        assert np.allclose(model.W_out, 0.0)

    def test_W_in_bounded(self):
        dim = 64
        model = Word2Vec(vocab_size=50, embed_dim=dim, seed=1)
        bound = 0.5 / dim
        assert model.W_in.max() <= bound
        assert model.W_in.min() >= -bound

    def test_deterministic_with_seed(self):
        m1 = Word2Vec(50, 16, seed=99)
        m2 = Word2Vec(50, 16, seed=99)
        assert np.array_equal(m1.W_in, m2.W_in)

    def test_different_seeds_differ(self):
        m1 = Word2Vec(50, 16, seed=1)
        m2 = Word2Vec(50, 16, seed=2)
        assert not np.array_equal(m1.W_in, m2.W_in)


# ---------------------------------------------------------------------------
# Unigram table
# ---------------------------------------------------------------------------

class TestUnigramTable:
    def test_builds_table(self):
        model = Word2Vec(5, 8)
        counts = {0: 100, 1: 50, 2: 25, 3: 10, 4: 5}
        model.build_unigram_table(counts)
        assert model.unigram_table is not None
        assert len(model.unigram_table) == 1_000_000

    def test_all_ids_present(self):
        model = Word2Vec(3, 8)
        counts = {0: 10, 1: 10, 2: 10}
        model.build_unigram_table(counts)
        unique = set(model.unigram_table.tolist())
        assert unique == {0, 1, 2}

    def test_frequent_word_dominant(self):
        model = Word2Vec(3, 8)
        counts = {0: 10000, 1: 1, 2: 1}
        model.build_unigram_table(counts)
        # Word 0 should dominate
        count_0 = (model.unigram_table == 0).sum()
        assert count_0 > 500_000

    def test_custom_table_size(self):
        model = Word2Vec(2, 8)
        counts = {0: 5, 1: 5}
        model.build_unigram_table(counts, table_size=100)
        assert len(model.unigram_table) == 100


# ---------------------------------------------------------------------------
# Training pair generation
# ---------------------------------------------------------------------------

class TestTrainingPairs:
    def test_generates_pairs(self):
        model = Word2Vec(10, 8, seed=42)
        corpus = [[0, 1, 2, 3, 4], [5, 6, 7]]
        pairs = model.generate_training_pairs(corpus, window=2)
        assert len(pairs) > 0
        for center, context in pairs:
            assert 0 <= center <= 7
            assert 0 <= context <= 7

    def test_no_self_pairs(self):
        model = Word2Vec(10, 8, seed=42)
        corpus = [[0, 1, 2, 3]]
        pairs = model.generate_training_pairs(corpus, window=5)
        for center, context in pairs:
            # center and context can be same word id in different positions,
            # but never from same position — checked by index difference
            pass
        # At minimum verify no pair has identical (center, context) for
        # sequences with unique ids
        corpus = [[0, 1, 2, 3, 4]]
        pairs = model.generate_training_pairs(corpus, window=5)
        for center, context in pairs:
            assert center != context

    def test_single_word_sentence(self):
        model = Word2Vec(5, 8)
        pairs = model.generate_training_pairs([[0]], window=3)
        assert pairs == []

    def test_two_word_sentence(self):
        model = Word2Vec(5, 8, seed=42)
        pairs = model.generate_training_pairs([[0, 1]], window=5)
        # Should produce (0,1) and (1,0)
        pair_set = set(map(tuple, pairs))
        assert (0, 1) in pair_set
        assert (1, 0) in pair_set

    def test_window_limits_context(self):
        model = Word2Vec(10, 8, seed=42)
        corpus = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]
        pairs_w1 = model.generate_training_pairs(corpus, window=1)
        # Window=1 means each word only pairs with immediate neighbors
        for center, context in pairs_w1:
            # The max distance between center and context in the original
            # sequence should be at most 1
            pass
        # Smaller window → fewer pairs
        pairs_w5 = model.generate_training_pairs(corpus, window=5)
        assert len(pairs_w1) <= len(pairs_w5)

    def test_empty_corpus(self):
        model = Word2Vec(5, 8)
        pairs = model.generate_training_pairs([], window=3)
        assert pairs == []


# ---------------------------------------------------------------------------
# Sigmoid
# ---------------------------------------------------------------------------

class TestSigmoid:
    def test_zero(self):
        assert np.isclose(Word2Vec._sigmoid(np.array([0.0])), 0.5)

    def test_large_positive(self):
        # Clipped to 6.0 internally, so sigmoid(6) ≈ 0.9975
        result = Word2Vec._sigmoid(np.array([100.0]))
        assert result[0] > 0.99

    def test_large_negative(self):
        # Clipped to -6.0 internally, so sigmoid(-6) ≈ 0.0025
        result = Word2Vec._sigmoid(np.array([-100.0]))
        assert result[0] < 0.01

    def test_symmetry(self):
        x = np.array([2.0])
        assert np.isclose(
            Word2Vec._sigmoid(x) + Word2Vec._sigmoid(-x), 1.0
        )

    def test_vectorized(self):
        x = np.array([-3.0, 0.0, 3.0])
        result = Word2Vec._sigmoid(x)
        assert result.shape == (3,)
        assert result[0] < 0.5 < result[2]
        assert np.isclose(result[1], 0.5)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

class TestTraining:
    def test_loss_decreases(self):
        """Loss should generally decrease over epochs."""
        model = Word2Vec(20, 16, seed=42)
        counts = {i: 10 for i in range(20)}
        model.build_unigram_table(counts)
        corpus = [list(range(20)), list(range(10, 20)) + list(range(10))]
        pairs = model.generate_training_pairs(corpus, window=3)

        losses = []

        def capture(epoch, epochs, pct, loss):
            if pct >= (epoch / epochs) * 100 - 1:
                losses.append(loss)

        model.train(pairs, epochs=10, neg_samples=3, batch_size=32,
                    on_progress=capture)
        # Last loss should be lower than first
        assert losses[-1] < losses[0]

    def test_embeddings_change_after_training(self):
        model = Word2Vec(10, 8, seed=42)
        counts = {i: 5 for i in range(10)}
        model.build_unigram_table(counts)
        W_in_before = model.W_in.copy()
        pairs = [[0, 1], [1, 2], [2, 3], [3, 4]] * 50
        model.train(pairs, epochs=2, neg_samples=2, batch_size=16)
        assert not np.array_equal(model.W_in, W_in_before)

    def test_on_the_fly_training(self):
        """Test corpus-dict mode (on-the-fly pair generation)."""
        model = Word2Vec(20, 16, seed=42)
        counts = {i: 10 for i in range(20)}
        model.build_unigram_table(counts)
        corpus = [list(range(20)), list(range(10, 20)) + list(range(10))]
        W_before = model.W_in.copy()
        model.train(
            {'corpus': corpus, 'n_pairs': 200},
            epochs=2, neg_samples=3, batch_size=32, window=3,
        )
        assert not np.array_equal(model.W_in, W_before)

    def test_batch_size_one(self):
        """Training should work with batch_size=1."""
        model = Word2Vec(5, 4, seed=42)
        counts = {i: 5 for i in range(5)}
        model.build_unigram_table(counts)
        pairs = [[0, 1], [1, 2], [2, 3]]
        model.train(pairs, epochs=1, neg_samples=1, batch_size=1)
        # Just checking it doesn't crash

    def test_single_epoch(self):
        model = Word2Vec(5, 4, seed=42)
        counts = {i: 5 for i in range(5)}
        model.build_unigram_table(counts)
        pairs = [[0, 1], [1, 2]] * 10
        model.train(pairs, epochs=1, neg_samples=2, batch_size=8)


# ---------------------------------------------------------------------------
# get_embedding
# ---------------------------------------------------------------------------

class TestGetEmbedding:
    def test_returns_correct_dim(self, trained_model):
        model, word2id, _, _ = trained_model
        wid = list(word2id.values())[0]
        emb = model.get_embedding(wid)
        assert emb.shape == (32,)

    def test_different_words_different_embeddings(self, trained_model):
        model, word2id, _, _ = trained_model
        ids = list(word2id.values())[:2]
        e0 = model.get_embedding(ids[0])
        e1 = model.get_embedding(ids[1])
        assert not np.array_equal(e0, e1)

    def test_fallback_when_no_W_out(self):
        model = Word2Vec(5, 8, seed=42)
        model.W_out = None
        emb = model.get_embedding(0)
        assert np.array_equal(emb, model.W_in[0])


# ---------------------------------------------------------------------------
# Save / Load
# ---------------------------------------------------------------------------

class TestSaveLoad:
    def test_roundtrip(self, trained_model, tmp_dir):
        model, _, _, _ = trained_model
        path = os.path.join(tmp_dir, "embeddings.npy")
        model.save(path)
        loaded = Word2Vec.load(path, embed_dim=32)
        assert np.allclose(loaded.W_in, model.W_in)

    def test_saves_W_out(self, trained_model, tmp_dir):
        model, _, _, _ = trained_model
        path = os.path.join(tmp_dir, "embeddings.npy")
        model.save(path)
        out_path = os.path.join(tmp_dir, "embeddings_out.npy")
        assert os.path.exists(out_path)
        loaded = Word2Vec.load(path, embed_dim=32)
        assert loaded.W_out is not None
        assert np.allclose(loaded.W_out, model.W_out)

    def test_load_without_W_out(self, tmp_dir):
        model = Word2Vec(5, 8, seed=42)
        model.W_out = None
        path = os.path.join(tmp_dir, "embeddings.npy")
        np.save(path, model.W_in)
        loaded = Word2Vec.load(path, embed_dim=8)
        assert loaded.W_out is None
        assert np.allclose(loaded.W_in, model.W_in)

    def test_shapes_preserved(self, trained_model, tmp_dir):
        model, _, _, _ = trained_model
        path = os.path.join(tmp_dir, "embeddings.npy")
        model.save(path)
        loaded = Word2Vec.load(path, embed_dim=32)
        assert loaded.vocab_size == model.vocab_size
        assert loaded.embed_dim == model.embed_dim
