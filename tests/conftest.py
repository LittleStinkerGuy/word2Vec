"""Shared fixtures for the w2v test suite."""

import os
import json
import shutil
import tempfile

import numpy as np
import pytest

from w2v.tokenizer import preprocess, build_vocab, tokens_to_ids
from w2v.word2vec import Word2Vec


# ---------------------------------------------------------------------------
# Tiny corpus used across many tests
# ---------------------------------------------------------------------------

TINY_DOCS = {
    "science.txt": (
        "machine learning uses neural networks to find patterns in data. "
        "deep learning is a subset of machine learning that uses many layers. "
        "training neural networks requires gradient descent optimization."
    ),
    "cooking.txt": (
        "baking bread requires flour water yeast and salt. "
        "cooking pasta involves boiling water and adding sauce. "
        "a good recipe balances flavor texture and presentation."
    ),
    "sports.txt": (
        "basketball players dribble pass and shoot the ball. "
        "soccer involves kicking the ball into the goal. "
        "athletes train hard to improve speed and endurance."
    ),
}


@pytest.fixture
def tiny_docs():
    return dict(TINY_DOCS)


@pytest.fixture
def tiny_vocab(tiny_docs):
    word2id, id2word, word_counts = build_vocab(tiny_docs, min_count=1)
    return word2id, id2word, word_counts


@pytest.fixture
def trained_model(tiny_docs, tiny_vocab):
    """A small Word2Vec model trained on TINY_DOCS (deterministic)."""
    word2id, id2word, word_counts = tiny_vocab
    vocab_size = len(word2id)

    corpus_ids = []
    for text in tiny_docs.values():
        tokens = preprocess(text)
        ids = tokens_to_ids(tokens, word2id)
        if ids:
            corpus_ids.append(ids)

    model = Word2Vec(vocab_size, embed_dim=32, seed=42)
    model.build_unigram_table(word_counts)
    pairs = model.generate_training_pairs(corpus_ids, window=3)
    model.train(pairs, epochs=3, neg_samples=3, batch_size=64)

    return model, word2id, id2word, word_counts


@pytest.fixture
def tmp_dir():
    """A temporary directory that is cleaned up after the test."""
    d = tempfile.mkdtemp(prefix="w2v_test_")
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def tmp_doc_dir(tmp_dir):
    """Temporary directory pre-populated with TINY_DOCS as .txt files."""
    for fname, content in TINY_DOCS.items():
        with open(os.path.join(tmp_dir, fname), "w") as f:
            f.write(content)
    return tmp_dir
