"""Tests for the tokenizer module."""

import math
import random

from w2v.tokenizer import preprocess, build_vocab, tokens_to_ids, subsample


# ---------------------------------------------------------------------------
# preprocess
# ---------------------------------------------------------------------------

class TestPreprocess:
    def test_lowercases(self):
        assert preprocess("Hello World") == ["hello", "world"]

    def test_strips_punctuation(self):
        assert preprocess("it's a test!") == ["it", "s", "a", "test"]

    def test_collapses_whitespace(self):
        assert preprocess("  lots   of    space  ") == ["lots", "of", "space"]

    def test_empty_string(self):
        assert preprocess("") == []

    def test_only_punctuation(self):
        assert preprocess("!@#$%^&*()") == []

    def test_numbers_preserved(self):
        assert preprocess("Python 3 is great") == ["python", "3", "is", "great"]

    def test_mixed_case_and_symbols(self):
        tokens = preprocess("Word2Vec: A Neural Model!")
        assert tokens == ["word2vec", "a", "neural", "model"]

    def test_tabs_and_newlines(self):
        assert preprocess("hello\tworld\nfoo") == ["hello", "world", "foo"]

    def test_unicode_stripped(self):
        # Non-ASCII letters become spaces and get stripped
        result = preprocess("café résumé")
        assert "caf" in result
        assert "r" in result


# ---------------------------------------------------------------------------
# build_vocab
# ---------------------------------------------------------------------------

class TestBuildVocab:
    def test_basic_vocab(self, tiny_docs):
        word2id, id2word, word_counts = build_vocab(tiny_docs, min_count=1)
        assert len(word2id) == len(id2word)
        assert len(word2id) > 0
        # Every id maps back to a word and vice versa
        for word, wid in word2id.items():
            assert id2word[wid] == word

    def test_min_count_filters(self, tiny_docs):
        w2id_all, _, _ = build_vocab(tiny_docs, min_count=1)
        w2id_high, _, _ = build_vocab(tiny_docs, min_count=999)
        assert len(w2id_high) == 0
        assert len(w2id_all) > 0

    def test_min_count_two(self, tiny_docs):
        w2id_1, _, _ = build_vocab(tiny_docs, min_count=1)
        w2id_2, _, _ = build_vocab(tiny_docs, min_count=2)
        assert len(w2id_2) <= len(w2id_1)

    def test_word_counts_positive(self, tiny_docs):
        _, _, word_counts = build_vocab(tiny_docs, min_count=1)
        for wid, count in word_counts.items():
            assert count >= 1

    def test_ids_contiguous(self, tiny_docs):
        word2id, _, _ = build_vocab(tiny_docs, min_count=1)
        ids = sorted(word2id.values())
        assert ids == list(range(len(ids)))

    def test_empty_documents(self):
        word2id, id2word, counts = build_vocab({}, min_count=1)
        assert len(word2id) == 0

    def test_single_word_doc(self):
        docs = {"a.txt": "hello"}
        w2id, _, counts = build_vocab(docs, min_count=1)
        assert "hello" in w2id
        assert len(w2id) == 1

    def test_duplicate_words_across_docs(self):
        docs = {"a.txt": "cat dog", "b.txt": "dog fish"}
        _, _, counts = build_vocab(docs, min_count=1)
        dog_id = None
        for wid, cnt in counts.items():
            # "dog" appears once in each doc = 2 total
            if cnt == 2:
                dog_id = wid
        assert dog_id is not None


# ---------------------------------------------------------------------------
# tokens_to_ids
# ---------------------------------------------------------------------------

class TestTokensToIds:
    def test_basic_conversion(self, tiny_vocab):
        word2id, _, _ = tiny_vocab
        words = list(word2id.keys())[:3]
        ids = tokens_to_ids(words, word2id)
        assert ids == [word2id[w] for w in words]

    def test_unknown_words_skipped(self, tiny_vocab):
        word2id, _, _ = tiny_vocab
        ids = tokens_to_ids(["xyznonexistent", "qqqqq"], word2id)
        assert ids == []

    def test_mixed_known_unknown(self, tiny_vocab):
        word2id, _, _ = tiny_vocab
        known_word = list(word2id.keys())[0]
        ids = tokens_to_ids(["unknown123", known_word, "unknown456"], word2id)
        assert ids == [word2id[known_word]]

    def test_empty_input(self, tiny_vocab):
        word2id, _, _ = tiny_vocab
        assert tokens_to_ids([], word2id) == []


# ---------------------------------------------------------------------------
# subsample
# ---------------------------------------------------------------------------

class TestSubsample:
    def test_returns_subset(self, tiny_vocab):
        _, _, word_counts = tiny_vocab
        ids = list(word_counts.keys()) * 100
        random.seed(42)
        result = subsample(ids, word_counts, threshold=1e-5)
        # Should return something (not empty for a reasonable threshold)
        assert len(result) > 0
        assert len(result) <= len(ids)

    def test_all_ids_valid(self, tiny_vocab):
        _, _, word_counts = tiny_vocab
        ids = list(word_counts.keys()) * 50
        random.seed(42)
        result = subsample(ids, word_counts)
        for tid in result:
            assert tid in word_counts

    def test_empty_input(self, tiny_vocab):
        _, _, word_counts = tiny_vocab
        assert subsample([], word_counts) == []

    def test_high_threshold_keeps_most(self, tiny_vocab):
        """A very high threshold should keep almost everything."""
        _, _, word_counts = tiny_vocab
        ids = list(word_counts.keys()) * 20
        random.seed(42)
        result = subsample(ids, word_counts, threshold=1.0)
        assert len(result) == len(ids)
