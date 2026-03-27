import re
import math
import random
from collections import Counter


def preprocess(text):
    """Lowercase, strip punctuation, split on whitespace."""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text.split()


def build_vocab(documents, min_count=1):
    """Build vocabulary from documents.

    Args:
        documents: dict of {filename: text_content}
        min_count: minimum word frequency to include

    Returns:
        word2id, id2word, word_counts
    """
    total_counts = Counter()
    for text in documents.values():
        tokens = preprocess(text)
        total_counts.update(tokens)

    word2id = {}
    id2word = {}
    word_counts = {}
    idx = 0
    for word, count in total_counts.items():
        if count >= min_count:
            word2id[word] = idx
            id2word[idx] = word
            word_counts[idx] = count
            idx += 1

    return word2id, id2word, word_counts


def tokens_to_ids(tokens, word2id):
    """Convert token list to id list, skipping unknown words."""
    return [word2id[t] for t in tokens if t in word2id]


def subsample(token_ids, word_counts, threshold=1e-5):
    """Probabilistically subsample frequent words."""
    total = sum(word_counts.values())
    if total < 10000:
        return list(token_ids)
    keep = []
    for tid in token_ids:
        freq = word_counts[tid] / total
        prob = (math.sqrt(threshold / freq) + threshold / freq)
        prob = min(prob, 1.0)
        if random.random() < prob:
            keep.append(tid)
    return keep
