import os
import json
import math
import numpy as np
from collections import Counter

from .tokenizer import preprocess, build_vocab, tokens_to_ids, subsample
from .word2vec import Word2Vec


INDEX_DIR = ".w2v_index"


def scan_documents(directory):
    """Find and read all .txt files in directory. Returns {filename: content}."""
    docs = {}
    for fname in sorted(os.listdir(directory)):
        if fname.endswith(".txt"):
            fpath = os.path.join(directory, fname)
            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                docs[fname] = f.read()
    return docs


def compute_sif_weights(word2id, word_counts, a=1e-3, min_reliable_count=50):
    """Compute SIF (Smooth Inverse Frequency) weights for each word.

    Weight = sif * confidence, where:
    - sif = a / (a + p(w)), down-weights frequent words
    - confidence = min(1, log1p(count) / log1p(min_reliable_count)),
      down-weights words with too few training examples (noisy embeddings)
    """
    total = sum(word_counts.values())
    threshold = math.log1p(min_reliable_count)
    sif = {}
    for word, wid in word2id.items():
        count = word_counts.get(wid, word_counts.get(str(wid), 1))
        freq = count / total
        sif_weight = a / (a + freq)
        confidence = min(1.0, math.log1p(count) / threshold)
        sif[wid] = sif_weight * confidence
    return sif


def vectorize_document(tokens, word2id, sif_weights, model):
    """Compute SIF-weighted average of word embeddings for a document."""
    token_ids = tokens_to_ids(tokens, word2id)
    if not token_ids:
        return np.zeros(model.embed_dim)

    weighted_sum = np.zeros(model.embed_dim)
    weight_total = 0.0
    for tid in token_ids:
        w = sif_weights.get(tid, 0.0)
        weighted_sum += w * model.get_embedding(tid)
        weight_total += w

    if weight_total == 0:
        return np.zeros(model.embed_dim)

    vec = weighted_sum / weight_total
    return vec


def remove_principal_component(vectors):
    """Remove the first principal component from a set of vectors (SIF step 2).

    This removes the common discourse direction shared by all documents,
    making semantic differences more prominent.
    """
    if len(vectors) < 2:
        return vectors, np.zeros(vectors.shape[1]).tolist()

    matrix = np.array(vectors)
    mean = matrix.mean(axis=0)
    centered = matrix - mean
    # SVD to find first principal component
    u, s, vt = np.linalg.svd(centered, full_matrices=False)
    pc = vt[0]  # first principal component

    # Remove projection onto pc
    projections = (matrix @ pc)[:, None] * pc[None, :]
    result = matrix - projections

    # L2 normalize each vector
    norms = np.linalg.norm(result, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    result = result / norms

    return result, pc.tolist()


def train_embeddings(corpus_dir, model_path, embed_dim=100, window=5, epochs=5,
                     min_count=1, neg_samples=5, seed=42,
                     on_status=None, on_train_progress=None):
    """Train Word2Vec embeddings on a corpus and save the model.

    Args:
        corpus_dir: directory containing .txt files for training
        model_path: directory to save trained model (embeddings, vocab, config)
        on_status: optional callback(message_str) for status updates
        on_train_progress: optional callback(epoch, epochs, pct, loss) for training
    """
    def status(msg):
        if on_status:
            on_status(msg)
        else:
            print(msg)

    status(f"Scanning for .txt files in: {os.path.abspath(corpus_dir)}")
    documents = scan_documents(corpus_dir)

    if not documents:
        status("No .txt files found. Nothing to train on.")
        return None

    status(f"Found {len(documents)} document(s)")

    # Auto-adjust for small corpora
    if len(documents) < 10:
        min_count = 1
        neg_samples = min(neg_samples, 3)

    # Build vocabulary
    word2id, id2word, word_counts = build_vocab(documents, min_count)
    vocab_size = len(word2id)
    status(f"Vocabulary: {vocab_size} words")

    if vocab_size < 2:
        status("Error: vocabulary too small to train. Add more text.")
        return None

    # Prepare corpus as token id sequences (one per document)
    corpus_ids = []
    for text in documents.values():
        tokens = preprocess(text)
        ids = tokens_to_ids(tokens, word2id)
        ids = subsample(ids, word_counts)
        if ids:
            corpus_ids.append(ids)

    # Initialize model
    model = Word2Vec(vocab_size, embed_dim, seed)
    model.build_unigram_table(word_counts)

    # Train - use on-the-fly pair generation for large corpora
    total_tokens = sum(len(s) for s in corpus_ids)
    n_pairs_est = total_tokens * window

    if total_tokens > 1_000_000:
        status(f"Training on ~{n_pairs_est:,} skip-gram pairs per epoch (on-the-fly)")
        model.train({'corpus': corpus_ids, 'n_pairs': n_pairs_est},
                    epochs=epochs, neg_samples=neg_samples, window=window,
                    on_progress=on_train_progress)
    else:
        status("Generating training pairs...")
        pairs = model.generate_training_pairs(corpus_ids, window)
        status(f"Training on {len(pairs)} skip-gram pairs")
        model.train(pairs, epochs=epochs, neg_samples=neg_samples,
                    on_progress=on_train_progress)

    # Save model
    os.makedirs(model_path, exist_ok=True)

    model.save(os.path.join(model_path, "embeddings.npy"))

    vocab_data = {
        "word2id": word2id,
        "id2word": {str(k): v for k, v in id2word.items()},
        "word_counts": {str(k): v for k, v in word_counts.items()},
    }
    with open(os.path.join(model_path, "vocab.json"), "w") as f:
        json.dump(vocab_data, f)

    config = {
        "embed_dim": embed_dim,
        "window": window,
        "epochs": epochs,
        "min_count": min_count,
        "neg_samples": neg_samples,
        "vocab_size": vocab_size,
        "corpus_dir": os.path.abspath(corpus_dir),
        "n_corpus_docs": len(documents),
    }
    with open(os.path.join(model_path, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    status(f"Model saved to {model_path} ({vocab_size} words, {embed_dim}d)")
    return {
        "vocab_size": vocab_size,
        "embed_dim": embed_dim,
        "model_path": model_path,
        "model": model,
        "word2id": word2id,
        "id2word": id2word,
        "word_counts": word_counts,
    }


def _load_model(model_path):
    """Load a pretrained model from model_path directory."""
    with open(os.path.join(model_path, "config.json")) as f:
        config = json.load(f)

    with open(os.path.join(model_path, "vocab.json")) as f:
        vocab_data = json.load(f)

    word2id = vocab_data["word2id"]
    model = Word2Vec.load(
        os.path.join(model_path, "embeddings.npy"),
        config["embed_dim"],
    )
    return model, word2id, config


def index_documents(doc_dir, model_path, on_status=None, on_progress=None):
    """Index documents using a pretrained model.

    Args:
        doc_dir: directory containing .txt files to index
        model_path: directory containing pretrained model
        on_status: optional callback(message_str) for status updates
        on_progress: optional callback(current, total) for vectorization progress
    """
    def status(msg):
        if on_status:
            on_status(msg)
        else:
            print(msg)

    status(f"Loading model from {model_path}")
    model, word2id, model_config = _load_model(model_path)

    # Load word counts from model for SIF weighting
    with open(os.path.join(model_path, "vocab.json")) as f:
        vocab_data = json.load(f)
    word_counts = {int(k): v for k, v in vocab_data["word_counts"].items()}

    status(f"Scanning for .txt files in: {os.path.abspath(doc_dir)}")
    documents = scan_documents(doc_dir)

    if not documents:
        status("No .txt files found. Nothing to index.")
        return None

    status(f"Found {len(documents)} document(s)")

    # Compute SIF weights from training corpus frequencies
    status("Computing document vectors...")
    sif_weights = compute_sif_weights(word2id, word_counts)

    doc_names = []
    raw_vectors = []
    total = len(documents)
    for i, (fname, text) in enumerate(documents.items()):
        tokens = preprocess(text)
        vec = vectorize_document(tokens, word2id, sif_weights, model)
        doc_names.append(fname)
        raw_vectors.append(vec)
        if on_progress:
            on_progress(i + 1, total)

    # Remove common component (SIF step 2)
    vectors, principal_component = remove_principal_component(np.array(raw_vectors))

    doc_vectors = {}
    for name, vec in zip(doc_names, vectors):
        doc_vectors[name] = vec.tolist()

    # Save index
    index_path = os.path.join(doc_dir, INDEX_DIR)
    os.makedirs(index_path, exist_ok=True)

    with open(os.path.join(index_path, "doc_vectors.json"), "w") as f:
        json.dump(doc_vectors, f)

    index_config = {
        "model_path": os.path.abspath(model_path),
        "embed_dim": model_config["embed_dim"],
        "n_documents": len(documents),
        "sif_weights": {str(k): v for k, v in sif_weights.items()},
        "principal_component": principal_component,
    }
    with open(os.path.join(index_path, "config.json"), "w") as f:
        json.dump(index_config, f, indent=2)

    status(f"Index saved! {len(documents)} docs indexed using model at {model_path}")
    return {
        "n_documents": len(documents),
        "embed_dim": model_config["embed_dim"],
    }


def build_index(directory, embed_dim=100, window=5, epochs=5, min_count=1,
                neg_samples=5, seed=42, on_status=None, on_train_progress=None):
    """Full indexing pipeline: scan, train, vectorize, save.

    Backward-compatible wrapper that trains and indexes in one step,
    storing everything in .w2v_index/ within the document directory.

    Args:
        on_status: optional callback(message_str) for status updates
        on_train_progress: optional callback(epoch, epochs, pct, loss) for training
    """
    def status(msg):
        if on_status:
            on_status(msg)
        else:
            print(msg)

    status(f"Scanning for .txt files in: {os.path.abspath(directory)}")
    documents = scan_documents(directory)

    if not documents:
        status("No .txt files found. Nothing to index.")
        return None

    status(f"Found {len(documents)} document(s)")

    # Auto-adjust for small corpora
    if len(documents) < 10:
        min_count = 1
        neg_samples = min(neg_samples, 3)

    # Build vocabulary
    word2id, id2word, word_counts = build_vocab(documents, min_count)
    vocab_size = len(word2id)
    status(f"Vocabulary: {vocab_size} words")

    if vocab_size < 2:
        status("Error: vocabulary too small to train. Add more text.")
        return None

    # Prepare corpus as token id sequences (one per document)
    corpus_ids = []
    for text in documents.values():
        tokens = preprocess(text)
        ids = tokens_to_ids(tokens, word2id)
        ids = subsample(ids, word_counts)
        if ids:
            corpus_ids.append(ids)

    # Initialize model
    model = Word2Vec(vocab_size, embed_dim, seed)
    model.build_unigram_table(word_counts)

    # Train - use on-the-fly pair generation for large corpora
    total_tokens = sum(len(s) for s in corpus_ids)
    n_pairs_est = total_tokens * window

    if total_tokens > 1_000_000:
        status(f"Training on ~{n_pairs_est:,} skip-gram pairs per epoch (on-the-fly)")
        model.train({'corpus': corpus_ids, 'n_pairs': n_pairs_est},
                    epochs=epochs, neg_samples=neg_samples, window=window,
                    on_progress=on_train_progress)
    else:
        status("Generating training pairs...")
        pairs = model.generate_training_pairs(corpus_ids, window)
        status(f"Training on {len(pairs)} skip-gram pairs")
        model.train(pairs, epochs=epochs, neg_samples=neg_samples,
                    on_progress=on_train_progress)

    # Compute SIF weights and document vectors
    status("Computing document vectors...")
    sif_weights = compute_sif_weights(word2id, word_counts)

    doc_names = []
    raw_vectors = []
    for fname, text in documents.items():
        tokens = preprocess(text)
        vec = vectorize_document(tokens, word2id, sif_weights, model)
        doc_names.append(fname)
        raw_vectors.append(vec)

    # Remove common component (SIF step 2)
    vectors, principal_component = remove_principal_component(np.array(raw_vectors))

    doc_vectors = {}
    for name, vec in zip(doc_names, vectors):
        doc_vectors[name] = vec.tolist()

    # Save index (everything in .w2v_index/ for backward compat)
    index_path = os.path.join(directory, INDEX_DIR)
    os.makedirs(index_path, exist_ok=True)

    model.save(os.path.join(index_path, "embeddings.npy"))

    vocab_data = {
        "word2id": word2id,
        "id2word": {str(k): v for k, v in id2word.items()},
        "word_counts": {str(k): v for k, v in word_counts.items()},
    }
    with open(os.path.join(index_path, "vocab.json"), "w") as f:
        json.dump(vocab_data, f)

    with open(os.path.join(index_path, "doc_vectors.json"), "w") as f:
        json.dump(doc_vectors, f)

    config = {
        "embed_dim": embed_dim,
        "window": window,
        "epochs": epochs,
        "min_count": min_count,
        "neg_samples": neg_samples,
        "n_documents": len(documents),
        "vocab_size": vocab_size,
        "sif_weights": {str(k): v for k, v in sif_weights.items()},
        "principal_component": principal_component,
    }
    with open(os.path.join(index_path, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    status(f"Index saved! {len(documents)} docs, {vocab_size} words, {embed_dim}d")
    return {
        "n_documents": len(documents),
        "vocab_size": vocab_size,
        "embed_dim": embed_dim,
    }
