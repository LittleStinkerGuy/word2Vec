"""Interactive CLI to explore word2vec vectors."""

import numpy as np
import json
import os
import sys
import readline
import argparse


def load_model(model_path):
    model_path = os.path.expanduser(model_path)
    embeddings = np.load(os.path.join(model_path, "embeddings.npy"))
    out_path = os.path.join(model_path, "embeddings_out.npy")
    embeddings_out = np.load(out_path) if os.path.exists(out_path) else None

    with open(os.path.join(model_path, "vocab.json")) as f:
        vocab_data = json.load(f)

    word2id = vocab_data["word2id"]
    id2word = {int(k): v for k, v in vocab_data["id2word"].items()}
    return embeddings, embeddings_out, word2id, id2word


def get_vector(word, embeddings, embeddings_out, word2id):
    if word not in word2id:
        return None
    idx = word2id[word]
    v_in = embeddings[idx]
    if embeddings_out is not None:
        out_norm = np.linalg.norm(embeddings_out[idx])
        in_norm = np.linalg.norm(v_in)
        if in_norm > 0 and out_norm / max(in_norm, 1e-10) > 0.1:
            return (v_in + embeddings_out[idx]) / 2
    return v_in


def normalize(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def most_similar(vec, embeddings, embeddings_out, id2word, exclude=None, top=10):
    exclude = exclude or set()
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-10)
    normed = embeddings / norms
    vec_normed = normalize(vec)
    sims = normed @ vec_normed
    top_ids = np.argsort(sims)[::-1]
    results = []
    for idx in top_ids:
        word = id2word.get(int(idx), f"<{idx}>")
        if word in exclude:
            continue
        results.append((word, float(sims[idx])))
        if len(results) >= top:
            break
    return results


def parse_expr(expr, embeddings, embeddings_out, word2id):
    """Parse an expression like 'king - man + woman' into a vector."""
    tokens = expr.replace("+", " + ").replace("-", " - ").split()
    vec = None
    op = "+"
    words_used = set()
    for token in tokens:
        token = token.strip()
        if token == "+":
            op = "+"
            continue
        elif token == "-":
            op = "-"
            continue
        elif token == "":
            continue

        word = token.lower()
        v = get_vector(word, embeddings, embeddings_out, word2id)
        if v is None:
            print(f"  '{word}' not in vocabulary")
            return None, set()
        words_used.add(word)
        if vec is None:
            vec = v.copy() if op == "+" else -v.copy()
        elif op == "+":
            vec += v
        else:
            vec -= v
    return vec, words_used


def cmd_similar(args, embeddings, embeddings_out, word2id, id2word, compact=False):
    word = args.strip().lower()
    v = get_vector(word, embeddings, embeddings_out, word2id)
    if v is None:
        print(f"  '{word}' not in vocabulary")
        return
    top = 1 if compact else 10
    results = most_similar(v, embeddings, embeddings_out, id2word, exclude={word}, top=top)
    if compact:
        w, score = results[0]
        print(f"  {word} → {w} ({score:+.4f})")
    else:
        print(f"\n  Most similar to '{word}':")
        for w, score in results:
            print(f"    {score:+.4f}  {w}")
        print()


def cmd_analogy(args, embeddings, embeddings_out, word2id, id2word, compact=False):
    vec, words_used = parse_expr(args, embeddings, embeddings_out, word2id)
    if vec is None:
        return
    top = 1 if compact else 10
    results = most_similar(vec, embeddings, embeddings_out, id2word, exclude=words_used, top=top)
    if compact:
        w, score = results[0]
        print(f"  {args.strip()} → {w} ({score:+.4f})")
    else:
        print(f"\n  Result of '{args.strip()}':")
        for w, score in results:
            print(f"    {score:+.4f}  {w}")
        print()


def cmd_vector(args, embeddings, embeddings_out, word2id, id2word):
    word = args.strip().lower()
    v = get_vector(word, embeddings, embeddings_out, word2id)
    if v is None:
        print(f"  '{word}' not in vocabulary")
        return
    idx = word2id[word]
    print(f"\n  '{word}' (id={idx}, dim={len(v)}):")
    print(f"  norm: {np.linalg.norm(v):.4f}")
    print(f"  first 10: {v[:10]}")
    print()


def cmd_similarity(args, embeddings, embeddings_out, word2id, id2word):
    parts = args.strip().lower().split()
    if len(parts) != 2:
        print("  Usage: similarity word1 word2")
        return
    v1 = get_vector(parts[0], embeddings, embeddings_out, word2id)
    v2 = get_vector(parts[1], embeddings, embeddings_out, word2id)
    if v1 is None:
        print(f"  '{parts[0]}' not in vocabulary")
        return
    if v2 is None:
        print(f"  '{parts[1]}' not in vocabulary")
        return
    sim = float(normalize(v1) @ normalize(v2))
    print(f"\n  similarity({parts[0]}, {parts[1]}) = {sim:+.4f}\n")


def cmd_vocab(args, embeddings, embeddings_out, word2id, id2word):
    print(f"\n  Vocabulary size: {len(word2id)}")
    print(f"  Embedding dim:   {embeddings.shape[1]}")
    if args.strip():
        query = args.strip().lower()
        matches = [w for w in word2id if query in w][:20]
        print(f"  Words matching '{query}': {', '.join(matches) if matches else 'none'}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Explore word2vec vectors")
    parser.add_argument("model", nargs="?", default="~/.w2v_models/wikitext",
                        help="Path to model directory")
    parser.add_argument("--top1", action="store_true",
                        help="Show only the top result on one line")
    cli_args = parser.parse_args()

    model_path = cli_args.model
    compact = cli_args.top1

    print(f"Loading model from {model_path}...")
    embeddings, embeddings_out, word2id, id2word = load_model(model_path)
    print(f"Loaded {len(word2id)} words, {embeddings.shape[1]}d vectors.\n")

    commands = {
        "similar": ("similar <word>", "Find most similar words", cmd_similar),
        "analogy": ("king - man + woman", "Vector arithmetic", cmd_analogy),
        "vector": ("vector <word>", "Show raw vector info", cmd_vector),
        "similarity": ("similarity <w1> <w2>", "Cosine similarity between two words", cmd_similarity),
        "vocab": ("vocab [search]", "Vocab info, optionally search", cmd_vocab),
    }

    print("Commands:")
    for name, (usage, desc, _) in commands.items():
        print(f"  {usage:<30} {desc}")
    print(f"  {'quit':<30} Exit")
    print()
    print("Or just type an expression like: king - man + woman")
    print()

    while True:
        try:
            line = input("w2v> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not line:
            continue
        if line in ("quit", "exit", "q"):
            break

        parts = line.split(None, 1)
        cmd = parts[0].lower()
        args = parts[1] if len(parts) > 1 else ""

        if cmd in commands:
            fn = commands[cmd][2]
            if cmd in ("similar", "analogy"):
                fn(args, embeddings, embeddings_out, word2id, id2word, compact=compact)
            else:
                fn(args, embeddings, embeddings_out, word2id, id2word)
        elif any(op in line for op in ["+", "-"]):
            cmd_analogy(line, embeddings, embeddings_out, word2id, id2word, compact=compact)
        else:
            cmd_similar(line, embeddings, embeddings_out, word2id, id2word, compact=compact)


if __name__ == "__main__":
    main()
