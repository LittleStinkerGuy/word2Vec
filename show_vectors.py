import numpy as np
import json
import sys

model = "/Users/daniel/.w2v_models/wikitext_Actual"

with open(f"{model}/vocab.json") as f:
    word2id = json.load(f)["word2id"]

emb = np.load(f"{model}/embeddings.npy")
words = sys.argv[1:] if len(sys.argv) > 1 else ["dog", "cat"]

for w in words:
    if w not in word2id:
        print(f"{w}: not in vocabulary")
        continue
    vec = emb[word2id[w]]
    print(f"{w}:")
    for i in range(0, len(vec), 10):
        row = "  ".join(f"{v: .6f}" for v in vec[i:i+10])
        print(f"  {row}")
