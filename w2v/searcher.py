import os
import json
import numpy as np

from .tokenizer import preprocess, tokens_to_ids
from .word2vec import Word2Vec
from .indexer import INDEX_DIR


class Searcher:
    def __init__(self, directory, model_path=None):
        index_path = os.path.join(directory, INDEX_DIR)

        if not os.path.exists(index_path):
            raise FileNotFoundError(
                f"No index found at {index_path}. Run 'index' first."
            )

        # Load index config
        with open(os.path.join(index_path, "config.json")) as f:
            self.config = json.load(f)

        # Resolve where the model lives (embeddings + vocab)
        resolved_model_path = self._resolve_model_path(
            index_path, model_path, self.config
        )

        # Load vocabulary
        with open(os.path.join(resolved_model_path, "vocab.json")) as f:
            vocab_data = json.load(f)
        self.word2id = vocab_data["word2id"]

        # Load model embeddings
        embed_dim = self.config.get("embed_dim")
        if embed_dim is None:
            # Load from model config if not in index config
            with open(os.path.join(resolved_model_path, "config.json")) as f:
                model_config = json.load(f)
            embed_dim = model_config["embed_dim"]

        self.model = Word2Vec.load(
            os.path.join(resolved_model_path, "embeddings.npy"),
            embed_dim,
        )

        # Load document vectors
        with open(os.path.join(index_path, "doc_vectors.json")) as f:
            raw = json.load(f)
        self.doc_names = list(raw.keys())
        self.doc_vectors = np.array([raw[name] for name in self.doc_names])

    @staticmethod
    def _resolve_model_path(index_path, explicit_model_path, config):
        """Determine where to load embeddings/vocab from.

        Priority:
        1. Explicit model_path argument
        2. model_path stored in index config.json
        3. Fall back to index_path itself (backward compat — all-in-one index)
        """
        if explicit_model_path:
            if not os.path.isdir(explicit_model_path):
                raise FileNotFoundError(
                    f"Model path not found: {explicit_model_path}"
                )
            return explicit_model_path

        stored_path = config.get("model_path")
        if stored_path and os.path.isdir(stored_path):
            return stored_path

        # Backward compat: embeddings and vocab live in .w2v_index/ itself
        return index_path

    def vectorize_query(self, query_text):
        """SIF-weighted average of word embeddings for query tokens, L2-normalized."""
        tokens = preprocess(query_text)
        ids = tokens_to_ids(tokens, self.word2id)

        if not ids:
            return None

        sif = self.config.get("sif_weights", {})
        weighted_sum = np.zeros(self.model.embed_dim)

        for wid in ids:
            w = sif.get(str(wid), 1.0)
            weighted_sum += w * self.model.get_embedding(wid)

        avg = weighted_sum / len(ids)

        # Remove principal component (same as was removed from doc vectors)
        pc = self.config.get("principal_component")
        if pc:
            pc = np.array(pc)
            avg = avg - (avg @ pc) * pc

        norm = np.linalg.norm(avg)
        if norm > 0:
            avg /= norm
        return avg

    def search(self, query_text, top_k=5):
        """Search for documents matching query. Returns list of (score, filename)."""
        q_vec = self.vectorize_query(query_text)

        if q_vec is None:
            return []

        # Cosine similarity (both normalized, so just dot product)
        similarities = self.doc_vectors @ q_vec

        # Sort descending
        ranked_idx = np.argsort(similarities)[::-1]

        results = []
        for i in ranked_idx[:top_k]:
            results.append((float(similarities[i]), self.doc_names[i]))
        return results
