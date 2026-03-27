import numpy as np
import random
import sys


class Word2Vec:
    """Skip-gram Word2Vec with negative sampling, implemented from scratch."""

    def __init__(self, vocab_size, embed_dim=100, seed=42):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        np.random.seed(seed)
        random.seed(seed)

        # Input embeddings (center words)
        self.W_in = np.random.uniform(
            -0.5 / embed_dim, 0.5 / embed_dim, (vocab_size, embed_dim)
        )
        # Output embeddings (context words)
        self.W_out = np.zeros((vocab_size, embed_dim))

        self.unigram_table = None

    def build_unigram_table(self, word_counts, table_size=1_000_000):
        """Build unigram distribution table for negative sampling.
        Probability proportional to count^0.75."""
        power = 0.75
        ids = sorted(word_counts.keys())
        powered = np.array([word_counts[i] ** power for i in ids], dtype=np.float64)
        powered /= powered.sum()

        self.unigram_table = np.zeros(table_size, dtype=np.int32)
        idx = 0
        cumulative = powered[0]
        for i in range(table_size):
            frac = i / table_size
            while frac > cumulative and idx < len(ids) - 1:
                idx += 1
                cumulative += powered[idx]
            self.unigram_table[i] = ids[idx]

    def _build_corpus_array(self, corpus_token_ids):
        """Flatten corpus into a single array with sentence boundaries for fast access."""
        flat = []
        boundaries = [0]
        for sentence in corpus_token_ids:
            flat.extend(sentence)
            boundaries.append(len(flat))
        return np.array(flat, dtype=np.int32), np.array(boundaries, dtype=np.int64)

    def _generate_batch(self, flat_corpus, boundaries, batch_size, window):
        """Generate a batch of (center, context) pairs on-the-fly using numpy."""
        n_sentences = len(boundaries) - 1
        sent_lengths = np.diff(boundaries)

        # Sample sentences weighted by length (longer sentences = more pairs)
        weights = sent_lengths.astype(np.float64)
        weights /= weights.sum()
        sent_indices = np.random.choice(n_sentences, size=batch_size, p=weights)

        starts = boundaries[sent_indices]
        lengths = sent_lengths[sent_indices]

        # Random position within each sentence
        positions = (np.random.random(batch_size) * lengths).astype(np.int64)
        # Random window size 1..window
        windows = np.random.randint(1, window + 1, size=batch_size)

        # Random offset within window, excluding 0 (the center)
        # Pick from [-window, -1] U [1, window], then clamp to sentence bounds
        raw_offsets = np.random.randint(1, windows + 1, size=batch_size)
        signs = np.random.choice([-1, 1], size=batch_size)
        offsets = raw_offsets * signs

        ctx_positions = positions + offsets
        # Clamp to valid range
        ctx_positions = np.clip(ctx_positions, 0, lengths - 1)
        # If offset landed on center, shift by 1
        same = ctx_positions == positions
        ctx_positions[same] = np.clip(positions[same] + 1, 0, lengths[same] - 1)

        centers = flat_corpus[starts + positions]
        contexts = flat_corpus[starts + ctx_positions]

        return centers, contexts

    def generate_training_pairs(self, corpus_token_ids, window=5):
        """Generate (center, context) skip-gram pairs from token id sequences."""
        pairs = []
        for sentence in corpus_token_ids:
            for i, center in enumerate(sentence):
                actual_window = random.randint(1, window)
                start = max(0, i - actual_window)
                end = min(len(sentence), i + actual_window + 1)
                for j in range(start, end):
                    if j != i:
                        pairs.append((center, sentence[j]))
        return pairs

    @staticmethod
    def _sigmoid(x):
        """Numerically stable sigmoid."""
        x = np.clip(x, -6.0, 6.0)
        return 1.0 / (1.0 + np.exp(-x))

    def train(self, pairs_or_corpus, epochs=5, alpha=0.025, min_alpha=0.0001,
              neg_samples=5, batch_size=512, on_progress=None, window=5):
        """Train the model using batched SGD with negative sampling.

        Args:
            pairs_or_corpus: either pre-generated pairs (list/array of [center, context])
                or a dict with 'corpus' key containing token id sequences for on-the-fly generation
            on_progress: optional callback(epoch, epochs, progress_pct, avg_loss)
            batch_size: number of pairs to process in each vectorized batch
            window: context window size (only used for on-the-fly generation)
        """
        # Determine mode: pre-generated pairs or on-the-fly
        if isinstance(pairs_or_corpus, dict) and 'corpus' in pairs_or_corpus:
            corpus_ids = pairs_or_corpus['corpus']
            n_pairs = pairs_or_corpus.get('n_pairs', sum(len(s) for s in corpus_ids) * window)
            flat_corpus, boundaries = self._build_corpus_array(corpus_ids)
            on_the_fly = True
        else:
            pairs = np.array(pairs_or_corpus, dtype=np.int32)
            n_pairs = len(pairs)
            on_the_fly = False

        total_pairs = n_pairs * epochs
        pair_count = 0
        table_size = len(self.unigram_table)
        report_every = max(1, n_pairs // 50)

        for epoch in range(epochs):
            if not on_the_fly:
                np.random.shuffle(pairs)
            epoch_loss = 0.0
            epoch_pairs = 0

            for batch_start in range(0, n_pairs, batch_size):
                # Learning rate with linear decay
                progress = pair_count / total_pairs
                lr = alpha - (alpha - min_alpha) * progress

                if on_the_fly:
                    B = min(batch_size, n_pairs - batch_start)
                    center_ids, context_ids = self._generate_batch(
                        flat_corpus, boundaries, B, window
                    )
                else:
                    batch = pairs[batch_start:batch_start + batch_size]
                    B = len(batch)
                    center_ids = batch[:, 0]
                    context_ids = batch[:, 1]

                # Snapshot current embeddings
                v_centers = self.W_in[center_ids].copy()    # (B, D)
                v_contexts = self.W_out[context_ids].copy() # (B, D)

                # Sample negatives
                neg_ids = self.unigram_table[
                    np.random.randint(0, table_size, size=(B, neg_samples))
                ]  # (B, K)
                v_negs = self.W_out[neg_ids].copy()  # (B, K, D)

                # --- Positive samples (batched) ---
                scores_pos = (v_centers * v_contexts).sum(axis=1)  # (B,)
                sig_pos = self._sigmoid(scores_pos)                # (B,)
                g_pos = (lr * (1.0 - sig_pos))[:, None]            # (B, 1)

                grad_centers = g_pos * v_contexts          # (B, D)
                grad_contexts = g_pos * v_centers          # (B, D)

                epoch_loss += -np.log(np.maximum(sig_pos, 1e-10)).sum()

                # --- Negative samples (batched) ---
                scores_neg = np.einsum('bd,bkd->bk', v_centers, v_negs)  # (B, K)
                sig_neg = self._sigmoid(scores_neg)                       # (B, K)

                mask = (neg_ids != context_ids[:, None]).astype(np.float64)  # (B, K)
                g_neg = (lr * (-sig_neg) * mask)  # (B, K)

                grad_centers += np.einsum('bk,bkd->bd', g_neg, v_negs)  # (B, D)
                grad_negs = np.einsum('bk,bd->bkd', g_neg, v_centers)  # (B, K, D)

                epoch_loss += -(np.log(np.maximum(1.0 - sig_neg, 1e-10)) * mask).sum()

                # --- Clip gradients ---
                grad_norms = np.linalg.norm(grad_centers, axis=1, keepdims=True)
                clip = grad_norms > 5.0
                grad_centers = np.where(
                    clip,
                    grad_centers * (5.0 / np.maximum(grad_norms, 1e-10)),
                    grad_centers,
                )

                # --- Apply updates ---
                np.add.at(self.W_in, center_ids, grad_centers)
                np.add.at(self.W_out, context_ids, grad_contexts)
                np.add.at(
                    self.W_out,
                    neg_ids.ravel(),
                    grad_negs.reshape(-1, self.embed_dim),
                )

                pair_count += B
                epoch_pairs += B

                if epoch_pairs % report_every < batch_size:
                    avg_loss = epoch_loss / max(epoch_pairs, 1)
                    pct = progress * 100
                    if on_progress:
                        on_progress(epoch + 1, epochs, pct, avg_loss)
                    else:
                        sys.stdout.write(
                            f"\r  Training: {pct:.1f}% | Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}"
                        )
                        sys.stdout.flush()

            avg_loss = epoch_loss / n_pairs
            pct = (epoch + 1) / epochs * 100
            if on_progress:
                on_progress(epoch + 1, epochs, pct, avg_loss)
            else:
                sys.stdout.write(
                    f"\r  Epoch {epoch+1}/{epochs} complete | Avg Loss: {avg_loss:.4f}          \n"
                )
                sys.stdout.flush()

    def get_embedding(self, word_id):
        if self.W_out is not None:
            out_norm = np.linalg.norm(self.W_out[word_id])
            in_norm = np.linalg.norm(self.W_in[word_id])
            if in_norm > 0 and out_norm / max(in_norm, 1e-10) > 0.1:
                return (self.W_in[word_id] + self.W_out[word_id]) / 2
        return self.W_in[word_id]

    def save(self, path):
        # Save both embedding matrices
        out_path = path.replace(".npy", "_out.npy")
        np.save(path, self.W_in)
        if self.W_out is not None:
            np.save(out_path, self.W_out)

    @classmethod
    def load(cls, path, embed_dim=100):
        W_in = np.load(path)
        vocab_size, embed_dim = W_in.shape
        model = cls(vocab_size, embed_dim)
        model.W_in = W_in
        # Load output embeddings if available
        out_path = path.replace(".npy", "_out.npy")
        import os
        if os.path.exists(out_path):
            model.W_out = np.load(out_path)
        else:
            model.W_out = None
        return model
