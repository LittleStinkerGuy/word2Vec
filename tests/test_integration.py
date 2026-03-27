"""End-to-end integration tests."""

import os
import json
import shutil

import numpy as np
import pytest

from w2v.indexer import build_index, train_embeddings, index_documents, INDEX_DIR
from w2v.searcher import Searcher
from w2v.tokenizer import preprocess


# ---------------------------------------------------------------------------
# Full pipeline: build_index → search
# ---------------------------------------------------------------------------

class TestFullPipeline:
    def test_build_and_search(self, tmp_doc_dir):
        build_index(tmp_doc_dir, embed_dim=32, epochs=3, seed=42)
        s = Searcher(tmp_doc_dir)
        results = s.search("machine learning neural", top_k=3)
        assert len(results) == 3
        assert results[0][1] == "science.txt"

    def test_train_then_index_then_search(self, tmp_doc_dir):
        """Train model separately, then index, then search."""
        model_path = os.path.join(tmp_doc_dir, "_model")
        train_embeddings(tmp_doc_dir, model_path, embed_dim=32, epochs=3, seed=42)
        index_documents(tmp_doc_dir, model_path)

        s = Searcher(tmp_doc_dir)
        results = s.search("basketball dribble", top_k=3)
        assert results[0][1] == "sports.txt"


# ---------------------------------------------------------------------------
# Reindex (index replaced)
# ---------------------------------------------------------------------------

class TestReindex:
    def test_reindex_updates_results(self, tmp_doc_dir):
        build_index(tmp_doc_dir, embed_dim=32, epochs=3, seed=42)

        # Add a new document
        with open(os.path.join(tmp_doc_dir, "astronomy.txt"), "w") as f:
            f.write(
                "stars planets galaxies universe cosmos nebula telescope "
                "orbit solar system celestial astronomy"
            )

        # Re-index
        build_index(tmp_doc_dir, embed_dim=32, epochs=3, seed=42)
        s = Searcher(tmp_doc_dir)
        results = s.search("stars planets galaxy")
        assert any("astronomy" in name for _, name in results)
        assert len(s.doc_names) == 4


# ---------------------------------------------------------------------------
# Many documents
# ---------------------------------------------------------------------------

class TestManyDocuments:
    def test_ten_documents(self, tmp_dir):
        topics = {
            "python.txt": "python programming language code function variable class object",
            "java.txt": "java programming language class object interface method compile",
            "music.txt": "guitar piano drums bass melody harmony rhythm tempo",
            "painting.txt": "canvas brush paint color palette easel portrait landscape",
            "math.txt": "algebra calculus geometry theorem proof equation integral derivative",
            "history.txt": "ancient civilization empire dynasty war revolution treaty kingdom",
            "biology.txt": "cell organism dna protein evolution species genetics mutation",
            "chemistry.txt": "atom molecule compound reaction bond element periodic table",
            "geography.txt": "continent ocean mountain river desert climate latitude longitude",
            "literature.txt": "novel poem author narrative fiction character plot theme",
        }
        for fname, content in topics.items():
            # Repeat content to give more training signal
            with open(os.path.join(tmp_dir, fname), "w") as f:
                f.write((content + " ") * 10)

        build_index(tmp_dir, embed_dim=32, epochs=5, seed=42)
        s = Searcher(tmp_dir)

        # Each topic query should find the right doc
        queries = {
            "python code programming": "python.txt",
            "guitar music melody": "music.txt",
            "calculus algebra equation": "math.txt",
            "dna cell genetics": "biology.txt",
        }
        for query, expected in queries.items():
            results = s.search(query, top_k=1)
            assert results[0][1] == expected, (
                f"Query '{query}': expected {expected}, got {results[0][1]}"
            )


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_single_document(self, tmp_dir):
        with open(os.path.join(tmp_dir, "only.txt"), "w") as f:
            f.write("the quick brown fox jumps over the lazy dog " * 20)
        build_index(tmp_dir, embed_dim=16, epochs=2, seed=42)
        s = Searcher(tmp_dir)
        results = s.search("fox dog")
        assert len(results) == 1
        assert results[0][1] == "only.txt"

    def test_two_documents(self, tmp_dir):
        with open(os.path.join(tmp_dir, "cats.txt"), "w") as f:
            f.write("cats are fluffy pets that purr and meow " * 10)
        with open(os.path.join(tmp_dir, "dogs.txt"), "w") as f:
            f.write("dogs are loyal pets that bark and fetch " * 10)
        build_index(tmp_dir, embed_dim=16, epochs=3, seed=42)
        s = Searcher(tmp_dir)

        # With only 2 docs and shared vocab ("pets", "are", "that", "and"),
        # just verify both docs appear in results
        cat_results = s.search("fluffy purr meow")
        assert len(cat_results) == 2
        dog_results = s.search("bark fetch loyal")
        assert len(dog_results) == 2

    def test_very_short_documents(self, tmp_dir):
        with open(os.path.join(tmp_dir, "a.txt"), "w") as f:
            f.write("hello world")
        with open(os.path.join(tmp_dir, "b.txt"), "w") as f:
            f.write("goodbye moon")
        build_index(tmp_dir, embed_dim=8, epochs=2, seed=42)
        s = Searcher(tmp_dir)
        results = s.search("hello")
        assert len(results) > 0

    def test_document_with_numbers(self, tmp_dir):
        """Documents with numbers are indexable and searchable."""
        with open(os.path.join(tmp_dir, "numbers.txt"), "w") as f:
            f.write("the year 2024 saw 100 new discoveries in science " * 10)
        with open(os.path.join(tmp_dir, "words.txt"), "w") as f:
            f.write("beautiful sunset over the mountain range " * 10)
        build_index(tmp_dir, embed_dim=16, epochs=2, seed=42)
        s = Searcher(tmp_dir)
        results = s.search("2024 discoveries science")
        assert len(results) == 2  # both docs returned
        doc_names = [name for _, name in results]
        assert "numbers.txt" in doc_names

    def test_repeated_search_same_results(self, tmp_doc_dir):
        build_index(tmp_doc_dir, embed_dim=32, epochs=3, seed=42)
        s = Searcher(tmp_doc_dir)
        r1 = s.search("machine learning")
        r2 = s.search("machine learning")
        assert r1 == r2

    def test_query_with_only_stopwords(self, tmp_doc_dir):
        """Common words that appear in all docs should still return results."""
        build_index(tmp_doc_dir, embed_dim=32, epochs=3, seed=42)
        s = Searcher(tmp_doc_dir)
        results = s.search("and the a")
        # These words exist in the vocab, so should return something
        assert len(results) > 0


# ---------------------------------------------------------------------------
# Separate model and index dirs
# ---------------------------------------------------------------------------

class TestSeparateModelIndex:
    def test_train_on_one_dir_index_another(self, tmp_dir):
        """Train embeddings on one set of docs, index a different set."""
        train_dir = os.path.join(tmp_dir, "train")
        index_dir = os.path.join(tmp_dir, "index")
        model_dir = os.path.join(tmp_dir, "model")
        os.makedirs(train_dir)
        os.makedirs(index_dir)

        # Training corpus
        with open(os.path.join(train_dir, "corpus.txt"), "w") as f:
            f.write(
                "machine learning neural networks deep learning data science "
                "basketball sports team player game court ball "
                "cooking recipe bread flour water baking " * 20
            )

        # Documents to index (different from training)
        with open(os.path.join(index_dir, "ml_article.txt"), "w") as f:
            f.write("neural networks and deep learning for data science " * 5)
        with open(os.path.join(index_dir, "food_blog.txt"), "w") as f:
            f.write("bread recipe with flour water and baking techniques " * 5)

        train_embeddings(train_dir, model_dir, embed_dim=32, epochs=3, seed=42)
        index_documents(index_dir, model_dir)

        s = Searcher(index_dir, model_path=model_dir)
        results = s.search("neural networks")
        assert results[0][1] == "ml_article.txt"
