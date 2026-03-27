"""Search relevance tests against the test_docs/ corpus.

These are end-to-end acceptance tests that run real queries against the
pre-built index in test_docs/ and verify that the search engine returns
sensible rankings. They exercise the full pipeline: tokenization → embedding
lookup → SIF weighting → principal component removal → cosine similarity.
"""

import os
import subprocess
import sys

import pytest

from w2v.searcher import Searcher

TEST_DOCS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "test_docs")


@pytest.fixture(scope="module")
def searcher():
    """Shared Searcher instance for all tests in this module.

    Requires test_docs/ to already have a .w2v_index built.
    If the index doesn't exist, rebuild it once.
    """
    index_path = os.path.join(TEST_DOCS_DIR, ".w2v_index")
    if not os.path.isdir(index_path):
        from w2v.indexer import build_index
        build_index(TEST_DOCS_DIR, embed_dim=100, epochs=5, seed=42)
    return Searcher(TEST_DOCS_DIR)


def top_n_names(searcher, query, n=5):
    """Return the filenames of the top-n results."""
    return [name for _, name in searcher.search(query, top_k=n)]


def top_result(searcher, query):
    """Return (score, filename) of the #1 result."""
    results = searcher.search(query, top_k=1)
    assert results, f"No results for: {query}"
    return results[0]


# ============================================================================
# Direct topic queries — each query targets one specific document
# ============================================================================

class TestDirectTopicQueries:
    """Query with words strongly associated with a single document."""

    def test_machine_learning(self, searcher):
        score, name = top_result(searcher, "neural networks deep learning algorithms")
        assert name == "machine_learning.txt"

    def test_cooking(self, searcher):
        score, name = top_result(searcher, "baking ingredients spices recipes")
        assert name == "cooking_recipes.txt"

    def test_space_exploration(self, searcher):
        score, name = top_result(searcher, "NASA rockets moon landing mars")
        assert name == "space_exploration.txt"

    def test_python_programming(self, searcher):
        score, name = top_result(searcher, "python programming django numpy")
        assert name == "python_programming.txt"

    def test_ocean_marine_life(self, searcher):
        score, name = top_result(searcher, "coral reef whales sharks ocean")
        assert name == "ocean_marine_life.txt"

    def test_music_history(self, searcher):
        score, name = top_result(searcher, "jazz rock classical instruments")
        assert name == "music_history.txt"

    def test_ancient_history(self, searcher):
        score, name = top_result(searcher, "pyramids roman greek mesopotamia archaeology")
        assert name == "ancient_history.txt"

    def test_photography(self, searcher):
        score, name = top_result(searcher, "aperture shutter ISO camera exposure")
        assert name == "photography.txt"

    def test_basketball(self, searcher):
        score, name = top_result(searcher, "NBA dribbling three point basketball")
        assert name == "basketball.txt"

    def test_climate_change(self, searcher):
        score, name = top_result(searcher, "greenhouse gases fossil fuels global warming")
        assert name == "climate_change.txt"

    def test_gardening(self, searcher):
        score, name = top_result(searcher, "seeds soil pruning mulching garden")
        assert name == "gardening.txt"

    def test_economics(self, searcher):
        score, name = top_result(searcher, "inflation GDP supply demand unemployment")
        assert name == "economics.txt"

    def test_medicine(self, searcher):
        score, name = top_result(searcher, "surgery vaccines antibiotics diagnosis")
        assert name == "medicine.txt"

    def test_automotive(self, searcher):
        score, name = top_result(searcher, "engine electric vehicle hybrid cars autonomous")
        assert name == "automotive.txt"

    def test_astronomy(self, searcher):
        score, name = top_result(searcher, "planets galaxies stars milky way telescope")
        assert name == "astronomy.txt"

    def test_film_cinema(self, searcher):
        score, name = top_result(searcher, "directors cinematography screenplays film")
        assert name == "film_cinema.txt"

    def test_architecture(self, searcher):
        score, name = top_result(searcher, "blueprints skyscrapers gothic cathedrals")
        assert name == "architecture.txt"

    def test_chess(self, searcher):
        score, name = top_result(searcher, "checkmate opening endgame grandmaster chess")
        assert name == "chess.txt"

    def test_wildlife_safari(self, searcher):
        score, name = top_result(searcher, "giraffes zebras poaching safari conservation")
        assert name == "wildlife_safari.txt"

    def test_cybersecurity(self, searcher):
        score, name = top_result(searcher, "firewall encryption hacking phishing ransomware")
        assert name == "cybersecurity.txt"


# ============================================================================
# Natural language / paraphrased queries — avoid exact terms from documents
# ============================================================================

class TestNaturalLanguageQueries:
    """Queries phrased naturally, not just keyword lists."""

    def test_how_computers_learn(self, searcher):
        names = top_n_names(searcher, "how computers learn from data", n=3)
        assert "machine_learning.txt" in names

    def test_what_to_cook_for_dinner(self, searcher):
        names = top_n_names(searcher, "what to cook for dinner", n=3)
        assert "cooking_recipes.txt" in names

    def test_life_under_the_sea(self, searcher):
        names = top_n_names(searcher, "life under the sea", n=3)
        assert "ocean_marine_life.txt" in names

    def test_traveling_beyond_earth(self, searcher):
        names = top_n_names(searcher, "traveling beyond earth into space", n=3)
        assert "space_exploration.txt" in names

    def test_how_the_economy_works(self, searcher):
        names = top_n_names(searcher, "how the economy works", n=3)
        assert "economics.txt" in names

    def test_protecting_endangered_animals(self, searcher):
        names = top_n_names(searcher, "protecting endangered animals in africa", n=3)
        assert "wildlife_safari.txt" in names

    def test_ancient_civilizations(self, searcher):
        names = top_n_names(searcher, "ancient civilizations and empires", n=3)
        assert "ancient_history.txt" in names

    def test_building_design(self, searcher):
        names = top_n_names(searcher, "building design and construction", n=3)
        assert "architecture.txt" in names

    def test_keeping_networks_safe(self, searcher):
        names = top_n_names(searcher, "keeping computer networks safe from attacks", n=3)
        assert "cybersecurity.txt" in names

    def test_growing_plants(self, searcher):
        names = top_n_names(searcher, "growing plants in your backyard", n=3)
        assert "gardening.txt" in names


# ============================================================================
# Queries that should surface related (not identical) documents
# ============================================================================

class TestRelatedDocuments:
    """Verify that topically related documents appear near the top together."""

    def test_space_and_astronomy_related(self, searcher):
        """A space query should surface both astronomy and space exploration."""
        names = top_n_names(searcher, "outer space stars planets rockets", n=3)
        assert "astronomy.txt" in names
        assert "space_exploration.txt" in names

    def test_tech_queries_surface_tech_docs(self, searcher):
        """A broad tech query should surface programming, ML, or cybersecurity."""
        names = top_n_names(searcher, "technology software computers", n=5)
        tech_docs = {"machine_learning.txt", "python_programming.txt", "cybersecurity.txt"}
        assert len(tech_docs & set(names)) >= 2

    def test_nature_queries(self, searcher):
        """A nature query should surface ocean, wildlife, or climate docs."""
        names = top_n_names(searcher, "wildlife ocean animals conservation species", n=5)
        nature_docs = {"ocean_marine_life.txt", "wildlife_safari.txt",
                       "climate_change.txt", "gardening.txt"}
        assert len(nature_docs & set(names)) >= 2

    def test_arts_queries(self, searcher):
        """An arts query should surface film, music, or photography."""
        names = top_n_names(searcher, "creative arts performance visual", n=5)
        arts_docs = {"film_cinema.txt", "music_history.txt", "photography.txt"}
        assert len(arts_docs & set(names)) >= 1


# ============================================================================
# Score sanity checks
# ============================================================================

class TestScoreProperties:
    """Verify mathematical properties of search scores."""

    def test_scores_in_valid_range(self, searcher):
        results = searcher.search("machine learning", top_k=20)
        for score, _ in results:
            assert -1.0 - 1e-6 <= score <= 1.0 + 1e-6

    def test_scores_strictly_descending(self, searcher):
        results = searcher.search("rockets space exploration", top_k=20)
        scores = [s for s, _ in results]
        for i in range(len(scores) - 1):
            assert scores[i] >= scores[i + 1]

    def test_exact_topic_scores_high(self, searcher):
        """A highly specific query should score well above 0.5 for the top hit."""
        score, name = top_result(searcher, "planets galaxies stars dark matter big bang")
        assert score > 0.5

    def test_relevant_beats_irrelevant(self, searcher):
        """The relevant doc should score higher than clearly irrelevant ones."""
        results = searcher.search("surgery vaccines hospital diagnosis", top_k=20)
        scores = {name: score for score, name in results}
        assert scores["medicine.txt"] > scores.get("basketball.txt", -1)
        assert scores["medicine.txt"] > scores.get("chess.txt", -1)

    def test_all_20_docs_returned(self, searcher):
        """A common word query should return all 20 documents."""
        results = searcher.search("the", top_k=100)
        assert len(results) == 20


# ============================================================================
# Edge cases and robustness
# ============================================================================

class TestSearchEdgeCases:
    def test_empty_query(self, searcher):
        assert searcher.search("") == []

    def test_nonsense_query(self, searcher):
        assert searcher.search("xyzzyflurb zqpwkj") == []

    def test_single_word_query(self, searcher):
        results = searcher.search("basketball")
        assert len(results) > 0
        assert results[0][1] == "basketball.txt"

    def test_very_long_query(self, searcher):
        query = "machine learning neural networks deep learning " * 20
        results = searcher.search(query, top_k=5)
        assert len(results) > 0
        assert results[0][1] == "machine_learning.txt"

    def test_punctuation_does_not_affect_results(self, searcher):
        r1 = searcher.search("machine learning", top_k=5)
        r2 = searcher.search("machine! learning?", top_k=5)
        assert r1 == r2

    def test_case_insensitive(self, searcher):
        r1 = searcher.search("BASKETBALL NBA", top_k=5)
        r2 = searcher.search("basketball nba", top_k=5)
        assert r1 == r2

    def test_repeated_words_query(self, searcher):
        results = searcher.search("chess chess chess chess chess")
        assert len(results) > 0
        assert results[0][1] == "chess.txt"

    def test_numbers_in_query(self, searcher):
        """Numeric tokens shouldn't crash the search."""
        results = searcher.search("100 200 300")
        # May or may not find results depending on vocab, but shouldn't crash
        assert isinstance(results, list)

    def test_top_k_one(self, searcher):
        results = searcher.search("photography camera", top_k=1)
        assert len(results) == 1

    def test_top_k_zero(self, searcher):
        results = searcher.search("photography camera", top_k=0)
        assert len(results) == 0

    def test_mixed_known_unknown_words(self, searcher):
        """Query with some known and some unknown words still returns results."""
        results = searcher.search("xyzzynotaword basketball zqpwkj")
        assert len(results) > 0


# ============================================================================
# CLI subprocess tests — test the actual command-line interface
# ============================================================================

def run_search(*query_words, top=5):
    """Run a search via main.py and return parsed (score, name) tuples."""
    result = subprocess.run(
        [sys.executable, "main.py",
         "--dir", "test_docs",
         "--search", *query_words,
         "--top", str(top)],
        capture_output=True,
        text=True,
        cwd=os.path.dirname(os.path.dirname(__file__)),
    )
    assert result.returncode == 0, f"CLI failed: {result.stderr}"
    parsed = []
    for line in result.stdout.strip().split("\n"):
        line = line.strip()
        if line and line[0].isdigit() and "[" in line:
            # e.g. "1. [0.6837] machine_learning.txt"
            parts = line.split("]")
            score = float(parts[0].split("[")[1])
            name = parts[1].strip()
            parsed.append((score, name))
    return parsed


class TestCLISearches:
    """Run queries via the CLI subprocess and check results."""

    def test_astronomy_cli(self):
        results = run_search("planets", "stars", "galaxies")
        assert results[0][1] == "astronomy.txt"

    def test_cooking_cli(self):
        results = run_search("baking", "ingredients", "recipes")
        assert results[0][1] == "cooking_recipes.txt"

    def test_cybersecurity_cli(self):
        results = run_search("hackers", "encryption", "firewall")
        assert results[0][1] == "cybersecurity.txt"

    def test_medicine_cli(self):
        results = run_search("surgery", "vaccines", "diagnosis")
        assert results[0][1] == "medicine.txt"

    def test_economics_cli(self):
        results = run_search("inflation", "GDP", "supply", "demand")
        assert results[0][1] == "economics.txt"

    def test_film_cli(self):
        results = run_search("directors", "screenplays", "cinematography")
        assert results[0][1] == "film_cinema.txt"

    def test_chess_cli(self):
        results = run_search("checkmate", "grandmaster", "chess")
        assert results[0][1] == "chess.txt"

    def test_automotive_cli(self):
        results = run_search("engine", "electric", "vehicle", "hybrid")
        assert results[0][1] == "automotive.txt"

    def test_ancient_history_cli(self):
        results = run_search("pyramids", "roman", "greek", "archaeology")
        assert results[0][1] == "ancient_history.txt"

    def test_wildlife_cli(self):
        results = run_search("safari", "giraffes", "zebras", "poaching")
        assert results[0][1] == "wildlife_safari.txt"

    def test_climate_cli(self):
        results = run_search("greenhouse", "fossil", "fuels", "warming")
        assert results[0][1] == "climate_change.txt"

    def test_top_flag_limits_output(self):
        results = run_search("music", "jazz", top=2)
        assert len(results) == 2

    def test_nonsense_cli(self):
        result = subprocess.run(
            [sys.executable, "main.py",
             "--dir", "test_docs",
             "--search", "xyzzyflurb", "zqpwkj"],
            capture_output=True,
            text=True,
            cwd=os.path.dirname(os.path.dirname(__file__)),
        )
        assert result.returncode == 0
        assert "No results" in result.stdout
