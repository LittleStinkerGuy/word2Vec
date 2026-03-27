"""Tests for the CLI interface."""

import os
import subprocess
import sys

import pytest

from w2v.indexer import build_index


@pytest.fixture
def indexed_dir(tmp_doc_dir):
    build_index(tmp_doc_dir, embed_dim=32, epochs=3, seed=42)
    return tmp_doc_dir


def run_cli(*args, cwd=None):
    """Run main.py as a subprocess and return (returncode, stdout, stderr)."""
    result = subprocess.run(
        [sys.executable, "main.py", *args],
        capture_output=True,
        text=True,
        cwd=cwd or os.path.dirname(os.path.dirname(__file__)),
    )
    return result.returncode, result.stdout, result.stderr


def run_w2v_cli(*args, cwd=None):
    """Run the w2v.cli main() via subprocess."""
    code = f"import sys; sys.argv = ['w2v.cli'] + {list(args)}; from w2v.cli import main; main()"
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=cwd or os.path.dirname(os.path.dirname(__file__)),
    )
    return result.returncode, result.stdout, result.stderr


# ---------------------------------------------------------------------------
# main.py CLI
# ---------------------------------------------------------------------------

class TestMainCLI:
    def test_no_args_shows_help(self):
        rc, stdout, stderr = run_cli()
        assert rc == 1

    def test_search_returns_results(self, indexed_dir):
        rc, stdout, stderr = run_cli(
            "--dir", indexed_dir, "--search", "neural", "networks"
        )
        assert rc == 0
        assert "science.txt" in stdout

    def test_search_unknown_query(self, indexed_dir):
        rc, stdout, stderr = run_cli(
            "--dir", indexed_dir, "--search", "xyzzynonexistent"
        )
        assert rc == 0
        assert "No results" in stdout

    def test_search_top_flag(self, indexed_dir):
        rc, stdout, stderr = run_cli(
            "--dir", indexed_dir, "--search", "learning",
            "--top", "1"
        )
        assert rc == 0
        assert "1." in stdout
        assert "2." not in stdout

    def test_index_and_search(self, tmp_doc_dir):
        # Index first
        rc, stdout, stderr = run_cli("--dir", tmp_doc_dir, "--index")
        assert rc == 0

        # Then search
        rc, stdout, stderr = run_cli(
            "--dir", tmp_doc_dir, "--search", "bread", "flour"
        )
        assert rc == 0
        assert "cooking.txt" in stdout

    def test_search_no_index_errors(self, tmp_doc_dir):
        rc, stdout, stderr = run_cli(
            "--dir", tmp_doc_dir, "--search", "hello"
        )
        assert rc == 1
        assert "Error" in stdout or "Error" in stderr


# ---------------------------------------------------------------------------
# w2v.cli module
# ---------------------------------------------------------------------------

class TestW2VCli:
    def test_no_args_shows_help(self):
        rc, stdout, stderr = run_w2v_cli()
        assert rc == 1 or "usage" in stdout.lower() or "usage" in stderr.lower()

    def test_search_subcommand(self, indexed_dir):
        rc, stdout, stderr = run_w2v_cli(
            "search", "--dir", indexed_dir, "basketball", "sports"
        )
        assert rc == 0
        assert "sports.txt" in stdout

    def test_search_no_index(self, tmp_doc_dir):
        rc, stdout, stderr = run_w2v_cli(
            "search", "--dir", tmp_doc_dir, "hello"
        )
        assert rc == 1

    def test_index_subcommand(self, tmp_doc_dir):
        rc, stdout, stderr = run_w2v_cli(
            "index", "--dir", tmp_doc_dir, "--epochs", "1", "--dim", "16"
        )
        assert rc == 0
        index_path = os.path.join(tmp_doc_dir, ".w2v_index")
        assert os.path.isdir(index_path)
