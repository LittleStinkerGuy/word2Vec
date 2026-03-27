"""Tests for the progress module."""

import sys
from io import StringIO

from w2v.progress import ProgressBar, make_train_progress, make_index_progress


class TestProgressBar:
    def test_update_writes_to_stderr(self, capsys):
        bar = ProgressBar(total=100)
        bar.update(50)
        captured = capsys.readouterr()
        assert "50%" in captured.err

    def test_update_zero(self, capsys):
        bar = ProgressBar(total=100)
        bar.update(0)
        captured = capsys.readouterr()
        assert "0%" in captured.err

    def test_update_full(self, capsys):
        bar = ProgressBar(total=100)
        bar.update(100)
        captured = capsys.readouterr()
        assert "100%" in captured.err

    def test_finish_message(self, capsys):
        bar = ProgressBar()
        bar.finish("All done!")
        captured = capsys.readouterr()
        assert "All done!" in captured.err

    def test_suffix_shown(self, capsys):
        bar = ProgressBar(total=10)
        bar.update(5, suffix="Loss: 0.5")
        captured = capsys.readouterr()
        assert "Loss: 0.5" in captured.err

    def test_zero_total_no_crash(self):
        bar = ProgressBar(total=0)
        bar.update(0)  # should not crash

    def test_prefix(self, capsys):
        bar = ProgressBar(total=100, prefix="Train ")
        bar.update(50)
        captured = capsys.readouterr()
        assert "Train" in captured.err


class TestMakeTrainProgress:
    def test_callback_updates_bar(self, capsys):
        bar = ProgressBar()
        cb = make_train_progress(bar)
        cb(1, 5, 20.0, 1.234)
        captured = capsys.readouterr()
        assert "Epoch 1/5" in captured.err
        assert "Loss: 1.2340" in captured.err


class TestMakeIndexProgress:
    def test_callback_updates_bar(self, capsys):
        bar = ProgressBar()
        cb = make_index_progress(bar)
        cb(3, 10)
        captured = capsys.readouterr()
        assert "3/10 docs" in captured.err
        assert "Indexing" in captured.err
