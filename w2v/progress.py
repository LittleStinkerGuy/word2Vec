import sys


class ProgressBar:
    """Simple inline progress bar for CLI output."""

    def __init__(self, total=100, prefix="", width=40):
        self.total = total
        self.prefix = prefix
        self.width = width

    def update(self, current, suffix=""):
        if self.total <= 0:
            return
        pct = current / self.total
        filled = int(self.width * pct)
        bar = "█" * filled + "░" * (self.width - filled)
        line = f"\r  {self.prefix}[{bar}] {pct * 100:.0f}%"
        if suffix:
            line += f" | {suffix}"
        sys.stderr.write(line)
        sys.stderr.flush()

    def finish(self, message="Done"):
        sys.stderr.write(f"\r  {message}{' ' * (self.width + 20)}\n")
        sys.stderr.flush()


def make_train_progress(bar):
    """Create an on_train_progress callback wired to a ProgressBar."""
    def on_train_progress(epoch, epochs, pct, loss):
        bar.total = 100
        bar.prefix = f"Epoch {epoch}/{epochs} "
        bar.update(pct, suffix=f"Loss: {loss:.4f}")
        if pct >= (epoch / epochs) * 100 - 0.1:
            pass  # epoch boundary handled by bar
    return on_train_progress


def make_index_progress(bar):
    """Create an on_progress callback for index_documents."""
    def on_progress(current, total):
        bar.total = total
        bar.prefix = "Indexing "
        bar.update(current, suffix=f"{current}/{total} docs")
    return on_progress
