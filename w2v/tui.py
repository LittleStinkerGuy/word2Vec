import curses
import os
import threading
import textwrap

from .indexer import build_index, index_documents, scan_documents, INDEX_DIR
from .searcher import Searcher


class SearchTUI:
    def __init__(self, directory, model_path=None):
        self.directory = os.path.abspath(directory)
        self.model_path = model_path
        self.query = ""
        self.cursor_pos = 0
        self.results = []
        self.selected = 0
        self.searcher = None
        self.status_lines = []
        self.mode = "search"  # "search" or "indexing"
        self.train_status = ""
        self.preview_scroll = 0
        self.doc_cache = {}

        # Try to load existing index
        try:
            self.searcher = Searcher(self.directory, model_path=self.model_path)
            self.status_lines = ["Index loaded. Type to search."]
        except FileNotFoundError:
            if self.model_path:
                self.status_lines = ["No index found. Press [i] to index using pretrained model."]
            else:
                self.status_lines = ["No index found. Press [i] to index documents."]

    def run(self):
        curses.wrapper(self._main)

    def _main(self, stdscr):
        self.stdscr = stdscr
        curses.curs_set(1)
        curses.use_default_colors()

        # Init color pairs
        curses.init_pair(1, curses.COLOR_BLACK, curses.COLOR_CYAN)    # title bar
        curses.init_pair(2, curses.COLOR_BLACK, curses.COLOR_WHITE)   # status bar
        curses.init_pair(3, curses.COLOR_CYAN, -1)                    # score
        curses.init_pair(4, curses.COLOR_BLACK, curses.COLOR_YELLOW)  # selected result
        curses.init_pair(5, curses.COLOR_GREEN, -1)                   # label
        curses.init_pair(6, curses.COLOR_YELLOW, -1)                  # dim text
        curses.init_pair(7, curses.COLOR_BLACK, curses.COLOR_GREEN)   # indexing bar

        stdscr.timeout(100)  # 100ms for non-blocking input during indexing
        self._draw()

        while True:
            try:
                ch = stdscr.getch()
            except curses.error:
                continue

            if ch == -1:
                if self.mode == "indexing":
                    self._draw()
                continue

            if self.mode == "indexing":
                # Only allow quit during indexing
                if ch == ord('q'):
                    break
                self._draw()
                continue

            # Normal mode key handling
            if ch == 27:  # ESC
                break
            elif ch == ord('\t') or ch == curses.KEY_BTAB:
                # Tab does nothing now - reserved
                pass
            elif ch == ord('i') and not self.query:
                self._start_indexing()
            elif ch == curses.KEY_UP:
                if self.selected > 0:
                    self.selected -= 1
                    self.preview_scroll = 0
            elif ch == curses.KEY_DOWN:
                if self.selected < len(self.results) - 1:
                    self.selected += 1
                    self.preview_scroll = 0
            elif ch == curses.KEY_PPAGE:  # Page up for preview scroll
                self.preview_scroll = max(0, self.preview_scroll - 3)
            elif ch == curses.KEY_NPAGE:  # Page down for preview scroll
                self.preview_scroll += 3
            elif ch in (curses.KEY_BACKSPACE, 127, 8):
                if self.cursor_pos > 0:
                    self.query = self.query[:self.cursor_pos - 1] + self.query[self.cursor_pos:]
                    self.cursor_pos -= 1
                    self._do_search()
            elif ch == curses.KEY_DC:  # Delete key
                if self.cursor_pos < len(self.query):
                    self.query = self.query[:self.cursor_pos] + self.query[self.cursor_pos + 1:]
                    self._do_search()
            elif ch == curses.KEY_LEFT:
                if self.cursor_pos > 0:
                    self.cursor_pos -= 1
            elif ch == curses.KEY_RIGHT:
                if self.cursor_pos < len(self.query):
                    self.cursor_pos += 1
            elif ch == curses.KEY_HOME or ch == 1:  # Ctrl+A
                self.cursor_pos = 0
            elif ch == curses.KEY_END or ch == 5:  # Ctrl+E
                self.cursor_pos = len(self.query)
            elif ch == 21:  # Ctrl+U clear line
                self.query = ""
                self.cursor_pos = 0
                self.results = []
                self.selected = 0
            elif ch == 10 or ch == 13:  # Enter
                self._do_search()
            elif ch == curses.KEY_RESIZE:
                pass
            elif 32 <= ch <= 126:
                self.query = self.query[:self.cursor_pos] + chr(ch) + self.query[self.cursor_pos:]
                self.cursor_pos += 1
                self._do_search()

            self._draw()

    def _do_search(self):
        if not self.searcher or not self.query.strip():
            self.results = []
            self.selected = 0
            return
        self.results = self.searcher.search(self.query.strip(), top_k=10)
        self.selected = 0
        self.preview_scroll = 0

    def _start_indexing(self):
        self.mode = "indexing"
        self.status_lines = ["Starting indexing..."]
        self.train_status = ""
        self._draw()

        def run_index():
            def on_status(msg):
                self.status_lines.append(msg)
                if len(self.status_lines) > 6:
                    self.status_lines = self.status_lines[-6:]

            def on_train(epoch, epochs, pct, loss):
                self.train_status = f"Epoch {epoch}/{epochs} | {pct:.0f}% | Loss: {loss:.4f}"

            def on_progress(current, total):
                self.train_status = f"Vectorizing {current}/{total} documents"

            if self.model_path:
                # Use pretrained model — just index documents
                index_documents(
                    self.directory,
                    model_path=self.model_path,
                    on_status=on_status,
                    on_progress=on_progress,
                )
            else:
                # Legacy: train + index in one step
                build_index(
                    self.directory,
                    on_status=on_status,
                    on_train_progress=on_train,
                )

            # Reload searcher
            try:
                self.searcher = Searcher(self.directory, model_path=self.model_path)
                self.status_lines.append("Ready to search!")
            except FileNotFoundError:
                self.status_lines.append("Error loading index.")

            self.mode = "search"
            self.train_status = ""

        t = threading.Thread(target=run_index, daemon=True)
        t.start()

    def _get_preview(self, filename):
        if filename in self.doc_cache:
            return self.doc_cache[filename]
        fpath = os.path.join(self.directory, filename)
        try:
            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
            self.doc_cache[filename] = text
            return text
        except Exception:
            return "(unable to read file)"

    def _draw(self):
        try:
            self.stdscr.erase()
            h, w = self.stdscr.getmaxyx()
            if h < 10 or w < 40:
                self.stdscr.addstr(0, 0, "Terminal too small")
                self.stdscr.refresh()
                return

            # ── Title bar ──
            title = " W2V Search Engine "
            title_bar = title.center(w)
            self.stdscr.attron(curses.color_pair(1) | curses.A_BOLD)
            self.stdscr.addnstr(0, 0, title_bar, w)
            self.stdscr.attroff(curses.color_pair(1) | curses.A_BOLD)

            # ── Directory info ──
            dir_display = self.directory
            if len(dir_display) > w - 8:
                dir_display = "..." + dir_display[-(w - 11):]
            self.stdscr.attron(curses.color_pair(6))
            self.stdscr.addnstr(1, 1, f"Dir: {dir_display}", w - 2)
            self.stdscr.attroff(curses.color_pair(6))

            # ── Search bar ──
            row = 3
            self.stdscr.attron(curses.color_pair(5) | curses.A_BOLD)
            self.stdscr.addstr(row, 1, "Search:")
            self.stdscr.attroff(curses.color_pair(5) | curses.A_BOLD)

            search_x = 9
            search_w = w - search_x - 2
            # Draw search box underline
            self.stdscr.addstr(row, search_x, self.query[:search_w])
            self.stdscr.addstr(row + 1, search_x, "─" * search_w, curses.color_pair(6))

            # ── Divider ──
            row = 5

            if self.mode == "indexing":
                self._draw_indexing(row, h, w)
            else:
                self._draw_results(row, h, w)

            # ── Bottom status bar ──
            if self.mode == "indexing":
                bar = " Indexing... Press [q] to quit "
            else:
                bar = " [i] Index  [↑↓] Navigate  [PgUp/Dn] Scroll  [Esc] Quit "
            bar = bar[:w]
            bar = bar.ljust(w)
            self.stdscr.attron(curses.color_pair(2))
            try:
                self.stdscr.addnstr(h - 1, 0, bar, w)
            except curses.error:
                pass
            self.stdscr.attroff(curses.color_pair(2))

            # Position cursor in search box
            if self.mode == "search":
                cursor_screen_x = 9 + min(self.cursor_pos, search_w - 1)
                try:
                    self.stdscr.move(3, cursor_screen_x)
                except curses.error:
                    pass

            self.stdscr.refresh()
        except curses.error:
            pass

    def _draw_indexing(self, start_row, h, w):
        row = start_row

        # Section header
        self.stdscr.attron(curses.color_pair(5) | curses.A_BOLD)
        self.stdscr.addnstr(row, 1, "Indexing Progress", w - 2)
        self.stdscr.attroff(curses.color_pair(5) | curses.A_BOLD)
        row += 1
        self.stdscr.addnstr(row, 1, "─" * (w - 2), w - 2, curses.color_pair(6))
        row += 1

        # Status lines
        for line in self.status_lines:
            if row >= h - 2:
                break
            self.stdscr.addnstr(row, 2, line[:w - 4], w - 4)
            row += 1

        # Training progress bar
        if self.train_status:
            row += 1
            if row < h - 2:
                self.stdscr.attron(curses.color_pair(7) | curses.A_BOLD)
                self.stdscr.addnstr(row, 2, f" {self.train_status} ", w - 4)
                self.stdscr.attroff(curses.color_pair(7) | curses.A_BOLD)

    def _draw_results(self, start_row, h, w):
        row = start_row

        # Results section header
        if self.results:
            n = len(self.results)
            header = f"Results ({n})"
        elif self.query.strip() and self.searcher:
            header = "No results"
        elif not self.searcher:
            header = "No index loaded"
        else:
            header = "Results"

        self.stdscr.attron(curses.color_pair(5) | curses.A_BOLD)
        self.stdscr.addnstr(row, 1, header, w - 2)
        self.stdscr.attroff(curses.color_pair(5) | curses.A_BOLD)
        row += 1
        self.stdscr.addnstr(row, 1, "─" * (w - 2), w - 2, curses.color_pair(6))
        row += 1

        # Calculate layout: results get up to half, preview gets the rest
        available = h - row - 3  # leave room for preview header + status bar
        results_height = min(len(self.results), max(3, available // 3))
        preview_start = row + results_height + 1

        # Draw results
        for i, (score, name) in enumerate(self.results):
            if row >= preview_start:
                break
            is_selected = (i == self.selected)

            score_str = f" {score:+.4f} "
            rank_str = f" {i + 1}."
            name_str = f" {name}"

            if is_selected:
                line = f"{rank_str}{score_str}{name_str}"
                line = line.ljust(w - 2)
                self.stdscr.attron(curses.color_pair(4) | curses.A_BOLD)
                self.stdscr.addnstr(row, 1, line, w - 2)
                self.stdscr.attroff(curses.color_pair(4) | curses.A_BOLD)
            else:
                self.stdscr.addstr(row, 1, rank_str)
                self.stdscr.attron(curses.color_pair(3))
                self.stdscr.addstr(row, 1 + len(rank_str), score_str)
                self.stdscr.attroff(curses.color_pair(3))
                remaining = w - 2 - len(rank_str) - len(score_str)
                if remaining > 0:
                    self.stdscr.addnstr(row, 1 + len(rank_str) + len(score_str),
                                        name_str, remaining)
            row += 1

        if not self.results:
            # Show status lines when no results
            for line in self.status_lines[-3:]:
                if row >= h - 2:
                    break
                self.stdscr.attron(curses.color_pair(6))
                self.stdscr.addnstr(row, 2, line[:w - 4], w - 4)
                self.stdscr.attroff(curses.color_pair(6))
                row += 1

        # ── Preview section ──
        preview_row = max(row + 1, preview_start)
        if preview_row >= h - 2:
            return

        self.stdscr.attron(curses.color_pair(5) | curses.A_BOLD)
        if self.results and self.selected < len(self.results):
            fname = self.results[self.selected][1]
            self.stdscr.addnstr(preview_row, 1, f"Preview: {fname}", w - 2)
        else:
            self.stdscr.addnstr(preview_row, 1, "Preview", w - 2)
        self.stdscr.attroff(curses.color_pair(5) | curses.A_BOLD)
        preview_row += 1
        self.stdscr.addnstr(preview_row, 1, "─" * (w - 2), w - 2, curses.color_pair(6))
        preview_row += 1

        if self.results and self.selected < len(self.results):
            fname = self.results[self.selected][1]
            text = self._get_preview(fname)
            preview_lines = []
            for paragraph in text.split('\n'):
                wrapped = textwrap.wrap(paragraph, width=w - 4) or [""]
                preview_lines.extend(wrapped)

            # Apply scroll
            visible_lines = preview_lines[self.preview_scroll:]
            for line in visible_lines:
                if preview_row >= h - 1:
                    break
                self.stdscr.addnstr(preview_row, 2, line, w - 4)
                preview_row += 1


def run_tui(directory=".", model_path=None):
    tui = SearchTUI(directory, model_path=model_path)
    tui.run()
