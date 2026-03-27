#!/usr/bin/env python3
"""Word2Vec search engine with terminal GUI."""

import argparse
import os
import sys

DEFAULT_MODEL_PATH = os.path.expanduser("~/.w2v_models/default")


def main():
    parser = argparse.ArgumentParser(
        description="Word2Vec-powered document search engine"
    )
    parser.add_argument("--dir", default=".", help="Directory with .txt files (default: current)")
    parser.add_argument("--cli", action="store_true", help="Use CLI mode instead of TUI")
    parser.add_argument("--model-path", default=None,
                        help="Path to pretrained model directory")

    # CLI-only options
    parser.add_argument("--train", action="store_true",
                        help="(CLI) Train embeddings on --corpus dir")
    parser.add_argument("--corpus", default=None,
                        help="(CLI) Corpus directory for training")
    parser.add_argument("--index", action="store_true", help="(CLI) Index documents and exit")
    parser.add_argument("--search", nargs="+", help="(CLI) Search query and exit")
    parser.add_argument("--top", type=int, default=5, help="(CLI) Number of results")

    # Training hyperparameters
    parser.add_argument("--embed-dim", type=int, default=100, help="Embedding dimensions")
    parser.add_argument("--window", type=int, default=5, help="Context window size")
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs")
    parser.add_argument("--min-count", type=int, default=1, help="Min word frequency")
    parser.add_argument("--neg-samples", type=int, default=5, help="Negative samples")

    args = parser.parse_args()

    # CLI mode
    if args.cli or args.train or args.index or args.search:
        if args.train:
            from w2v.indexer import train_embeddings
            from w2v.progress import ProgressBar, make_train_progress

            corpus = args.corpus or args.dir
            model_path = args.model_path or DEFAULT_MODEL_PATH

            bar = ProgressBar()
            result = train_embeddings(
                corpus_dir=corpus,
                model_path=model_path,
                embed_dim=args.embed_dim,
                window=args.window,
                epochs=args.epochs,
                min_count=args.min_count,
                neg_samples=args.neg_samples,
                on_train_progress=make_train_progress(bar),
            )
            if result:
                bar.finish(f"Training complete! Model saved to {model_path}")

        elif args.index:
            model_path = args.model_path
            if model_path:
                from w2v.indexer import index_documents
                from w2v.progress import ProgressBar, make_index_progress

                bar = ProgressBar()
                result = index_documents(
                    doc_dir=args.dir,
                    model_path=model_path,
                    on_progress=make_index_progress(bar),
                )
                if result:
                    bar.finish(f"Indexing complete! {result['n_documents']} docs indexed")
            else:
                from w2v.indexer import build_index
                from w2v.progress import ProgressBar, make_train_progress

                bar = ProgressBar()
                result = build_index(
                    directory=args.dir,
                    embed_dim=args.embed_dim,
                    window=args.window,
                    epochs=args.epochs,
                    min_count=args.min_count,
                    neg_samples=args.neg_samples,
                    on_train_progress=make_train_progress(bar),
                )
                if result:
                    bar.finish("Indexing complete!")

        elif args.search:
            from w2v.searcher import Searcher
            query = " ".join(args.search)
            try:
                searcher = Searcher(args.dir, model_path=args.model_path)
            except FileNotFoundError as e:
                print(f"Error: {e}")
                sys.exit(1)
            results = searcher.search(query, top_k=args.top)
            if not results:
                print(f'No results for "{query}"')
                sys.exit(0)
            print(f'\nResults for "{query}":\n')
            for rank, (score, name) in enumerate(results, 1):
                print(f"  {rank}. [{score:.4f}] {name}")
            print()
        return

    # TUI mode (default)
    from w2v.tui import run_tui
    run_tui(args.dir, model_path=args.model_path)


if __name__ == "__main__":
    main()
