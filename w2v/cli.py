import argparse
import os
import sys

from .indexer import build_index, train_embeddings, index_documents
from .searcher import Searcher
from .progress import ProgressBar, make_train_progress, make_index_progress

DEFAULT_MODEL_PATH = os.path.expanduser("~/.w2v_models/default")


def main():
    parser = argparse.ArgumentParser(
        description="Word2Vec-powered document search engine"
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Train command
    train_parser = subparsers.add_parser("train", help="Train embeddings on a corpus")
    train_parser.add_argument("--corpus", required=True, help="Directory with .txt files for training")
    train_parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH,
                              help=f"Where to save the model (default: {DEFAULT_MODEL_PATH})")
    train_parser.add_argument("--dim", type=int, default=100, help="Embedding dimensions (default: 100)")
    train_parser.add_argument("--window", type=int, default=5, help="Context window size (default: 5)")
    train_parser.add_argument("--epochs", type=int, default=5, help="Training epochs (default: 5)")
    train_parser.add_argument("--min-count", type=int, default=1, help="Min word frequency (default: 1)")
    train_parser.add_argument("--neg-samples", type=int, default=5, help="Negative samples (default: 5)")
    train_parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")

    # Index command
    idx_parser = subparsers.add_parser("index", help="Index documents in a directory")
    idx_parser.add_argument("--dir", default=".", help="Directory with .txt files (default: current)")
    idx_parser.add_argument("--model-path", default=None,
                            help="Pretrained model to use (omit to train on the same directory)")
    idx_parser.add_argument("--dim", type=int, default=100, help="Embedding dimensions (default: 100)")
    idx_parser.add_argument("--window", type=int, default=5, help="Context window size (default: 5)")
    idx_parser.add_argument("--epochs", type=int, default=5, help="Training epochs (default: 5)")
    idx_parser.add_argument("--min-count", type=int, default=1, help="Min word frequency (default: 1)")
    idx_parser.add_argument("--neg-samples", type=int, default=5, help="Negative samples (default: 5)")
    idx_parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")

    # Search command
    search_parser = subparsers.add_parser("search", help="Search indexed documents")
    search_parser.add_argument("query", nargs="+", help="Search query")
    search_parser.add_argument("--dir", default=".", help="Directory with index (default: current)")
    search_parser.add_argument("--model-path", default=None, help="Override model path for search")
    search_parser.add_argument("--top", type=int, default=5, help="Number of results (default: 5)")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    if args.command == "train":
        bar = ProgressBar()
        result = train_embeddings(
            corpus_dir=args.corpus,
            model_path=args.model_path,
            embed_dim=args.dim,
            window=args.window,
            epochs=args.epochs,
            min_count=args.min_count,
            neg_samples=args.neg_samples,
            seed=args.seed,
            on_train_progress=make_train_progress(bar),
        )
        if result:
            bar.finish(f"Training complete! Model saved to {args.model_path}")

    elif args.command == "index":
        if args.model_path:
            # Use pretrained model
            bar = ProgressBar()
            result = index_documents(
                doc_dir=args.dir,
                model_path=args.model_path,
                on_progress=make_index_progress(bar),
            )
            if result:
                bar.finish(f"Indexing complete! {result['n_documents']} docs indexed")
        else:
            # Legacy: train + index in one step
            bar = ProgressBar()
            build_index(
                directory=args.dir,
                embed_dim=args.dim,
                window=args.window,
                epochs=args.epochs,
                min_count=args.min_count,
                neg_samples=args.neg_samples,
                seed=args.seed,
                on_train_progress=make_train_progress(bar),
            )
            bar.finish("Indexing complete!")

    elif args.command == "search":
        query = " ".join(args.query)
        try:
            searcher = Searcher(args.dir, model_path=args.model_path)
        except FileNotFoundError as e:
            print(f"Error: {e}")
            sys.exit(1)

        results = searcher.search(query, top_k=args.top)

        if not results:
            print(f'No results for "{query}" — none of the query words are in the vocabulary.')
            sys.exit(0)

        print(f'\nResults for "{query}":\n')
        for rank, (score, name) in enumerate(results, 1):
            print(f"  {rank}. [{score:.4f}] {name}")
        print()
