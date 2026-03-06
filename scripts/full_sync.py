"""Full sync script: index one or more repos into Qdrant.

Usage:
    python scripts/full_sync.py --repos https://github.com/org/repo1 https://github.com/org/repo2
    python scripts/full_sync.py --repos-file repos.txt
    python scripts/full_sync.py --repos https://github.com/org/repo1 --full
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.git.sync import CodeSyncer


def main():
    parser = argparse.ArgumentParser(description="Sync Git repos into code RAG")
    parser.add_argument("--repos", nargs="+", help="Repo URLs to sync")
    parser.add_argument("--repos-file", help="File with one repo URL per line")
    parser.add_argument("--branch", default="main", help="Branch to sync (default: main)")
    parser.add_argument("--full", action="store_true", help="Force full re-index")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    repos = []
    if args.repos:
        repos = args.repos
    elif args.repos_file:
        repos = [
            line.strip()
            for line in Path(args.repos_file).read_text().splitlines()
            if line.strip() and not line.startswith("#")
        ]
    else:
        parser.error("Provide --repos or --repos-file")

    syncer = CodeSyncer()
    total = 0
    for repo_url in repos:
        count = syncer.sync_repo(repo_url, branch=args.branch, full=args.full)
        total += count
        logging.info(f"  {repo_url}: {count} chunks")

    logging.info(f"Done. Total chunks indexed: {total}")


if __name__ == "__main__":
    main()
