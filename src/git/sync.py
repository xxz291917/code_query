"""Sync pipeline: clone/pull repos -> AST parse -> embed -> upsert to Qdrant."""

import json
import logging
from pathlib import Path

from src.config import settings
from src.git.repo_manager import RepoManager
from src.indexing.embedder import Embedder
from src.indexing.qdrant_store import QdrantStore
from src.parsing.ast_parser import ASTParser
from src.parsing.chunker import chunk_code

logger = logging.getLogger(__name__)


class SyncState:
    """Tracks sync state per repo (last commit hash)."""

    def __init__(self):
        self.state_file = Path(settings.sync_state_file)
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self._state = self._load()

    def _load(self) -> dict:
        if self.state_file.exists():
            return json.loads(self.state_file.read_text())
        return {}

    def _save(self) -> None:
        self.state_file.write_text(json.dumps(self._state, indent=2))

    def get_last_commit(self, repo_name: str) -> str | None:
        return self._state.get(repo_name, {}).get("last_commit")

    def set_last_commit(self, repo_name: str, commit: str) -> None:
        if repo_name not in self._state:
            self._state[repo_name] = {}
        self._state[repo_name]["last_commit"] = commit
        self._save()


class CodeSyncer:
    def __init__(self):
        self.repo_manager = RepoManager()
        self.parser = ASTParser()
        self.embedder = Embedder()
        self.store = QdrantStore()
        self.sync_state = SyncState()
        self.store.ensure_collection()

    def sync_repo(self, repo_url: str, branch: str = "main", full: bool = False) -> int:
        """Sync a single repo. Returns number of chunks indexed.

        Args:
            repo_url: Git clone URL.
            branch: Branch to sync.
            full: If True, re-index all files. Otherwise, only changed files.
        """
        repo_name = RepoManager._repo_name(repo_url)
        logger.info(f"Syncing {repo_name} ({branch}), full={full}")

        # 1. Clone or pull
        local_path = self.repo_manager.clone_or_pull(repo_url, branch)

        # 2. Determine files to process
        last_commit = None if full else self.sync_state.get_last_commit(repo_name)
        if last_commit:
            changed_files = self.repo_manager.get_changed_files(repo_url, last_commit)
            # Filter to source files only
            source_exts = {".py", ".go", ".java", ".js", ".ts", ".tsx", ".jsx"}
            files = [
                f for f in changed_files
                if Path(f).suffix in source_exts and not RepoManager._should_skip(f)
            ]
            logger.info(f"Incremental sync: {len(files)} changed source files")
        else:
            files = self.repo_manager.list_source_files(repo_url)
            logger.info(f"Full sync: {len(files)} source files")

        if not files:
            logger.info("No files to process")
            self.sync_state.set_last_commit(
                repo_name, self.repo_manager.get_head_commit(repo_url)
            )
            return 0

        # 3. Parse and chunk
        all_records = []
        for file_path in files:
            abs_path = local_path / file_path
            if not abs_path.exists():
                # File was deleted
                self.store.delete_by_repo_file(repo_name, file_path)
                continue

            source = abs_path.read_text(encoding="utf-8", errors="replace")
            ast_chunks = self.parser.parse_file(file_path, source)

            def commit_info_fn(fp):
                return self.repo_manager.get_file_last_commit(repo_url, fp)

            records = chunk_code(ast_chunks, repo=repo_name, commit_info_fn=commit_info_fn)

            # Delete old chunks for this file before re-inserting
            self.store.delete_by_repo_file(repo_name, file_path)

            all_records.extend(records)

        if not all_records:
            self.sync_state.set_last_commit(
                repo_name, self.repo_manager.get_head_commit(repo_url)
            )
            return 0

        # 4. Embed and upsert in batches
        texts = [r["text"] for r in all_records]
        total_upserted = 0
        for dense_vecs, sparse_vecs in self.embedder.embed_batch(texts, batch_size=32):
            batch_size = len(dense_vecs)
            batch_records = all_records[total_upserted : total_upserted + batch_size]
            self.store.upsert_chunks(batch_records, dense_vecs, sparse_vecs)
            total_upserted += batch_size

        # 5. Update sync state
        self.sync_state.set_last_commit(
            repo_name, self.repo_manager.get_head_commit(repo_url)
        )

        logger.info(f"Synced {repo_name}: {total_upserted} chunks indexed")
        return total_upserted
