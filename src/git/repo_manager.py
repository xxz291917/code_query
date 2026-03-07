"""Git repository manager: clone, pull, diff tracking."""

import logging
from pathlib import Path

from git import Repo

from src.config import settings

logger = logging.getLogger(__name__)


class RepoManager:
    """Manages local clones of Git repositories."""

    def __init__(self):
        self.repos_dir = Path(settings.repos_dir)
        self.repos_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _auth_url(repo_url: str) -> str:
        """Inject git_token into HTTPS URL for private repo access."""
        token = settings.git_token
        if not token:
            return repo_url
        if repo_url.startswith("https://"):
            # https://github.com/org/repo -> https://<token>@github.com/org/repo
            return repo_url.replace("https://", f"https://{token}@", 1)
        return repo_url

    def clone_or_pull(self, repo_url: str, branch: str = "main") -> Path:
        """Clone repo if not exists, otherwise pull latest changes.

        Returns the local path to the repo.
        """
        repo_name = self._repo_name(repo_url)
        local_path = self.repos_dir / repo_name
        auth_url = self._auth_url(repo_url)

        if local_path.exists():
            logger.info(f"Pulling latest for {repo_name} ({branch})")
            repo = Repo(local_path)
            origin = repo.remotes.origin
            # Update remote URL in case token changed
            if origin.url != auth_url:
                origin.set_url(auth_url)
            origin.fetch()
            repo.git.checkout(branch)
            origin.pull(branch)
        else:
            logger.info(f"Cloning {repo_url} -> {local_path}")
            repo = Repo.clone_from(
                auth_url, local_path, branch=branch, single_branch=True
            )

        return local_path

    def get_changed_files(self, repo_url: str, since_commit: str | None) -> list[str]:
        """Get list of files changed since a given commit.

        If since_commit is None, returns all tracked files.
        """
        repo_name = self._repo_name(repo_url)
        local_path = self.repos_dir / repo_name
        repo = Repo(local_path)

        if since_commit is None:
            return self._all_tracked_files(repo)

        try:
            diff = repo.git.diff("--name-only", since_commit, "HEAD")
            return [f for f in diff.strip().split("\n") if f]
        except Exception:
            logger.warning(f"Could not diff from {since_commit}, returning all files")
            return self._all_tracked_files(repo)

    def get_head_commit(self, repo_url: str) -> str:
        repo_name = self._repo_name(repo_url)
        local_path = self.repos_dir / repo_name
        repo = Repo(local_path)
        return repo.head.commit.hexsha

    def get_file_last_commit(self, repo_url: str, file_path: str) -> dict:
        """Get last commit info for a specific file."""
        repo_name = self._repo_name(repo_url)
        local_path = self.repos_dir / repo_name
        repo = Repo(local_path)

        try:
            commits = list(repo.iter_commits(paths=file_path, max_count=1))
            if commits:
                c = commits[0]
                return {
                    "commit_hash": c.hexsha[:8],
                    "commit_msg": c.message.strip().split("\n")[0],
                    "author": str(c.author),
                    "timestamp": c.committed_datetime.isoformat(),
                }
        except Exception:
            pass
        return {}

    def list_source_files(self, repo_url: str, extensions: set[str] | None = None) -> list[str]:
        """List all source files in the repo, filtered by extension."""
        if extensions is None:
            extensions = {".py", ".go", ".java", ".js", ".ts", ".tsx", ".jsx", ".php"}
        repo_name = self._repo_name(repo_url)
        local_path = self.repos_dir / repo_name
        repo = Repo(local_path)

        files = []
        for item in repo.tree().traverse():
            if item.type == "blob":
                p = Path(item.path)
                if p.suffix in extensions and not self._should_skip(item.path):
                    files.append(item.path)
        return files

    @staticmethod
    def _repo_name(repo_url: str) -> str:
        name = repo_url.rstrip("/").split("/")[-1]
        if name.endswith(".git"):
            name = name[:-4]
        return name

    @staticmethod
    def _all_tracked_files(repo: Repo) -> list[str]:
        return [item.path for item in repo.tree().traverse() if item.type == "blob"]

    @staticmethod
    def _should_skip(path: str) -> bool:
        skip_dirs = {
            "node_modules", "vendor", ".git", "__pycache__",
            "dist", "build", ".venv", "venv",
        }
        parts = Path(path).parts
        return any(p in skip_dirs for p in parts)
