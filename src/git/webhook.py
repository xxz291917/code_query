"""Webhook handler for GitHub/GitLab push events."""

import hashlib
import hmac
import logging

from fastapi import APIRouter, Header, HTTPException, Request

from src.config import settings

logger = logging.getLogger(__name__)
router = APIRouter()

# Will be set by the app on startup
_sync_callback = None


def set_sync_callback(callback):
    global _sync_callback
    _sync_callback = callback


@router.post("/webhook/github")
async def github_webhook(
    request: Request,
    x_hub_signature_256: str | None = Header(None),
):
    """Handle GitHub push webhook."""
    body = await request.body()

    if settings.webhook_secret:
        if not x_hub_signature_256:
            raise HTTPException(status_code=401, detail="Missing signature")
        expected = "sha256=" + hmac.new(
            settings.webhook_secret.encode(), body, hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(expected, x_hub_signature_256):
            raise HTTPException(status_code=401, detail="Invalid signature")

    payload = await request.json()
    repo_url = payload.get("repository", {}).get("clone_url", "")
    ref = payload.get("ref", "")
    branch = ref.split("/")[-1] if ref else "main"

    logger.info(f"Received push event for {repo_url} ({branch})")

    if _sync_callback:
        _sync_callback(repo_url=repo_url, branch=branch)

    return {"status": "accepted", "repo": repo_url, "branch": branch}
