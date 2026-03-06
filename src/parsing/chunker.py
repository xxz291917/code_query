"""Code chunker: splits large functions, assembles chunk records with metadata."""

import logging

from src.config import settings
from src.parsing.ast_parser import CodeChunk

logger = logging.getLogger(__name__)


def chunk_code(
    chunks: list[CodeChunk],
    repo: str,
    commit_info_fn=None,
) -> list[dict]:
    """Convert AST-parsed code chunks into indexable records.

    Applies splitting rules for large functions per the design doc:
    - < max_function_lines: single chunk
    - max_function_lines ~ large_function_lines: split into two with signature anchor
    - > large_function_lines: signature+docstring chunk, body split by logical blocks

    Args:
        chunks: Parsed code chunks from ASTParser.
        repo: Repository name.
        commit_info_fn: Optional callable(file_path) -> dict with commit metadata.

    Returns:
        List of dicts ready for embedding and indexing.
    """
    max_lines = settings.max_function_lines
    large_lines = settings.large_function_lines
    records = []

    for chunk in chunks:
        line_count = chunk.end_line - chunk.start_line + 1
        base_id = f"{repo}:{chunk.file_path}:{chunk.symbol_name}"

        commit_meta = {}
        if commit_info_fn:
            commit_meta = commit_info_fn(chunk.file_path)

        base_metadata = {
            "repo": repo,
            "file_path": chunk.file_path,
            "language": chunk.language,
            "chunk_type": chunk.chunk_type,
            "symbol_name": chunk.symbol_name,
            "signature": chunk.signature,
            "start_line": chunk.start_line,
            "end_line": chunk.end_line,
            "imports": chunk.imports,
            **commit_meta,
        }

        if chunk.chunk_type in ("import", "class"):
            records.append({
                "chunk_id": f"{base_id}#0",
                "text": chunk.body,
                "metadata": base_metadata,
            })
        elif line_count <= max_lines:
            records.append({
                "chunk_id": f"{base_id}#0",
                "text": chunk.body,
                "metadata": base_metadata,
            })
        elif line_count <= large_lines:
            parts = _split_in_two(chunk)
            for i, part in enumerate(parts):
                records.append({
                    "chunk_id": f"{base_id}#{i}",
                    "text": f"{chunk.signature}\n\n{part}",
                    "metadata": {**base_metadata, "part": i, "total_parts": len(parts)},
                })
        else:
            # Large function: signature+docstring as one chunk, body split
            sig_text = chunk.signature
            docstring = _extract_docstring(chunk.body, chunk.language)
            if docstring:
                sig_text += f"\n{docstring}"
            records.append({
                "chunk_id": f"{base_id}#sig",
                "text": sig_text,
                "metadata": {**base_metadata, "part": "signature"},
            })
            body_parts = _split_body(chunk.body, chunk.signature, max_lines)
            for i, part in enumerate(body_parts):
                records.append({
                    "chunk_id": f"{base_id}#body{i}",
                    "text": f"{chunk.signature}\n\n{part}",
                    "metadata": {**base_metadata, "part": f"body_{i}", "total_parts": len(body_parts)},
                })

    logger.info(f"Chunked {len(chunks)} AST nodes into {len(records)} records for {repo}")
    return records


def _split_in_two(chunk: CodeChunk) -> list[str]:
    lines = chunk.body.split("\n")
    mid = len(lines) // 2
    return ["\n".join(lines[:mid]), "\n".join(lines[mid:])]


def _extract_docstring(body: str, language: str) -> str:
    """Extract docstring/comment block from the top of a function body."""
    lines = body.split("\n")
    if language == "py":
        in_docstring = False
        doc_lines = []
        for line in lines[1:]:  # skip signature line
            stripped = line.strip()
            if not in_docstring and stripped.startswith('"""'):
                in_docstring = True
                doc_lines.append(line)
                if stripped.endswith('"""') and len(stripped) > 3:
                    break
            elif in_docstring:
                doc_lines.append(line)
                if stripped.endswith('"""'):
                    break
        return "\n".join(doc_lines) if doc_lines else ""
    else:
        # For C-style languages, extract leading /* */ or // comments
        doc_lines = []
        for line in lines[1:]:
            stripped = line.strip()
            if stripped.startswith("//") or stripped.startswith("/*") or stripped.startswith("*"):
                doc_lines.append(line)
                if stripped.endswith("*/"):
                    break
            elif doc_lines:
                break
            else:
                break
        return "\n".join(doc_lines) if doc_lines else ""


def _split_body(body: str, signature: str, max_chunk_lines: int) -> list[str]:
    """Split function body into chunks of roughly max_chunk_lines."""
    # Remove signature from body
    lines = body.split("\n")
    sig_lines = signature.count("\n") + 1
    body_lines = lines[sig_lines:]

    parts = []
    current = []
    for line in body_lines:
        current.append(line)
        if len(current) >= max_chunk_lines:
            parts.append("\n".join(current))
            current = []
    if current:
        parts.append("\n".join(current))
    return parts if parts else ["\n".join(body_lines)]
