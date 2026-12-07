"""Document loader and sliding-window text chunker."""

from __future__ import annotations

import glob
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    doc_id: str
    source: str
    content: str
    index: int


def chunk_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into overlapping chunks, preferring natural whitespace boundaries."""
    if size <= 0:
        raise ValueError(f"size must be > 0, got {size}")
    if not 0 <= overlap < size:
        raise ValueError(f"overlap must satisfy 0 <= overlap < size, got {overlap}")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    length = len(cleaned)
    while start < length:
        end = min(start + size, length)
        if end < length:
            # Prefer breaking on paragraph or whitespace in the second half of the window
            min_break = start + max(size // 2, 1)
            cut = cleaned.rfind("\n\n", min_break, end)
            if cut == -1:
                cut = cleaned.rfind("\n", min_break, end)
            if cut == -1:
                cut = cleaned.rfind(" ", min_break, end)
            if cut > start:
                end = cut

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break
        next_start = max(end - overlap, start + 1)
        start = next_start
    return chunks


def load_and_chunk(
    pattern: str,
    *,
    size: int = 500,
    overlap: int = 50,
    base_dir: Path | None = None,
    allow_outside_root: bool = False,
    max_file_bytes: int = 10 * 1024 * 1024,
) -> tuple[int, list[TextChunk]]:
    """Load UTF-8 files matching a glob pattern and split them into deterministic chunks.

    Unless `allow_outside_root` is set, every file must resolve (symlinks included) inside
    `base_dir` (default: the working directory).
    """
    root = (base_dir or Path.cwd()).resolve()
    search_pattern = pattern if Path(pattern).is_absolute() else str(root / pattern)
    # Reject absolute / `..` escapes before globbing, so e.g. '/**/*' never walks the filesystem.
    if not allow_outside_root and not Path(os.path.normpath(search_pattern)).is_relative_to(root):
        raise ValueError(f"Path {pattern!r} is outside the allowed root directory")
    matched = sorted(p for p in glob.glob(search_pattern, recursive=True) if Path(p).is_file())
    if not matched:
        raise FileNotFoundError(f"No files matched pattern: {pattern!r}")

    chunks: list[TextChunk] = []
    for raw_path in matched:
        path = Path(raw_path).resolve()
        if not allow_outside_root and not path.is_relative_to(root):
            raise ValueError(f"Path {pattern!r} resolves outside the allowed root directory")
        if path.stat().st_size > max_file_bytes:
            raise ValueError(
                f"File {path.name!r} exceeds the {max_file_bytes}-byte ingest size limit"
            )
        try:
            display_source = path.relative_to(root).as_posix()
            doc_key = display_source  # root-relative: unique, and stable if the root moves
        except ValueError:
            # Outside root only the file name is shown (no local absolute path is stored),
            # but the id hashes the full path so a/readme.md and b/readme.md don't collide.
            display_source = path.name
            doc_key = path.as_posix()

        text = path.read_text(encoding="utf-8")
        doc_id = hashlib.sha256(doc_key.encode("utf-8")).hexdigest()[:12]
        pieces = chunk_text(text, size=size, overlap=overlap)
        for idx, piece in enumerate(pieces):
            chunk_id = f"{doc_id}_{idx:04d}"
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    source=display_source,
                    content=piece,
                    index=idx,
                )
            )
    return len(matched), chunks
