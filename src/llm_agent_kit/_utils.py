"""
Internal Utilities
==================

Lightweight helpers with zero external dependencies.
"""

import mimetypes
from pathlib import Path

from llm_agent_kit._types import Paths


def setup_path(path: Paths, is_file: bool = False, mkdir: bool = True) -> Path:
    """Resolve a path and optionally create its parent directories.

    Args:
        path: The input path (string or Path object).
        is_file: If True, creates directories for its parent.
        mkdir: If True, creates the directory structure.

    Returns:
        The resolved absolute Path object.
    """
    if path is None:
        raise ValueError("Path cannot be None.")

    p = Path(path).resolve()

    if mkdir:
        target_dir = p.parent if is_file else p
        target_dir.mkdir(parents=True, exist_ok=True)

    return p


def get_mime_type(path: Paths) -> str:
    """Get the MIME type from a file path."""
    mime_type, _ = mimetypes.guess_type(str(path))
    return mime_type or ""
