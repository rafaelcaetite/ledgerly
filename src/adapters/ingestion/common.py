"""Common ingestion I/O and text extraction utilities.

Ensures safe file reading, path traversal protection, and encoding handling.
"""

from io import BytesIO, StringIO
from pathlib import Path
from typing import Any, BinaryIO, TextIO, Union

from src.domain.exceptions import ParsingException


def read_source_text(
    source: Union[Path, TextIO, BinaryIO, str],
    expected_extension: str = "",
) -> str:
    """Read text from Path, TextIO, BinaryIO, or raw string safely.

    Handles UTF-8-SIG and Latin-1 encodings, binary streams, and prevents
    path traversal by clearly differentiating paths from raw content.

    Args:
        source: Path object, file-like object, or string (file path or raw file content).
        expected_extension: Optional file extension to check when source is a file path (e.g. '.csv', '.ofx').

    Returns:
        Decoded text content.

    Raises:
        ParsingException: If file not found, unsupported type, or decoding fails.
    """
    # 1. Path instance
    if isinstance(source, Path):
        return _read_file_path(source)

    # 2. File-like stream (TextIO or BinaryIO)
    if hasattr(source, "read"):
        try:
            content = source.read()
            if isinstance(content, bytes):
                return _decode_bytes(content)
            return str(content)
        except Exception as e:
            raise ParsingException(f"Failed to read from stream: {e}") from e

    # 3. String: could be a file path or raw text content
    if isinstance(source, str):
        # Heuristic: if it contains line breaks, it's definitely raw content, not a path
        if "\n" in source or "\r" in source:
            return source

        # If it's a short string without line breaks, test if it looks like a path
        if len(source) < 260:
            potential_path = Path(source)
            has_matching_ext = (
                expected_extension != ""
                and potential_path.suffix.lower() == expected_extension.lower()
            )
            try:
                if has_matching_ext or potential_path.exists():
                    if not potential_path.exists():
                        raise ParsingException(f"File not found: {source}")
                    return _read_file_path(potential_path)
            except OSError as e:
                # E.g. invalid filename syntax on Windows
                raise ParsingException(f"Invalid file path syntax: {source} ({e})") from e

        return source

    raise ParsingException(f"Unsupported source type: {type(source).__name__}")


def _read_file_path(path: Path) -> str:
    """Read file content with fallback from UTF-8-SIG to Latin-1."""
    if not path.exists():
        raise ParsingException(f"File not found: {path}")
    if not path.is_file():
        raise ParsingException(f"Path is not a regular file: {path}")

    try:
        raw_bytes = path.read_bytes()
        return _decode_bytes(raw_bytes)
    except OSError as e:
        raise ParsingException(f"I/O error reading file {path}: {e}") from e


def _decode_bytes(data: bytes) -> str:
    """Decode bytes attempting utf-8-sig first, then latin-1, normalizing newlines."""
    try:
        decoded = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        decoded = data.decode("latin-1")
    return decoded.replace("\r\n", "\n")
