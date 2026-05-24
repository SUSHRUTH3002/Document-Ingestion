"""
File validation utility — magic-number detection & size checks.

Uses binary file signatures (magic numbers) rather than trusting
the file extension, providing robust defence against mis-labelled
or malicious uploads.
"""

from __future__ import annotations

import logging
from typing import Optional

from app.config import settings
from app.exceptions import FileTooLargeException, InvalidFileException
from app.models.schemas import FileType

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Magic-number signatures   (offset, bytes_sequence, FileType)
# ---------------------------------------------------------------------------
_SIGNATURES: list[tuple[int, bytes, FileType]] = [
    # PDF  — "%PDF"
    (0, b"%PDF", FileType.PDF),
    # PNG  — 8-byte header
    (0, b"\x89PNG\r\n\x1a\n", FileType.PNG),
    # JPEG — SOI marker
    (0, b"\xff\xd8\xff", FileType.JPG),
    # DOCX (ZIP / Office Open XML)  — PK header
    (0, b"PK\x03\x04", FileType.DOCX),
]

# Allowed MIME extensions (lower-cased, with leading dot)
_ALLOWED_EXTENSIONS: dict[str, FileType] = {
    ".pdf": FileType.PDF,
    ".docx": FileType.DOCX,
    ".png": FileType.PNG,
    ".jpg": FileType.JPG,
    ".jpeg": FileType.JPEG,
}


def _detect_type_by_magic(header: bytes) -> Optional[FileType]:
    """
    Detect file type by matching binary header against known signatures.

    Parameters
    ----------
    header : bytes
        First ≥16 bytes of the file.

    Returns
    -------
    Optional[FileType]
        Detected type, or None if unrecognized.
    """
    for offset, sig, ftype in _SIGNATURES:
        end = offset + len(sig)
        if len(header) >= end and header[offset:end] == sig:
            return ftype
    return None


def validate_file(
    filename: str,
    data: bytes,
) -> FileType:
    """
    Validate an uploaded file against extension whitelist, magic-number
    signature, and size limit.

    Parameters
    ----------
    filename : str
        Original filename.
    data : bytes
        Complete file bytes.

    Returns
    -------
    FileType
        Validated file type.

    Raises
    ------
    InvalidFileException
        If the file type is unsupported or the magic bytes don't match.
    FileTooLargeException
        If the payload exceeds ``MAX_FILE_SIZE_MB``.
    """
    # --- size check ---
    max_bytes = settings.max_file_size_mb * 1024 * 1024
    if len(data) > max_bytes:
        raise FileTooLargeException(
            f"File exceeds {settings.max_file_size_mb} MB limit.",
            detail=f"Received {len(data)} bytes (limit {max_bytes}).",
        )

    # --- extension check ---
    ext = ""
    if "." in filename:
        ext = "." + filename.rsplit(".", 1)[-1].lower()

    ext_type = _ALLOWED_EXTENSIONS.get(ext)
    if ext_type is None:
        raise InvalidFileException(
            f"Unsupported file extension: '{ext}'.",
            detail=f"Allowed: {list(_ALLOWED_EXTENSIONS.keys())}",
        )

    # --- magic-number check ---
    header = data[:16]
    magic_type = _detect_type_by_magic(header)

    if magic_type is None:
        raise InvalidFileException(
            "File content does not match any supported binary signature.",
            detail=f"Extension says '{ext}', but magic bytes are unrecognized.",
        )

    # JPEG / JPG are interchangeable
    ext_canonical = ext_type.value.replace("jpeg", "jpg")
    magic_canonical = magic_type.value.replace("jpeg", "jpg")

    if ext_canonical != magic_canonical:
        raise InvalidFileException(
            "File extension does not match file content.",
            detail=f"Extension='{ext}' but detected type='{magic_type.value}'.",
        )

    logger.info("Validated file '%s' as %s (%d bytes)", filename, ext_type.value, len(data))
    return ext_type
