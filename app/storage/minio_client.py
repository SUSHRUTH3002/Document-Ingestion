"""
MinIO object-storage client wrapper.

Provides async-friendly helpers around the MinIO Python SDK for
uploading, downloading, and deleting document files. Falls back
to local filesystem storage when MinIO is unreachable.
"""

from __future__ import annotations

import io
import logging
import os
import shutil
import uuid
from pathlib import Path
from typing import Optional

from minio import Minio
from minio.error import S3Error

from app.config import settings
from app.exceptions import StorageException

logger = logging.getLogger(__name__)


class StorageClient:
    """
    Unified storage interface backed by MinIO.
    Falls back to local disk if MinIO is unreachable.
    """

    def __init__(self) -> None:
        self._client: Optional[Minio] = None
        self._bucket = settings.minio_bucket_name
        self._local_dir = Path(settings.local_tmp_dir) / "raw"
        self._local_dir.mkdir(parents=True, exist_ok=True)
        self._use_local_fallback = False
        self._connect()

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def _connect(self) -> None:
        """Attempt to connect to MinIO; fall back to local FS on failure."""
        try:
            self._client = Minio(
                endpoint=settings.minio_endpoint,
                access_key=settings.minio_access_key,
                secret_key=settings.minio_secret_key,
                secure=settings.minio_secure,
            )
            # Ensure bucket exists
            if not self._client.bucket_exists(self._bucket):
                self._client.make_bucket(self._bucket)
                logger.info("Created MinIO bucket: %s", self._bucket)
            logger.info("Connected to MinIO at %s", settings.minio_endpoint)
        except Exception as exc:
            logger.warning(
                "MinIO unavailable (%s). Falling back to local storage at %s",
                exc,
                self._local_dir,
            )
            self._use_local_fallback = True

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    def is_connected(self) -> bool:
        """Return True if MinIO is reachable."""
        if self._use_local_fallback:
            return False
        try:
            assert self._client is not None
            self._client.bucket_exists(self._bucket)
            return True
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Upload
    # ------------------------------------------------------------------

    def upload(self, data: bytes, original_filename: str) -> tuple[str, str]:
        """
        Store raw bytes and return (file_id, storage_path).

        Parameters
        ----------
        data : bytes
            Raw file content.
        original_filename : str
            Original name of the uploaded file (used for extension).

        Returns
        -------
        tuple[str, str]
            (uuid_key, storage_path)
        """
        ext = Path(original_filename).suffix.lower()
        file_id = str(uuid.uuid4())
        object_name = f"{file_id}{ext}"

        if self._use_local_fallback:
            return self._upload_local(file_id, object_name, data)
        return self._upload_minio(file_id, object_name, data)

    def _upload_minio(self, file_id: str, object_name: str, data: bytes) -> tuple[str, str]:
        try:
            assert self._client is not None
            self._client.put_object(
                bucket_name=self._bucket,
                object_name=object_name,
                data=io.BytesIO(data),
                length=len(data),
            )
            storage_path = f"minio://{self._bucket}/{object_name}"
            logger.info("Uploaded %s to MinIO (%d bytes)", object_name, len(data))
            return file_id, storage_path
        except S3Error as exc:
            raise StorageException(f"MinIO upload failed: {exc}") from exc

    def _upload_local(self, file_id: str, object_name: str, data: bytes) -> tuple[str, str]:
        try:
            dest = self._local_dir / object_name
            dest.write_bytes(data)
            storage_path = str(dest)
            logger.info("Uploaded %s to local FS (%d bytes)", object_name, len(data))
            return file_id, storage_path
        except OSError as exc:
            raise StorageException(f"Local upload failed: {exc}") from exc

    # ------------------------------------------------------------------
    # Download
    # ------------------------------------------------------------------

    def download(self, file_id: str, ext: str) -> bytes:
        """
        Retrieve raw bytes by file_id.

        Parameters
        ----------
        file_id : str
            UUID key.
        ext : str
            File extension including the dot (e.g. '.pdf').

        Returns
        -------
        bytes
        """
        object_name = f"{file_id}{ext}"
        if self._use_local_fallback:
            return self._download_local(object_name)
        return self._download_minio(object_name)

    def _download_minio(self, object_name: str) -> bytes:
        try:
            assert self._client is not None
            response = self._client.get_object(self._bucket, object_name)
            data = response.read()
            response.close()
            response.release_conn()
            return data
        except S3Error as exc:
            raise StorageException(f"MinIO download failed: {exc}") from exc

    def _download_local(self, object_name: str) -> bytes:
        path = self._local_dir / object_name
        if not path.exists():
            raise StorageException(f"File not found: {path}")
        return path.read_bytes()

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def delete(self, file_id: str, ext: str) -> None:
        """Remove an object from storage."""
        object_name = f"{file_id}{ext}"
        if self._use_local_fallback:
            self._delete_local(object_name)
        else:
            self._delete_minio(object_name)

    def _delete_minio(self, object_name: str) -> None:
        try:
            assert self._client is not None
            self._client.remove_object(self._bucket, object_name)
            logger.info("Deleted %s from MinIO", object_name)
        except S3Error as exc:
            logger.warning("MinIO delete failed: %s", exc)

    def _delete_local(self, object_name: str) -> None:
        path = self._local_dir / object_name
        if path.exists():
            path.unlink()
            logger.info("Deleted local file %s", path)

    # ------------------------------------------------------------------
    # Temp file helper (for parsers that need a filesystem path)
    # ------------------------------------------------------------------

    def get_temp_path(self, file_id: str, ext: str, data: bytes) -> Path:
        """
        Write bytes to a temporary local path and return it.
        The caller is responsible for cleanup via `cleanup_temp_path`.
        """
        tmp_dir = Path(settings.local_tmp_dir) / "tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = tmp_dir / f"{file_id}{ext}"
        tmp_path.write_bytes(data)
        return tmp_path

    @staticmethod
    def cleanup_temp_path(path: Path) -> None:
        """Remove a temporary file if it exists."""
        try:
            if path.exists():
                path.unlink()
        except OSError as exc:
            logger.warning("Failed to clean up temp file %s: %s", path, exc)


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
storage_client = StorageClient()
