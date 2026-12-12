import logging
import os
import stat
from pathlib import Path, PurePosixPath
from uuid import uuid4

from httpx import TransportError
from storage3.exceptions import StorageApiError
from supabase import create_client

from .config import (
    DATA_DIR,
    STORAGE_BACKEND,
    SUPABASE_SERVICE_ROLE_KEY,
    SUPABASE_STORAGE_BUCKET,
    SUPABASE_URL,
)

logger = logging.getLogger("insuregraph.storage")

_supabase = None


class StorageError(RuntimeError):
    """A storage backend could not complete an operation."""


class StorageUnavailableError(StorageError, ConnectionError):
    """A transient storage failure that may succeed on a bounded retry."""


class InvalidSourceKeyError(ValueError):
    """A stored source key is malformed or escapes its configured root."""


def _get_supabase():
    global _supabase

    if _supabase is None:
        try:
            _supabase = create_client(
                SUPABASE_URL,
                SUPABASE_SERVICE_ROLE_KEY,
            )
        except Exception as exc:
            raise StorageError("Supabase Storage client initialization failed.") from exc

    return _supabase


def _object_key(source_key: str) -> str:
    if not source_key.startswith("supabase://"):
        raise InvalidSourceKeyError("Invalid Supabase source key.")

    key = source_key[len("supabase://"):]
    parts = PurePosixPath(key).parts
    if (
        not key
        or key.startswith("/")
        or "\\" in key
        or not parts
        or any(part in {"", ".", ".."} for part in key.split("/"))
    ):
        raise InvalidSourceKeyError("Invalid Supabase source key.")
    return key


def _local_path(source_key: str) -> Path:
    if not source_key or source_key.startswith(("supabase://", "file://")):
        raise InvalidSourceKeyError("Invalid local source key.")

    try:
        root = DATA_DIR.resolve()
        path = Path(source_key).resolve()
    except (OSError, RuntimeError) as exc:
        raise StorageError("Local document storage could not resolve the source location.") from exc
    if path == root or not path.is_relative_to(root):
        raise InvalidSourceKeyError("Local source key is outside the configured data directory.")
    return path


def _local_file_exists(path: Path) -> bool:
    try:
        return stat.S_ISREG(path.stat().st_mode)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise StorageError("Local document storage could not inspect the source file.") from exc


def _storage_failure(operation: str, exc: Exception) -> StorageError:
    if isinstance(exc, StorageError):
        return exc
    if isinstance(exc, StorageApiError):
        try:
            status = int(exc.status)
        except (TypeError, ValueError):
            status = 0
        error_type = StorageUnavailableError if status == 429 or status >= 500 else StorageError
        return error_type(f"Supabase Storage {operation} failed.")
    if isinstance(exc, (ConnectionError, TimeoutError, TransportError)):
        return StorageUnavailableError(f"Supabase Storage {operation} failed.")
    return StorageError(f"Supabase Storage {operation} failed.")


def _storage_call(operation: str, callback):
    try:
        return callback()
    except Exception as exc:
        raise _storage_failure(operation, exc) from exc


def _is_missing_object(exc: StorageApiError) -> bool:
    return str(exc.status) == "404" and str(exc.code).lower() == "not_found"


def save_source(document_id: str, data: bytes) -> str:
    """Save a document and return its storage key or local path."""

    if not document_id or "/" in document_id or "\\" in document_id or document_id in {".", ".."}:
        raise InvalidSourceKeyError("Invalid document identifier for source storage.")

    if STORAGE_BACKEND == "supabase":
        object_key = f"{document_id}/{uuid4().hex}.upload"
        _storage_call(
            "upload",
            lambda: _get_supabase().storage.from_(SUPABASE_STORAGE_BUCKET).upload(
                path=object_key,
                file=data,
                file_options={
                    "content-type": "application/octet-stream",
                    "upsert": "false",
                },
            ),
        )
        return f"supabase://{object_key}"

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = _local_path(str(DATA_DIR / f"{document_id}-{uuid4().hex}.upload"))

    try:
        with path.open("xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        raise StorageError("Local document storage could not save the source file.") from exc

    try:
        os.chmod(path, 0o600)
    except OSError:
        logger.warning("Could not restrict permissions on a stored source file.")

    return str(path)


def read_source(source_key: str) -> bytes:
    """Read a document from Supabase or a legacy local file."""

    if not source_key:
        raise FileNotFoundError("The retained source file is unavailable.")

    if source_key.startswith("supabase://"):
        object_key = _object_key(source_key)
        try:
            result = _get_supabase().storage.from_(
                SUPABASE_STORAGE_BUCKET
            ).download(object_key)
        except StorageApiError as exc:
            if _is_missing_object(exc):
                raise FileNotFoundError("The retained source file is unavailable.") from exc
            raise _storage_failure("download", exc) from exc
        except Exception as exc:
            raise _storage_failure("download", exc) from exc

        if result is None:
            raise FileNotFoundError("The retained source file is unavailable.")
        return bytes(result)

    path = _local_path(source_key)
    if not _local_file_exists(path):
        raise FileNotFoundError("The retained source file is unavailable.")

    try:
        return path.read_bytes()
    except OSError as exc:
        raise StorageError("Local document storage could not read the source file.") from exc


def source_exists(source_key: str) -> bool:
    """Check source metadata without downloading document contents."""

    if not source_key:
        return False

    if source_key.startswith("supabase://"):
        object_key = _object_key(source_key)
        try:
            _get_supabase().storage.from_(
                SUPABASE_STORAGE_BUCKET
            ).info(object_key)
            return True
        except StorageApiError as exc:
            if _is_missing_object(exc):
                return False
            raise _storage_failure("metadata lookup", exc) from exc
        except Exception as exc:
            raise _storage_failure("metadata lookup", exc) from exc

    return _local_file_exists(_local_path(source_key))


def remove_source(source_key: str | None) -> None:
    """Remove a document from its actual storage backend."""

    if not source_key:
        return

    if source_key.startswith("supabase://"):
        object_key = _object_key(source_key)
        try:
            _get_supabase().storage.from_(
                SUPABASE_STORAGE_BUCKET
            ).remove([object_key])
        except StorageApiError as exc:
            if _is_missing_object(exc):
                return
            raise _storage_failure("delete", exc) from exc
        except Exception as exc:
            raise _storage_failure("delete", exc) from exc
        return

    path = _local_path(source_key)
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        raise StorageError("Local document storage could not delete the source file.") from exc
