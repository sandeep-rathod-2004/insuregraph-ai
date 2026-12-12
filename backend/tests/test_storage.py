import os
from pathlib import Path

import pytest
from storage3.exceptions import StorageApiError

from app import storage
from app.storage import InvalidSourceKeyError, StorageError


class FakeBucket:
    def __init__(self):
        self.uploaded = []
        self.downloaded = []
        self.removed = []
        self.infos = []
        self.objects = {}
        self.info_error = None
        self.download_error = None
        self.remove_error = None

    def upload(self, **kwargs):
        self.uploaded.append(kwargs)
        self.objects[kwargs["path"]] = kwargs["file"]

    def download(self, key):
        self.downloaded.append(key)
        if self.download_error:
            raise self.download_error
        if key not in self.objects:
            raise StorageApiError("Object not found", "not_found", 404)
        return self.objects[key]

    def info(self, key):
        self.infos.append(key)
        if self.info_error:
            raise self.info_error
        if key not in self.objects:
            raise StorageApiError("Object not found", "not_found", 404)
        return {"name": Path(key).name}

    def remove(self, keys):
        if self.remove_error:
            raise self.remove_error
        self.removed.extend(keys)
        for key in keys:
            self.objects.pop(key, None)
        return [{"name": key} for key in keys]


class FakeStorage:
    def __init__(self, bucket):
        self.bucket = bucket
        self.requested_buckets = []

    def from_(self, bucket_name):
        self.requested_buckets.append(bucket_name)
        return self.bucket


class FakeSupabase:
    def __init__(self, bucket):
        self.storage = FakeStorage(bucket)


@pytest.fixture
def local_storage(tmp_path, monkeypatch):
    root = tmp_path / "configured-data"
    monkeypatch.setattr(storage, "DATA_DIR", root)
    monkeypatch.setattr(storage, "STORAGE_BACKEND", "local")
    return root


@pytest.fixture
def supabase_storage(monkeypatch):
    bucket = FakeBucket()
    client = FakeSupabase(bucket)
    monkeypatch.setattr(storage, "_supabase", client)
    monkeypatch.setattr(storage, "STORAGE_BACKEND", "supabase")
    monkeypatch.setattr(storage, "SUPABASE_STORAGE_BUCKET", "private-documents")
    return bucket


def test_local_source_upload_download_and_delete(local_storage):
    source_key = storage.save_source("document-1", b"private document")

    assert Path(source_key).parent == local_storage
    if os.name != "nt":
        assert Path(source_key).stat().st_mode & 0o777 == 0o600
    assert storage.source_exists(source_key)
    assert storage.read_source(source_key) == b"private document"

    storage.remove_source(source_key)

    assert not Path(source_key).exists()
    assert not storage.source_exists(source_key)


def test_legacy_local_document_inside_data_dir_remains_readable(local_storage):
    local_storage.mkdir(parents=True)
    legacy_source = local_storage / "legacy-upload.pdf"
    legacy_source.write_bytes(b"legacy content")

    assert storage.source_exists(str(legacy_source))
    assert storage.read_source(str(legacy_source)) == b"legacy content"


@pytest.mark.parametrize("operation", ["read", "delete", "exists"])
def test_local_paths_outside_data_dir_are_rejected(local_storage, tmp_path, operation):
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"do not touch")
    operations = {
        "read": lambda: storage.read_source(str(outside)),
        "delete": lambda: storage.remove_source(str(outside)),
        "exists": lambda: storage.source_exists(str(outside)),
    }

    with pytest.raises(InvalidSourceKeyError):
        operations[operation]()

    assert outside.read_bytes() == b"do not touch"


def test_local_path_traversal_is_rejected(local_storage, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"do not touch")
    traversal = str(local_storage / ".." / "outside.txt")

    with pytest.raises(InvalidSourceKeyError):
        storage.read_source(traversal)
    with pytest.raises(InvalidSourceKeyError):
        storage.remove_source(traversal)

    assert outside.read_bytes() == b"do not touch"


def test_local_symlink_cannot_escape_configured_data_dir(local_storage, tmp_path):
    local_storage.mkdir(parents=True)
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"do not touch")
    link = local_storage / "linked.txt"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation is unavailable on this platform.")

    with pytest.raises(InvalidSourceKeyError):
        storage.read_source(str(link))
    with pytest.raises(InvalidSourceKeyError):
        storage.remove_source(str(link))
    assert outside.read_bytes() == b"do not touch"


def test_supabase_upload_download_and_delete_use_private_object_key(supabase_storage):
    source_key = storage.save_source("document-2", b"cloud document")

    assert source_key.startswith("supabase://document-2/")
    object_key = source_key.removeprefix("supabase://")
    assert supabase_storage.uploaded[0]["path"] == object_key
    assert supabase_storage.uploaded[0]["file_options"]["upsert"] == "false"
    assert storage.read_source(source_key) == b"cloud document"

    storage.remove_source(source_key)

    assert supabase_storage.removed == [object_key]
    assert object_key not in supabase_storage.objects


def test_supabase_source_exists_uses_exact_metadata_key_without_download(supabase_storage):
    supabase_storage.objects["document-3/exact.upload"] = b"content"
    source_key = "supabase://document-3/exact.upload"

    assert storage.source_exists(source_key)
    assert supabase_storage.infos == ["document-3/exact.upload"]
    assert supabase_storage.downloaded == []


def test_missing_supabase_object_is_reported_as_missing(supabase_storage):
    assert not storage.source_exists("supabase://document-4/missing.upload")
    with pytest.raises(FileNotFoundError):
        storage.read_source("supabase://document-4/missing.upload")


def test_supabase_non_object_404_is_not_misreported_as_missing(supabase_storage):
    supabase_storage.info_error = StorageApiError("Bucket unavailable", "BucketNotFound", 404)

    with pytest.raises(StorageError):
        storage.source_exists("supabase://document-4/file.upload")


def test_supabase_delete_is_idempotent_when_object_is_already_missing(supabase_storage):
    supabase_storage.remove_error = StorageApiError("Object not found", "not_found", 404)

    storage.remove_source("supabase://document-4/file.upload")


@pytest.mark.parametrize("operation", ["exists", "read", "delete"])
def test_supabase_network_failures_are_not_misreported_as_missing(
    supabase_storage, operation
):
    failure = ConnectionError("network unavailable")
    if operation == "exists":
        supabase_storage.info_error = failure
        callback = lambda: storage.source_exists("supabase://document-5/file.upload")
    elif operation == "read":
        supabase_storage.objects["document-5/file.upload"] = b"content"
        supabase_storage.download_error = failure
        callback = lambda: storage.read_source("supabase://document-5/file.upload")
    else:
        supabase_storage.remove_error = failure
        callback = lambda: storage.remove_source("supabase://document-5/file.upload")

    with pytest.raises(StorageError):
        callback()


@pytest.mark.parametrize(
    "source_key",
    [
        "supabase://",
        "supabase:///absolute.upload",
        "supabase://document/../outside.upload",
        "supabase://document\\outside.upload",
    ],
)
def test_invalid_supabase_object_keys_are_rejected(supabase_storage, source_key):
    with pytest.raises(InvalidSourceKeyError):
        storage.read_source(source_key)
    with pytest.raises(InvalidSourceKeyError):
        storage.remove_source(source_key)
