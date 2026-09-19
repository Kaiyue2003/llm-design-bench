"""Small archive and input-boundary tests; no external release or network needed."""

from __future__ import annotations

import hashlib
import json
import stat
import zipfile
from dataclasses import asdict
from pathlib import Path

import pytest

from llm_design_bench.tasks import _memory_archive as module
from llm_design_bench.tasks._memory_archive import (
    VerifiedMemoryArchive,
    read_json_object,
)
from llm_design_bench.tasks.memory_types import (
    MemoryContext,
    MemoryCorpus,
    MemoryDataset,
    MemoryUnit,
)


def _archive(
    path: Path,
    payload: bytes = b'{"value":1}\n',
    *,
    relative: str = "records.jsonl",
    manifest: bytes | None = None,
    extra: tuple[tuple[str | zipfile.ZipInfo, bytes], ...] = (),
    include_manifest: bool = True,
) -> Path:
    checksum = hashlib.sha256(payload).hexdigest()
    if manifest is None:
        manifest = f"{checksum}  {relative}\n".encode()
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("release/" + relative, payload)
        if include_manifest:
            archive.writestr("release/SHA256SUMS", manifest)
        for name, value in extra:
            archive.writestr(name, value)
    return path


def test_verified_archive_streams_without_extracting_or_executing(tmp_path):
    path = _archive(tmp_path / "release.zip")
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    with VerifiedMemoryArchive(path, expected_sha256=checksum) as archive:
        assert archive.archive_sha256 == checksum
        assert archive.release_name == "release"
        assert list(archive.json_rows("records.jsonl")) == [{"value": 1}]
        assert archive.json_document("records.jsonl") == {"value": 1}
        with pytest.raises(TypeError):
            archive.file_sha256["other"] = "0" * 64
        with pytest.raises(ValueError, match="unverified"):
            archive.json_document("not-present.json")
        with pytest.raises(RuntimeError, match="already open"):
            archive.__enter__()
    assert sorted(item.name for item in tmp_path.iterdir()) == ["release.zip"]
    with pytest.raises(RuntimeError, match="not open"):
        archive.json_document("records.jsonl")


def test_archive_pin_and_full_manifest_integrity(tmp_path):
    path = _archive(tmp_path / "release.zip")
    with (
        pytest.raises(ValueError, match="SHA-256 mismatch"),
        VerifiedMemoryArchive(path, expected_sha256="0" * 64),
    ):
        pass
    with pytest.raises(ValueError, match="expected_sha256"):
        VerifiedMemoryArchive(path, expected_sha256="not-a-hash")
    path = _archive(path, manifest=("0" * 64 + "  records.jsonl\n").encode())
    with (
        pytest.raises(ValueError, match="checksum mismatch"),
        VerifiedMemoryArchive(path),
    ):
        pass


@pytest.mark.parametrize(
    "options,message",
    [
        ({"include_manifest": False}, "requires SHA256SUMS"),
        ({"manifest": b""}, "cover every"),
        ({"manifest": b"oops\n"}, "invalid memory checksum"),
        ({"extra": (("release/uncovered.txt", b"extra"),)}, "cover every"),
        ({"extra": (("other/file.txt", b"extra"),)}, "one release root"),
        ({"relative": "../escape.json"}, "unsafe"),
        ({"relative": "sub\\file.json"}, "unsafe"),
        ({"relative": "/absolute.json"}, "unsafe"),
    ],
)
def test_archive_rejects_unsafe_or_incomplete_sources(tmp_path, options, message):
    path = _archive(tmp_path / "invalid.zip", **options)
    with pytest.raises(ValueError, match=message), VerifiedMemoryArchive(path):
        pass
    assert not (tmp_path / "escape.json").exists()


def test_duplicate_and_symlink_entries_rejected(tmp_path):
    with pytest.warns(UserWarning, match="Duplicate"):
        path = _archive(
            tmp_path / "duplicate.zip",
            extra=(("release/records.jsonl", b"duplicate"),),
        )
    with (
        pytest.raises(ValueError, match="duplicate memory ZIP"),
        VerifiedMemoryArchive(path),
    ):
        pass
    link = zipfile.ZipInfo("release/link")
    link.create_system = 3
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    path = _archive(tmp_path / "link.zip", extra=((link, b"/outside"),))
    with pytest.raises(ValueError, match="links"), VerifiedMemoryArchive(path):
        pass


@pytest.mark.parametrize(
    "encoded",
    [
        b'{"value":1,"value":2}',
        b'{"nested":{"value":1,"value":2}}',
        b'{"value":NaN}',
        b'{"value":Infinity}',
        b'{"value":1e309}',
        b'{"value":-1e309}',
        b"[]",
        b"null",
        b"\xff",
        '{"value": 1}'.encode("utf-16"),
    ],
)
def test_json_rejects_duplicate_nonfinite_nonobject_and_non_utf8(encoded):
    with pytest.raises(ValueError):
        read_json_object(encoded)


def test_bounded_document_and_line_reads(tmp_path, monkeypatch):
    path = _archive(tmp_path / "limits.zip", b'{"value":"abcdef"}\n')
    with VerifiedMemoryArchive(path) as archive:
        monkeypatch.setattr(module, "_MAX_DOCUMENT_BYTES", 8)
        with pytest.raises(ValueError, match="size limit"):
            archive.json_document("records.jsonl")
        monkeypatch.setattr(module, "_MAX_LINE_BYTES", 8)
        with pytest.raises(ValueError, match="size limit"):
            list(archive.json_rows("records.jsonl"))


def test_empty_missing_file_is_valid_but_blank_jsonl_rows_are_not(tmp_path):
    path = _archive(tmp_path / "empty.zip", b"")
    with VerifiedMemoryArchive(path) as archive:
        assert list(archive.json_rows("records.jsonl")) == []
    path = _archive(tmp_path / "blank.zip", b"\n")
    with (
        VerifiedMemoryArchive(path) as archive,
        pytest.raises(ValueError, match="blank memory JSONL"),
    ):
        list(archive.json_rows("records.jsonl"))


def test_dataset_snapshots_and_nested_query_allowlist():
    ids = ["m1"]
    context = MemoryContext("deepseek", "c1", "t1", "before", ids, ["p1"], 1, "pool")
    unit = MemoryUnit("m1", "memory text", "title", "privileged-task", "episode")
    memories = {"m1": unit}
    contexts = {"c1": context}
    corpus = MemoryCorpus("deepseek", contexts, [], [], ["t1"], [])
    hashes = {"file": "1" * 64}
    dataset = MemoryDataset(
        "release", "0" * 64, hashes, memories, {"deepseek": corpus}, []
    )
    identity = dataset.dataset_id
    ids.append("m2")
    memories.clear()
    contexts.clear()
    hashes.clear()
    assert dataset.dataset_id == identity
    assert dataset.corpora["deepseek"].contexts["c1"].candidate_memory_ids == ("m1",)
    with pytest.raises(TypeError):
        dataset.memories["new"] = unit
    visible = asdict(dataset.query("deepseek", "c1"))
    assert set(visible) == {
        "agent",
        "context_id",
        "task_id",
        "context_text",
        "candidates",
    }
    assert set(visible["candidates"][0]) == {"memory_id", "text", "title"}
    encoded = json.dumps(visible)
    assert "privileged-task" not in encoded
    assert "episode" not in encoded
