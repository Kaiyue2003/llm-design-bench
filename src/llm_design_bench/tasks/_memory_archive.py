"""Checksum-verified, bounded ZIP reads; never extract or execute release code."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import zipfile
from collections.abc import Iterator
from pathlib import Path
from types import MappingProxyType, TracebackType
from typing import Any, BinaryIO, Self, cast

_HASH = re.compile(r"[0-9a-f]{64}\Z")
_MAX_FILES = 10_000
_MAX_ARCHIVE_BYTES = 8 * 1024**3
_MAX_DOCUMENT_BYTES = 16 * 1024**2
_MAX_LINE_BYTES = 16 * 1024**2


def _safe_name(name: str) -> str:
    if not name or "\\" in name or ":" in name or "\x00" in name:
        raise ValueError("unsafe memory archive path")
    parts = name.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError("unsafe memory archive path")
    return name


def _object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def _invalid_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def _finite_float(encoded: str) -> float:
    value = float(encoded)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    return value


def read_json_object(encoded: bytes | str) -> dict[str, Any]:
    """Strict JSON object, with no duplicate keys or NaN/Infinity constants."""

    try:
        if isinstance(encoded, bytes):
            encoded = encoded.decode("utf-8")
        value = json.loads(
            encoded,
            object_pairs_hook=_object_pairs,
            parse_constant=_invalid_constant,
            parse_float=_finite_float,
        )
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid UTF-8 JSON in memory data") from exc
    if not isinstance(value, dict):
        raise ValueError("memory JSON record must be an object")  # noqa: TRY004 -- serialized schema error
    return value


class VerifiedMemoryArchive:
    """Read a complete collaborator release with optional out-of-band SHA pin.

    The checksum manifest proves internal consistency, not authenticity. All
    declared files are hashed, including privileged evidence, but only compact
    JSON requested by the loader is decoded. Source-local paths remain strings.
    """

    def __init__(
        self, path: str | os.PathLike[str], *, expected_sha256: str | None = None
    ) -> None:
        self.path = Path(path)
        if expected_sha256 is not None and not _HASH.fullmatch(expected_sha256):
            raise ValueError("expected_sha256 must be a lowercase SHA-256 hex digest")
        self.expected_sha256 = expected_sha256
        self.release_name = ""
        self.archive_sha256 = ""
        self.file_sha256: MappingProxyType[str, str] = MappingProxyType({})
        self._stream: BinaryIO | None = None
        self._archive: zipfile.ZipFile | None = None
        self._source_stat: os.stat_result | None = None

    def __enter__(self) -> Self:
        if self._stream is not None:
            raise RuntimeError("memory archive is already open")
        try:
            self._stream = self.path.open("rb")
            self._source_stat = os.fstat(self._stream.fileno())
            if not stat.S_ISREG(self._source_stat.st_mode):
                raise ValueError("memory archive must be a regular file")
            if self._source_stat.st_size > _MAX_ARCHIVE_BYTES:
                raise ValueError("memory ZIP exceeds the supported size limit")
            self.archive_sha256 = hashlib.file_digest(
                self._stream, "sha256"
            ).hexdigest()
            if (
                self.expected_sha256 is not None
                and self.archive_sha256 != self.expected_sha256
            ):
                raise ValueError("memory ZIP SHA-256 mismatch")
            self._stream.seek(0)
            self._archive = zipfile.ZipFile(self._stream)
            self._verify()
            return self
        except Exception:
            self._close()
            raise

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            if (
                exc_type is None
                and self._stream is not None
                and self._source_stat is not None
            ):
                current = os.fstat(self._stream.fileno())
                if (current.st_size, current.st_mtime_ns) != (
                    self._source_stat.st_size,
                    self._source_stat.st_mtime_ns,
                ):
                    raise ValueError("memory archive changed while being read")
        finally:
            self._close()

    def _close(self) -> None:
        if self._archive is not None:
            self._archive.close()
            self._archive = None
        if self._stream is not None:
            self._stream.close()
            self._stream = None

    def _zip(self) -> zipfile.ZipFile:
        if self._archive is None:
            raise RuntimeError("memory archive is not open")
        return self._archive

    def _verify(self) -> None:
        archive = self._zip()
        entries = archive.infolist()
        if not entries or len(entries) > _MAX_FILES:
            raise ValueError("invalid memory ZIP entry count")
        names: set[str] = set()
        roots: set[str] = set()
        total = 0
        for entry in entries:
            name = _safe_name(entry.filename[:-1] if entry.is_dir() else entry.filename)
            if name in names:
                raise ValueError("duplicate memory ZIP entry")
            names.add(name)
            roots.add(name.split("/")[0])
            mode = entry.external_attr >> 16
            if stat.S_ISLNK(mode) or entry.flag_bits & 1:
                raise ValueError(
                    "links and encrypted memory ZIP entries are unsupported"
                )
            total += entry.file_size
        if len(roots) != 1 or total > _MAX_ARCHIVE_BYTES:
            raise ValueError(
                "memory ZIP must have one release root and bounded contents"
            )
        self.release_name = roots.pop()
        prefix = self.release_name + "/"
        checksum_path = prefix + "SHA256SUMS"
        if checksum_path not in names:
            raise ValueError("memory release requires SHA256SUMS")
        manifest_bytes = self._read_bounded(checksum_path)
        hashes: dict[str, str] = {}
        try:
            lines = manifest_bytes.decode("utf-8").splitlines()
        except UnicodeError as exc:
            raise ValueError("checksum manifest must be UTF-8") from exc
        for line in lines:
            parts = line.split("  ", 1)
            if len(parts) != 2 or not _HASH.fullmatch(parts[0]):
                raise ValueError("invalid memory checksum manifest entry")
            expected, relative = parts
            _safe_name(relative)
            if relative in hashes or relative == "SHA256SUMS":
                raise ValueError("duplicate or self-referential memory checksum entry")
            hashes[relative] = expected
        actual = {
            entry.filename[len(prefix) :]
            for entry in entries
            if not entry.is_dir() and entry.filename != checksum_path
        }
        if actual != hashes.keys():
            raise ValueError("memory checksum manifest must cover every release file")
        for relative, expected in hashes.items():
            with archive.open(prefix + relative, "r") as stream:
                # ZipFile.open in read mode returns ZipExtFile, including readinto.
                actual_hash = hashlib.file_digest(
                    cast(zipfile.ZipExtFile, stream), "sha256"
                ).hexdigest()
            if actual_hash != expected:
                raise ValueError(f"memory checksum mismatch: {relative}")
        self.file_sha256 = MappingProxyType(hashes)

    def _read_bounded(self, full_name: str) -> bytes:
        archive = self._zip()
        try:
            entry = archive.getinfo(full_name)
        except KeyError as exc:
            raise ValueError(f"missing memory file: {full_name}") from exc
        if entry.file_size > _MAX_DOCUMENT_BYTES:
            raise ValueError("memory JSON document exceeds size limit")
        with archive.open(entry) as stream:
            encoded = stream.read(_MAX_DOCUMENT_BYTES + 1)
        if len(encoded) > _MAX_DOCUMENT_BYTES:
            raise ValueError("memory JSON document exceeds size limit")
        return encoded

    def _member(self, relative: str) -> str:
        _safe_name(relative)
        if relative not in self.file_sha256:
            raise ValueError(f"missing or unverified memory file: {relative}")
        return self.release_name + "/" + relative

    def json_document(self, relative: str) -> dict[str, Any]:
        return read_json_object(self._read_bounded(self._member(relative)))

    def json_rows(self, relative: str) -> Iterator[dict[str, Any]]:
        with self._zip().open(self._member(relative)) as stream:
            line_number = 0
            while line := stream.readline(_MAX_LINE_BYTES + 1):
                line_number += 1
                if len(line) > _MAX_LINE_BYTES:
                    raise ValueError(
                        f"memory JSONL line exceeds size limit: {relative}"
                    )
                if not line.strip():
                    raise ValueError(
                        f"blank memory JSONL row: {relative}:{line_number}"
                    )
                try:
                    yield read_json_object(line)
                except ValueError as exc:
                    raise ValueError(
                        f"invalid memory JSONL: {relative}:{line_number}: {exc}"
                    ) from exc
