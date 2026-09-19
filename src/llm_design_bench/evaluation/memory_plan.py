"""Immutable execution plans for outcome-blind memory development replay.

Plans bind an existing, explicitly chosen data manifest rather than inventing an
official split. Source hashes use relative package paths and normalized newlines,
so the same sources in a checkout, installed wheel, or container have one identity.
Archival verification may explicitly relax the current-runtime check; it never
relaxes data, schema, policy, or recorded-content validation.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.resources
import json
import platform
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from importlib.resources.abc import Traversable
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

from llm_design_bench.evaluation.memory_protocol import (
    MEMORY_PROTOCOL_ID,
    MemoryManifest,
    validate_memory_manifest,
)
from llm_design_bench.evaluation.memory_report import (
    MEMORY_AGGREGATION_POLICY,
    MEMORY_COMPARISON_POLICY,
    MEMORY_REPORT_SCHEMA_VERSION,
)
from llm_design_bench.evaluation.run_artifacts import atomic_json, result_directory_lock
from llm_design_bench.optimizers.memory_baselines import (
    MEMORY_BASELINE_IDS,
    MEMORY_BASELINE_VERSION,
)
from llm_design_bench.tasks._memory_archive import read_json_object
from llm_design_bench.tasks.memory_actions import MEMORY_ACTION_SPACE_ID
from llm_design_bench.tasks.memory_types import MemoryDataset

MEMORY_PLAN_SCHEMA_VERSION = 1
MEMORY_SOURCE_HASH_POLICY = "relative-python-utf8-lf-sha256-v1"
MEMORY_EXECUTION_POLICY = "memory-outcome-blind-no-training-v1"
_IDENTIFIER = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}\Z")
_RESERVED_IDENTIFIERS = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"{prefix}{index}" for prefix in ("com", "lpt") for index in range(1, 10)}
)
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_PYTHON_VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+(?:(?:a|b|rc)[0-9]+)?\Z")
_EXTRA_SOURCES = frozenset(
    {
        "tasks/_memory_archive.py",
        "tasks/_memory_validation.py",
        "evaluation/run_artifacts.py",
    }
)
_REQUIRED_SOURCES = _EXTRA_SOURCES | frozenset(
    {
        "tasks/memory_actions.py",
        "tasks/memory_retrieval.py",
        "tasks/memory_types.py",
        "evaluation/memory_protocol.py",
        "evaluation/memory_decisions.py",
        "evaluation/memory_plan.py",
        "evaluation/memory_replay.py",
        "evaluation/memory_replay_io.py",
        "evaluation/memory_replay_types.py",
        "evaluation/memory_report.py",
        "optimizers/memory_baselines.py",
    }
)


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _hash_string(value: object, label: str) -> None:
    if type(value) is not str or not _HASH.fullmatch(value):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")


def _source_path(value: object) -> bool:
    if type(value) is not str or not value or "\\" in value or ":" in value:
        return False
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts) or any(
        not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", part) for part in parts[:-1]
    ):
        return False
    path = PurePosixPath(value)
    return value in _EXTRA_SOURCES or bool(
        re.fullmatch(r"memory[A-Za-z0-9_]*\.py", path.name)
    )


@dataclass(frozen=True, slots=True)
class MemoryMethodSpec:
    """Only the four reviewed baselines, with no hidden hyperparameters in v1."""

    method_id: str
    config: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.method_id) is not str or self.method_id not in MEMORY_BASELINE_IDS:
            raise ValueError("unknown memory baseline method_id")
        if not isinstance(self.config, Mapping) or self.config:
            raise ValueError("memory baseline config must be an empty mapping")
        object.__setattr__(self, "config", MappingProxyType({}))


@dataclass(frozen=True, slots=True)
class MemoryRunBudget:
    """No model fitting or online queries; one canonical choice per context."""

    fit_updates: int = 0
    decisions_per_context: int = 1
    legal_action_count: int = 10
    online_evaluations: int = 0

    def __post_init__(self) -> None:
        for name, expected in (
            ("fit_updates", 0),
            ("decisions_per_context", 1),
            ("legal_action_count", 10),
            ("online_evaluations", 0),
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) != expected:
                raise ValueError(f"unsupported memory budget: {name}")


@dataclass(frozen=True, slots=True)
class MemoryCodeFingerprint:
    """Source inventory is metadata only; loaded paths are never opened."""

    files: tuple[tuple[str, str], ...]
    hash_policy: str = MEMORY_SOURCE_HASH_POLICY

    def __post_init__(self) -> None:
        if self.hash_policy != MEMORY_SOURCE_HASH_POLICY:
            raise ValueError("unknown memory source hash policy")
        if type(self.files) is not tuple or not self.files:
            raise ValueError("memory source inventory must be a nonempty tuple")
        for row in self.files:
            if type(row) is not tuple or len(row) != 2 or not _source_path(row[0]):
                raise ValueError("invalid relative memory source path")
            _hash_string(row[1], "memory source file hash")
        names = tuple(row[0] for row in self.files)
        if names != tuple(sorted(set(names))) or not _REQUIRED_SOURCES <= set(names):
            raise ValueError("memory source inventory is incomplete or noncanonical")

    @property
    def source_id(self) -> str:
        return _digest({"hash_policy": self.hash_policy, "files": self.files})


@dataclass(frozen=True, slots=True)
class MemoryRuntimeRequirements:
    """Exact Python patch and package version; OS and GPU are not run requirements."""

    python_implementation: str
    python_version: str
    package_version: str

    def __post_init__(self) -> None:
        if (
            type(self.python_implementation) is not str
            or not re.fullmatch(
                r"[A-Za-z][A-Za-z0-9_]{0,63}", self.python_implementation
            )
            or type(self.python_version) is not str
            or not _PYTHON_VERSION.fullmatch(self.python_version)
            or type(self.package_version) is not str
            or not self.package_version
            or self.package_version.strip() != self.package_version
        ):
            raise ValueError("invalid memory runtime requirements")


@dataclass(frozen=True, slots=True)
class MemoryRunPlan:
    manifest_id: str
    experiment_id: str
    partition: str
    methods: tuple[MemoryMethodSpec, ...]
    method_seeds: tuple[int, ...]
    source: MemoryCodeFingerprint
    runtime: MemoryRuntimeRequirements
    budget: MemoryRunBudget = field(default_factory=MemoryRunBudget)
    schema_version: int = MEMORY_PLAN_SCHEMA_VERSION
    stage: str = "development_replay"
    protocol_id: str = MEMORY_PROTOCOL_ID
    baseline_version: str = MEMORY_BASELINE_VERSION
    action_space_id: str = MEMORY_ACTION_SPACE_ID
    aggregation_policy: str = MEMORY_AGGREGATION_POLICY
    comparison_policy: str = MEMORY_COMPARISON_POLICY
    report_schema_version: int = MEMORY_REPORT_SCHEMA_VERSION
    execution_policy: str = MEMORY_EXECUTION_POLICY

    @property
    def plan_id(self) -> str:
        return _digest(_plan_content(self))


def _plain(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: _plain(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Mapping):
        if any(type(key) is not str for key in value):
            raise ValueError("memory plan mapping keys must be strings")
        return {key: _plain(item) for key, item in value.items()}
    if type(value) is tuple:
        return [_plain(item) for item in value]
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise ValueError(f"unsupported memory plan value type: {type(value).__name__}")


def _plan_content(plan: MemoryRunPlan) -> dict[str, Any]:
    if type(plan) is not MemoryRunPlan:
        raise ValueError("expected a typed MemoryRunPlan")
    content = _plain(plan)
    content["source"]["source_id"] = plan.source.source_id
    return content


def memory_plan_payload(plan: MemoryRunPlan) -> dict[str, Any]:
    """Return a detached, JSON-compatible complete artifact including its hash."""
    _validate_schema(plan)
    return {**_plan_content(plan), "plan_id": plan.plan_id}


def _walk_sources(directory: Traversable, prefix: str = "") -> list[tuple[str, str]]:
    result = []
    for item in sorted(directory.iterdir(), key=lambda entry: entry.name):
        if item.name.startswith(".") or item.name == "__pycache__":
            continue
        relative = f"{prefix}{item.name}"
        if item.is_dir():
            result.extend(_walk_sources(item, f"{relative}/"))
        elif _source_path(relative):
            # Universal newline normalization makes Windows checkout and Linux
            # wheel/container source identities independent of Git's autocrlf.
            normalized = item.read_bytes().decode("utf-8").replace("\r\n", "\n")
            normalized = normalized.replace("\r", "\n")
            result.append(
                (relative, hashlib.sha256(normalized.encode("utf-8")).hexdigest())
            )
    return result


def capture_memory_source() -> MemoryCodeFingerprint:
    """Hash currently installed memory modules without Git or absolute path identity."""
    return MemoryCodeFingerprint(
        tuple(sorted(_walk_sources(importlib.resources.files("llm_design_bench"))))
    )


def capture_memory_runtime() -> MemoryRuntimeRequirements:
    return MemoryRuntimeRequirements(
        python_implementation=platform.python_implementation(),
        python_version=platform.python_version(),
        package_version=importlib.metadata.version("llm-design-bench"),
    )


def _validate_schema(plan: MemoryRunPlan) -> None:
    if type(plan) is not MemoryRunPlan:
        raise ValueError("expected a typed MemoryRunPlan")
    fixed: dict[str, object] = {
        "schema_version": MEMORY_PLAN_SCHEMA_VERSION,
        "stage": "development_replay",
        "protocol_id": MEMORY_PROTOCOL_ID,
        "baseline_version": MEMORY_BASELINE_VERSION,
        "action_space_id": MEMORY_ACTION_SPACE_ID,
        "aggregation_policy": MEMORY_AGGREGATION_POLICY,
        "comparison_policy": MEMORY_COMPARISON_POLICY,
        "report_schema_version": MEMORY_REPORT_SCHEMA_VERSION,
        "execution_policy": MEMORY_EXECUTION_POLICY,
    }
    for name, expected in fixed.items():
        value = getattr(plan, name)
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"unsupported memory plan field: {name}")
    _hash_string(plan.manifest_id, "manifest_id")
    if (
        type(plan.experiment_id) is not str
        or not _IDENTIFIER.fullmatch(plan.experiment_id)
        or plan.experiment_id.lower() in _RESERVED_IDENTIFIERS
    ):
        raise ValueError("experiment_id must be a safe 1-128 character identifier")
    if type(plan.partition) is not str or plan.partition not in (
        "validation",
        "holdout",
    ):
        raise ValueError("memory plan partition must be validation or holdout")
    if (
        type(plan.methods) is not tuple
        or not plan.methods
        or any(type(method) is not MemoryMethodSpec for method in plan.methods)
    ):
        raise ValueError("methods must be a nonempty tuple of MemoryMethodSpec records")
    ids = tuple(method.method_id for method in plan.methods)
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate memory methods are not allowed")
    for method in plan.methods:
        MemoryMethodSpec(method.method_id, method.config)
    if (
        type(plan.method_seeds) is not tuple
        or not plan.method_seeds
        or any(type(seed) is not int or seed < 0 for seed in plan.method_seeds)
        or len(set(plan.method_seeds)) != len(plan.method_seeds)
    ):
        raise ValueError(
            "method_seeds must be a nonempty tuple of unique nonnegative integers"
        )
    for name, expected_type in (
        ("source", MemoryCodeFingerprint),
        ("runtime", MemoryRuntimeRequirements),
        ("budget", MemoryRunBudget),
    ):
        value = getattr(plan, name)
        if type(value) is not expected_type:
            raise ValueError(f"memory plan {name} must be a typed record")
        # Recheck nested invariants even for an in-memory, manually constructed
        # plan. There is no loose dataclass-to-dict coercion at this boundary.
        expected_type(
            **{item.name: getattr(value, item.name) for item in fields(value)}
        )
    _digest(_plan_content(plan))


def freeze_memory_plan(
    dataset: MemoryDataset,
    manifest: MemoryManifest,
    *,
    experiment_id: str,
    partition: str,
    methods: tuple[str, ...],
    method_seeds: tuple[int, ...],
) -> MemoryRunPlan:
    """Freeze an explicit baseline queue without changing or inferring its split."""
    validate_memory_manifest(manifest, dataset)
    if type(methods) is not tuple or not methods:
        raise ValueError("methods must be an explicit nonempty tuple")
    plan = MemoryRunPlan(
        manifest_id=manifest.manifest_id,
        experiment_id=experiment_id,
        partition=partition,
        methods=tuple(MemoryMethodSpec(method_id) for method_id in methods),
        method_seeds=method_seeds,
        source=capture_memory_source(),
        runtime=capture_memory_runtime(),
    )
    _validate_schema(plan)
    return plan


def validate_memory_plan(
    plan: MemoryRunPlan,
    dataset: MemoryDataset,
    manifest: MemoryManifest,
    *,
    check_runtime: bool = True,
) -> None:
    """Always check source data; require matching installed code/runtime to execute."""
    if type(check_runtime) is not bool:
        raise ValueError("check_runtime must be boolean")
    validate_memory_manifest(manifest, dataset)
    _validate_schema(plan)
    if plan.manifest_id != manifest.manifest_id:
        raise ValueError("memory plan belongs to a different manifest")
    if check_runtime and plan.source != capture_memory_source():
        raise ValueError("memory source changed; freeze a new plan before execution")
    if check_runtime and plan.runtime != capture_memory_runtime():
        raise ValueError(
            "memory runtime changed; use the frozen Python/package versions"
        )


def save_memory_plan(plan: MemoryRunPlan, path: str | Path) -> Path:
    """Write once under the shared directory lock; an existing plan is immutable."""
    payload = memory_plan_payload(plan)
    target = Path(path)
    with result_directory_lock(target.parent):
        atomic_json(target, payload, replace=False)
    return target


def _object(value: Any, expected_keys: set[str], label: str) -> dict[str, Any]:
    if type(value) is not dict or set(value) != expected_keys:
        raise ValueError(f"unknown memory plan {label} schema")
    return value


def _load_source(value: Any) -> MemoryCodeFingerprint:
    raw = _object(value, {"files", "hash_policy", "source_id"}, "source")
    if type(raw["files"]) is not list or any(
        type(row) is not list or len(row) != 2 for row in raw["files"]
    ):
        raise ValueError("unknown memory source inventory schema")
    source = MemoryCodeFingerprint(
        files=tuple((row[0], row[1]) for row in raw["files"]),
        hash_policy=raw["hash_policy"],
    )
    if type(raw["source_id"]) is not str or raw["source_id"] != source.source_id:
        raise ValueError("memory source content hash mismatch")
    return source


def load_memory_plan(
    path: str | Path,
    dataset: MemoryDataset,
    manifest: MemoryManifest,
    *,
    check_runtime: bool = True,
) -> MemoryRunPlan:
    """Load an exact, strictly typed schema; hashes are integrity, not signatures."""
    raw = read_json_object(Path(path).read_bytes())
    _object(
        raw, {item.name for item in fields(MemoryRunPlan)} | {"plan_id"}, "top-level"
    )
    content = {key: value for key, value in raw.items() if key != "plan_id"}
    if type(raw["plan_id"]) is not str or raw["plan_id"] != _digest(content):
        raise ValueError("memory plan content hash mismatch")
    if type(raw["methods"]) is not list or type(raw["method_seeds"]) is not list:
        raise ValueError("memory methods and seeds must be JSON arrays")
    methods = tuple(
        MemoryMethodSpec(**_object(row, {"method_id", "config"}, "method"))
        for row in raw["methods"]
    )
    runtime = MemoryRuntimeRequirements(
        **_object(
            raw["runtime"],
            {item.name for item in fields(MemoryRuntimeRequirements)},
            "runtime",
        )
    )
    budget = MemoryRunBudget(
        **_object(
            raw["budget"], {item.name for item in fields(MemoryRunBudget)}, "budget"
        )
    )
    plan = MemoryRunPlan(
        **{
            key: value
            for key, value in content.items()
            if key not in ("methods", "method_seeds", "source", "runtime", "budget")
        },
        methods=methods,
        method_seeds=tuple(raw["method_seeds"]),
        source=_load_source(raw["source"]),
        runtime=runtime,
        budget=budget,
    )
    validate_memory_plan(plan, dataset, manifest, check_runtime=check_runtime)
    if memory_plan_payload(plan) != raw:
        raise ValueError("noncanonical memory plan payload")
    return plan
