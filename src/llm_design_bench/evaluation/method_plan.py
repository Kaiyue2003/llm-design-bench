"""Shared method configuration and pilot checks for frozen offline experiments."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from llm_design_bench.evaluation.plan_types import (
    MethodPlanEntry,
    MethodRequest,
    PackageSourceIdentity,
)
from llm_design_bench.evaluation.run_artifacts import verify_successful_attempt
from llm_design_bench.evaluation.seed_runner import MethodSpec, resolved_method_config
from llm_design_bench.evaluation.unified_report import BenchmarkTaskSpec
from llm_design_bench.optimizers.registry import make_method

DOUBLE_METHODS = frozenset({"bo_qei", "ga_on_gp", "bdi"})


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def package_source_identity() -> PackageSourceIdentity:
    """Hash installed Python sources; commit alone cannot identify dirty code."""
    package = Path(__file__).resolve().parents[1]
    sources = {
        path.relative_to(package).as_posix(): hashlib.sha256(
            path.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for path in sorted(package.rglob("*.py"))
    }
    checkout = package.parent.parent
    commit = None
    dirty = None
    if (checkout / ".git").exists():
        try:
            prefix = ["git", "-c", f"safe.directory={checkout.as_posix()}"]
            commit = subprocess.check_output(
                [*prefix, "rev-parse", "HEAD"],
                cwd=checkout,
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=10,
            ).strip()
            dirty = bool(
                subprocess.check_output(
                    [*prefix, "status", "--porcelain"],
                    cwd=checkout,
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                ).strip()
            )
        except (OSError, subprocess.SubprocessError):
            pass
    return {"sha256": _digest(sources), "git_commit": commit, "git_dirty": dirty}


def _validate_name(value: str, name: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"{name} must use letters, digits, underscores, dots or hyphens")


def resolve_method_entries(
    methods: Sequence[MethodRequest], *, experiment_id: str
) -> list[MethodPlanEntry]:
    """Expand and round-trip constructor defaults for both frozen protocols."""
    _validate_name(experiment_id, "experiment_id")
    if not methods:
        raise ValueError("select at least one method with explicit kwargs")
    entries: list[MethodPlanEntry] = []
    for entry in methods:
        if not isinstance(entry, Mapping):
            raise TypeError("each method must be an object")
        if set(entry) - {"method_id", "kwargs", "run_id"}:
            raise ValueError("method entries allow only method_id, kwargs and run_id")
        if "method_id" not in entry or "kwargs" not in entry:
            raise ValueError("each method requires method_id and explicit kwargs")
        method_id = entry["method_id"]
        run_id = entry.get("run_id", method_id)
        _validate_name(method_id, "method_id")
        _validate_name(run_id, "run_id")
        if not isinstance(entry["kwargs"], Mapping):
            raise TypeError("method kwargs must be an object")
        requested = json.loads(_canonical(dict(entry["kwargs"])))
        method = make_method(method_id, **requested)
        resolved = json.loads(_canonical(resolved_method_config(method, requested)))
        # Ensure the saved JSON is executable without implicit constructor defaults.
        replay = make_method(method_id, **resolved)
        if _canonical(resolved_method_config(replay, resolved)) != _canonical(resolved):
            raise ValueError(f"method {method_id!r} does not round-trip its config")
        entries.append(
            {
                "method_id": method_id,
                "run_id": run_id,
                "requested_kwargs": requested,
                "kwargs": resolved,
                "dtype": "float64" if method_id in DOUBLE_METHODS else "float32",
            }
        )
    if len({entry["run_id"] for entry in entries}) != len(entries):
        raise ValueError("method run_id values must be unique")
    return entries


def save_method_plan(plan: Mapping[str, object], path: str | Path) -> Path:
    """Write a new plan; never overwrite an existing frozen configuration."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(plan, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return output


def select_method_seeds(
    phase: str, required: tuple[int, ...], seeds: Sequence[int] | None
) -> tuple[int, ...]:
    """Reject invalid shards before loading task data or initializing a GPU."""
    selected = required if seeds is None else tuple(seeds)
    if not selected or any(seed not in required for seed in selected):
        raise ValueError(f"{phase} seeds must be a non-empty subset of {required}")
    if len(set(selected)) != len(selected):
        raise ValueError(f"{phase} seeds must be unique")
    return selected


def select_method_specs(
    entries: Sequence[MethodPlanEntry], run_ids: Sequence[str] | None = None
) -> list[MethodSpec]:
    """Select frozen methods in request order and restore their protocol dtypes."""
    available = {entry["run_id"]: entry for entry in entries}
    chosen = list(available) if run_ids is None else list(run_ids)
    if not chosen or len(set(chosen)) != len(chosen) or set(chosen) - set(available):
        raise ValueError("select unique run IDs present in the frozen plan")
    return [
        MethodSpec(
            available[name]["method_id"],
            available[name]["kwargs"],
            run_id=name,
            dtype=getattr(torch, available[name]["dtype"]),
        )
        for name in chosen
    ]


def require_pilots(
    results_dir: str | Path | None,
    plan_id: str,
    tasks: Sequence[BenchmarkTaskSpec],
    specs: Sequence[MethodSpec],
) -> None:
    if results_dir is None:
        raise ValueError("formal runs require pilot_results from the same frozen plan")
    path = Path(results_dir) / "method_seed_results.csv"
    if not path.is_file():
        raise ValueError("pilot method_seed_results.csv is missing")
    frame = pd.read_csv(path)
    required = {
        "task_id",
        "run_id",
        "method_seed",
        "phase",
        "status",
        "provenance_json",
        "artifact_relative_dir",
    }
    if not required.issubset(frame.columns):
        raise ValueError("pilot results do not have the frozen-protocol schema")
    for task in tasks:
        for spec in specs:
            rows = frame[
                (frame["task_id"] == task.task_id)
                & (frame["run_id"] == spec.run_id)
                & (frame["method_seed"] == 0)
                & (frame["phase"] == "pilot")
            ]
            if len(rows) != 1 or rows.iloc[0]["status"] != "success":
                raise ValueError(f"successful seed-0 pilot missing: {task.task_id}/{spec.run_id}")
            provenance = json.loads(rows.iloc[0]["provenance_json"])
            if provenance.get("plan_id") != plan_id:
                raise ValueError("pilot was run under a different frozen plan")
            root = Path(results_dir).resolve()
            relative = rows.iloc[0]["artifact_relative_dir"]
            if not isinstance(relative, str):
                raise TypeError("pilot is missing its artifact location")
            artifact = (root / relative).resolve()
            if not artifact.is_relative_to(root):
                raise ValueError("pilot artifact path must stay inside its results directory")
            manifest, saved = verify_successful_attempt(artifact)
            logical = manifest["logical_config"]
            expected = {
                "phase": "pilot",
                "method_seed": 0,
                "candidate_budget": 128,
                "task_id": task.task_id,
                "run_id": spec.run_id,
                "method_id": spec.method_id,
                "dtype": str(spec.dtype),
            }
            if any(logical.get(key) != value for key, value in expected.items()):
                raise ValueError("pilot artifact configuration does not match the frozen plan")
            if json.loads(logical["method_config_json"]) != spec.kwargs:
                raise ValueError("pilot method budget does not match the frozen plan")
            if json.loads(logical["provenance_json"]).get("plan_id") != plan_id:
                raise ValueError("pilot artifact belongs to a different frozen plan")
            if saved["status"] != "success":
                raise ValueError("pilot artifacts do not contain a complete successful result")
