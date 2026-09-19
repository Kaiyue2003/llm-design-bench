"""Persist committed-choice replay and verify reports against their source data.

This is not a training scheduler or automatic retry mechanism. Each output
directory is reserved once; interrupted directories remain inspectable. A caller
can replay the same saved choices into a new directory without resampling them.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from llm_design_bench.evaluation.memory_decisions import load_memory_decisions
from llm_design_bench.evaluation.memory_protocol import MemoryManifest
from llm_design_bench.evaluation.memory_replay import replay_memory_decisions
from llm_design_bench.evaluation.memory_replay_types import (
    MemoryDecisionBatch,
    MemoryReplayResult,
)
from llm_design_bench.evaluation.memory_report import (
    MemoryReplayReport,
    summarize_memory_replay,
)
from llm_design_bench.evaluation.run_artifacts import (
    atomic_bytes,
    result_directory_lock,
)
from llm_design_bench.tasks._memory_archive import read_json_object
from llm_design_bench.tasks.memory_types import MemoryDataset

_ARTIFACT_NAMES = frozenset(
    {
        "decisions.json",
        "replay.json",
        "report.json",
        "observations.csv",
        "parents.csv",
        "tasks.csv",
        "summary.csv",
    }
)
_COMPLETION_SCHEMA = 1


def _json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _decision_bytes(batch: MemoryDecisionBatch) -> bytes:
    return _json_bytes({**asdict(batch), "decision_id": batch.decision_id})


def _flatten(row: Mapping[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for name, value in row.items():
        if name == "metrics":
            flat.update(value)
        elif name == "coverage":
            flat.update(
                {
                    key if key == "coverage" else key + "_observations": item
                    for key, item in value.items()
                }
            )
        else:
            flat[name] = value
    return flat


def _csv_bytes(rows: Sequence[Mapping[str, Any]], metadata: Mapping[str, Any]) -> bytes:
    if not rows:
        raise ValueError("memory replay report must not contain empty result tables")
    records = [{**metadata, **_flatten(row)} for row in rows]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    for row in records:
        writer.writerow(
            {
                name: json.dumps(value, ensure_ascii=False, allow_nan=False)
                if isinstance(value, (tuple, list, dict))
                else value
                for name, value in row.items()
            }
        )
    return buffer.getvalue().encode("utf-8")


def _payloads(
    batch: MemoryDecisionBatch,
    result: MemoryReplayResult,
    report: MemoryReplayReport,
) -> dict[str, bytes]:
    result_data = asdict(result)
    report_data = asdict(report)
    metadata = {
        name: report_data[name]
        for name in (
            "manifest_id",
            "decision_id",
            "partition",
            "method_id",
            "method_seed",
            "aggregation_policy",
            "comparison_policy",
        )
    }
    return {
        "decisions.json": _decision_bytes(batch),
        "replay.json": _json_bytes(result_data),
        "report.json": _json_bytes(report_data),
        "observations.csv": _csv_bytes(result_data["observations"], metadata),
        "parents.csv": _csv_bytes(report_data["parents"], metadata),
        "tasks.csv": _csv_bytes(report_data["tasks"], metadata),
        "summary.csv": _csv_bytes(report_data["agents"], metadata),
    }


def _completion(
    batch: MemoryDecisionBatch, payloads: Mapping[str, bytes]
) -> dict[str, Any]:
    return {
        "schema_version": _COMPLETION_SCHEMA,
        "stage": "development_replay",
        "status": "complete",
        "manifest_id": batch.manifest_id,
        "decision_id": batch.decision_id,
        "artifact_sha256": {
            name: hashlib.sha256(value).hexdigest()
            for name, value in sorted(payloads.items())
        },
    }


def evaluate_saved_memory_decisions(
    dataset: MemoryDataset,
    manifest: MemoryManifest,
    decision_path: str | Path,
    output_directory: str | Path,
) -> MemoryReplayReport:
    """Score an already committed choice file and publish a complete audited run.

    The decision copy is durable before score lookup. Completion is written last.
    Existing output directories are never overwritten, even if interrupted.
    Missing logged observations are valid replay outcomes, not run failures.
    """
    batch = load_memory_decisions(decision_path, dataset=dataset, manifest=manifest)
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=False)
    with result_directory_lock(directory):
        atomic_bytes(directory / "decisions.json", _decision_bytes(batch))
        result = replay_memory_decisions(dataset, manifest, batch)
        report = summarize_memory_replay(result)
        payloads = _payloads(batch, result, report)
        for name, value in payloads.items():
            if name != "decisions.json":
                atomic_bytes(directory / name, value)
        atomic_bytes(
            directory / "completion.json", _json_bytes(_completion(batch, payloads))
        )
    return report


def verify_memory_replay(
    directory: str | Path,
    *,
    dataset: MemoryDataset,
    manifest: MemoryManifest,
) -> MemoryReplayReport:
    """Verify completeness, fixed artifact hashes, AND recomputed source scores.

    Hashes establish integrity, not authenticity. Replaying the saved decisions
    prevents altered scores/counts from passing merely by re-signing JSON files.
    Only the fixed filenames below are read; metadata cannot redirect file reads.
    """
    path = Path(directory)
    if not path.is_dir():
        raise ValueError("memory replay output directory does not exist")
    with result_directory_lock(path):
        if not (path / "completion.json").is_file():
            raise ValueError("memory replay is incomplete: completion.json is missing")
        completion = read_json_object((path / "completion.json").read_bytes())
        hashes = completion.get("artifact_sha256")
        if type(hashes) is not dict or set(hashes) != _ARTIFACT_NAMES:
            raise ValueError(
                "memory replay artifact inventory is incomplete or unknown"
            )
        saved = {}
        for name in sorted(_ARTIFACT_NAMES):
            if not (path / name).is_file():
                raise ValueError(f"memory replay artifact is missing: {name}")
            saved[name] = (path / name).read_bytes()
            if hashlib.sha256(saved[name]).hexdigest() != hashes[name]:
                raise ValueError(f"memory replay artifact hash mismatch: {name}")
        batch = load_memory_decisions(
            path / "decisions.json", dataset=dataset, manifest=manifest
        )
        result = replay_memory_decisions(dataset, manifest, batch)
        report = summarize_memory_replay(result)
        expected = _payloads(batch, result, report)
        if saved != expected:
            raise ValueError(
                "saved memory replay artifacts disagree with recomputed source results"
            )
        if _json_bytes(completion) != _json_bytes(_completion(batch, expected)):
            raise ValueError("memory replay completion identity or schema mismatch")
    return report
