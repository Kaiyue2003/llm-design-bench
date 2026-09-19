"""Immutable logical identities and attempt receipts for memory replay runs."""

from __future__ import annotations

import platform
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from llm_design_bench.evaluation.memory_decisions import load_memory_decisions
from llm_design_bench.evaluation.memory_plan import MemoryRunPlan
from llm_design_bench.evaluation.memory_protocol import MemoryManifest
from llm_design_bench.evaluation.memory_replay_io import verify_memory_replay
from llm_design_bench.evaluation.memory_replay_types import MemoryDecisionBatch
from llm_design_bench.evaluation.memory_report import MemoryReplayReport
from llm_design_bench.evaluation.run_artifacts import file_sha256
from llm_design_bench.tasks._memory_archive import read_json_object
from llm_design_bench.tasks.memory_types import MemoryDataset

_ATTEMPT_NAME = re.compile(r"[0-9a-f]{32}\Z")


@dataclass(frozen=True, slots=True)
class MemoryRunOutcome:
    method_id: str
    method_seed: int
    directory: Path
    report: MemoryReplayReport
    reused: bool


def run_identity(plan: MemoryRunPlan, method_id: str, seed: int) -> dict[str, object]:
    return {
        "schema_version": 1,
        "stage": "development_replay",
        "plan_id": plan.plan_id,
        "manifest_id": plan.manifest_id,
        "method_id": method_id,
        "method_seed": seed,
        "partition": plan.partition,
    }


def runtime_record() -> dict[str, str]:
    """Operational details, separate from portable source/Python requirements."""
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }


def checked_choices(
    path: Path,
    dataset: MemoryDataset,
    manifest: MemoryManifest,
    identity: dict[str, object],
) -> MemoryDecisionBatch:
    batch = load_memory_decisions(path, dataset=dataset, manifest=manifest)
    for field in ("manifest_id", "partition", "method_id", "method_seed"):
        if getattr(batch, field) != identity[field]:
            raise ValueError(f"committed choices disagree with frozen run: {field}")
    return batch


def attempt_directories(logical: Path) -> tuple[Path, ...]:
    root = logical / "attempts"
    if not root.exists():
        return ()
    attempts = tuple(sorted(root.iterdir()))
    if any(not p.is_dir() or not _ATTEMPT_NAME.fullmatch(p.name) for p in attempts):
        raise ValueError("unexpected entry in memory attempt directory; inspect it")
    return attempts


def check_logical_identity(logical: Path, identity: dict[str, object]) -> None:
    if read_json_object((logical / "identity.json").read_bytes()) != identity:
        raise ValueError("memory result directory belongs to a different frozen run")


def completion_record(
    attempt: Path, choices: Path, identity: dict[str, object], decision_id: str
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "status": "complete",
        "identity": identity,
        "decision_id": decision_id,
        "intent_sha256": file_sha256(attempt / "intent.json"),
        "choices_sha256": file_sha256(choices),
        "replay_completion_sha256": file_sha256(attempt / "replay" / "completion.json"),
    }


def completed_outcome(
    logical: Path,
    dataset: MemoryDataset,
    manifest: MemoryManifest,
    identity: dict[str, object],
) -> MemoryRunOutcome | None:
    """Verify a sole completed attempt; corrupted success is never retried away."""
    check_logical_identity(logical, identity)
    attempts = attempt_directories(logical)
    completed = [p for p in attempts if (p / "completion.json").exists()]
    if len(completed) > 1:
        raise ValueError("multiple completed attempts for one frozen memory run")
    # An intent-only or empty directory can be an interrupted dispatch. Keep it.
    for attempt in attempts:
        path = attempt / "intent.json"
        if path.exists():
            intent = read_json_object(path.read_bytes())
            if (
                set(intent) != {"schema_version", "identity", "runtime", "retry_reason"}
                or type(intent["schema_version"]) is not int
                or intent["schema_version"] != 1
                or intent["identity"] != identity
                or type(intent["runtime"]) is not dict
                or set(intent["runtime"]) != {"python", "platform", "machine"}
                or any(type(v) is not str for v in intent["runtime"].values())
                or not (
                    intent["retry_reason"] is None
                    or type(intent["retry_reason"]) is str
                )
            ):
                raise ValueError(
                    "memory attempt intent has an invalid identity or schema"
                )
        elif (attempt / "completion.json").exists():
            raise ValueError("completed memory attempt has no intent")
    choices = logical / "choices" / "decisions.json"
    if not completed:
        if choices.exists():
            checked_choices(choices, dataset, manifest, identity)
        elif any((p / "replay").exists() for p in attempts):
            raise ValueError(
                "saved choices are missing after replay started; do not resample"
            )
        return None
    attempt = completed[0]
    batch = checked_choices(choices, dataset, manifest, identity)
    receipt = read_json_object((attempt / "completion.json").read_bytes())
    expected = completion_record(attempt, choices, identity, batch.decision_id)
    # JSON booleans must not pass as integer schema versions through Python equality.
    if type(receipt.get("schema_version")) is not int or receipt != expected:
        raise ValueError("memory attempt completion hash or identity mismatch")
    replayed = checked_choices(
        attempt / "replay" / "decisions.json", dataset, manifest, identity
    )
    if replayed != batch:
        raise ValueError("replayed decisions differ from committed run choices")
    report = verify_memory_replay(
        attempt / "replay", dataset=dataset, manifest=manifest
    )
    return MemoryRunOutcome(
        method_id=batch.method_id,
        method_seed=batch.method_seed,
        directory=attempt / "replay",
        report=report,
        reused=True,
    )
