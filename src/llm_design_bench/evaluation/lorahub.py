"""Frozen per-task Bottom 40% data and raw-accuracy evaluation adapters."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from llm_design_bench.evaluation.run_artifacts import (
    atomic_json,
    atomic_npz,
    file_sha256,
)
from llm_design_bench.evaluation.unified_report import BenchmarkTaskSpec, BenchmarkTrial
from llm_design_bench.problem import OfflineProblem, ProblemMetadata
from llm_design_bench.tasks.lorahub import (
    BOUND,
    DIMENSION,
    TASKS,
    TOTAL,
    VISIBLE,
    LoRAHubTask,
    Oracle,
    validate_accuracy,
)

TIE_SEED = 43
PROTOCOL = "lorahub_bbh_bottom40_v1"


def bottom40(raw: np.ndarray) -> tuple[np.ndarray, dict]:
    validate_accuracy(raw, TOTAL)
    cutoff = np.partition(raw, VISIBLE - 1)[VISIBLE - 1]
    below = np.flatnonzero(raw < cutoff)
    tied = np.flatnonzero(raw == cutoff)
    if not len(below) or cutoff >= raw.max():
        raise ValueError("Need variable visible utility and hidden higher scores")
    count = VISIBLE - len(below)
    rng = np.random.Generator(np.random.PCG64(TIE_SEED))
    ids = np.sort(np.concatenate((below, rng.choice(tied, count, replace=False))))
    return ids, {
        "cutoff": float(cutoff),
        "ties": len(tied),
        "selected_ties": count,
        "minimum": float(raw.min()),
        "maximum": float(raw.max()),
    }


def _identity(manifest: dict) -> str:
    return hashlib.sha256(
        json.dumps(manifest, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def freeze_lorahub(
    root: Path, designs: np.ndarray, scores: dict[str, np.ndarray], *, source: dict
) -> str:
    """Only visible/*.npz is distributed to optimizers. All row IDs stay private."""
    if (
        designs.shape != (TOTAL, DIMENSION)
        or not np.isfinite(designs).all()
        or np.any(np.abs(designs) > BOUND)
        or set(scores) != set(TASKS)
    ):
        raise ValueError("Expected 10,000 aligned Date and Color records")
    splits = {name: bottom40(scores[name]) for name in TASKS}
    root.mkdir(parents=True, exist_ok=False)
    (root / "visible").mkdir()
    private = root / "evaluator"
    private.mkdir()
    manifest = {"protocol": PROTOCOL, "tie_seed": TIE_SEED, "source": source, "tasks": {}}
    for name, (ids, stats) in splits.items():
        raw = scores[name]
        visible = root / "visible" / f"{name}.npz"
        reference = private / f"{name}.npy"
        atomic_npz(
            visible,
            task=np.array(name),
            designs=designs[ids],
            utility=(raw[ids] - raw.min()) / np.ptp(raw),
        )
        np.save(reference, raw, allow_pickle=False)
        manifest["tasks"][name] = dict(
            **stats,
            row_ids=ids.tolist(),
            visible_sha256=file_sha256(visible),
            reference_sha256=file_sha256(reference),
        )
    identity = _identity(manifest)
    atomic_json(private / "manifest.json", dict(manifest, manifest_id=identity))
    return identity


def verify_lorahub(root: Path) -> str:
    record = json.loads((root / "evaluator" / "manifest.json").read_bytes())
    identity = record.pop("manifest_id")
    if (
        record["protocol"] != PROTOCOL
        or record["tie_seed"] != TIE_SEED
        or identity != _identity(record)
    ):
        raise ValueError("LoRAHub manifest mismatch")
    for name in TASKS:
        entry = record["tasks"][name]
        if entry["visible_sha256"] != file_sha256(root / "visible" / f"{name}.npz") or entry[
            "reference_sha256"
        ] != file_sha256(root / "evaluator" / f"{name}.npy"):
            raise ValueError(f"LoRAHub data hash mismatch for {name}")
    return identity


class _AccuracyEvaluator:
    """The shared runner needs raw utility to report both accuracy and refnorm."""

    def __init__(self, task: LoRAHubTask):
        self.at_target_fidelity = task.at_target_fidelity
        self.predict = task.accuracy


def make_lorahub_task_spec(
    task: str, *, data_root: str | Path, oracle: Oracle
) -> BenchmarkTaskSpec:
    root = Path(data_root)
    identity = verify_lorahub(root)
    adapter = LoRAHubTask(task, data_root=root, oracle=oracle)
    raw = adapter.reference()
    ids, stats = bottom40(raw)
    if not np.array_equal(adapter.logged_y, (raw[ids] - raw.min()) / np.ptp(raw)):
        raise ValueError("Visible utility does not match the full reference")
    problem = OfflineProblem.from_task(
        adapter,
        dtype=torch.float64,
        metadata=ProblemMetadata(
            task_name=adapter.name,
            objective_name="exact_match_accuracy",
            source="lorahub",
            extra={"training_utility_transform": "reference_minmax"},
        ),
    )
    trial = BenchmarkTrial(
        evaluator_task=_AccuracyEvaluator(adapter),
        problem=problem,
        reference_utility=raw,
        d_best_utility=stats["cutoff"],
    )
    return BenchmarkTaskSpec(
        task_id=adapter.name,
        display_name=f"LoRAHub {task.title()}",
        suite="lorahub",
        category="bbh",
        category_display_name="BIG-Bench Hard",
        trial_factory=lambda seed: trial,
        normalization_reference_id=f"{adapter.name}_full_{identity}",
    )
