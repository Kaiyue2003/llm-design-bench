"""Frozen per-task Bottom 40% data and validation of evaluator-owned inputs."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from llm_design_bench.evaluation.run_artifacts import (
    atomic_json,
    atomic_npz,
    file_sha256,
)
from llm_design_bench.tasks.lorahub import (
    BOUND,
    BUNDLED_SHA256,
    DIMENSION,
    LORAHUB_TASKS,
    TASKS,
    TIE_SEED,
    TOTAL,
    bottom40,
    normalize_accuracy,
    open_bundled_log,
    validate_weights,
)

PROTOCOL = "lorahub_bottom40_v2"


def _identity(manifest: dict) -> str:
    return hashlib.sha256(
        json.dumps(manifest, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def freeze_lorahub(
    root: Path, designs: np.ndarray, scores: dict[str, np.ndarray], *, source: dict
) -> str:
    """Only visible/*.npz is distributed to optimizers. All row IDs stay private."""
    if designs.shape != (TOTAL, DIMENSION) or set(scores) != set(TASKS):
        raise ValueError("Expected 10,000 aligned LoRAHub task records")
    validate_weights(designs)
    from llm_design_bench.tasks.lorahub import LORAHUB_TASKS

    splits = {
        name: bottom40(
            scores[name], discrete_questions=LORAHUB_TASKS[name].discrete_questions
        )
        for name in TASKS
    }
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
            utility=normalize_accuracy(raw[ids], raw),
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
        visible = root / "visible" / f"{name}.npz"
        reference = root / "evaluator" / f"{name}.npy"
        if entry["visible_sha256"] != file_sha256(visible) or entry[
            "reference_sha256"
        ] != file_sha256(reference):
            raise ValueError(f"LoRAHub data hash mismatch for {name}")
    return identity


def read_lorahub_scores(path: Path, source: dict) -> dict[str, np.ndarray]:
    """Match each score to its named BBH task, independent of column order."""
    if path.suffix == ".npy":
        complete = json.loads(path.with_name("complete.json").read_bytes())
        if (
            complete["scores_sha256"] != file_sha256(path)
            or complete["x_sha256"] != source["sha256"]
            or complete["tasks"] != source["tasks"]
        ):
            raise ValueError("Scores do not belong to the completed design")
        scores = np.load(path, allow_pickle=False)
        if scores.shape != (TOTAL, len(source["tasks"])):
            raise ValueError("Incomplete score matrix")
        columns = source["tasks"]
        if len(set(columns)) != len(columns):
            raise ValueError("Duplicate task names in score matrix")
        return {
            name: scores[:, columns.index(spec.bbh_name)] for name, spec in LORAHUB_TASKS.items()
        }
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [row["point_id"] for row in rows] != list(map(str, range(TOTAL))):
        raise ValueError("Expected each point_id once in X.npy order")
    return {
        name: np.array([float(row[spec.score_column]) for row in rows])
        for name, spec in LORAHUB_TASKS.items()
    }


def prepare_lorahub_manifest(
    source: Path | None, output: Path, *, scores: Path | None = None
) -> str:
    """Import a complete uniform design without loading any model weights."""
    from llm_design_bench.tasks.lorahub_assets import LOCK

    if source is None:
        if scores is not None:
            raise ValueError("--scores requires an explicit --source")
        with open_bundled_log() as log:
            return freeze_lorahub(
                output,
                log["designs"],
                {name: log[spec.score_column] for name, spec in LORAHUB_TASKS.items()},
                source={
                    "archive_sha256": BUNDLED_SHA256,
                    "adapters_sha256": LOCK["adapter_files_sha256"],
                    "base": LOCK["base"],
                },
            )

    manifest = json.loads((source / "dataset_manifest.json").read_bytes())
    x = source / "X.npy"
    designs = np.load(x, allow_pickle=False)
    columns = manifest["tasks"]
    expected = {spec.bbh_name for spec in LORAHUB_TASKS.values()}
    if (
        manifest["sha256"] != file_sha256(x)
        or not expected.issubset(columns)
        or len(columns) != len(set(columns))
        or manifest["adapters"] != LOCK["adapters"]
        or manifest["sampling"] != "uniform"
        or manifest["dataset_seed"] != 42
        or manifest["generator"] != "PCG64"
        or manifest["shape"] != list(designs.shape)
        or manifest["dtype"] != "float64"
        or designs.dtype != np.float64
        or (manifest["lower"], manifest["upper"]) != (-BOUND, BOUND)
    ):
        raise ValueError("Wrong LoRAHub design, adapter order or tasks")
    scores = scores or source / "scores.npy"
    return freeze_lorahub(
        output,
        designs,
        read_lorahub_scores(scores, manifest),
        source={
            "x_sha256": manifest["sha256"],
            "scores_sha256": file_sha256(scores),
            "adapters_sha256": LOCK["adapter_files_sha256"],
            "base": LOCK["base"],
        },
    )
