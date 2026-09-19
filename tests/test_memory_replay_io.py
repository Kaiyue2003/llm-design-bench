"""Audited replay from durable choices, interruption retention and verification."""

from __future__ import annotations

import csv
import hashlib
import json

import pytest
from memory_fixtures import write_memory_release

from llm_design_bench.evaluation import memory_replay_io as replay_io
from llm_design_bench.evaluation.memory_decisions import (
    prepare_memory_decisions,
    save_memory_decisions,
)
from llm_design_bench.evaluation.memory_protocol import (
    MemorySplitConfig,
    prepare_memory_manifest,
    selector_view,
)
from llm_design_bench.evaluation.run_artifacts import result_directory_lock
from llm_design_bench.optimizers.memory_baselines import select_memory_baseline
from llm_design_bench.tasks.memory_retrieval import load_memory_dataset


def _prepared(tmp_path, method_id="empty"):
    dataset = load_memory_dataset(write_memory_release(tmp_path, sol_missing=True))
    manifest = prepare_memory_manifest(
        dataset, MemorySplitConfig(0.5, 0.25, 5, ("deepseek", "sol"))
    )
    partition = next(
        part
        for part in ("train", "validation", "holdout")
        if "train/task-1" in getattr(manifest, part + "_task_ids")
    )
    view = selector_view(dataset, manifest, partition)
    batch = prepare_memory_decisions(
        dataset,
        manifest,
        partition=partition,
        method_id=method_id,
        method_seed=38,
        decisions=select_memory_baseline(
            view.queries, method_id=method_id, method_seed=38
        ),
    )
    path = save_memory_decisions(
        batch, tmp_path / "committed.json", dataset=dataset, manifest=manifest
    )
    return dataset, manifest, batch, path


def test_saved_decisions_replay_roundtrip_and_identical_new_directory(tmp_path):
    dataset, manifest, batch, path = _prepared(tmp_path)
    output = tmp_path / "replay"
    report = replay_io.evaluate_saved_memory_decisions(dataset, manifest, path, output)
    assert report == replay_io.verify_memory_replay(
        output, dataset=dataset, manifest=manifest
    )
    assert report.decision_id == batch.decision_id
    assert report.method_seed == 38
    deepseek, sol = report.agents
    assert deepseek.metrics.answer_f1 == sol.metrics.answer_f1 == 0.25
    assert (
        deepseek.metrics.reward_minus_paired_empty
        == sol.metrics.reward_minus_paired_empty
        == 0
    )
    assert deepseek.rank_eligible and not sol.rank_eligible
    assert sol.canonical_missing_count == 1 and sol.coverage.missing == 0
    assert sol.coverage.coverage == 1
    second = tmp_path / "replay-again"
    assert (
        replay_io.evaluate_saved_memory_decisions(dataset, manifest, path, second)
        == report
    )
    for file in output.iterdir():
        if file.name != ".suite.lock":
            assert file.read_bytes() == (second / file.name).read_bytes()
    with pytest.raises(FileExistsError):
        replay_io.evaluate_saved_memory_decisions(dataset, manifest, path, output)
    with (output / "summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert all(row["decision_id"] == batch.decision_id for row in rows)
    assert rows[1]["rank_eligible"] == "False"
    assert rows[1]["answer_f1"] == "0.25"
    with (output / "observations.csv").open(encoding="utf-8", newline="") as stream:
        observations = list(csv.DictReader(stream))
    assert all(json.loads(row["selected_memory_ids"]) == [] for row in observations)
    assert all(
        row["environment_seed"] == "3000" and row["method_seed"] == "38"
        for row in observations
    )


def test_choices_are_durable_before_first_score_lookup(tmp_path, monkeypatch):
    dataset, manifest, batch, path = _prepared(tmp_path)
    output = tmp_path / "replay"
    original = replay_io.replay_memory_decisions
    calls = []

    def check_commit(*args):
        raw = json.loads((output / "decisions.json").read_text())
        assert raw["decision_id"] == batch.decision_id
        assert not (output / "completion.json").exists()
        assert not (output / "report.json").exists()
        assert all(
            set(row) == {"agent", "context_id", "selected_memory_ids"}
            for row in raw["decisions"]
        )
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(replay_io, "replay_memory_decisions", check_commit)
    replay_io.evaluate_saved_memory_decisions(dataset, manifest, path, output)
    assert calls == [True]


def test_selected_missing_is_null_in_json_blank_in_csv_and_not_ranked(tmp_path):
    dataset, manifest, _, path = _prepared(tmp_path, "rank1")
    output = tmp_path / "missing"
    report = replay_io.evaluate_saved_memory_decisions(dataset, manifest, path, output)
    assert report.agents[0].metrics.answer_f1 == 0.25
    assert report.agents[1].metrics.answer_f1 is None
    assert not report.agents[1].rank_eligible
    assert report.agents[1].coverage.missing == 1
    raw = json.loads((output / "replay.json").read_text())
    missing = [row for row in raw["observations"] if row["status"] == "missing"]
    assert len(missing) == 1 and missing[0]["reward"] is None
    assert missing[0]["paired_delta"] is None
    with (output / "summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[1]["answer_f1"] == ""
    assert report == replay_io.verify_memory_replay(
        output, dataset=dataset, manifest=manifest
    )


@pytest.mark.parametrize(
    "artifact",
    [
        "observations.csv",
        "parents.csv",
        "tasks.csv",
        "summary.csv",
        "replay.json",
        "report.json",
    ],
)
def test_modified_results_are_rejected_even_with_recomputed_file_hash(
    tmp_path, artifact
):
    dataset, manifest, _, path = _prepared(tmp_path)
    output = tmp_path / "replay"
    replay_io.evaluate_saved_memory_decisions(dataset, manifest, path, output)
    target = output / artifact
    original = target.read_bytes()
    changed = original.replace(b"0.25", b"0.75", 1)
    assert changed != original
    target.write_bytes(changed)
    with pytest.raises(ValueError, match="hash mismatch"):
        replay_io.verify_memory_replay(output, dataset=dataset, manifest=manifest)
    completion_path = output / "completion.json"
    completion = json.loads(completion_path.read_text())
    completion["artifact_sha256"][artifact] = hashlib.sha256(changed).hexdigest()
    completion_path.write_text(json.dumps(completion), encoding="utf-8")
    with pytest.raises(ValueError, match="recomputed source"):
        replay_io.verify_memory_replay(output, dataset=dataset, manifest=manifest)


def test_interrupted_output_is_retained_and_never_silently_reused(
    tmp_path, monkeypatch
):
    dataset, manifest, batch, path = _prepared(tmp_path)
    output = tmp_path / "interrupted"
    original = replay_io.atomic_bytes

    def failing_write(target, value):
        if target.name == "summary.csv":
            raise OSError("simulated disk failure")
        return original(target, value)

    with monkeypatch.context() as patch:
        patch.setattr(replay_io, "atomic_bytes", failing_write)
        with pytest.raises(OSError, match="disk failure"):
            replay_io.evaluate_saved_memory_decisions(dataset, manifest, path, output)
    assert (
        json.loads((output / "decisions.json").read_text())["decision_id"]
        == batch.decision_id
    )
    assert not (output / "completion.json").exists()
    with pytest.raises(ValueError, match="incomplete"):
        replay_io.verify_memory_replay(output, dataset=dataset, manifest=manifest)
    with pytest.raises(FileExistsError):
        replay_io.evaluate_saved_memory_decisions(dataset, manifest, path, output)
    report = replay_io.evaluate_saved_memory_decisions(
        dataset, manifest, path, tmp_path / "retry-new-output"
    )
    assert report.decision_id == batch.decision_id


def test_unknown_inventory_wrong_identity_missing_files_and_lock_rejected(tmp_path):
    dataset, manifest, _, path = _prepared(tmp_path)
    output = tmp_path / "replay"
    replay_io.evaluate_saved_memory_decisions(dataset, manifest, path, output)
    with (
        result_directory_lock(output),
        pytest.raises(RuntimeError, match="another worker"),
    ):
        replay_io.verify_memory_replay(output, dataset=dataset, manifest=manifest)
    completion_path = output / "completion.json"
    original = completion_path.read_bytes()
    data = json.loads(original)
    data["artifact_sha256"]["../../outside"] = "0" * 64
    completion_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="inventory"):
        replay_io.verify_memory_replay(output, dataset=dataset, manifest=manifest)
    data = json.loads(original)
    data["decision_id"] = "0" * 64
    completion_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="completion identity"):
        replay_io.verify_memory_replay(output, dataset=dataset, manifest=manifest)
    completion_path.write_bytes(original)
    (output / "summary.csv").unlink()
    with pytest.raises(ValueError, match="artifact is missing"):
        replay_io.verify_memory_replay(output, dataset=dataset, manifest=manifest)


def test_invalid_or_absent_decisions_do_not_reserve_output(tmp_path):
    dataset, manifest, _, path = _prepared(tmp_path)
    output = tmp_path / "replay"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        replay_io.evaluate_saved_memory_decisions(dataset, manifest, path, output)
    assert not output.exists()
    with pytest.raises(ValueError, match="does not exist"):
        replay_io.verify_memory_replay(output, dataset=dataset, manifest=manifest)
    assert not output.exists()
