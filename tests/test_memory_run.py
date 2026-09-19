"""Frozen-run isolation, explicit resumption, and committed-choice recovery."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from memory_fixtures import write_memory_release

from llm_design_bench.evaluation import memory_run as runner
from llm_design_bench.evaluation.memory_plan import freeze_memory_plan
from llm_design_bench.evaluation.memory_protocol import (
    MemorySplitConfig,
    prepare_memory_manifest,
)
from llm_design_bench.evaluation.run_artifacts import result_directory_lock
from llm_design_bench.tasks.memory_retrieval import load_memory_dataset


def prepared(tmp_path, *, methods=("empty", "rank1", "top2", "uniform"), seeds=(0, 1)):
    dataset = load_memory_dataset(write_memory_release(tmp_path, sol_missing=True))
    manifest = prepare_memory_manifest(
        dataset, MemorySplitConfig(0.5, 0.25, 7, ("deepseek", "sol"))
    )
    plan = freeze_memory_plan(
        dataset,
        manifest,
        experiment_id="invented-test",
        partition="holdout",
        methods=methods,
        method_seeds=seeds,
    )
    return dataset, manifest, plan, tmp_path / "results"


def snapshot(root):
    return {
        str(path.relative_to(root)): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file() and path.name != ".suite.lock"
    }


def no_selection(*args, **kwargs):
    raise AssertionError("must reuse committed choices without selecting")


def test_all_runs_verify_resume_without_writes_or_selection(tmp_path, monkeypatch):
    dataset, manifest, plan, root = prepared(tmp_path)
    outcomes = runner.run_memory_plan(dataset, manifest, plan, root)
    assert len(outcomes) == 8 and all(not o.reused for o in outcomes)
    assert all(o.report.agents[0].rank_eligible for o in outcomes)
    assert all(not o.report.agents[1].rank_eligible for o in outcomes)
    before = snapshot(root)
    monkeypatch.setattr(runner, "create_memory_selector", no_selection)
    verified = runner.verify_memory_plan_results(dataset, manifest, plan, root)
    resumed = runner.run_memory_plan(dataset, manifest, plan, root, resume=True)
    assert verified == resumed and all(o.reused for o in resumed)
    assert snapshot(root) == before
    with pytest.raises(FileExistsError, match="resume"):
        runner.run_memory_plan(dataset, manifest, plan, root)
    assert snapshot(root) == before


def test_saved_choices_survive_interruption_and_explicit_retry(tmp_path, monkeypatch):
    dataset, manifest, plan, root = prepared(tmp_path, methods=("uniform",), seeds=(4,))
    evaluate = runner.evaluate_saved_memory_decisions

    def interrupted(*args):
        # Exercise an abrupt termination after choices, before receipt publication.
        evaluate(*args)
        raise KeyboardInterrupt("simulated runtime loss")

    monkeypatch.setattr(runner, "evaluate_saved_memory_decisions", interrupted)
    with pytest.raises(KeyboardInterrupt):
        runner.run_memory_plan(dataset, manifest, plan, root)
    before = snapshot(root)
    logical = root / plan.plan_id / "uniform" / "seed-4"
    choices = logical / "choices" / "decisions.json"
    committed = choices.read_bytes()
    with pytest.raises(ValueError, match="infrastructure retry reason"):
        runner.run_memory_plan(dataset, manifest, plan, root, resume=True)
    monkeypatch.setattr(runner, "evaluate_saved_memory_decisions", evaluate)
    monkeypatch.setattr(runner, "create_memory_selector", no_selection)
    result = runner.run_memory_plan(
        dataset,
        manifest,
        plan,
        root,
        resume=True,
        infrastructure_retry_reason="Colab runtime lost after choice commit",
    )
    assert len(result) == 1 and not result[0].reused
    assert len(tuple((logical / "attempts").iterdir())) == 2
    assert choices.read_bytes() == committed
    after = snapshot(root)
    assert all(after[name] == value for name, value in before.items())
    intents = [
        json.loads(p.read_text()) for p in logical.glob("attempts/*/intent.json")
    ]
    assert {i["retry_reason"] for i in intents} == {
        None,
        "Colab runtime lost after choice commit",
    }


def test_failure_before_choices_is_logged_and_requires_explicit_retry(
    tmp_path, monkeypatch
):
    dataset, manifest, plan, root = prepared(tmp_path, methods=("uniform",), seeds=(0,))
    factory = runner.create_memory_selector

    def fail(*args, **kwargs):
        raise OSError("temporary resource failure")

    monkeypatch.setattr(runner, "create_memory_selector", fail)
    with pytest.raises(OSError):
        runner.run_memory_plan(dataset, manifest, plan, root)
    failure = next(root.rglob("failure.json"))
    assert json.loads(failure.read_text())["stage"] == "select"
    assert not list(root.rglob("decisions.json"))
    with pytest.raises(ValueError, match="infrastructure retry reason"):
        runner.run_memory_plan(dataset, manifest, plan, root, resume=True)
    monkeypatch.setattr(runner, "create_memory_selector", factory)
    assert runner.run_memory_plan(
        dataset,
        manifest,
        plan,
        root,
        resume=True,
        infrastructure_retry_reason="temporary resource issue resolved",
    )
    assert failure.exists()


def test_filters_require_plan_members_and_verifier_requires_entire_plan(tmp_path):
    dataset, manifest, plan, root = prepared(tmp_path)
    subset = runner.run_memory_plan(
        dataset, manifest, plan, root, method_ids=("top2",), method_seeds=(1,)
    )
    assert len(subset) == 1
    with pytest.raises(ValueError, match="missing planned"):
        runner.verify_memory_plan_results(dataset, manifest, plan, root)
    completed = runner.run_memory_plan(dataset, manifest, plan, root, resume=True)
    assert sum(o.reused for o in completed) == 1
    assert len(runner.verify_memory_plan_results(dataset, manifest, plan, root)) == 8


@pytest.mark.parametrize(
    "options",
    [
        {"method_ids": ()},
        {"method_ids": ("coms",)},
        {"method_ids": ("empty", "empty")},
        {"method_ids": ["empty"]},
        {"method_seeds": ()},
        {"method_seeds": (True,)},
        {"method_seeds": (99,)},
        {"method_seeds": (0, 0)},
        {"resume": 1},
        {"infrastructure_retry_reason": "lost"},
        {"resume": True, "infrastructure_retry_reason": "  "},
    ],
)
def test_bad_run_options_write_nothing(tmp_path, options):
    dataset, manifest, plan, root = prepared(tmp_path)
    with pytest.raises(ValueError):
        runner.run_memory_plan(dataset, manifest, plan, root, **options)
    assert not root.exists()


def test_result_lock_rejects_concurrent_writer(tmp_path):
    dataset, manifest, plan, root = prepared(tmp_path)
    with result_directory_lock(root), pytest.raises(RuntimeError):
        runner.run_memory_plan(dataset, manifest, plan, root)
    assert not (root / plan.plan_id).exists()


@pytest.mark.parametrize(
    "artifact", ["report.json", "identity.json", "completion.json", "decisions.json"]
)
def test_corruption_is_not_retried_or_overwritten(tmp_path, artifact):
    dataset, manifest, plan, root = prepared(tmp_path, methods=("empty",), seeds=(0,))
    runner.run_memory_plan(dataset, manifest, plan, root)
    target = next(root.rglob(artifact))
    target.write_text("{}", encoding="utf-8")
    before = snapshot(root)
    with pytest.raises((ValueError, KeyError)):
        runner.run_memory_plan(
            dataset,
            manifest,
            plan,
            root,
            resume=True,
            infrastructure_retry_reason="this must not hide corruption",
        )
    assert snapshot(root) == before


def test_changed_runtime_cannot_execute_but_can_audit(tmp_path, monkeypatch):
    dataset, manifest, plan, root = prepared(tmp_path, methods=("empty",), seeds=(0,))
    runner.run_memory_plan(dataset, manifest, plan, root)
    from llm_design_bench.evaluation import memory_plan

    monkeypatch.setattr(
        memory_plan,
        "capture_memory_runtime",
        lambda: replace(plan.runtime, python_version="3.99.0"),
    )
    monkeypatch.setattr(runner, "create_memory_selector", no_selection)
    with pytest.raises(ValueError, match="runtime changed"):
        runner.run_memory_plan(dataset, manifest, plan, root, resume=True)
    assert runner.verify_memory_plan_results(dataset, manifest, plan, root)


def test_lost_committed_choices_after_replay_cannot_be_resampled(tmp_path, monkeypatch):
    dataset, manifest, plan, root = prepared(tmp_path, methods=("uniform",), seeds=(0,))
    evaluate = runner.evaluate_saved_memory_decisions

    def interrupted(*args):
        evaluate(*args)
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "evaluate_saved_memory_decisions", interrupted)
    with pytest.raises(KeyboardInterrupt):
        runner.run_memory_plan(dataset, manifest, plan, root)
    next(root.glob("*/uniform/seed-0/choices/decisions.json")).unlink()
    monkeypatch.setattr(runner, "create_memory_selector", no_selection)
    with pytest.raises(ValueError, match="do not resample"):
        runner.run_memory_plan(
            dataset,
            manifest,
            plan,
            root,
            resume=True,
            infrastructure_retry_reason="lost choices",
        )


def test_unicode_choice_ids_run_verify_and_resume(tmp_path, monkeypatch):
    from memory_fixtures import memory_release_files

    files = memory_release_files()
    memory_replacements = {
        f'"memory-{index:02d}"'.encode(): f'"记忆-{index:02d}"'.encode()
        for index in range(50)
    }
    for name, content in files.items():
        content = content.replace(b":context-", ":上下文-".encode())
        for old, new in memory_replacements.items():
            content = content.replace(old, new)
        files[name] = content
    dataset = load_memory_dataset(write_memory_release(tmp_path, files=files))
    manifest = prepare_memory_manifest(dataset, MemorySplitConfig(0.5, 0.25, 7))
    plan = freeze_memory_plan(
        dataset,
        manifest,
        experiment_id="unicode-identities",
        partition="holdout",
        methods=("rank1",),
        method_seeds=(0,),
    )
    root = tmp_path / "results"
    outcomes = runner.run_memory_plan(dataset, manifest, plan, root)
    assert len(outcomes) == 1 and not outcomes[0].reused
    logical_choices = (
        root / plan.plan_id / "rank1" / "seed-0" / "choices" / "decisions.json"
    )
    replay_choices = outcomes[0].directory / "decisions.json"
    # Equivalent JSON serialization must not fail the run's commitment check.
    assert logical_choices.read_bytes() != replay_choices.read_bytes()
    assert json.loads(logical_choices.read_bytes()) == json.loads(
        replay_choices.read_bytes()
    )
    row = json.loads(logical_choices.read_bytes())["decisions"][0]
    assert "上下文" in row["context_id"]
    assert row["selected_memory_ids"][0].startswith("记忆-")
    before = snapshot(root)
    monkeypatch.setattr(runner, "create_memory_selector", no_selection)
    verified = runner.verify_memory_plan_results(dataset, manifest, plan, root)
    resumed = runner.run_memory_plan(dataset, manifest, plan, root, resume=True)
    assert verified == resumed and all(outcome.reused for outcome in resumed)
    assert snapshot(root) == before
