"""Exercise installed-CLI semantics with a small synthetic, external ZIP."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from memory_fixtures import write_memory_release
from typer.testing import CliRunner

from llm_design_bench import memory_cli
from llm_design_bench.evaluation.formal_methods import FORMAL_METHOD_IDS
from llm_design_bench.llmdm_cli import app

RUNNER = CliRunner()


def invoke(arguments: list[str]) -> dict[str, Any] | list[Any]:
    result = RUNNER.invoke(app, arguments)
    assert result.exit_code == 0, (result.output, result.exception)
    return json.loads(result.stdout)


@pytest.fixture()
def source(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    archive = write_memory_release(tmp_path)
    return (
        archive,
        tmp_path / "manifest.json",
        tmp_path / "plan.json",
        tmp_path / "runs",
    )


def prepare_arguments(source: tuple[Path, Path, Path, Path]) -> list[str]:
    archive, manifest, _, _ = source
    return [
        "memory",
        "prepare",
        "--archive",
        str(archive),
        "--train-fraction",
        "0.5",
        "--validation-fraction",
        "0.2",
        "--split-seed",
        "7",
        "--output",
        str(manifest),
    ]


def freeze_arguments(source: tuple[Path, Path, Path, Path]) -> list[str]:
    archive, manifest, plan, _ = source
    return [
        "memory",
        "freeze",
        "--archive",
        str(archive),
        "--manifest",
        str(manifest),
        "--experiment-id",
        "cli-check",
        "--partition",
        "holdout",
        "--method",
        "empty",
        "--method",
        "uniform",
        "--seed",
        "0",
        "--seed",
        "3",
        "--output",
        str(plan),
    ]


def run_arguments(
    source: tuple[Path, Path, Path, Path], command: str = "run"
) -> list[str]:
    archive, manifest, plan, results = source
    return [
        "memory",
        command,
        "--archive",
        str(archive),
        "--manifest",
        str(manifest),
        "--plan",
        str(plan),
        "--results-dir",
        str(results),
    ]


def test_method_lists_remain_separate_and_do_not_open_archive(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("listing methods must not load a dataset")

    monkeypatch.setattr(memory_cli, "load_memory_dataset", unexpected)
    rows = invoke(["memory", "methods"])
    assert [row["method_id"] for row in rows] == ["empty", "rank1", "top2", "uniform"]
    assert all(row["learned"] is False and row["action_count"] == 10 for row in rows)
    existing = invoke(["methods"])
    assert [row["method_id"] for row in existing] == list(FORMAL_METHOD_IDS)
    assert len(existing) == 27


@pytest.mark.parametrize("command", ["methods", "prepare", "freeze", "run", "verify"])
def test_help_lists_explicit_memory_commands(command):
    result = RUNNER.invoke(app, ["memory", command, "--help"])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    "option", ["--train-fraction", "--validation-fraction", "--split-seed"]
)
def test_prepare_requires_explicit_split(source, option):
    arguments = prepare_arguments(source)
    position = arguments.index(option)
    del arguments[position : position + 2]
    result = RUNNER.invoke(app, arguments)
    assert result.exit_code != 0
    assert not source[1].exists()


def test_prepare_external_hash_pin_and_default_agent(source):
    digest = hashlib.sha256(source[0].read_bytes()).hexdigest()
    payload = invoke(prepare_arguments(source) + ["--expected-sha256", digest])
    assert payload["status"] == "prepared"
    assert payload["stage"] == "development_replay"
    assert payload["agents"] == ["deepseek"]
    assert payload["task_counts"] == {
        "train": 3,
        "validation": 1,
        "holdout": 3,
        "quarantine": 1,
    }
    assert json.loads(source[1].read_text())["manifest_id"] == payload["manifest_id"]
    assert not source[2].exists()
    assert not source[3].exists()


def test_prepare_repeated_agents(source):
    payload = invoke(
        prepare_arguments(source) + ["--agent", "deepseek", "--agent", "sol"]
    )
    assert payload["agents"] == ["deepseek", "sol"]


def test_prepare_wrong_archive_hash_fails_without_output(source):
    result = RUNNER.invoke(
        app, prepare_arguments(source) + ["--expected-sha256", "0" * 64]
    )
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert "Traceback" not in result.output
    assert not source[1].exists()


def test_prepare_invalid_fraction_is_concise(source):
    arguments = prepare_arguments(source)
    arguments[arguments.index("--train-fraction") + 1] = "0.9"
    result = RUNNER.invoke(app, arguments)
    assert result.exit_code == 1
    assert "positive holdout" in result.output
    assert "Traceback" not in result.output
    assert not source[1].exists()


def test_prepare_rejects_overwrite(source):
    invoke(prepare_arguments(source))
    original = source[1].read_bytes()
    result = RUNNER.invoke(app, prepare_arguments(source))
    assert result.exit_code == 1
    assert source[1].read_bytes() == original


def test_prepare_invalid_zip_is_concise(source):
    source[0].write_bytes(b"not a zip file")
    result = RUNNER.invoke(app, prepare_arguments(source))
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert "Traceback" not in result.output
    assert not source[1].exists()


@pytest.mark.parametrize("option", ["--method", "--seed", "--partition"])
def test_freeze_requires_explicit_method_seed_and_partition(source, option):
    invoke(prepare_arguments(source))
    arguments = freeze_arguments(source)
    while option in arguments:
        position = arguments.index(option)
        del arguments[position : position + 2]
    result = RUNNER.invoke(app, arguments)
    assert result.exit_code != 0
    assert not source[2].exists()


def test_freeze_does_not_run_and_does_not_overwrite(source, monkeypatch):
    from llm_design_bench.evaluation import memory_run

    def unexpected(*args, **kwargs):
        pytest.fail("freeze must not run the plan")

    monkeypatch.setattr(memory_run, "run_memory_plan", unexpected)
    prepared = invoke(prepare_arguments(source))
    frozen = invoke(freeze_arguments(source))
    assert frozen["status"] == "frozen"
    assert frozen["manifest_id"] == prepared["manifest_id"]
    assert frozen["plan_id"] == json.loads(source[2].read_text())["plan_id"]
    assert not source[3].exists()
    original = source[2].read_bytes()
    denied = RUNNER.invoke(app, freeze_arguments(source))
    assert denied.exit_code == 1
    assert source[2].read_bytes() == original


def test_freeze_rejects_unknown_method(source):
    invoke(prepare_arguments(source))
    arguments = freeze_arguments(source)
    arguments[arguments.index("--method") + 1] = "offline_mlp"
    result = RUNNER.invoke(app, arguments)
    assert result.exit_code == 1
    assert not source[2].exists()


def test_cli_complete_resume_and_read_only_verify(source, monkeypatch):
    from llm_design_bench.evaluation import memory_run

    invoke(prepare_arguments(source))
    frozen = invoke(freeze_arguments(source))
    completed = invoke(run_arguments(source))
    assert completed["plan_id"] == frozen["plan_id"]
    assert len(completed["outputs"]) == 4
    assert {(row["method_id"], row["method_seed"]) for row in completed["outputs"]} == {
        (method, seed) for method in ("empty", "uniform") for seed in (0, 3)
    }
    assert all(not row["reused"] for row in completed["outputs"])
    assert all(row["agents"][0]["agent"] == "deepseek" for row in completed["outputs"])
    saved = {path: path.read_bytes() for path in source[3].rglob("decisions.json")}
    assert saved
    denied = RUNNER.invoke(app, run_arguments(source))
    assert denied.exit_code != 0
    resumed = invoke(run_arguments(source) + ["--resume"])
    assert all(row["reused"] for row in resumed["outputs"])
    assert all(path.read_bytes() == content for path, content in saved.items())

    def unexpected(*args, **kwargs):
        pytest.fail("verify must not invoke run")

    monkeypatch.setattr(memory_run, "run_memory_plan", unexpected)
    verified = invoke(run_arguments(source, "verify"))
    assert verified["status"] == "verified"
    assert len(verified["outputs"]) == 4
    assert all(path.read_bytes() == content for path, content in saved.items())


def test_cli_filters_do_not_claim_full_plan_completion(source):
    invoke(prepare_arguments(source))
    invoke(freeze_arguments(source))
    completed = invoke(run_arguments(source) + ["--method", "uniform", "--seed", "3"])
    assert len(completed["outputs"]) == 1
    assert completed["scope"] == "selected_runs"
    assert completed["selected_run_count"] == 1
    assert completed["planned_run_count"] == 4
    assert completed["outputs"][0]["method_id"] == "uniform"
    assert completed["outputs"][0]["method_seed"] == 3
    missing = RUNNER.invoke(app, run_arguments(source, "verify"))
    assert missing.exit_code == 1
    assert "Error:" in missing.output
    assert "Traceback" not in missing.output
    invoke(run_arguments(source) + ["--resume"])
    assert len(invoke(run_arguments(source, "verify"))["outputs"]) == 4


@pytest.mark.parametrize("option,value", [("--method", "rank1"), ("--seed", "99")])
def test_cli_rejects_filters_outside_frozen_plan(source, option, value):
    invoke(prepare_arguments(source))
    invoke(freeze_arguments(source))
    result = RUNNER.invoke(app, run_arguments(source) + [option, value])
    assert result.exit_code == 1
    assert "Error:" in result.output


def test_verify_accepts_runtime_audit_only_not_execution_override(source, monkeypatch):
    from llm_design_bench.evaluation import memory_plan, memory_run

    invoke(prepare_arguments(source))
    invoke(freeze_arguments(source))
    source[3].mkdir()
    load = memory_plan.load_memory_plan
    runtime_checks = []

    def tracked_load(*args, **kwargs):
        runtime_checks.append(kwargs.get("check_runtime", True))
        return load(*args, **kwargs)

    monkeypatch.setattr(memory_plan, "load_memory_plan", tracked_load)
    monkeypatch.setattr(memory_run, "verify_memory_plan_results", lambda *args: ())
    verified = invoke(run_arguments(source, "verify"))
    assert verified["status"] == "verified"
    assert runtime_checks == [False]
    run = RUNNER.invoke(app, run_arguments(source) + ["--check-runtime", "false"])
    assert run.exit_code != 0
