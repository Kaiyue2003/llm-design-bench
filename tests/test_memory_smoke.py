"""Test the pip/container memory smoke without a Docker daemon or live API."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
from memory_fixtures import memory_release_files, write_memory_release
from typer.testing import CliRunner

from llm_design_bench.llmdm_cli import app

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "memory_smoke.py"
SPEC = importlib.util.spec_from_file_location("memory_smoke_under_test", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
smoke = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(smoke)


@pytest.fixture()
def in_process_cli(monkeypatch):
    calls = []

    def invoke(prefix, arguments, log):
        calls.append((tuple(prefix), tuple(arguments)))
        result = CliRunner().invoke(app, arguments)
        log.write_text(result.stdout, encoding="utf-8")
        log.with_suffix(".stderr.log").write_text(result.stderr, encoding="utf-8")
        assert result.exit_code == 0, (result.output, result.exception)
        return json.loads(result.stdout)

    monkeypatch.setattr(smoke, "_run_cli", invoke)
    return calls


def test_invented_smoke_checks_all_methods_and_persisted_resume(
    tmp_path_factory, in_process_cli
):
    root = tmp_path_factory.mktemp("memory-smoke")
    sentinel = root / "existing-results.txt"
    sentinel.write_text("preserve", encoding="utf-8")
    output = root / "run"
    result = smoke.run_smoke(output)
    assert result["status"] == "passed"
    assert result["invented_data"] is True
    assert result["scientific_result"] is False
    assert result["methods"] == 4
    assert result["runs"] == 8
    assert result["resume_reused"] is True
    assert result["archive_unchanged"] is True
    assert len(result["plan_id"]) == len(result["manifest_id"]) == 64
    assert sentinel.read_text(encoding="utf-8") == "preserve"
    assert json.loads((output / "memory_smoke_verification.json").read_text()) == result
    assert all(
        prefix == (sys.executable, "-I", "-m", "llm_design_bench")
        for prefix, _ in in_process_cli
    )
    assert [arguments[:2] for _, arguments in in_process_cli] == [
        ("memory", "prepare"),
        ("memory", "freeze"),
        ("memory", "run"),
        ("memory", "verify"),
        ("memory", "run"),
    ]
    assert "--resume" in in_process_cli[-1][1]
    with pytest.raises(FileExistsError):
        smoke.run_smoke(output)
    assert sentinel.read_text(encoding="utf-8") == "preserve"


def test_preexisting_external_fixture_is_read_only(tmp_path_factory, in_process_cli):
    root = tmp_path_factory.mktemp("memory-external")
    archive = write_memory_release(root)
    before = archive.read_bytes()
    result = smoke.run_smoke(
        root / "run", archive=archive, command_prefix=("custom-cli",)
    )
    assert result["archive_unchanged"] is True
    assert archive.read_bytes() == before
    assert all(prefix == ("custom-cli",) for prefix, _ in in_process_cli)
    assert not (root / "run" / "fixture").exists()


def test_non_default_archive_is_not_mislabeled_as_invented_smoke(tmp_path):
    files = memory_release_files()
    files["README.md"] = b"Different or real dataset\n"
    archive = write_memory_release(tmp_path, files=files)
    with pytest.raises(ValueError, match="invented default fixture"):
        smoke.run_smoke(tmp_path / "run", archive=archive)
    assert not (tmp_path / "run").exists()


def test_empty_command_prefix_creates_nothing(tmp_path):
    with pytest.raises(ValueError, match="command_prefix"):
        smoke.run_smoke(tmp_path / "run", command_prefix=())
    assert not (tmp_path / "run").exists()


def test_smoke_rejects_resume_that_changes_result_files(
    tmp_path_factory, in_process_cli, monkeypatch
):
    output = tmp_path_factory.mktemp("memory-mutated") / "run"
    invoke = smoke._run_cli

    def mutate_after_resume(prefix, arguments, log):
        result = invoke(prefix, arguments, log)
        if "--resume" in arguments:
            (output / "runs" / "unexpected.txt").write_text("changed")
        return result

    monkeypatch.setattr(smoke, "_run_cli", mutate_after_resume)
    with pytest.raises(AssertionError, match="modified or replaced"):
        smoke.run_smoke(output)
    assert (output / "05-resume.log").exists()
    assert not (output / "memory_smoke_verification.json").exists()


def test_smoke_rejects_modified_source_archive(
    tmp_path_factory, in_process_cli, monkeypatch
):
    output = tmp_path_factory.mktemp("memory-source") / "run"
    invoke = smoke._run_cli

    def mutate_after_resume(prefix, arguments, log):
        result = invoke(prefix, arguments, log)
        if "--resume" in arguments:
            with (output / "fixture" / "memory.zip").open("ab") as stream:
                stream.write(b"changed")
        return result

    monkeypatch.setattr(smoke, "_run_cli", mutate_after_resume)
    with pytest.raises(AssertionError, match="read-only source archive"):
        smoke.run_smoke(output)
    assert not (output / "memory_smoke_verification.json").exists()


def test_failed_subprocess_keeps_separate_output_and_error_logs(tmp_path):
    log = tmp_path / "failed.log"
    with pytest.raises(RuntimeError, match=r"Memory smoke CLI failed \(7\)"):
        smoke._run_cli(
            [
                sys.executable,
                "-c",
                "import sys; print('output'); print('failure', file=sys.stderr); raise SystemExit(7)",
            ],
            [],
            log,
        )
    assert "output" in log.read_text(encoding="utf-8")
    assert "failure" in log.with_suffix(".stderr.log").read_text(encoding="utf-8")


def test_cli_timeout_preserves_logs_and_reports_diagnostic_paths(tmp_path, monkeypatch):
    log = tmp_path / "timeout.log"

    def timeout(command, **kwargs):
        kwargs["stdout"].write("partial output\n")
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(smoke.subprocess, "run", timeout)
    with pytest.raises(RuntimeError, match="timed out"):
        smoke._run_cli(["cli"], [], log)
    assert "partial output" in log.read_text(encoding="utf-8")
    assert log.with_suffix(".stderr.log").exists()


def test_cli_invalid_json_rejected(tmp_path):
    with pytest.raises(RuntimeError, match="did not return JSON"):
        smoke._run_cli(
            [sys.executable, "-c", "print('not JSON')"], [], tmp_path / "output.log"
        )


def test_cli_success_json_is_parsed(tmp_path):
    result = smoke._run_cli(
        [sys.executable, "-c", 'print(\'{"status": "test"}\')'],
        [],
        tmp_path / "output.log",
    )
    assert result == {"status": "test"}
