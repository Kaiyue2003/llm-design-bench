"""Test the installed memory CLI with invented data, never benchmark results.

The only source-checkout import is the standard-library synthetic fixture writer.
Every package operation uses an isolated installed Python subprocess. This is a
pip/container engineering check, not an alternative experiment entry point.
``--archive`` accepts only the exact tiny default ``tests/memory_fixtures.py``
fixture, not a real memory release or a user-selected scientific dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any
from zipfile import ZipFile

METHODS = ("empty", "rank1", "top2", "uniform")
SEEDS = (0, 1)
CLI_TIMEOUT_SECONDS = 180


def _fixture_module() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "tests" / "memory_fixtures.py"
    spec = importlib.util.spec_from_file_location("memory_smoke_fixture", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load the synthetic fixture writer: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _check_invented_archive(archive: Path, fixture: ModuleType) -> None:
    """Do not accidentally label a real dataset as an invented smoke result."""
    expected = fixture.memory_release_files()
    expected["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(content).hexdigest()}  {member}\n"
        for member, content in sorted(expected.items())
    ).encode("utf-8")
    members = {
        f"{fixture.RELEASE_NAME}/{name}": content for name, content in expected.items()
    }
    with ZipFile(archive) as source:
        infos = source.infolist()
        if len(infos) != len(members) or {row.filename for row in infos} != set(
            members
        ):
            raise ValueError(
                "--archive must be the exact tiny synthetic memory fixture"
            )
        for row in infos:
            expected_content = members[row.filename]
            # Check sizes before reading/decompression; no arbitrary ZIP extraction.
            if (
                row.file_size != len(expected_content)
                or source.read(row) != expected_content
            ):
                raise ValueError(
                    "--archive must contain invented default fixture data only"
                )


def _run_cli(prefix: Sequence[str], arguments: list[str], log: Path) -> dict[str, Any]:
    print(f"[memory smoke] {log.stem}", flush=True)
    error_log = log.with_suffix(".stderr.log")
    with (
        log.open("x", encoding="utf-8") as output,
        error_log.open("x", encoding="utf-8") as errors,
    ):
        try:
            completed = subprocess.run(
                [*prefix, *arguments],
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=errors,
                text=True,
                timeout=CLI_TIMEOUT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                f"Memory smoke CLI timed out; diagnostic logs: {log}, {error_log}"
            ) from error
    if completed.returncode:
        diagnostic = error_log.read_text(encoding="utf-8", errors="replace")[-4000:]
        raise RuntimeError(
            f"Memory smoke CLI failed ({completed.returncode}); see {log}, {error_log}\n"
            f"{diagnostic}"
        )
    try:
        payload = json.loads(log.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError) as error:
        raise RuntimeError(
            f"Memory smoke CLI did not return JSON; see {log}"
        ) from error
    if type(payload) is not dict:
        raise RuntimeError(f"Memory smoke CLI returned an unexpected JSON shape: {log}")
    return payload


def _snapshot(directory: Path) -> dict[str, tuple[str, int]]:
    return {
        path.relative_to(directory).as_posix(): (
            hashlib.sha256(path.read_bytes()).hexdigest(),
            path.stat().st_mtime_ns,
        )
        for path in directory.rglob("*")
        if path.is_file() and path.name != ".suite.lock"
    }


def _check_outputs(
    payload: dict[str, Any], *, plan_id: str, status: str, reused: bool
) -> None:
    rows = payload.get("outputs")
    if payload.get("status") != status or payload.get("plan_id") != plan_id:
        raise AssertionError("Memory smoke command status or frozen plan mismatch")
    if type(rows) is not list or len(rows) != len(METHODS) * len(SEEDS):
        raise AssertionError("Memory smoke run count mismatch")
    if {(row["method_id"], row["method_seed"]) for row in rows} != {
        (method, seed) for method in METHODS for seed in SEEDS
    }:
        raise AssertionError("Memory smoke method/seed coverage mismatch")
    if any(row.get("reused") is not reused for row in rows):
        raise AssertionError(
            "Memory smoke did not preserve the requested resume behavior"
        )
    if any([agent["agent"] for agent in row["agents"]] != ["deepseek"] for row in rows):
        raise AssertionError("Memory smoke agent coverage mismatch")


def run_smoke(
    results_root: Path,
    *,
    archive: Path | None = None,
    command_prefix: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run all four baselines, verify, and reuse all eight invented method seeds."""
    prefix = (
        (sys.executable, "-I", "-m", "llm_design_bench")
        if command_prefix is None
        else tuple(command_prefix)
    )
    if not prefix:
        raise ValueError("command_prefix must not be empty")
    fixture = _fixture_module()
    if archive is not None:
        archive = archive.resolve(strict=True)
        _check_invented_archive(archive, fixture)
    output = results_root.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "SMOKE_ONLY.json").write_text(
        json.dumps({"invented_data": True, "scientific_result": False}) + "\n",
        encoding="utf-8",
    )
    if archive is None:
        fixture_root = output / "fixture"
        fixture_root.mkdir()
        archive = fixture.write_memory_release(fixture_root)
        _check_invented_archive(archive, fixture)
    archive_sha256 = hashlib.sha256(archive.read_bytes()).hexdigest()
    manifest, plan, results = (
        output / "manifest.json",
        output / "plan.json",
        output / "runs",
    )
    prepared = _run_cli(
        prefix,
        [
            "memory",
            "prepare",
            "--archive",
            str(archive),
            "--expected-sha256",
            archive_sha256,
            "--train-fraction",
            "0.5",
            "--validation-fraction",
            "0.25",
            "--split-seed",
            "7",
            "--agent",
            "deepseek",
            "--output",
            str(manifest),
        ],
        output / "01-prepare.log",
    )
    frozen = _run_cli(
        prefix,
        [
            "memory",
            "freeze",
            "--archive",
            str(archive),
            "--manifest",
            str(manifest),
            "--experiment-id",
            "invented-memory-smoke-only",
            "--partition",
            "holdout",
            *[value for method in METHODS for value in ("--method", method)],
            *[value for seed in SEEDS for value in ("--seed", str(seed))],
            "--output",
            str(plan),
        ],
        output / "02-freeze.log",
    )
    if prepared.get("status") != "prepared" or frozen.get("status") != "frozen":
        raise AssertionError("Memory smoke preparation/freezing failed")
    if frozen.get("manifest_id") != prepared.get("manifest_id"):
        raise AssertionError("Memory smoke manifest changed during freezing")
    if results.exists():
        raise AssertionError("Preparation/freezing must not execute the run plan")
    common = [
        "--archive",
        str(archive),
        "--manifest",
        str(manifest),
        "--plan",
        str(plan),
        "--results-dir",
        str(results),
    ]
    plan_id = frozen["plan_id"]
    completed = _run_cli(prefix, ["memory", "run", *common], output / "03-run.log")
    _check_outputs(completed, plan_id=plan_id, status="complete", reused=False)
    verified = _run_cli(prefix, ["memory", "verify", *common], output / "04-verify.log")
    _check_outputs(verified, plan_id=plan_id, status="verified", reused=True)
    before = _snapshot(results)
    if not before:
        raise AssertionError("Memory smoke produced no persisted results")
    resumed = _run_cli(
        prefix, ["memory", "run", *common, "--resume"], output / "05-resume.log"
    )
    _check_outputs(resumed, plan_id=plan_id, status="complete", reused=True)
    if _snapshot(results) != before:
        raise AssertionError("Resume modified or replaced persisted memory results")
    if hashlib.sha256(archive.read_bytes()).hexdigest() != archive_sha256:
        raise AssertionError("Memory smoke modified the read-only source archive")
    result = {
        "status": "passed",
        "scientific_result": False,
        "invented_data": True,
        "methods": len(METHODS),
        "runs": len(METHODS) * len(SEEDS),
        "resume_reused": True,
        "archive_unchanged": True,
        "manifest_id": prepared["manifest_id"],
        "plan_id": plan_id,
    }
    (output / "memory_smoke_verification.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Memory engineering smoke passed; NOT benchmark results: {output}", flush=True
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        type=Path,
        required=True,
        help="New output directory; must not exist.",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        help="Optional exact tiny synthetic fixture ZIP, not real data.",
    )
    args = parser.parse_args()
    try:
        run_smoke(args.results_root, archive=args.archive)
    except (OSError, ValueError, RuntimeError, AssertionError) as error:
        parser.exit(1, f"Memory smoke failed: {error}\n")


if __name__ == "__main__":
    main()
