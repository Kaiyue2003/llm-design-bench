"""Explicit, offline-only memory replay commands under the shared package CLI."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any
from zipfile import BadZipFile

import typer

from llm_design_bench.evaluation.memory_protocol import (
    MemorySplitConfig,
    load_memory_manifest,
    prepare_memory_manifest,
    save_memory_manifest,
)
from llm_design_bench.optimizers.memory_baselines import (
    MEMORY_BASELINE_IDS,
    MEMORY_BASELINE_VERSION,
)
from llm_design_bench.tasks.memory_retrieval import load_memory_dataset

if TYPE_CHECKING:
    from llm_design_bench.evaluation.memory_run import MemoryRunOutcome


class EvaluationPartition(str, Enum):
    validation = "validation"
    holdout = "holdout"


app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Development replay of recorded memory actions; no paid API or LLM training.",
)


@contextmanager
def _command_errors() -> Iterator[None]:
    """Surface source, protocol, and safe-resume errors without a traceback."""
    try:
        yield
    except (ValueError, OSError, RuntimeError, BadZipFile) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from error


def _echo_json(value: Any) -> None:
    typer.echo(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def _outcome_payload(outcome: MemoryRunOutcome) -> dict[str, Any]:
    return {
        "method_id": outcome.method_id,
        "method_seed": outcome.method_seed,
        "directory": str(outcome.directory),
        "reused": outcome.reused,
        "agents": [asdict(agent) for agent in outcome.report.agents],
    }


@app.command()
def methods() -> None:
    """List the four memory-specific outcome-blind baselines, without execution."""
    _echo_json(
        [
            {
                "method_id": method_id,
                "version": MEMORY_BASELINE_VERSION,
                "learned": False,
                "action_count": 10,
            }
            for method_id in MEMORY_BASELINE_IDS
        ]
    )


@app.command()
def prepare(
    archive: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    train_fraction: Annotated[
        float, typer.Option(help="Explicit development training fraction; no default.")
    ],
    validation_fraction: Annotated[
        float,
        typer.Option(help="Explicit development validation fraction; no default."),
    ],
    split_seed: Annotated[int, typer.Option(min=0)],
    output: Annotated[
        Path, typer.Option(help="New memory manifest JSON; must not already exist.")
    ],
    agent: Annotated[
        list[str] | None,
        typer.Option("--agent", help="Repeat deepseek/sol; default: deepseek only."),
    ] = None,
    expected_sha256: Annotated[
        str | None, typer.Option(help="Optional trusted SHA256 pin for the entire ZIP.")
    ] = None,
) -> None:
    """Validate the external ZIP and freeze explicit task-grouped split choices."""
    with _command_errors():
        config = MemorySplitConfig(
            train_fraction=train_fraction,
            validation_fraction=validation_fraction,
            split_seed=split_seed,
            agents=tuple(agent) if agent is not None else ("deepseek",),
        )
        dataset = load_memory_dataset(archive, expected_sha256=expected_sha256)
        manifest = prepare_memory_manifest(dataset, config)
        save_memory_manifest(manifest, output)
        _echo_json(
            {
                "status": "prepared",
                "stage": manifest.stage,
                "manifest_id": manifest.manifest_id,
                "dataset_id": dataset.dataset_id,
                "output": str(output),
                "agents": list(manifest.config.agents),
                "task_counts": {
                    "train": len(manifest.train_task_ids),
                    "validation": len(manifest.validation_task_ids),
                    "holdout": len(manifest.holdout_task_ids),
                    "quarantine": len(manifest.quarantined_task_ids),
                },
            }
        )


@app.command()
def freeze(
    archive: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    experiment_id: Annotated[str, typer.Option()],
    partition: Annotated[EvaluationPartition, typer.Option()],
    method: Annotated[
        list[str],
        typer.Option("--method", help="Explicit method; repeat to select more."),
    ],
    seed: Annotated[
        list[int],
        typer.Option("--seed", min=0, help="Explicit method seed; repeat as needed."),
    ],
    output: Annotated[
        Path, typer.Option(help="New independent memory plan JSON; must not exist.")
    ],
) -> None:
    """Freeze methods, seeds, source identity, runtime, and replay budget; do not run."""
    from llm_design_bench.evaluation.memory_plan import (
        freeze_memory_plan,
        save_memory_plan,
    )

    with _command_errors():
        dataset = load_memory_dataset(archive)
        frozen_manifest = load_memory_manifest(manifest, dataset)
        plan = freeze_memory_plan(
            dataset,
            frozen_manifest,
            experiment_id=experiment_id,
            partition=partition.value,
            methods=tuple(method),
            method_seeds=tuple(seed),
        )
        save_memory_plan(plan, output)
        _echo_json(
            {
                "status": "frozen",
                "stage": frozen_manifest.stage,
                "manifest_id": frozen_manifest.manifest_id,
                "plan_id": plan.plan_id,
                "experiment_id": experiment_id,
                "partition": partition.value,
                "output": str(output),
            }
        )


@app.command()
def run(
    archive: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    plan: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    results_dir: Annotated[Path, typer.Option()],
    resume: Annotated[
        bool, typer.Option(help="Verify and reuse matching saved runs or decisions.")
    ] = False,
    infrastructure_retry_reason: Annotated[
        str | None,
        typer.Option(
            help="Explicit reason to resume an infrastructure-interrupted run."
        ),
    ] = None,
    method: Annotated[
        list[str] | None,
        typer.Option("--method", help="Optional filter within the frozen method list."),
    ] = None,
    seed: Annotated[
        list[int] | None,
        typer.Option(
            "--seed", min=0, help="Optional filter within the frozen seed list."
        ),
    ] = None,
) -> None:
    """Commit baseline choices, then replay only the matching original observations."""
    from llm_design_bench.evaluation.memory_plan import load_memory_plan
    from llm_design_bench.evaluation.memory_run import run_memory_plan

    with _command_errors():
        dataset = load_memory_dataset(archive)
        frozen_manifest = load_memory_manifest(manifest, dataset)
        frozen_plan = load_memory_plan(plan, dataset, frozen_manifest)
        outcomes = run_memory_plan(
            dataset,
            frozen_manifest,
            frozen_plan,
            results_dir,
            resume=resume,
            infrastructure_retry_reason=infrastructure_retry_reason,
            method_ids=tuple(method) if method is not None else None,
            method_seeds=tuple(seed) if seed is not None else None,
        )
        _echo_json(
            {
                "status": "complete",
                "scope": "selected_runs",
                "stage": frozen_manifest.stage,
                "manifest_id": frozen_manifest.manifest_id,
                "plan_id": frozen_plan.plan_id,
                "selected_run_count": len(outcomes),
                "planned_run_count": len(frozen_plan.methods)
                * len(frozen_plan.method_seeds),
                "outputs": [_outcome_payload(outcome) for outcome in outcomes],
            }
        )


@app.command()
def verify(
    archive: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    plan: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    results_dir: Annotated[Path, typer.Option(exists=True, file_okay=False)],
) -> None:
    """Recompute and verify every frozen run; never select, fit, or repair outputs."""
    from llm_design_bench.evaluation.memory_plan import load_memory_plan
    from llm_design_bench.evaluation.memory_run import verify_memory_plan_results

    with _command_errors():
        dataset = load_memory_dataset(archive)
        frozen_manifest = load_memory_manifest(manifest, dataset)
        # Archive auditing is allowed on another runtime, unlike run/resume.
        frozen_plan = load_memory_plan(
            plan, dataset, frozen_manifest, check_runtime=False
        )
        outcomes = verify_memory_plan_results(
            dataset, frozen_manifest, frozen_plan, results_dir
        )
        _echo_json(
            {
                "status": "verified",
                "scope": "entire_plan",
                "stage": frozen_manifest.stage,
                "manifest_id": frozen_manifest.manifest_id,
                "plan_id": frozen_plan.plan_id,
                "outputs": [_outcome_payload(outcome) for outcome in outcomes],
            }
        )
