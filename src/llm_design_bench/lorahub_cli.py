"""CLI for the frozen LoRAHub workflow."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from llm_design_bench.evaluation.lorahub_manifest import prepare_lorahub_manifest
from llm_design_bench.evaluation.lorahub_protocol import (
    freeze_method_plan,
    load_method_plan,
    run_frozen_experiment,
    task_names,
)
from llm_design_bench.evaluation.method_plan import save_method_plan
from llm_design_bench.tasks.lorahub import LORAHUB_TASKS

app = typer.Typer(
    no_args_is_help=True,
    help="LoRAHub Date, Color and DialogSum offline optimization.",
)


@app.command()
def prepare(
    output: Annotated[Path, typer.Option()],
    source: Annotated[Path | None, typer.Option(exists=True, file_okay=False)] = None,
    scores: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
) -> None:
    """Freeze 4,000 rows per task from the bundled log or an external source."""
    identity = prepare_lorahub_manifest(source, output, scores=scores)
    typer.echo(f"Frozen data {identity} in {output}")


@app.command()
def freeze(
    data_bundle: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    methods_file: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    experiment_id: Annotated[str, typer.Option()],
    output: Annotated[Path, typer.Option()],
) -> None:
    """Freeze resolved method defaults, data identity and evaluator source."""
    methods = json.loads(methods_file.read_bytes())
    if not isinstance(methods, list):
        raise typer.BadParameter("methods-file must contain a list of method objects")
    plan = freeze_method_plan(data_bundle, methods, experiment_id=experiment_id)
    save_method_plan(plan, output)
    typer.echo(f"Frozen plan {plan['plan_id']} in {output}")


@app.command()
def run(
    data_bundle: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    plan: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    bbh: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    results_dir: Annotated[Path, typer.Option()],
    phase: Annotated[str, typer.Option()],
    task: str = "both",
    adapter_root: Path | None = None,
    pilot_results: Path | None = None,
    device: str = "cpu",
    oracle_device: str = "cuda",
    seed: Annotated[list[int] | None, typer.Option("--seed")] = None,
    run_id: Annotated[list[str] | None, typer.Option("--run-id")] = None,
    resume: bool = False,
    infrastructure_retry_reason: str | None = None,
) -> None:
    """Run a seed-0 pilot or formal seeds 38–45 with real CUDA inference."""
    frozen = load_method_plan(plan, data_bundle)
    result = run_frozen_experiment(
        data_bundle,
        frozen,
        bbh=bbh,
        results_dir=results_dir,
        phase=phase,
        task=task,
        adapter_root=adapter_root,
        pilot_results=pilot_results,
        device=device,
        oracle_device=oracle_device,
        seeds=seed,
        run_ids=run_id,
        resume=resume,
        infrastructure_retry_reason=infrastructure_retry_reason,
    )
    typer.echo(result.summary.to_string(index=False))
    # Report failure only for the requested shard, even after a resume.
    methods = run_id or [entry["run_id"] for entry in frozen["methods"]]
    seeds = seed or frozen[f"{phase}_seeds"]
    tasks = [LORAHUB_TASKS[key].task_id for key in task_names(task)]
    rows = result.per_seed
    selected = rows[
        rows.task_id.isin(tasks) & rows.run_id.isin(methods) & rows.method_seed.isin(seeds)
    ]
    if (
        len(selected) != len(tasks) * len(methods) * len(seeds)
        or not selected.status.eq("success").all()
    ):
        raise typer.Exit(1)
