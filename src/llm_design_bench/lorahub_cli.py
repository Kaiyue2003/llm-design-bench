"""Prepare, freeze and run the two independent LoRAHub tasks."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
import typer

from llm_design_bench.evaluation import (
    DEFAULT_METHOD_SEEDS,
    MethodSpec,
    SeedBenchmarkConfig,
    make_lorahub_task_spec,
    run_benchmark_suite,
)
from llm_design_bench.evaluation.llmdm_protocol import (
    package_source_identity,
    require_pilots,
    resolve_method_entries,
    save_method_plan,
)
from llm_design_bench.evaluation.lorahub import (
    PROTOCOL,
    freeze_lorahub,
    verify_lorahub,
)
from llm_design_bench.evaluation.run_artifacts import file_sha256
from llm_design_bench.optimizers.registry import get_method_capabilities
from llm_design_bench.tasks.lorahub import TASKS, TOTAL

app = typer.Typer(no_args_is_help=True, help="LoRAHub Date and Color offline optimization.")


def _read_scores(path: Path, source: dict) -> dict[str, np.ndarray]:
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
        return {name: scores[:, i] for i, name in enumerate(TASKS)}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [row["point_id"] for row in rows] != list(map(str, range(TOTAL))):
        raise ValueError("Expected each point_id once in X.npy order")
    return {name: np.array([float(row[f"{name}_accuracy"]) for row in rows]) for name in TASKS}


@app.command()
def prepare(
    source: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    output: Annotated[Path, typer.Option()],
    scores: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
) -> None:
    """Freeze 4,000 rows per task from the uniform design and raw accuracies."""
    from experiments.lorahub.assets import LOCK
    from experiments.lorahub.assets import TASKS as source_tasks

    manifest = json.loads((source / "dataset_manifest.json").read_bytes())
    x = source / "X.npy"
    designs = np.load(x, allow_pickle=False)
    if (
        manifest["sha256"] != file_sha256(x)
        or manifest["tasks"] != list(source_tasks)
        or manifest["adapters"] != LOCK["adapters"]
        or manifest["sampling"] != "uniform"
        or manifest["dataset_seed"] != 42
        or manifest["generator"] != "PCG64"
        or manifest["shape"] != list(designs.shape)
        or manifest["dtype"] != "float64"
        or designs.dtype != np.float64
        or (manifest["lower"], manifest["upper"]) != (-0.2, 0.2)
    ):
        raise ValueError("Wrong LoRAHub design, adapter order or tasks")
    scores = scores or source / "scores.npy"
    identity = freeze_lorahub(
        output,
        designs,
        _read_scores(scores, manifest),
        source={
            "x_sha256": manifest["sha256"],
            "scores_sha256": file_sha256(scores),
            "adapters_sha256": LOCK["adapter_files_sha256"],
            "base": LOCK["base"],
        },
    )
    typer.echo(f"Frozen data {identity} in {output}")


def _plan(root: Path, methods: list[dict], experiment_id: str) -> dict:
    from experiments import lorahub

    folder = Path(lorahub.__file__).parent
    entries = resolve_method_entries(methods, experiment_id=experiment_id)
    for entry in entries:
        if not get_method_capabilities(entry["method_id"]).supports_box:
            raise ValueError(f"{entry['method_id']} does not support LoRAHub box designs")
    files = ["assets.py", "assets.json", "oracle.py", "evaluator.py", "requirements.txt"]
    evaluator = {
        name: hashlib.sha256((folder / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for name in files
    }
    plan = {
        "protocol_id": PROTOCOL,
        "experiment_id": experiment_id,
        "data_manifest_id": verify_lorahub(root),
        "tasks": list(TASKS),
        "package_sha256": package_source_identity()["sha256"],
        "evaluator": evaluator,
        "candidate_budget": 128,
        "pilot_seeds": [0],
        "formal_seeds": list(DEFAULT_METHOD_SEEDS),
        "normalization": "per_task_full_10000_minmax",
        "primary_score": "refnorm_max_score",
        "methods": entries,
    }
    encoded = json.dumps(plan, sort_keys=True, allow_nan=False).encode()
    return dict(plan, plan_id=hashlib.sha256(encoded).hexdigest())


@app.command()
def freeze(
    data_bundle: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    methods_file: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    experiment_id: Annotated[str, typer.Option()],
    output: Annotated[Path, typer.Option()],
) -> None:
    """Freeze resolved method defaults, data identity and evaluator source."""
    plan = _plan(data_bundle, json.loads(methods_file.read_bytes()), experiment_id)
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
    """Run a seed-0 pilot or formal seeds 38–45 with real H100 inference."""
    from experiments.lorahub.oracle import BBHOracle

    frozen = json.loads(plan.read_bytes())
    requests = [
        {"method_id": m["method_id"], "run_id": m["run_id"], "kwargs": m["requested_kwargs"]}
        for m in frozen["methods"]
    ]
    if frozen != _plan(data_bundle, requests, frozen["experiment_id"]):
        raise ValueError("Frozen LoRAHub plan, sources or data changed")
    if phase not in ("pilot", "formal") or task not in (*TASKS, "both"):
        raise typer.BadParameter("Choose pilot/formal and date/color/both")
    names = TASKS if task == "both" else (task,)
    required = tuple(frozen[f"{phase}_seeds"])
    seeds = tuple(seed or required)
    methods = [
        MethodSpec(
            m["method_id"], m["kwargs"], run_id=m["run_id"], dtype=getattr(torch, m["dtype"])
        )
        for m in frozen["methods"]
        if not run_id or m["run_id"] in run_id
    ]
    if run_id and len(methods) != len(run_id):
        raise typer.BadParameter("Choose unique run IDs from the plan")
    if (
        torch.device(oracle_device).type != "cuda"
        or not torch.cuda.is_available()
        or "H100" not in torch.cuda.get_device_name(oracle_device)
    ):
        raise RuntimeError("Pilot and formal scoring require the H100 reference configuration")
    oracle = BBHOracle(bbh, adapter_root=adapter_root, device=oracle_device)
    tasks = [make_lorahub_task_spec(name, data_root=data_bundle, oracle=oracle) for name in names]
    if phase == "formal":
        require_pilots(pilot_results, frozen["plan_id"], tasks, methods)
    result = run_benchmark_suite(
        tasks,
        methods,
        config=SeedBenchmarkConfig(
            experiment_id=f"{frozen['experiment_id']}_{phase}",
            phase=phase,
            seeds=seeds,
            required_seeds=required,
            candidate_budget=frozen["candidate_budget"],
            device=device,
            results_dir=results_dir,
            save_artifacts=True,
            resume=resume,
            infrastructure_retry_reason=infrastructure_retry_reason,
            provenance={
                "protocol_id": PROTOCOL,
                "plan_id": frozen["plan_id"],
                "data_manifest_id": frozen["data_manifest_id"],
                "oracle_device": oracle_device,
            },
        ),
        metadata={"protocol_id": PROTOCOL, "frozen_plan": frozen},
    )
    typer.echo(result.summary.to_string(index=False))
    rows = result.per_seed
    selected = rows[
        rows.task_id.isin([t.task_id for t in tasks])
        & rows.run_id.isin([m.run_id for m in methods])
        & rows.method_seed.isin(seeds)
    ]
    if (
        len(selected) != len(tasks) * len(methods) * len(seeds)
        or not selected.status.eq("success").all()
    ):
        raise typer.Exit(1)
