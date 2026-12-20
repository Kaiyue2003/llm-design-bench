"""Frozen evaluation protocol for LoRAHub Date and Color."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import torch

from llm_design_bench.evaluation.lorahub_manifest import PROTOCOL, verify_lorahub
from llm_design_bench.evaluation.method_plan import (
    _canonical,
    package_source_identity,
    require_pilots,
    resolve_method_entries,
    select_method_seeds,
    select_method_specs,
)
from llm_design_bench.evaluation.plan_types import (
    FrozenLoRAHubPlan,
    LoRAHubPlanPayload,
    MethodRequest,
)
from llm_design_bench.evaluation.seed_runner import (
    DEFAULT_METHOD_SEEDS,
    SeedBenchmarkConfig,
)
from llm_design_bench.evaluation.task_specs import make_lorahub_task_spec
from llm_design_bench.evaluation.unified_report import (
    UnifiedBenchmarkResult,
    run_benchmark_suite,
)
from llm_design_bench.optimizers.registry import get_method_capabilities
from llm_design_bench.tasks.lorahub import TASKS


def freeze_method_plan(
    data_bundle: Path, methods: Sequence[MethodRequest], *, experiment_id: str
) -> FrozenLoRAHubPlan:
    """Expand method defaults and bind the evaluator and data to this plan."""
    from experiments import lorahub

    # The task adapter and oracle are covered by package_source_identity.
    folder = Path(lorahub.__file__).parent
    entries = resolve_method_entries(methods, experiment_id=experiment_id)
    for entry in entries:
        if not get_method_capabilities(entry["method_id"]).supports_box:
            raise ValueError(f"{entry['method_id']} does not support LoRAHub box designs")
    files = ["assets.py", "assets.json", "evaluator.py", "requirements.txt"]
    evaluator = {
        name: hashlib.sha256((folder / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for name in files
    }
    plan: LoRAHubPlanPayload = {
        "protocol_id": PROTOCOL,
        "experiment_id": experiment_id,
        "data_manifest_id": verify_lorahub(data_bundle),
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
    return {**plan, "plan_id": hashlib.sha256(encoded).hexdigest()}


def validate_method_plan(frozen: Mapping[str, Any], data_bundle: Path) -> None:
    """Reconstruct the plan before trusting executable method arguments."""
    try:
        requests: list[MethodRequest] = [
            {"method_id": m["method_id"], "run_id": m["run_id"], "kwargs": m["requested_kwargs"]}
            for m in frozen["methods"]
        ]
        expected = freeze_method_plan(data_bundle, requests, experiment_id=frozen["experiment_id"])
    except (KeyError, TypeError) as exc:
        raise ValueError("Invalid LoRAHub method plan") from exc
    if _canonical(frozen) != _canonical(expected):
        raise ValueError("Frozen LoRAHub plan, sources or data changed")


def load_method_plan(path: Path, data_bundle: Path) -> FrozenLoRAHubPlan:
    frozen = json.loads(path.read_bytes())
    validate_method_plan(frozen, data_bundle)
    return cast(FrozenLoRAHubPlan, frozen)


def task_names(task: str) -> tuple[str, ...]:
    if task == "both":
        return TASKS
    if task not in TASKS:
        raise ValueError(f"Unknown LoRAHub task: {task}")
    return (task,)


def run_frozen_experiment(
    data_bundle: Path,
    plan: FrozenLoRAHubPlan,
    *,
    bbh: Path,
    results_dir: Path,
    phase: str,
    task: str = "both",
    adapter_root: Path | None = None,
    pilot_results: Path | None = None,
    device: str = "cpu",
    oracle_device: str = "cuda",
    seeds: Sequence[int] | None = None,
    run_ids: Sequence[str] | None = None,
    resume: bool = False,
    infrastructure_retry_reason: str | None = None,
) -> UnifiedBenchmarkResult:
    """Run only the selected frozen task/method/seed combinations."""
    from llm_design_bench.tasks.lorahub_oracle import BBHOracle

    validate_method_plan(plan, data_bundle)
    if phase not in {"pilot", "formal"}:
        raise ValueError("phase must be pilot or formal")
    names = task_names(task)
    required = tuple(plan["pilot_seeds"] if phase == "pilot" else plan["formal_seeds"])
    selected_seeds = select_method_seeds(phase, required, seeds)
    methods = select_method_specs(plan["methods"], run_ids)
    if torch.device(oracle_device).type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Pilot and formal scoring require a CUDA oracle device")
    oracle_gpu = torch.cuda.get_device_name(oracle_device)
    oracle = BBHOracle(bbh, adapter_root=adapter_root, device=oracle_device)
    tasks = [make_lorahub_task_spec(name, data_root=data_bundle, oracle=oracle) for name in names]
    if phase == "formal":
        require_pilots(pilot_results, plan["plan_id"], tasks, methods)
    return run_benchmark_suite(
        tasks,
        methods,
        config=SeedBenchmarkConfig(
            experiment_id=f"{plan['experiment_id']}_{phase}",
            phase=phase,
            seeds=selected_seeds,
            required_seeds=required,
            candidate_budget=plan["candidate_budget"],
            device=device,
            results_dir=results_dir,
            save_artifacts=True,
            resume=resume,
            infrastructure_retry_reason=infrastructure_retry_reason,
            provenance={
                "protocol_id": PROTOCOL,
                "plan_id": plan["plan_id"],
                "data_manifest_id": plan["data_manifest_id"],
                "package_source_sha256": plan["package_sha256"],
                "oracle_device": oracle_device,
                "oracle_gpu": oracle_gpu,
            },
        ),
        metadata={"protocol_id": PROTOCOL, "frozen_plan": dict(plan)},
    )
