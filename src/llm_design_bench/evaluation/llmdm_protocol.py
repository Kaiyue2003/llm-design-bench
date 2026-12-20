"""Freeze and run the agreed LLM-DM protocol, without selecting method budgets.

Preparation is read-only with respect to the oracle. A frozen plan expands every
method constructor default, so subsequent code defaults cannot silently change a
run. Only the evaluator receives reference utilities and the simulator.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

from llm_design_bench.evaluation.data_manifest import (
    FrozenDataManifest,
    make_frozen_data_recipes_task_spec,
)
from llm_design_bench.evaluation.method_plan import (
    DOUBLE_METHODS,
    _canonical,
    _digest,
    _validate_name,
    package_source_identity,
    require_pilots,
    resolve_method_entries,
    save_method_plan,
    select_method_seeds,
    select_method_specs,
)
from llm_design_bench.evaluation.plan_types import (
    FrozenMethodPlan,
    MethodPlanPayload,
    MethodRequest,
    SharedSettings,
    read_plan_shape,
)
from llm_design_bench.evaluation.seed_runner import (
    DEFAULT_METHOD_SEEDS,
    SeedBenchmarkConfig,
    resolved_method_config,
)
from llm_design_bench.evaluation.unified_report import (
    UnifiedBenchmarkResult,
    run_benchmark_suite,
)
from llm_design_bench.optimizers.registry import make_method

__all__ = [
    "DOUBLE_METHODS",
    "PROTOCOL_ID",
    "freeze_method_plan",
    "load_method_plan",
    "package_source_identity",
    "require_pilots",
    "resolve_method_entries",
    "run_frozen_experiment",
    "save_method_plan",
    "shared_settings",
    "validate_method_plan",
]

PROTOCOL_ID = "llmdm_scale_stratified_v1"


def shared_settings() -> SharedSettings:
    """Return a fresh JSON-compatible copy of the group-wide settings."""
    return {
        "protocol_id": PROTOCOL_ID,
        "metric_index": 4,
        "objective": "eval/RedPajamaStackExchange/CrossEntropyLoss",
        "utility_transform": "negative_loss",
        "split": "model_scale_grouped_utility_percentile",
        "utility_percentiles": [0.0, 40.0],
        "percentile_method": "linear",
        "threshold_ties": "include_all",
        "target_model_scale": 1000,
        "target_training_steps": 19500,
        "fixed_1b": "subset_of_main_visible_without_resplitting",
        "candidate_budget": 128,
        "duplicates": "allowed_and_counted_after_rounding_to_12_decimals",
        "pilot_seeds": [0],
        "formal_seeds": list(DEFAULT_METHOD_SEEDS),
        "reference": "full_multiscale_logged_utility_evaluator_only",
        "training_normalization": "visible_data_only",
        "primary_score": "refnorm_max_score",
        "uncertainty": "sample_sd_ddof1_and_se",
        "mixed_precision": False,
        "float64_methods": sorted(DOUBLE_METHODS),
        "other_methods_dtype": "float32",
    }


def freeze_method_plan(
    bundle: FrozenDataManifest,
    methods: Sequence[MethodRequest],
    *,
    experiment_id: str,
) -> FrozenMethodPlan:
    """Expand explicitly selected methods; do not train, search, or query oracle.

    An empty kwargs mapping explicitly selects that method's current defaults.
    The protocol does not impose one member's budgets on another's methods.
    """
    entries = resolve_method_entries(methods, experiment_id=experiment_id)
    payload: MethodPlanPayload = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "data_manifest_id": bundle.manifest_id,
        "shared_settings": shared_settings(),
        "package_source": package_source_identity(),
        "methods": entries,
    }
    return {**payload, "plan_id": _digest(payload)}


def validate_method_plan(
    plan: Mapping[str, object], bundle: FrozenDataManifest
) -> None:
    payload = dict(plan)
    plan_id = payload.pop("plan_id", None)
    if plan_id != _digest(payload):
        raise ValueError("frozen method plan hash mismatch")
    if (
        payload.get("schema_version") != 1
        or payload.get("shared_settings") != shared_settings()
    ):
        raise ValueError("frozen plan does not match the agreed LLM-DM protocol")
    if payload.get("data_manifest_id") != bundle.manifest_id:
        raise ValueError("frozen plan references a different data manifest")
    # Keep the public Mapping input contract; the shape reader describes JSON dicts.
    checked = read_plan_shape(dict(plan))
    if checked["package_source"]["sha256"] != package_source_identity()["sha256"]:
        raise ValueError(
            "package source changed; create a new plan and rerun the pilot"
        )
    _validate_name(checked["experiment_id"], "experiment_id")
    if not checked["methods"]:
        raise ValueError("frozen plan contains no methods")
    run_ids = []
    for entry in checked["methods"]:
        _validate_name(entry["run_id"], "run_id")
        run_ids.append(entry["run_id"])
        expected = "float64" if entry["method_id"] in DOUBLE_METHODS else "float32"
        if entry["dtype"] != expected:
            raise ValueError("method dtype does not match the shared protocol")
        method = make_method(entry["method_id"], **entry["kwargs"])
        if _canonical(resolved_method_config(method, entry["kwargs"])) != _canonical(
            entry["kwargs"]
        ):
            raise ValueError(
                "frozen method config is incomplete or no longer compatible"
            )
    if len(set(run_ids)) != len(run_ids):
        raise ValueError("frozen plan contains duplicate run_id values")


def load_method_plan(path: str | Path, bundle: FrozenDataManifest) -> FrozenMethodPlan:
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(plan, dict):
        raise TypeError("frozen plan must be a JSON object")
    validate_method_plan(plan, bundle)
    # Structural and semantic validation above precede this JSON-boundary cast.
    return cast(FrozenMethodPlan, plan)


def run_frozen_experiment(
    bundle: FrozenDataManifest,
    plan: FrozenMethodPlan,
    *,
    data_recipes_root: str | Path,
    results_dir: str | Path,
    phase: str,
    setting: str = "multi_scale",
    run_ids: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    device: str = "cpu",
    oracle_device: str = "cpu",
    pilot_results: str | Path | None = None,
    resume: bool = False,
    infrastructure_retry_reason: str | None = None,
) -> UnifiedBenchmarkResult:
    """Explicit execution entry point; never called by preparation or freezing."""
    validate_method_plan(plan, bundle)
    if phase not in {"pilot", "formal"}:
        raise ValueError("phase must be pilot or formal")
    if setting not in {"multi_scale", "fixed_1b", "both"}:
        raise ValueError("setting must be multi_scale, fixed_1b or both")
    expected_seeds = (0,) if phase == "pilot" else DEFAULT_METHOD_SEEDS
    selected_seeds = select_method_seeds(phase, expected_seeds, seeds)
    specs = select_method_specs(plan["methods"], run_ids)
    scales = (
        [None, 1000.0]
        if setting == "both"
        else [1000.0 if setting == "fixed_1b" else None]
    )
    tasks = [
        make_frozen_data_recipes_task_spec(
            bundle,
            data_recipes_root=data_recipes_root,
            logged_model_scale=scale,
            device=oracle_device,
        )
        for scale in scales
    ]
    if phase == "formal":
        require_pilots(pilot_results, plan["plan_id"], tasks, specs)
    provenance = {
        "protocol_id": PROTOCOL_ID,
        "plan_id": plan["plan_id"],
        "data_manifest_id": bundle.manifest_id,
        "package_source_sha256": plan["package_source"]["sha256"],
        "oracle_device": oracle_device,
    }
    return run_benchmark_suite(
        tasks,
        specs,
        config=SeedBenchmarkConfig(
            experiment_id=f"{plan['experiment_id']}_{phase}",
            seeds=selected_seeds,
            required_seeds=expected_seeds,
            phase=phase,
            candidate_budget=128,
            device=device,
            results_dir=Path(results_dir),
            save_artifacts=True,
            resume=resume,
            infrastructure_retry_reason=infrastructure_retry_reason,
            package_commit=plan["package_source"]["git_commit"],
            provenance=provenance,
        ),
        metadata={"frozen_plan": dict(plan), "protocol_id": PROTOCOL_ID},
    )
