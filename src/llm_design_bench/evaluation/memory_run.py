"""Run frozen memory selectors and resume without replacing committed decisions.

One directory lock serializes a results root. Logical runs retain one choice
file and append-only attempt directories. There is no live LLM/oracle call.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Literal, cast
from uuid import uuid4

from llm_design_bench.evaluation.memory_decisions import (
    prepare_memory_decisions,
    save_memory_decisions,
)
from llm_design_bench.evaluation.memory_plan import (
    MemoryRunPlan,
    load_memory_plan,
    save_memory_plan,
    validate_memory_plan,
)
from llm_design_bench.evaluation.memory_protocol import MemoryManifest
from llm_design_bench.evaluation.memory_replay_io import evaluate_saved_memory_decisions
from llm_design_bench.evaluation.memory_run_io import (
    MemoryRunOutcome,
    checked_choices,
    completed_outcome,
    completion_record,
    run_identity,
    runtime_record,
)
from llm_design_bench.evaluation.run_artifacts import atomic_json, result_directory_lock
from llm_design_bench.optimizers.memory_selector import create_memory_selector
from llm_design_bench.tasks.memory_task import MemoryTask
from llm_design_bench.tasks.memory_types import MemoryDataset


def _selection(
    plan: MemoryRunPlan,
    method_ids: tuple[str, ...] | None,
    method_seeds: tuple[int, ...] | None,
) -> tuple[tuple[str, int], ...]:
    available = tuple(spec.method_id for spec in plan.methods)
    methods = available if method_ids is None else method_ids
    seeds = plan.method_seeds if method_seeds is None else method_seeds
    if (
        type(methods) is not tuple
        or not methods
        or any(type(m) is not str or m not in available for m in methods)
        or len(set(methods)) != len(methods)
    ):
        raise ValueError("method filter must be a nonempty, unique subset of the plan")
    if (
        type(seeds) is not tuple
        or not seeds
        or any(type(s) is not int or s not in plan.method_seeds for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("seed filter must be a nonempty, unique subset of the plan")
    return tuple((m, s) for m in methods for s in seeds)


def _bind_plan(
    scoped: Path,
    dataset: MemoryDataset,
    manifest: MemoryManifest,
    plan: MemoryRunPlan,
    *,
    create: bool,
) -> None:
    path = scoped / "plan.json"
    if path.exists():
        saved = load_memory_plan(path, dataset, manifest, check_runtime=False)
        if saved != plan:
            raise ValueError("saved memory plan differs from requested plan")
    elif create and not scoped.exists():
        save_memory_plan(plan, path)
    else:
        raise ValueError(
            "saved memory plan is missing; preserve and inspect this directory"
        )


def _execute_attempt(
    logical: Path,
    dataset: MemoryDataset,
    manifest: MemoryManifest,
    plan: MemoryRunPlan,
    method_id: str,
    seed: int,
    retry_reason: str | None,
) -> MemoryRunOutcome:
    identity = run_identity(plan, method_id, seed)
    attempt = logical / "attempts" / uuid4().hex
    attempt.mkdir(parents=True, exist_ok=False)
    atomic_json(
        attempt / "intent.json",
        {
            "schema_version": 1,
            "identity": identity,
            "runtime": runtime_record(),
            "retry_reason": retry_reason,
        },
    )
    choices = logical / "choices" / "decisions.json"
    stage = "select"
    try:
        if not choices.exists():
            spec = next(s for s in plan.methods if s.method_id == method_id)
            selector = create_memory_selector(
                method_id, method_seed=seed, config=spec.config
            )
            problem = MemoryTask(
                dataset=dataset,
                manifest=manifest,
                partition=cast(Literal["validation", "holdout"], plan.partition),
            ).build_problem(seed)
            selector.fit(problem.training_view)
            batch = prepare_memory_decisions(
                dataset,
                manifest,
                partition=plan.partition,
                method_id=method_id,
                method_seed=seed,
                decisions=selector.select(problem.queries),
            )
            save_memory_decisions(batch, choices, dataset=dataset, manifest=manifest)
        batch = checked_choices(choices, dataset, manifest, identity)
        stage = "replay"
        report = evaluate_saved_memory_decisions(
            dataset, manifest, choices, attempt / "replay"
        )
        atomic_json(
            attempt / "completion.json",
            completion_record(attempt, choices, identity, batch.decision_id),
        )
        return MemoryRunOutcome(method_id, seed, attempt / "replay", report, False)
    except Exception as error:
        atomic_json(
            attempt / "failure.json",
            {
                "schema_version": 1,
                "identity": identity,
                "stage": stage,
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        raise


def run_memory_plan(
    dataset: MemoryDataset,
    manifest: MemoryManifest,
    plan: MemoryRunPlan,
    results_dir: str | Path,
    *,
    resume: bool = False,
    infrastructure_retry_reason: str | None = None,
    method_ids: tuple[str, ...] | None = None,
    method_seeds: tuple[int, ...] | None = None,
) -> tuple[MemoryRunOutcome, ...]:
    """Execute explicitly selected frozen runs; never automatically retry failures.

    Resume verifies and reuses completed runs. An incomplete run additionally
    requires an operator-supplied infrastructure reason, preserved in its next
    intent. Saved choices are always reused. If interrupted before committing
    choices, these four versioned deterministic baselines can restart selection.
    """
    validate_memory_plan(plan, dataset, manifest)
    if type(resume) is not bool:
        raise ValueError("resume must be boolean")
    if infrastructure_retry_reason is not None and (
        type(infrastructure_retry_reason) is not str
        or not infrastructure_retry_reason.strip()
        or not resume
    ):
        raise ValueError(
            "an infrastructure retry requires --resume and a nonempty reason"
        )
    selected = _selection(plan, method_ids, method_seeds)
    root = Path(results_dir)
    scoped = root / plan.plan_id
    outcomes = []
    with result_directory_lock(root):
        _bind_plan(scoped, dataset, manifest, plan, create=True)
        for method_id, seed in selected:
            logical = scoped / method_id / f"seed-{seed}"
            identity = run_identity(plan, method_id, seed)
            existed = logical.exists()
            if existed:
                if not resume:
                    raise FileExistsError(
                        f"memory run already exists; use --resume: {logical}"
                    )
                # mkdir/identity commit is itself interruptible, before any choices.
                if not (logical / "identity.json").exists():
                    if any(logical.iterdir()):
                        raise ValueError(
                            "nonempty memory run has no identity; inspect it"
                        )
                    if infrastructure_retry_reason is None:
                        raise ValueError(
                            "interrupted memory dispatch requires an infrastructure retry reason"
                        )
                    atomic_json(logical / "identity.json", identity)
                complete = completed_outcome(logical, dataset, manifest, identity)
                if complete is not None:
                    outcomes.append(complete)
                    continue
                if infrastructure_retry_reason is None:
                    raise ValueError(
                        "prior memory run was interrupted or failed; inspect it and supply an infrastructure retry reason"
                    )
            else:
                logical.mkdir(parents=True, exist_ok=False)
                atomic_json(logical / "identity.json", identity)
            outcome = _execute_attempt(
                logical,
                dataset,
                manifest,
                plan,
                method_id,
                seed,
                infrastructure_retry_reason if existed else None,
            )
            # Return only results that pass the same verification used on resume.
            verified = completed_outcome(logical, dataset, manifest, identity)
            if verified is None or verified.report != outcome.report:
                raise ValueError("new memory result failed post-write verification")
            outcomes.append(replace(verified, reused=False))
    return tuple(outcomes)


def verify_memory_plan_results(
    dataset: MemoryDataset,
    manifest: MemoryManifest,
    plan: MemoryRunPlan,
    results_dir: str | Path,
) -> tuple[MemoryRunOutcome, ...]:
    """Require every planned method/seed, checking saved choices against raw logs.

    This archival operation does not fit/select or require the original runtime;
    it recomputes report semantics using the installed verifier. The original
    plan and attempt runtime remain recorded, not rewritten as current results.
    """
    validate_memory_plan(plan, dataset, manifest, check_runtime=False)
    root = Path(results_dir)
    if not root.is_dir():
        raise ValueError("memory results directory does not exist")
    scoped = root / plan.plan_id
    outcomes = []
    with result_directory_lock(root):
        _bind_plan(scoped, dataset, manifest, plan, create=False)
        for method_id, seed in _selection(plan, None, None):
            logical = scoped / method_id / f"seed-{seed}"
            if not (logical / "identity.json").is_file():
                raise ValueError(f"missing planned memory run: {method_id}/seed-{seed}")
            complete = completed_outcome(
                logical, dataset, manifest, run_identity(plan, method_id, seed)
            )
            if complete is None:
                raise ValueError(
                    f"incomplete planned memory run: {method_id}/seed-{seed}"
                )
            outcomes.append(complete)
    return tuple(outcomes)
