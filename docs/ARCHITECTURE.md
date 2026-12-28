# Unified PyTorch Architecture

The benchmark separates method-visible data from evaluator-only state. This is
the central reproducibility and leakage-prevention rule.

All tasks implement [BenchmarkTask](TASK_API.md). A registry factory binds a
dataset or manifest to a task. The shared runner checks method IDs and run
settings before handing off to the appropriate backend. Continuous tasks use
`BenchmarkTaskSpec` and the paired-seed runner below. `MemoryTask` uses sanitized
training examples, label-free queries and audited replay of discrete decisions.
Each backend saves submissions before scoring. Only the evaluator owns hidden
outcomes and references.

All task families expose a seed-independent `task.description`. Each method
can use the description through its public inputs or ignore it. Numerical
methods receive it with the problem metadata. Memory selectors receive it
through their training view, independently of which actions were scored.

## Continuous optimization

```text
task adapter -> frozen visible manifest -> OfflineProblem
                                              |
                           registered OfflineBBOMethod
                             /                       \
                   direct fit/search            Prepared pipeline
                                                   (visible split,
                                                   train-only transforms)
                             \                       /
                               MethodResult(candidates)
                                         |
                                  save candidates
                                         |
hidden oracle/reference ------------> evaluator -> saved results/reports
```

## Tensor contract

The data arrays in `OfflineProblem` are floating-point PyTorch tensors:

| Tensor | Shape | Meaning |
| --- | ---: | --- |
| `train_designs` | `[N, D]` | optimizer-visible physical designs |
| `train_context` | `[N, C]` | fidelity or task context for each logged row |
| `train_utility` | `[N]` | maximization utility |
| `target_context` | `[C]` | context at which final candidates are evaluated |

`metadata.description` is a `TaskDescription`: a plain-language summary, one
entry per design column and per context column, and the meaning of utility.
Methods that read text, such as LLM optimizers, use its `prompt_text()` as task
context; no other metadata field may enter a prompt.
`OfflineProblem` checks the entry counts and `BenchmarkTrial` requires it, so
every numerical benchmark trial has one ([Adding a Task](ADDING_TASKS.md)).

The data-mixture task uses simplex designs and the context
`[model_scale_millions, training_steps]`. Synthetic functions and
[LoRAHub Date, Color and DialogSum](LORAHUB.md) use box-bounded designs and constant
context. All three suites use the same method API.

## LoRAHub integration

- `tasks/lorahub.py` defines all three tasks and loads the visible training rows.
  `tasks/lorahub_oracle.py` loads the model and adapters on the first evaluation.
  `tasks/lorahub_assets.py` verifies local BBH files and the ordered adapter pool.
  The default loader selects exactly 4,000 rows per task from the bundled
  10,000-point log. An explicit data root selects a frozen visible file.
- `evaluation/lorahub_manifest.py` freezes the Bottom 40% split for each task.
  `evaluation/task_specs.py` pairs normalized training labels with an evaluator
  that returns raw accuracy for the shared reporting pipeline.
- `evaluation/lorahub_protocol.py` implements plan freezing and execution.
  It uses `evaluation/method_plan.py` for method configuration, seed selection
  and pilot verification. LLM-DM uses its own protocol in
  `evaluation/llmdm_protocol.py`. Both protocols call the same benchmark runner.

For methods using preparation, `OfflineTensorDataset` preserves original row indices.
`split_offline_dataset` uses a dedicated CPU
`torch.Generator`, making the train/validation assignment independent
of model randomness and auditable across devices.

## Fitted transforms

`prepare_offline_problem` is used by the additional methods, not imposed on every
forward method. It fits context and utility standardizers on training rows only.
Validation values never influence the fitted mean or scale, and both partitions
come solely from the shared optimizer-visible rows.

- Positive model scale is transformed with `log1p` before standardization.
- Utility is standardized for model training but remains a maximization target.
- Simplex designs use additive log-ratio coordinates with the final component
  as reference.
- Box designs use unit-box coordinates.
- Candidate outputs are decoded back to physical coordinates and validated
  before evaluation.

The optimization `to_unconstrained` and `from_unconstrained` maps
remain available for gradient search. Model coordinates and optimization
parameters are deliberately separate concepts.

## Method boundary

Every runnable method subclasses `OfflineBBOMethod` and returns a
`MethodResult`. A result contains unevaluated candidates, training
summaries, and diagnostics. Oracle utilities cannot appear in this object.

`FitThenProposeMethod` supports direct visible-data fitting and proposal.
`PreparedFitThenProposeMethod` supplies an optional preparation lifecycle:

1. deterministically split the visible dataset;
2. fit transformations on training rows;
3. call `fit_prepared`;
4. call `propose_prepared`;
5. validate the exact candidate count, dtype, device, and search-space bounds.

The runnable registry contains executable implementations. The integration
catalog separately tracks `planned`, `implemented_adaptation`, and
`parity_validated` states. Equation checks and executable contract tests do not
establish numerical equivalence to an upstream implementation.

## Current implementations and runtime

The formal registry contains 28 methods, including the official-core-derived
SPADE from the forward branch. The four overlapping baseline IDs select the
forward implementations. [Integrated Methods](INTEGRATED_METHODS.md) records ownership;
[Method Notes](METHODS.md) and [Additional Methods](ADDITIONAL_METHODS.md) describe
the selected algorithms and adaptations.

The new methods isolate module initialization with `torch.random.fork_rng`
and use the run's generator for stochastic operations. Trajectory and bridge
pairs stay within observed fidelity groups. The evaluator saves candidates after
optimization returns and before oracle evaluation, then saves evaluation arrays.

The public execution route is `llm-design-bench` (alias
`llm-design-bench-llmdm`) → frozen protocol → unified suite → seed runner → method
boundary → evaluator → artifact-backed reports. Docker uses the same entry point.
The old experiment runners/optimizer compatibility layer are removed. Generic
synthetic tasks and Prepared APIs remain available, not as a parallel formal CLI.

Within `evaluation/`, data manifests and plans establish input identity;
`seed_runner.py` executes trials, with contract/persistence/statistics/rendering
helpers; `run_artifacts.py` protects per-attempt evidence; `unified_report.py`
assembles task/method coverage and reports. `llmdm_cli.py` is the thin formal CLI,
and `report_cli.py` provides read-input/write-report operations only.

## Statistical outputs

The seed runner writes raw results before aggregation. For every metric it
reports the number of successful runs, mean, sample SD, standard error,
two-sided 95% Student-t confidence interval, observed minimum, observed
maximum, and range. Failed seeds remain in the raw table.

Tables derive from the same per-seed rows and identify the uncertainty statistic
being shown; incomplete formal coverage is not ranked. Historical result formats
remain historical evidence, not inputs to a mixed-plan leaderboard. Approving
the next campaign's budgets and running full-budget pilots happens after the code
merge, not as an architectural prerequisite.
