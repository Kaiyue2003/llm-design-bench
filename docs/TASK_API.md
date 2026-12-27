# Registering and running benchmark tasks

Use `task_names()` or `llm-design-bench tasks` for discovery. A name identifies a
factory. Calling `make_task(name, **settings)` binds the data and returns a
`BenchmarkTask`. For example, the name `synthetic-ackley` retains the existing
report ID `ackley`. A task's `method_kind` identifies its decision interface and
`method_ids` lists the methods registered for that interface.

Every `BenchmarkTask` must provide a `TaskDescription`. Read
`task.description.prompt_text()` to inspect the task without generating a trial.
Each method can decide whether to use the text. Give methods only the public
problem or its allowed fields. The task itself stays with the evaluator.

| Factory | Required inputs | Method input | Submission | Return from run_task |
| --- | --- | --- | --- | --- |
| `synthetic-<function>` | Optional `logged_samples` | `OfflineProblem` | Bounded design matrix | `UnifiedBenchmarkResult` |
| `data-recipes`, `data-recipes-stack-exchange`, `data-recipes-1b` | Trusted `data_recipes_root`, optional frozen `bundle` | `OfflineProblem` restricted to visible records | Mixture matrix | `UnifiedBenchmarkResult` |
| `memory` | Verified `dataset`, `manifest`, explicit `partition` | `MemoryProblem` | One ordered selection per query | Tuple of `MemoryRunOutcome` |
| `rag-hotpotqa` | `root` with release, retrieval cache, questions and corpus | `OfflineProblem` | Unit-cube retrieval configurations | `UnifiedBenchmarkResult` |
| `lorahub-date`, `lorahub-color`, `lorahub-dialogsum` | Scoring `oracle`, optional frozen `data_root` | `OfflineProblem` | Signed adapter weights | `UnifiedBenchmarkResult` |

## Data and execution

For [LoRAHub](LORAHUB.md) training alone, `make("lorahub-date")` uses the bundled
log without an oracle. Use `make_task("lorahub-date", oracle=...)` for a scored
run. The shared runner uses raw metrics for evaluation and normalizes once.
Use the frozen LoRAHub CLI for formal experiments with verified resumption.

For HotpotQA, `make_task("rag-hotpotqa", root=...)` builds its problem from
`release.jsonl` alone. Scoring needs the corresponding cache and a generator.
Pass `generate=` for a custom generator, or install vLLM on the GPU evaluator.
The split CPU/GPU workflow is documented in `scripts/rag_methods.py`. Use
a fresh results directory when the generator, cache or proposals change.

`task.build_problem(seed).description` matches `task.description` for every
built-in task. Numerical methods get isolated tensors and can also read
`problem.metadata.description`. A memory selector can read `view.description`
during `fit` and receives queries without rewards during selection. Validation
and holdout use the same task-level split across method seeds.

```python
from llm_design_bench import make_task, run_task

task = make_task("synthetic-booth", logged_samples=32)
result = run_task(
    task,
    methods=("best_logged", "sobol"),
    seeds=(0, 1),
    experiment_id="booth-demo",
    results_dir="results/booth-demo",
    candidate_budget=8,
)
print(result.summary[["method_id", "successful_runs", "raw_max_utility_mean"]])
```

For memory, see the [fixture example](../examples/memory_quickstart.py) and
[instructions for the external data](MEMORY_RETRIEVAL.md#shared-task-entry-point).
The four current selectors operate on discrete actions. The 28 built-in
continuous optimization methods require numerical designs. An incompatible
method ID is rejected before a run directory is created.

Each backend preserves its own metric definitions, missing-data rules and
artifacts. A memory query has one decision, scored against matching logged
outcomes. Taking the highest observed F1 over all actions would expose the
answer to the selector. Never combine those F1 values with normalized
best-of-batch utilities in a common ranking.

Use a fresh output directory for a new experiment. Set `resume=True` to reuse
verified matching attempts. Numerical resume requires an evaluator identity.
For DataMixture pass a verified `FrozenDataManifest` as `bundle`, alongside
`data_recipes_root`. Without that bundle, the exploratory factory cannot pin
the simulator weights. For formal LLM-DM experiments use the
[frozen workflow](REPRODUCING.md) including its pilot checks.

## Adding a task

1. For a continuous problem, use `BenchmarkTaskSpec` from
   `llm_design_bench.evaluation`. Its `trial_factory(seed)` returns a
   `BenchmarkTrial` with the visible `OfflineProblem`, evaluator and reference
   utilities. Pass the same [TaskDescription](ADDING_TASKS.md) as the required
   `description=` keyword to `BenchmarkTaskSpec` and to each trial's
   `ProblemMetadata`. Use an empty context tuple for a context-free problem.
   A `DesignEvaluator` implements `evaluate(designs)` and returns one
   finite maximization utility per row, in submission order. Validation of
   design-space constraints happens before evaluation. Existing evaluators with
   `at_target_fidelity` and `predict` remain supported. Include an `evaluator_id`
   that changes with external assets or custom scoring code to enable resume.
2. For a different decision type, subclass
   `BenchmarkTask[ProblemType, ReportType]`. Supply `task_id`, `method_kind`,
   `description`, `method_ids`, `build_problem(seed)` and `run(request: TaskRun)`.
   Share the description through the method's public input. Keep private
   labels and score lookup in the backend. Validate and persist submissions
   before consulting the evaluator. The [memory adapter](../src/llm_design_bench/tasks/memory_task.py)
   shows how to reuse an existing audited backend.
3. Call `register_task("my-task", factory)` during application initialization.
   Registration is local to the Python process, lazy and rejects duplicate
   names. Built-ins are registered in `registry.py`. Keep data loading inside
   the factory. No change to `run_task` is needed.
4. Test label isolation, compatibility, output validation, scoring order,
   replay and recovery. See [the context-free example](../tests/test_task_entrypoint.py)
   and [memory adapter tests](../tests/test_memory_task_adapter.py).

The older `make()` API still returns the original raw numerical datasets.
Use `make_task()` for the task runner. In particular, the raw data-recipes
dataset contains the full log and should never be passed directly to a method.
