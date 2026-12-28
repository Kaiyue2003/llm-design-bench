# Adding a Task

## How a task enters the benchmark

Every [registered task](TASK_API.md) provides a `TaskDescription` through
`task.description`. Define it from the task's public rules and settings, so
reading it never runs an evaluation or samples a seed. Methods may ignore it.

For structured decisions, describe what to choose in `design_variables` and
what the method observes in `context_variables`. For example, the
[memory selector](MEMORY_RETRIEVAL.md) chooses one ordered tuple of IDs per
query. Its description explains the allowed ranks, the visible candidates and
the answer F1 objective. It contains no individual queries or outcomes.

## Numerical tasks

A numerical task reaches benchmark runs through a `BenchmarkTaskSpec`. Its
`trial_factory(seed)` returns a `BenchmarkTrial` holding two sides:

- the evaluator-side task (oracle and hidden reference), which methods never see;
- the method-visible `OfflineProblem`: logged designs, context, utility, target
  context, design space and `ProblemMetadata`.

Existing builders to copy: `make_synthetic_task_spec` and
`make_data_recipes_task_spec` in `evaluation/task_specs.py`, and
`make_frozen_data_recipes_task_spec` in `evaluation/data_manifest.py`.

Use the same description in `BenchmarkTaskSpec(description=..., ...)` and
`ProblemMetadata(description=..., ...)` for every seed. The spec requires
the keyword even when a custom trial factory already sets the metadata.

`metadata.description.prompt_text()` is the only metadata a prompt may contain.
Every other metadata field, including `task_name`, `objective_name`, `source` and
`extra`, is for running and reporting and must stay out of prompts. The logged
rows, bounds and target context come from the problem tensors.

| Field | What to write | Enforced |
| --- | --- | --- |
| `summary` | What is optimized, what one logged row is, where final candidates are scored | non-empty |
| `design_variables` | One entry per design column, in column order: what the value means and any constraint | one entry per `design_space` dimension, none blank |
| `context_variables` | One entry per context column, such as model size; say "unused" for a constant column | one entry per `target_context` column, none blank |
| `utility` | What y measures and how it relates to the raw metric, for example "negative loss, higher is better" | non-empty |

`TaskDescription` rejects blank fields and non-tuple variable lists.
`OfflineProblem` checks column counts. `BenchmarkTrial` requires a description,
and `BenchmarkTaskSpec.build_trial(seed)` checks it against the task declaration
before any method runs.

### Write meaning, not numbers

Bounds, dimensions, logged rows and the target context values are already in
the problem tensors, and a prompt builder reads them from there. Repeating them
in the text lets the two drift apart.

### Never leak

Do not put any of these in the description:

- the location or value of the optimum, the best reachable utility, or how far
  the logged best is from it;
- anything about rows the method may not see, such as the unreleased
  high-utility part of the dataset or the evaluation reference;
- a name that identifies a known function or benchmark whose answer a language
  model may have memorized. Synthetic functions are described without their
  names for this reason; `task_name` and `objective_name` still name them, so a
  prompt builder must copy neither into a prompt.

Code can check that every column is described, not whether the text is right or
leaks. Reviewers check both.

## Example

The data-recipes description (`tasks/data_recipes.py`, metric index 4):

```python
TaskDescription(
    summary=(
        "Choose the pre-training data mixture for a language model, drawn from five "
        "RedPajama subsets. Each logged row is one training run: the mixture it used, "
        "the model size and number of training steps it ran at, and the utility it "
        "reached. The five shares are non-negative and sum to 1. Final candidates are "
        "scored at the target context."
    ),
    design_variables=(
        "Share of training data from Wikipedia articles.",
        "Share from StackExchange questions and answers.",
        "Share from GitHub source code.",
        "Share from arXiv scientific papers.",
        "Share from books.",
    ),
    context_variables=(
        "Model size of the run, in millions of parameters.",
        "Number of training steps of the run.",
    ),
    utility=(
        "Negative cross-entropy loss (eval/RedPajamaStackExchange/CrossEntropyLoss) "
        "of each run at its own model size and number of training steps; higher is better."
    ),
)
```

Keep the description next to the task's own code. Build it from the selected
metric if the task supports multiple objectives.

## Tests

Add a test that checks the description against the task's problem shape, and
make it run without external assets so CI covers it.
`tests/test_task_descriptions.py` does this for data-recipes (the real task
needs a separate checkout, so the test builds the problem shape directly) and
for every synthetic function, including a check that `prompt_text()` never names
the function.
