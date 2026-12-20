# LoRAHub Date and Color

Each task uses 10,000 uniform designs in the same 196-dimensional box
`[-0.2, 0.2]^196`. Its utility is based on exact-match accuracy on all 250
questions. Date and Color use separate Bottom 40% selections.

| Task | Registry key | Raw minimum | Raw maximum | Visible maximum | Normalized visible maximum |
| --- | --- | ---: | ---: | ---: | ---: |
| Date Understanding | `lorahub-date` | 0 | 0.464 | 0.208 | 0.448276 |
| Reasoning About Colored Objects | `lorahub-color` | 0 | 0.456 | 0.364 | 0.798246 |

These values describe the Transformers 4.50.3 H100 run. For each task, the
4,000th raw accuracy in ascending order sets the cutoff. Keep every lower
score. Among ties ordered by original row ID, draw the remaining rows without
replacement with a fresh PCG64 generator seeded at 43. Restore source order
after selection. Date takes 97 of 460 tied rows and Color takes 32 of 370.

The training label and reported score are both
`(accuracy - min_10k) / (max_10k - min_10k)`. Compute both extrema on the
full log **for that task**. A better candidate can score above 1. The
report's `raw_max_utility` stays in accuracy units and `refnorm_max_score`
is the primary score. The runner records both scales for D(best) too.

## Prepare the data

Start with a completed external 10,000-point log. The benchmark imports the
designs and scores without running any model. Install the base package for
preparation and training. For evaluation, install CUDA-enabled PyTorch and
the optional LoRAHub dependencies with `python -m pip install -e ".[lorahub]"`.
The reference environment used Python 3.11 and PyTorch 2.6 with CUDA 12.4.

```bash
python -m pip install -e .
llm-design-bench lorahub prepare --source /path/to/source \
  --scores /path/to/scores.csv \
  --output results/lorahub/bottom40
```

The source directory contains `X.npy` and `dataset_manifest.json`. The CSV
must have `point_id` 0 through 9999 in order and raw `date_accuracy` and
`color_accuracy` columns. Omit `--scores` for the original completed dataset
directory with `scores.npy` and `complete.json`. Use a new output directory.
For NumPy input, the loader locates each BBH column by its full task name
in the dataset manifest. Other score columns are ignored.

Distribute only the relevant `visible/date.npz` or `visible/color.npz` to
each optimizer. Keep the source files and `evaluator/` private. The latter
contains row IDs, tie statistics, raw reference vectors and hashes. On an
optimizer machine, keep the same `visible/` subdirectory layout.

```python
from llm_design_bench import OfflineProblem, make

task = make("lorahub-date", data_root="results/lorahub/bottom40")
problem = OfflineProblem.from_task(task)
assert problem.train_designs.shape == (4000, 196)
```

## Freeze, pilot and run

Use the same methods JSON format as LLM-DM. A plan covers both tasks, so
task shards use the same method defaults and data identity. For example,
save the following baseline selection as `methods.json`.

```json
[
  {"method_id": "random_search", "kwargs": {}},
  {"method_id": "best_logged", "kwargs": {}}
]
```

```bash
llm-design-bench lorahub freeze --data-bundle results/lorahub/bottom40 \
  --methods-file methods.json --experiment-id bbh \
  --output results/lorahub/plan.json
llm-design-bench lorahub run --phase pilot --task both \
  --data-bundle results/lorahub/bottom40 --plan results/lorahub/plan.json \
  --bbh /path/to/bbh --results-dir results/lorahub/pilot
llm-design-bench lorahub run --phase formal --task both \
  --data-bundle results/lorahub/bottom40 --plan results/lorahub/plan.json \
  --bbh /path/to/bbh --pilot-results results/lorahub/pilot \
  --results-dir results/lorahub/formal
```

Use `--task date` or `--task color` for a single task. Repeat `--run-id` or
`--seed` to select shards. Pilot uses seed 0 and formal uses 38–45. Each
method returns 128 candidates in one batch. The shared runner saves
`candidates.npz` before scoring. It saves raw `utility` and normalized
`refnorm_score` arrays in `evaluation.npz` and writes the unified reports.
`--resume` verifies completed attempts. Repeated candidates in a new
submission each consume one evaluation.

Plans include hashes of the benchmark and evaluator sources. After a source
change, freeze a new plan and run its seed-0 pilot in a fresh results directory
before starting formal runs. An unchanged data bundle can be reused.

## Oracle

The CLI supports CUDA inference on A100, H100 and other compatible GPUs.
It records the oracle GPU model in each run's provenance. The reference
accuracies and normalization bounds come from the original H100 log.
Decoded answers can vary across devices. Both pilot and formal runs use BF16,
250 examples per batch, a 512-token input limit and greedy generation of up
to eight tokens.

Supply `date_understanding.json` and `reasoning_about_colored_objects.json`
in the BBH directory. The [asset manifest](../src/llm_design_bench/tasks/lorahub_assets.json)
lists the BBH source URL and checksums, base model revision and adapter order.
The base model and 196 adapters come from the local Hugging Face cache.
Use `--adapter-root` to point to the staged `lorahub-part-*`
directories instead. The oracle validates adapter contents and BBH checksums,
reuses the loaded model and tokenized questions, mixes the A and B factors
for every candidate, and generates all answers again. It has no score
lookup or fallback. The fixed context is `[1, 1]`.

For a small local inference check, use the Python API with the complete
bundle. CPU FP32 and smaller batches can change decoded answers.

```python
from llm_design_bench import make
from llm_design_bench.tasks.lorahub_oracle import BBHOracle

oracle = BBHOracle("/path/to/bbh", device="cpu", batch_size=8)
task = make("lorahub-color", data_root="results/lorahub/bottom40", oracle=oracle)
batch = task.at_target_fidelity(task.logged_x.mixtures[:1])
print(task.predict(batch))  # normalized score
```

For the unified runner use `make_lorahub_task_spec("color", data_root=..., oracle=oracle)`
from `llm_design_bench.evaluation`. Its evaluator returns raw accuracy and
the runner applies the reference transform once.
