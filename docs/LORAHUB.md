# LoRAHub Date, Color and DialogSum

Each task uses 10,000 uniform designs in the same 196-dimensional box
`[-0.2, 0.2]^196` and a separate Bottom 40% selection. Date and Color use
exact-match accuracy on 250 questions. DialogSum uses ROUGE-L F1 on 500 test
dialogues, averaging all three references per dialogue.

| Task | Registry key | Raw minimum | Raw maximum | Visible maximum | Normalized visible maximum |
| --- | --- | ---: | ---: | ---: | ---: |
| Date Understanding | `lorahub-date` | 0 | 0.464 | 0.208 | 0.448276 |
| Reasoning About Colored Objects | `lorahub-color` | 0 | 0.456 | 0.364 | 0.798246 |
| DialogSum | `lorahub-dialogsum` | 0.088822 | 0.299867 | 0.286176 | 0.935128 |

These values describe the Transformers 4.50.3 H100 run. For each task, the
4,000th raw accuracy in ascending order sets the cutoff. Keep every lower
score. Among ties ordered by original row ID, draw the remaining rows without
replacement with a fresh PCG64 generator seeded at 43. Restore source order
after selection. Date takes 97 of 460 tied rows, Color takes 32 of 370, and
DialogSum takes its single boundary row.

The training label and reported score are both
`(score - min_10k) / (max_10k - min_10k)`. Compute both extrema on the
full log **for that task**. A better candidate can score above 1. The
report's `raw_max_utility` stays in the task's native metric units and
`refnorm_max_score` is the primary score. The runner records both scales
for D(best) too.

## Offline training

The base installation includes [lorahub_10k.npz](../src/llm_design_bench/tasks/lorahub_10k.npz).
It contains four float64 arrays in the original point order. Row `i` of
`designs` (10,000 × 196) corresponds to entry `i` of `date_accuracy`,
`color_accuracy` and `dialogsum_rougeL_f1` (10,000 each). The uniform designs
use PCG64 seed 42.
The scores are the raw measurements from the H100 run above.

Use the standard task and problem APIs without a data path or an oracle.
Each problem contains exactly 4,000 rows. Pass only the problem to the method.

```python
from llm_design_bench import OfflineProblem, OfflineTensorDataset, make

date = OfflineProblem.from_task(make("lorahub-date"))
color = OfflineProblem.from_task(make("lorahub-color"))
dialogsum = OfflineProblem.from_task(make("lorahub-dialogsum"))
for problem in (date, color, dialogsum):
    assert problem.train_designs.shape == (4000, 196)
    assert problem.train_utility.shape == (4000,)

# Optional PyTorch dataset for a custom training loop.
dataset = OfflineTensorDataset.from_problem(date)
```

The data-mixture percentile mask keeps all cutoff ties. Applied to these
single-fidelity logs it would include 4,363 Date rows and 4,338 Color rows.
Both the task loader and the frozen workflow use the exact-count rule above.

## Prepare a frozen bundle

For the CLI workflow, export the same split to a new directory. This step
uses the packaged archive and requires no model downloads.

```bash
llm-design-bench lorahub prepare --output results/lorahub/bottom40
```

The `visible/` directory contains one optimizer file per task. Pass
`data_root="results/lorahub/bottom40"` to `make` to read the corresponding
visible file directly. The `evaluator/` directory holds the full reference
scores, row IDs, tie statistics and checksums. The full archive is available
to anyone with the package. For filesystem isolation, give the optimizer
only its visible file and an environment without the full archive.

To import a different completed run, supply `--source /path/to/source`
with `X.npy`, `dataset_manifest.json`, `scores.npy` and `complete.json`.
Alternatively, add `--scores /path/to/scores.csv` to use CSV scores instead
of the score matrix and completion record. CSV rows must have `point_id`
0 through 9999 in order and raw `date_accuracy`, `color_accuracy` and
`dialogsum_rougeL_f1` columns.
NumPy columns are located by their full BBH names in the source manifest.

## Freeze, pilot and run

Use the same methods JSON format as LLM-DM. A plan covers all three tasks, so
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

Use `--task date`, `--task color` or `--task dialogsum` for a single task. Repeat `--run-id` or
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

For evaluation install CUDA-enabled PyTorch and the optional dependencies
with `python -m pip install -e ".[lorahub]"`. The reference environment
used Python 3.11 and PyTorch 2.6 with CUDA 12.4.

The CLI supports CUDA inference on A100, H100 and other compatible GPUs.
It records the oracle GPU model in each run's provenance. The reference scores and normalization bounds come from the original H100 log.
Decoded answers can vary across devices. Date and Color use BF16, 250 examples
per batch, a 512-token input limit and greedy generation of up to eight tokens.
DialogSum uses BF16, dynamic longest padding in batches of 125, a 1024-token
input limit and greedy generation of up to 128 tokens.

Supply `date_understanding.json`, `reasoning_about_colored_objects.json` and
the pinned DialogSum `test.csv` in the evaluator directory. The DialogSum file
may be named `dialogsum_test.csv` or placed at `dialogsum/test.csv`. The [asset manifest](../src/llm_design_bench/tasks/lorahub_assets.json)
lists the BBH source URL and checksums, base model revision and adapter order.
The oracle first checks the local Hugging Face cache for the pinned base model
and 196 adapters. On a cache miss it downloads the required files from
Hugging Face. For offline runs, populate the cache in advance or use
`--adapter-root` to supply staged `lorahub-part-*` directories and cache the
base model. The oracle validates adapter contents and BBH checksums,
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
