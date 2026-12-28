# Memory retrieval: data and development protocol

This is a separate, experimental **development replay workflow**, not a new formal
LLM-DM task. It implements release loading, split manifests, outcome-blind
baselines, original-log replay, audited output files, and task-balanced reports.
It has a Python API and `llm-design-bench memory` commands, also available through
the existing Docker entry point. These four baselines do not train a selector or
call a live agent/LLM. Existing DataMixture plans, methods, results and top-level
CLI commands are unchanged. Memory replay has its own method registry.

## External data

The supported collaborator release is `memory-retrieval-data-v1-20260915.zip`.
Keep it outside the source package; neither pip installation nor package import
downloads it. Obtain the data through the project's agreed distribution channel.
Its SHA-256 is:

```text
64942e0c130f784b22078fdc560e79e620397ab62f72e8f510388993cf1b6fd7
```

`load_memory_dataset` verifies the ZIP and all members listed in `SHA256SUMS`,
rejects incomplete checksum coverage and unsafe archive paths, and reads bounded
UTF-8 JSON/JSONL. It never extracts the archive, executes its Python files, or
follows source-machine paths in provenance records. A checksum manifest establishes
internal consistency; use the independently obtained ZIP hash to pin a release.

The loader decodes the shared memory store, contexts, evaluations, scheduled
missing records, collection metadata, and source task rosters. Answer-key tasks,
full trajectories, parents, and extension-selection evidence are hashed but not
decoded by this adapter. There are no new third-party dependencies.

Audited v1 source counts, before protocol filtering:

| Source | Task roster | Contexts | Observed evaluations | Scheduled missing |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek | 1,000 | 1,231 | 27,358 | 0 |
| Sol | 1,000 | 1,032 | 27,509 | 41 |

The shared store has 22,770 memories. Both agents have the same 1,000 task IDs;
51 overlap the memory store's source tasks. The source release is development
data, not an independently collected final test set.

## Data boundary

The evaluator owns `MemoryDataset`, its `MemoryCorpus` records, and manifests.
These immutable records preserve original rewards, statuses, collection phases,
paired-empty baselines, ordered selections, and missing-observation identities.
Identifiers, parent/context/task links, candidate membership, numeric values,
baseline pairing, and collection counts are checked during loading. Missing
observations are not assigned a zero reward. Truncated observations are retained;
the loader does not selectively discard outcomes.

Only `MemorySelectorView` should be passed to a method:

- `description`: the same public `TaskDescription` as on `MemoryTask` and
  `MemoryProblem`. A selector can read `view.description.prompt_text()` in
  `fit`. The text describes legal choices and scoring and is identical for
  train, validation and holdout.
- `queries`: query/task/context identifiers, agent name, pre-decision context
  text, and ordered candidate memories containing only ID, text, and title.
- `training_examples`: selected memory IDs and observed reward, attached to the
  sanitized query, **only for the training partition**.

Validation and holdout views have empty `training_examples`. No answer keys,
predictions, future trajectories, memory-source task metadata, paired evaluation
IDs, or held-out rewards are included in the method-facing objects. This is an
API isolation contract, not a security sandbox for untrusted Python running in
the evaluator's process. Do not pass the raw dataset or manifest to a selector.

## Independent development protocol

The versioned rule is `memory-retrieval-original-canonical10-v1`:

1. Group by task ID **across all contexts, parent episodes, rollouts, and agents**.
   Agent rosters must agree; do not silently reduce them to an intersection.
2. Quarantine the 51 source-overlap tasks before partitioning the remaining 949.
   Do not delete their memories or modify any of the original top-50 pools.
3. Require explicit train fraction, validation fraction, and nonnegative split
   seed. Hash-sort task IDs deterministically; floor the train/validation counts
   and assign the remainder to holdout. All three partitions must be nonempty.
4. Use original-collection observations of exactly ten canonical actions: empty,
   each individual memory at ranks 1 through 8, and the **ordered** pair at ranks
   1 and 2. Ranks are one-based positions in the original candidate pool. Original
   tail actions and `reranker_extension` records remain in the raw dataset but
   are outside this protocol. They are not independent extra repetitions.
5. Audit canonical-action coverage per parent/seed/rollout. Every canonical action
   must have either its original observation or an explicit missing record.
   Missing rows stay visible to the evaluator; they do not remove tasks from the
   shared partition or acquire fabricated labels.

Across all partitions including quarantine, v1 has 19,860 canonical observations
and no missing ones for DeepSeek; Sol has 19,958 observations and 32 missing
canonical observations. Its other nine missing records are outside canonical10.

Utility is the original `answer_f1`, maximized unchanged. The DataMixture loss
negation, utility-percentile split, K=128 candidate budget, and eight formal seed
schedule are **not automatically transferred to this discrete memory task**.
DeepSeek is the default selected agent; request both explicitly for paired
analysis. Selecting different agents does not change the shared task partition.

No official split proportions or real-data manifest have been frozen by this
integration. Partitioning these development records does not turn their holdout
into an independent publication test set. Training budgets, an agreed Sol
comparison population, agreed real-data run plans, and any final held-out
collection remain experimental decisions. The software can now freeze explicit
baseline run plans; this integration does not choose those real-data settings.

## Shared task entry point

The [task API](TASK_API.md) registers memory retrieval as `memory`. It uses the
same plans, method restrictions and replay verification as the memory CLI.
After creating a dataset and a checked manifest as described below, run:

```python
from llm_design_bench import make_task, run_task

task = make_task("memory", dataset=dataset, manifest=manifest, partition="validation")
outcomes = run_task(
    task, methods=task.method_ids, seeds=(0,),
    experiment_id="memory-dev", results_dir="results/memory-dev",
)
for outcome in outcomes:
    for agent in outcome.report.agents:
        print(outcome.method_id, agent.agent, agent.metrics.answer_f1, agent.coverage)
```

The example uses seed 0 for development. The selected partition, methods, seeds
and input identities are frozen in the saved plan. The task requires CPU and
one decision per query. Omit `candidate_budget` or set it to 1. A repeated call
with `resume=True` verifies saved results before reusing them. Use the native
memory CLI for partial runs or a documented infrastructure retry.

## Python usage

Install the checkout containing this API using the existing pip instructions.
Supply the ZIP path and **agreed** configuration values explicitly:

```python
from llm_design_bench.tasks.memory_retrieval import load_memory_dataset
from llm_design_bench.evaluation.memory_protocol import (
    MemorySplitConfig,
    load_memory_manifest,
    prepare_memory_manifest,
    save_memory_manifest,
    selector_view,
)


def prepare_memory_data(zip_path, manifest_path, *, train_fraction,
                        validation_fraction, split_seed):
    dataset = load_memory_dataset(
        zip_path,
        expected_sha256=(
            "64942e0c130f784b22078fdc560e79e620397ab62f72e8f510388993cf1b6fd7"
        ),
    )
    config = MemorySplitConfig(
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
        split_seed=split_seed,
        agents=("deepseek",),  # Or explicitly ("deepseek", "sol").
    )
    manifest = prepare_memory_manifest(dataset, config)
    save_memory_manifest(manifest, manifest_path)
    checked = load_memory_manifest(manifest_path, dataset)
    train = selector_view(dataset, checked, "train")
    validation = selector_view(dataset, checked, "validation")
    holdout = selector_view(dataset, checked, "holdout")
    return train, validation, holdout
```

The JSON manifest records source fingerprints, split configuration, task lists,
quarantine, exact context/evaluation IDs, explicit missing keys, and counts. Its
`manifest_id` covers the complete content. Loading checks that identity **and**
reconstructs membership from the supplied verified dataset, so an edited file
with a recomputed hash still cannot substitute rows. Saving is atomic under the
existing result-directory lock and refuses to overwrite a manifest. To reuse an
existing manifest, load it; to change the protocol, use a new output path.

## Original-log replay and baselines

`canonical_memory_actions(query)` in `tasks.memory_actions` provides the ten
legal ordered ID tuples using public candidate ranks only. Seeing all 50
candidates does not authorize rank-nine singletons, arbitrary pairs, reversed
pairs, or unobserved actions. Invalid output is rejected, not scored as zero.
The action definitions are shared with the protocol; existing manifest identities
have not changed.

`select_memory_baseline(queries, method_id=..., method_seed=...)` accepts only
sanitized queries. It implements `empty`, `rank1`, `top2` (the ordered first two),
and `uniform` (uniform over all ten legal actions). It never receives observed
rewards or chooses the highest true evaluation score. Uniform randomness is
local to each `(baseline version, method seed, agent, context ID)`, so ordering,
batching, and unrelated global RNG calls do not change a context's selection.
Method seeds control choices, not additional LLM/environment rollouts. These
baselines are not additions to the continuous DataMixture method registry.

For each context there must be exactly one decision. The evaluator expands it
to all original `(agent, context, parent, environment seed, rollout)` groups in
the chosen partition, preserving memory order. It looks up the corresponding
original action and that group's exact empty baseline. It does not use extension
rows, borrow another parent's score, or infer missing values. Scores are copied
from the release, not recomputed by executing the publisher's answer scorer.

### Aggregation and missingness

Policy `rollout-parent-task-macro-v1` averages:

1. Rollouts within a parent, equally.
2. Parents within a task, equally.
3. Tasks within each agent, equally.

Contexts do not add a separate equal-weight layer, and agents are not pooled.
Reports include F1, exact match, paired F1 minus that same rollout's empty F1,
expected/observed/missing counts, coverage, and truncated-observation counts.
Truncated rows remain observations rather than being silently excluded.

If a selected rollout is missing, its metrics are `None`. That parent's metrics,
its task's metrics, and the agent's full-scope macro metrics are also unavailable.
Other rows and their scores remain in the detailed tables. There is no implicit
`dropna`, smaller-denominator primary mean, zero imputation, or automatic
complete-case panel. JSON uses `null`; CSV uses empty metric cells, not zeros.

`deepseek-complete-canonical10-v1` permits comparison eligibility only for
DeepSeek with complete support for **all ten actions** throughout that partition.
Sol remains diagnostic even when the selected actions happen to be fully scored.
`canonical_missing_count` (data scope) and `missing_observations` (chosen actions)
are distinct. A future Sol comparison panel must be agreed independently of
method outputs and record exclusions; this implementation does not select one.
`rank_eligible` is a coverage/policy guard, not certification of a fresh test set
or a substitute for a future frozen formal run plan.

### Save choices before scoring

With a verified `dataset` and explicitly prepared `manifest` from above:

```python
from pathlib import Path
from llm_design_bench.evaluation.memory_decisions import (
    prepare_memory_decisions, save_memory_decisions,
)
from llm_design_bench.evaluation.memory_replay_io import (
    evaluate_saved_memory_decisions, verify_memory_replay,
)
from llm_design_bench.optimizers.memory_baselines import select_memory_baseline


def replay_baseline(dataset, manifest, output_root, *, method_id, method_seed):
    root = Path(output_root)
    view = selector_view(dataset, manifest, "holdout")
    choices = select_memory_baseline(
        view.queries, method_id=method_id, method_seed=method_seed,
    )
    batch = prepare_memory_decisions(
        dataset, manifest, partition="holdout", method_id=method_id,
        method_seed=method_seed, decisions=choices,
    )
    decision_path = save_memory_decisions(
        batch, root / "committed_choices.json", dataset=dataset, manifest=manifest,
    )
    report = evaluate_saved_memory_decisions(
        dataset, manifest, decision_path, root / "replay",
    )
    assert report == verify_memory_replay(
        root / "replay", dataset=dataset, manifest=manifest,
    )
    return report
```

Use a new `output_root` for each run. The audited workflow requires an already
saved choice file; inside the reserved result directory it durably copies the
choices before any score lookup. The lower-level pure `replay_memory_decisions`
function exists for testing and composition, not as a method-visible oracle.

Outputs are `decisions.json`, `replay.json`, `report.json`, `observations.csv`,
`parents.csv`, `tasks.csv`, and `summary.csv`. Every CSV row carries the manifest,
decision, method, seed, partition, and reporting policy identities. The
`completion.json` marker records hashes and is written last under the directory
lock. `verify_memory_replay` checks completeness and file hashes, then replays the
same choices from the supplied source and compares all regenerated artifacts;
merely re-signing an edited score file does not pass verification.

Existing directories are never overwritten. If interrupted, retain the partial
directory for inspection and replay the **same saved choices** into a new one.
No resampling or model training is needed. The higher-level frozen runner below
automates this append-only attempt handling. Current training views do not expose parent pairing; future paired-loss
methods need controlled training-only group/target fields rather than raw access
to the evaluator dataset.

## Method interface and frozen execution

`optimizers.memory_selector.MemorySelector` defines `fit(training_view)` followed
by `select(queries)`. A method only sees the sanitized training view and label-free
evaluation queries. The four current implementations validate the training view
but do not learn from or retain its rewards; selection remains the same as the
previous baseline API. `create_memory_selector` rejects other method IDs and
nonempty baseline configurations. Future learned methods need their own reviewed
implementation, training budget and registry entry, not just a DataMixture alias.

`evaluation.memory_plan` freezes the manifest identity, experiment ID, evaluation
partition, explicit methods/seeds, baseline/action/report versions, source hashes,
Python implementation/full patch version, and installed package version. Source
hashes use relative module paths and normalized LF newlines, not local checkout
paths or Git metadata. Plans therefore work across pip/Docker with identical
source and Python/package versions. Freeze inside the environment you will run;
a different Python patch or changed memory code requires a new plan. OS details
are recorded per attempt but are not a portable-plan requirement. These stdlib
baselines use no tensor precision, GPU or optimizer settings; their fixed budget
is **0 training updates, 0 online evaluations, 1 choice per context from 10 legal
actions**, not DataMixture's K=128 budget.

`run_memory_plan` verifies the plan before execution. Each method/seed gets one
logical identity and one committed choice file. A results-root lock serializes
writers. Every execution attempt has a new directory; intent is saved before
selection, choices before replay, and completion only after replay output is
saved. Failure records and interrupted attempts are preserved. Completed runs
are verified before reuse; corrupted artifacts are errors, not retry candidates.

`--resume` alone reuses completed runs. An incomplete run also requires
`--infrastructure-retry-reason "..."` after inspection. If choices were committed,
the runner replays exactly those choices in a new attempt, never calls the selector
again. If interrupted before the choice commit, it can restart the same versioned,
deterministic baseline with the same seed. This is not a promise of arbitrary
trainable-model checkpoint recovery. A missing plan or corrupted identity fails
closed for manual inspection; it is not silently repaired or re-frozen.

Output layout:

```text
results/<plan_id>/
  plan.json
  <method>/seed-<n>/
    identity.json
    choices/decisions.json
    attempts/<unique-id>/
      intent.json
      failure.json                 # only on caught failure
      completion.json              # only on successful attempt
      replay/                      # per-observation/parent/task/agent artifacts
```

The plan copy and run receipts bind older replay artifacts to the new plan without
changing their schema. `verify_memory_plan_results` requires every method/seed
specified in the plan and recomputes all reports from source logs. Archival
verification may use a different installed runtime, but cannot run/select/repair
anything or claim the old execution used the current runtime. Hashes establish
integrity, not cryptographic authorship. Detailed per-seed outputs are retained;
this development workflow does not imply an official eight-seed ranking or a
fresh publication test set.

## Command-line usage (pip or Docker)

Use the normal project installation, then `llm-design-bench memory --help` or
`llm-design-bench memory methods`. The following **shell placeholders** must be
set to the group's agreed choices; there are deliberately no default fractions,
split seed, method seeds or evaluation partition. Seed 0 here is an explicit
example baseline seed, not an adopted formal schedule:

```bash
llm-design-bench memory prepare --archive "$MEMORY_ZIP" \
  --expected-sha256 64942e0c130f784b22078fdc560e79e620397ab62f72e8f510388993cf1b6fd7 \
  --train-fraction "$TRAIN_FRACTION" --validation-fraction "$VALIDATION_FRACTION" \
  --split-seed "$SPLIT_SEED" --agent deepseek --output results/memory/manifest.json

llm-design-bench memory freeze --archive "$MEMORY_ZIP" \
  --manifest results/memory/manifest.json --experiment-id memory-development-v1 \
  --partition "$EVALUATION_PARTITION" \
  --method empty --method rank1 --method top2 --method uniform --seed 0 \
  --output results/memory/plan.json

llm-design-bench memory run --archive "$MEMORY_ZIP" \
  --manifest results/memory/manifest.json --plan results/memory/plan.json \
  --results-dir results/memory/runs

llm-design-bench memory verify --archive "$MEMORY_ZIP" \
  --manifest results/memory/manifest.json --plan results/memory/plan.json \
  --results-dir results/memory/runs
```

Repeat `--seed` at freeze time to request additional method seeds. Use the same
run command with `--resume` for a restart; add an explicit infrastructure reason
only for an inspected interrupted attempt. Optional `run --method/--seed` filters
must be subsets of the plan. A successful filtered run is not full-plan completion;
`verify` checks the entire plan. Sol can be explicitly added with `--agent sol`,
but its results remain diagnostic under the current comparison policy.

For Docker, use the same existing wrappers and host-directory safeguards from
[Docker instructions](DOCKER.md). Set `ASSETS_DIR` to a directory containing the
ZIP and `RESULTS_DIR` to a writable output directory. Both mounts already exist
in Compose: `/assets` is **read-only**, `/results` is persistent and host-owned.
Build the checkout containing memory support first:

```bash
./scripts/reproduce_docker.sh --build memory methods
./scripts/reproduce_docker.sh memory prepare --archive /assets/memory-retrieval-data-v1-20260915.zip \
  --expected-sha256 64942e0c130f784b22078fdc560e79e620397ab62f72e8f510388993cf1b6fd7 \
  --train-fraction "$TRAIN_FRACTION" --validation-fraction "$VALIDATION_FRACTION" \
  --split-seed "$SPLIT_SEED" --output /results/memory/manifest.json
```

For freeze/run/verify replace the command prefix with
`./scripts/reproduce_docker.sh memory` and use `/assets/...` and `/results/...`
paths. On Windows use `scripts/reproduce_docker.ps1` and PowerShell argument
syntax; the memory subcommands are identical. Prepare and freeze **inside the
same pinned image** you use to run; do not mix a host-frozen Python 3.12 plan
with a Python 3.11 image. Preserve the image digest for later reproduction.
The ZIP never needs to be copied into the image or committed to the repository.

Pip provides the application; Docker provides an environment that installs and
runs that same application. Neither supplies the external data automatically.
These baselines run on CPU without Colab, Google Drive, a GPU or API credentials.

## Checks

Small synthetic fixtures exercise the loader and protocol without the external
ZIP, network, LLM calls, or GPU:

```bash
python -m pytest tests/test_memory_archive.py tests/test_memory_retrieval.py tests/test_memory_protocol.py tests/test_memory_decisions.py tests/test_memory_replay.py tests/test_memory_report.py tests/test_memory_replay_io.py tests/test_memory_selector.py tests/test_memory_plan.py tests/test_memory_run.py tests/test_memory_cli.py tests/test_memory_smoke.py -q
```

The real-release integration test is opt-in. Set `MEMORY_RETRIEVAL_V1_ZIP` to the
local ZIP path, then run:

```bash
python -m pytest tests/test_memory_release_integration.py -q
```

It verifies the pinned release, counts, coverage, grouping, label isolation, and
all four baseline replay/save/verify paths. Its explicit example fractions are
diagnostic only: outputs are written into pytest temporary directories, not a
formal result archive. It does not save a real-data manifest or select an
official experimental split. No GPU or paid API is needed for these baselines.

CI also runs `scripts/memory_smoke.py` against a clean installed wheel outside the
checkout, and inside the actual Docker image with an invented ZIP mounted under
read-only `/assets`. It checks four baselines with two explicitly chosen testing
seeds, complete verification, and byte/mtime-preserving resume. Those are
engineering tests, not benchmark measurements. The script's `--archive` option
accepts only the exact tiny synthetic fixture and refuses the real release.
