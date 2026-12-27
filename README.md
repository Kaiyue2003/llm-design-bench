# LLM Design Bench

A Python benchmark for offline black-box optimization of LLM pre-training data
mixtures. Methods learn from logged experiments, return candidate mixtures, and
are evaluated by the separate
[data-recipes](https://github.com/namkoong-lab/data-recipes) simulator; this
workflow does not pre-train new LLMs. Every task exposes maximization utility:
for cross-entropy, `utility = -loss`.

## Task API

Use `llm-design-bench tasks` to list registered task names without opening any
datasets. Every task provides a description of the decision, visible context
and score. Methods can use this text or ignore it. Continuous optimization and
memory selection keep their own evaluation rules.

```python
from llm_design_bench import make_task, run_task

task = make_task("synthetic-ackley", logged_samples=32)
print(task.description.prompt_text())
report = run_task(
    task, methods=("random_search", "sobol"), seeds=(0,),
    candidate_budget=4, experiment_id="example", results_dir="results/ackley-demo",
)
print(report.summary)
```

For a self-contained memory example, run
`python examples/memory_quickstart.py results/memory-demo` from a source checkout
with a fresh output directory. It verifies saved decisions and resume on invented
data. See the [task interface and registration guide](docs/TASK_API.md) and
[real memory data requirements](docs/MEMORY_RETRIEVAL.md).
Numerical runs via this convenience API are exploratory. The formal LLM-DM
workflow below still requires a frozen plan and matching pilots.

The HotpotQA RAG task uses 11 retrieval settings and scores answer F1.
See the [task guide](docs/TASK_API.md) for the release and evaluator inputs.

[LoRAHub Date, Color and DialogSum](docs/LORAHUB.md) use the same offline method API
and result reports. The package includes 10,000 measured designs.
`OfflineProblem.from_task(make("lorahub-date"))`,
`OfflineProblem.from_task(make("lorahub-color"))` and
`OfflineProblem.from_task(make("lorahub-dialogsum"))` each select the lowest
4,000 scores for that task. Offline training requires no model downloads.

## Formal data mixture workflow

`llm-design-bench` is the default frozen LLM-DM entry point.
`llm-design-bench-llmdm` is an explicit alias for the **same application**, not a
second experiment workflow. Reporting uses `llm-design-bench-report`.

The formal benchmark includes **28 methods**, including the official-core-derived
PyTorch SPADE adaptation.
Their implementation ownership, adaptations and precision are documented in
[Integrated Methods](docs/INTEGRATED_METHODS.md) and [Method Notes](docs/METHODS.md).

| Setting | Agreed rule |
| --- | --- |
| Main task | Multi-scale logged data → target 1B data-mixture recommendation |
| Objective | StackExchange cross-entropy; maximize its negative |
| Visible data | Utility percentiles 0–40 **within each model scale**, then merged |
| Target fidelity | 1B, 19500 training steps |
| fixed-1B ablation | 1B subset of the same visible manifest; no new split |
| Candidates | K=128 per method/seed; duplicates allowed and counted |
| Pilot | Full configured budget, seed 0; cost/stability/artifact checks |
| Formal seeds | 38–45; logged data stays fixed |

For a formal experiment, choose method-specific budgets, freeze a new plan
against the installed release, and run pilots before the eight-seed experiments.

## Installation

Install from GitHub. Pin the Git revision for a reproducible run.

```bash
python -m pip install "llm-design-bench @ git+https://github.com/Kaiyue2003/llm-design-bench.git"
llm-design-bench methods
```

To develop locally:

```bash
git clone https://github.com/Kaiyue2003/llm-design-bench.git
cd llm-design-bench
python -m pip install -e ".[dev]"
llm-design-bench --help
llm-design-bench methods
```

Python 3.11 and 3.12 are supported. The package uses PyTorch, with GPyTorch for
GA on GP, BO-qEI and GABO; BDI uses kernel ridge regression, not a GP posterior.

## Running a formal experiment

The only experiment sequence is:

```text
trusted data-recipes checkout + checkpoints
  → prepare shared visible-data manifest
  → freeze approved method settings and source identity
  → full-budget pilot (seed 0)
  → formal runs (seeds 38–45)
  → verify and summarize saved artifacts
```

Select SPADE in the methods JSON with `{"method_id": "spade", "kwargs": {}}`
to freeze its current defaults. The same PyTorch adapter is available through
`make_method("spade")` for an `OfflineProblem` built from your own logged data.
See [SPADE method details](docs/METHODS.md#spade).

`methods`, `prepare`, and `freeze` do not train or query the oracle. `run` does.
Use the complete path-based examples in [Reproducing Results](docs/REPRODUCING.md)
after the post-merge budget decision. For a local Docker daemon, use the wrappers
to prepare host directories and the container user before running Compose:

```bash
./scripts/reproduce_docker.sh --build methods
./scripts/reproduce_docker.sh --build --smoke
```

On Windows with Docker Desktop using Linux containers:

```powershell
.\scripts\reproduce_docker.ps1 --build methods
.\scripts\reproduce_docker.ps1 --build --smoke
```

The first command only lists methods. The second checks a tiny invented-data
workflow, not a real LLM experiment. No arguments prints help. Raw Compose now
requires an explicit `LLMDM_CONTAINER_USER=uid:gid` and existing mount directories;
it never silently falls back to root. See [Docker](docs/DOCKER.md) for platform
defaults, rootless overrides, asset mounts and the limits of these smoke checks.

The upstream logged data and simulator checkpoints are external inputs. Use only
a trusted checkout: their pickle/checkpoint formats can execute code when loaded.
The manifest records hashes, and the simulator is only exposed to the evaluator.

## Memory retrieval (development replay)

An independent [memory retrieval development workflow](docs/MEMORY_RETRIEVAL.md)
validates the external v1 ZIP, prepares task-grouped manifests, and replays four
outcome-blind baselines against original logged observations. It saves decisions
before scoring and reports task-balanced metrics with explicit missing coverage.
Use `llm-design-bench memory prepare / freeze / run / verify` with an explicitly
agreed split, method list and seeds. Its separate `MemorySelector.fit/select`
interface currently supports only these four baselines; no LLM training or paid
API is used. Frozen plans and append-only attempts support verified resumption.
The existing pip package and Docker image expose the same memory subcommands;
the external ZIP is not bundled. No official memory split is selected by this
integration, and the DataMixture workflow above remains unchanged.

## Python API and synthetic tasks

The generic simplex/box task API and 47 synthetic functions remain available for
component tests and research. They are not a second formal LLM-DM command line.

```python
from llm_design_bench import OfflineProblem, RunContext, make
from llm_design_bench.optimizers import make_method

task = make("synthetic-ackley", logged_samples=32, seed=0)
problem = OfflineProblem.from_task(task)
result = make_method("random_search").run(
    problem, RunContext(method_seed=0, candidate_budget=4)
)

# Evaluation is outside the method boundary, after candidate generation.
batch = task.at_target_fidelity(result.candidates.detach().cpu().numpy())
print(task.predict(batch))
```

See [synthetic_quickstart.py](examples/synthetic_quickstart.py) for a tiny API
demonstration and [data_recipes_quickstart.py](examples/data_recipes_quickstart.py)
for proposing from an existing frozen visible-data bundle without querying the
oracle. Neither example freezes a release or creates formal results.

## Results and history

New run output belongs in the Git-ignored `results/` directory. The runtime saves
per-attempt candidates/evaluations, configuration, provenance, checksums, failures,
and per-seed/summary tables. Resume only reuses verified compatible attempts;
changing code, data or settings requires a new plan and output directory.

Committed [reference results](reference_results/) are immutable historical
archives. Their documented old commands require the original recorded commit and
environment; the retired experiment entry points are not installed here. Those
tables, including the 14-method integration snapshot and the 19-method forward
campaign, must not be merged into a new formal ranking.

## Development

```bash
python -m pytest -q
python -m build
python -m twine check dist/*
```

Read the [protocol](docs/BENCHMARK_PROTOCOL.md), [architecture](docs/ARCHITECTURE.md),
[method integration guide](docs/ADDING_METHODS.md),
[task integration guide](docs/ADDING_TASKS.md), and
[integration scope](docs/INTEGRATION.md). Contribution requirements are in
[CONTRIBUTING.md](CONTRIBUTING.md). Released under the [MIT License](LICENSE).
