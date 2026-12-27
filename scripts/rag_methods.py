"""Run offline methods on the RAG task: propose candidates from the release alone, score them, summarize.

    python scripts/rag_methods.py propose OUT RESULTS --methods coms random_search --seeds 0 1 2   # CPU, full package
    python scripts/rag_jobs.py evaluate OUT RESULTS/<method> --designs RESULTS/<method>/designs.npy  # GPU, vLLM image
    python scripts/rag_methods.py summary RESULTS

Proposing reads only OUT/release.jsonl, so methods never see the held-out top half or the oracle. Candidates of
seed position s are rows s*budget .. (s+1)*budget-1 of designs.npy (Design-Bench: 128 candidates per run, report
the best and the median of each run).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from llm_design_bench.optimizers import make_method
from llm_design_bench.problem import OfflineProblem, RunContext
from llm_design_bench.tasks.rag_task import RagTask


def cmd_propose(out: Path, results: Path, methods: list[str], seeds: list[int], budget: int) -> None:
    task = RagTask(out)
    problem = OfflineProblem.from_task(task)
    for name in methods:
        if any((results / name).glob("shard*.jsonl")):
            raise ValueError(f"{name} already has scored candidates. Use a fresh results directory.")
        runs = [
            make_method(name).run(problem, RunContext(method_seed=seed, candidate_budget=budget)).candidates
            for seed in seeds
        ]
        designs = np.concatenate([r.detach().cpu().double().numpy() for r in runs])
        task.validate(task.at_target_fidelity(designs))
        (results / name).mkdir(parents=True, exist_ok=True)
        np.save(results / name / "designs.npy", designs)
        (results / name / "run.json").write_text(json.dumps({"method": name, "seeds": seeds, "budget": budget}))
        print(f"{name}: {designs.shape[0]} candidates", flush=True)


def cmd_summary(results: Path) -> None:
    summary = {}
    for run_path in sorted(results.glob("*/run.json")):
        run = json.loads(run_path.read_text())
        n = len(run["seeds"]) * run["budget"]
        designs = np.load(run_path.parent / "designs.npy", allow_pickle=False)
        if designs.shape != (n, RagTask.mixture_dim):
            raise ValueError(f"Candidate count or dimension disagrees with {run_path}")
        f1 = {}
        for shard in run_path.parent.glob("shard*.jsonl"):
            for line in shard.read_text().splitlines():
                row = json.loads(line)
                index = row["index"]
                if type(index) is not int or not 0 <= index < n or index in f1:
                    raise ValueError(f"Invalid or duplicate candidate index in {shard}")
                if not np.array_equal(row["unit"], designs[index]):
                    raise ValueError(f"Scored candidate {index} differs from the proposal in {shard}")
                if not 0 <= row["f1"] <= 1:
                    raise ValueError(f"Invalid answer F1 in {shard}")
                f1[index] = row["f1"]
        if sorted(f1) != list(range(n)):
            print(f"{run['method']}: {len(f1)}/{n} candidates scored, skipped", flush=True)
            continue
        y = np.array([f1[i] for i in range(n)]).reshape(len(run["seeds"]), run["budget"])
        per_seed = {"best": y.max(axis=1), "median": np.median(y, axis=1)}
        summary[run["method"]] = {
            stat: {
                "f1": values.tolist(),
                **{k: v.tolist() for k, v in RagTask.normalize(values).items()},
                "f1_mean": float(values.mean()),
                "f1_std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            }
            for stat, values in per_seed.items()
        }
    (results / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["propose", "summary"])
    parser.add_argument("paths", type=Path, nargs="+", help="propose: OUT RESULTS; summary: RESULTS")
    parser.add_argument("--methods", nargs="+", default=["coms", "random_search"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--budget", type=int, default=128)
    args = parser.parse_args()
    if args.command == "propose":
        cmd_propose(*args.paths, args.methods, args.seeds, args.budget)
    else:
        cmd_summary(args.paths[0])


if __name__ == "__main__":
    main()
