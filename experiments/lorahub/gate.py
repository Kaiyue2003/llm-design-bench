"""Run the LoRAHub correctness, search-space and timing checks, offline."""
import argparse
import importlib.metadata
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import qmc
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .assets import (COUNT, LOCK, SEED, TASKS, adapter_dir, check_pool, dump, snapshot,
                     splits, verify_files)
from .evaluator import (EXPERTS, LIMITS, MAX_INPUT, PROMPTS, compare, generate, install,
                        score, tokenize)

BOUNDS = (0.05, 0.1, 0.2, 0.5, 1.5)
SOBOL_SEED = 2026


def sobol():
    engine = qmc.Sobol(COUNT, scramble=True, seed=SOBOL_SEED)
    return 2 * engine.random_base2(6)[:50] - 1


def summarize(rows, example_count=50):
    scores = sorted(r["score"] for r in rows)
    if len(scores) != 50 or not all(0 <= x <= 1 for x in scores):
        raise ValueError("Expected 50 valid scores per task and bound")
    invalid = sum(r["invalid"] for r in rows) / (50 * example_count)
    distinct = len(set(scores[:20]))
    return dict(scores=scores, zero_fraction=scores.count(0) / 50,
                mean=float(np.mean(scores)), invalid_fraction=invalid,
                empty_fraction=sum(r["empty"] for r in rows) / (50 * example_count),
                constant_output_queries=sum(r["unique_outputs"] == 1 for r in rows),
                bottom20_distinct=distinct, headroom=scores[-1] - scores[19],
                usable=distinct >= 2 and scores[-1] > scores[19] and invalid < 0.9)


def select_bound(summary):
    eligible = [a for a in BOUNDS if all(summary[a][t]["usable"] for t in TASKS)]
    if not eligible:
        return None
    return max(eligible, key=lambda a: (min(summary[a][t]["bottom20_distinct"] for t in TASKS),
                                         sum(summary[a][t]["headroom"] for t in TASKS), -a))


def cost(rows):
    times = [r["seconds"] for r in rows]
    avg = float(np.mean(times))
    return dict(n=len(times), mean_seconds=avg, median_seconds=float(np.median(times)),
                p95_seconds=float(np.percentile(times, 95)),
                peak_allocated_bytes=max(r["peak_bytes"] for r in rows),
                build_hours=avg * 10000 / 3600, final_seconds=avg * 128)


def gate(base, paths, batches, out, points):
    def trace(model):
        return {t: generate(model, batches[t], t, trace=True) for t in TASKS}

    zero = trace(base)
    model, fusion = install(base, paths)
    direct = trace(model)
    result = {"atol": 1e-5, "rtol": 0, "expert": EXPERTS[0], "max_abs_logit_error": {}}

    def verify(name, w, reference):
        fusion.apply(w)
        result["max_abs_logit_error"][name] = {
            t: compare(reference[t], generate(model, batches[t], t, trace=True)) for t in TASKS
        }
        print(name, result["max_abs_logit_error"][name], flush=True)

    verify("zero", torch.zeros(COUNT), zero)
    verify("one_hot", torch.eye(COUNT)[EXPERTS[0]], direct)
    a, b = points[:2] * 0.1
    fusion.apply(a)
    first = trace(model)
    fusion.apply(b)
    trace(model)
    verify("A_B_A", a, first)
    result["tokens_identical"] = True
    dump(out / "correctness.json", result)
    return model, fusion


def measure(model, fusion, tokenizer, batches, examples, points, out):
    def query(task, w):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        fusion.apply(w)
        ids = generate(model, batches[task], task)
        predictions = tokenizer.batch_decode(ids, skip_special_tokens=True)
        metrics = score(task, examples[task], predictions)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        return dict(task=task, seconds=elapsed, peak_bytes=torch.cuda.max_memory_allocated(),
                    **metrics)

    controls = {"zero": torch.zeros(COUNT)}
    controls.update({f"expert_{i}": torch.eye(COUNT)[i] for i in EXPERTS})
    for task in TASKS:
        query(task, controls["zero"])
    baselines = {k: [query(task, w) for task in TASKS] for k, w in controls.items()}
    dump(out / "controls.json", baselines)
    print("Controls", {k: [r["score"] for r in v] for k, v in baselines.items()}, flush=True)
    rows, summary = [], {}
    with (out / "queries.jsonl").open("x", encoding="utf-8") as log:
        for a in BOUNDS:
            summary[a] = {}
            for task in TASKS:
                group = []
                for i, w in enumerate(points * a):
                    row = dict(bound=a, index=i, **query(task, w))
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                    log.flush()
                    group.append(row)
                rows.extend(group)
                stats = summarize(group, len(examples[task]))
                summary[a][task] = stats
                print(len(rows), a, task, "mean", stats["mean"], "bottom20",
                      stats["bottom20_distinct"], "invalid", stats["invalid_fraction"],
                      flush=True)
            dump(out / "distributions.json", summary)
    costs = {task: cost([r for r in rows if r["task"] == task]) for task in TASKS}
    dump(out / "cost.json", costs)
    bound = select_bound(summary)
    dump(out / "decision.json", dict(bound=bound, queries=len(rows),
                                     status="passed" if bound else "retest_required"))
    print("Selected bound", bound, "costs", costs, flush=True)
    if bound is None:
        raise SystemExit("No common usable bound. Adjust the range and retest before building.")


@torch.inference_mode()
def run(bbh, out, require_h100, adapter_root=None):
    gpu = torch.cuda.get_device_properties(0)
    if require_h100 and "H100" not in gpu.name.upper():
        raise RuntimeError(f"Expected an H100, got {gpu.name}")
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    out.mkdir(parents=True, exist_ok=False)
    matches = check_pool(LOCK["adapters"])
    dump(out / "name_check.json", matches)
    if any(matches.values()):
        raise ValueError(f"Matching task names in pool: {matches}")
    ids, examples = splits(bbh, snapshot(LOCK["dialogsum"], dataset=True))
    dump(out / "splits.json", ids)
    points = torch.from_numpy(sobol())
    np.save(out / "sobol_unit.npy", points.numpy())
    versions = {p: importlib.metadata.version(p) for p in
                ("torch", "numpy", "scipy", "transformers", "tokenizers", "rouge-score",
                 "peft", "huggingface-hub", "accelerate", "sentencepiece")}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    dump(out / "manifest.json", dict(assets=LOCK, code=commit.stdout.strip(), versions=versions,
         gpu=gpu.name, memory_bytes=gpu.total_memory, cuda=torch.version.cuda,
         python=platform.python_version(), split_seed=SEED, sobol_seed=SOBOL_SEED,
         bounds=BOUNDS, controls=EXPERTS, precision="bfloat16",
         batch_size={task: len(examples[task]) for task in TASKS},
         prompts=PROMPTS, max_input=MAX_INPUT, truncation="right", max_new_tokens=LIMITS,
         do_sample=False, num_beams=1))
    print(gpu.name, versions, flush=True)
    paths = [adapter_dir(adapter_root, i) if adapter_root else snapshot(ref)
             for i, ref in enumerate(LOCK["adapters"])]
    dump(out / "pool.json", verify_files(paths))
    root = snapshot(LOCK["base"])
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, truncation_side="right")
    batches = tokenize(tokenizer, examples, "cuda")
    base = AutoModelForSeq2SeqLM.from_pretrained(
        root, local_files_only=True, torch_dtype=torch.bfloat16).to("cuda").eval()
    model, fusion = gate(base, paths, batches, out, points)
    measure(model, fusion, tokenizer, batches, examples, points, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bbh", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--require-h100", action="store_true")
    parser.add_argument("--adapter-root", type=Path)
    args = parser.parse_args()
    run(args.bbh, args.out, args.require_h100, args.adapter_root)
