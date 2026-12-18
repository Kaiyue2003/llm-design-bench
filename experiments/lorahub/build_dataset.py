"""Freeze a uniform full-pool design and score all selected task data."""
import argparse
import importlib.metadata
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from .assets import (COUNT, LOCK, SEED, TASKS, adapter_dir, digest, dump, snapshot,
                     splits, verify_files)

N = 10_000
BOUND = 0.2
DATASET_SEED = 42


def freeze(out, expected_hash=None):
    """Use one PCG64 draw for all tasks, independent of worker count and order."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "X.npy"
    meta = out / "dataset_manifest.json"
    create = not meta.exists() and not path.exists()
    if create:
        rng = np.random.Generator(np.random.PCG64(DATASET_SEED))
        x = rng.uniform(-BOUND, BOUND, size=(N, COUNT))
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f, x, allow_pickle=False)
        tmp.replace(path)
    sha = digest(path)
    if expected_hash and sha != expected_hash:
        raise ValueError("X.npy differs from the frozen design")
    manifest = dict(dataset_seed=DATASET_SEED, generator="PCG64", sampling="uniform",
                    numpy=np.__version__, lower=-BOUND, upper=BOUND, shape=[N, COUNT],
                    dtype="float64", sha256=sha, adapters=LOCK["adapters"], tasks=list(TASKS))
    if meta.exists():
        if json.loads(meta.read_bytes()) != manifest:
            raise ValueError("Design manifest mismatch")
    elif expected_hash or create:
        dump(meta, manifest)
    else:
        raise ValueError("Cannot verify existing X.npy without a manifest or expected hash")
    return sha


def valid(row, index):
    return (row["id"] == index and set(row["scores"]) == set(TASKS)
            and all(type(v) in (float, int) and 0 <= v <= 1 for v in row["scores"].values()))


def read_rows(path, start, stop, *, resume=False):
    """A missing newline marks an interrupted append, never a committed row."""
    rows = []
    with path.open("a+b" if resume else "rb") as f:
        f.seek(0)
        while line := f.readline():
            if resume and not line.endswith(b"\n"):
                f.truncate(f.tell() - len(line))
                break
            row = json.loads(line)
            index = start + len(rows)
            if index >= stop or not valid(row, index):
                raise ValueError(f"Invalid score or unexpected row ID at {index}")
            rows.append(row)
    if not resume and len(rows) != stop - start:
        raise ValueError(f"Incomplete shard {path}")
    return rows


def score_rows(path, start, stop, evaluate):
    done = len(read_rows(path, start, stop, resume=True))
    t0 = time.monotonic()
    with path.open("ab") as f:
        for index in range(start + done, stop):
            for attempt in range(1, 4):
                try:
                    row = dict(id=index, scores=evaluate(index))
                    if not valid(row, index):
                        raise ValueError("Invalid score")
                    break
                except (RuntimeError, ValueError) as exc:
                    print(f"row={index} attempt={attempt} error={exc}", flush=True)
                    if attempt == 3:
                        raise
            f.write((json.dumps(row, allow_nan=False) + "\n").encode())
            f.flush()
            count = index - start + 1
            if count == done + 1 or count % 50 == 0 or index + 1 == stop:
                os.fsync(f.fileno())
                elapsed = time.monotonic() - t0
                print(f"{path.stem} {count}/{stop-start} last_id={index} "
                      f"seconds_per_point={elapsed/(count-done):.3f}", flush=True)


def shard(out, rank, workers):
    start, stop = N * rank // workers, N * (rank + 1) // workers
    return out / f"rows-{start:05d}-{stop:05d}.jsonl", start, stop


def finalize(out, workers):
    rows = []
    for rank in range(workers):
        rows.extend(read_rows(*shard(out, rank, workers)))
    scores = np.array([[r["scores"][task] for task in TASKS] for r in rows])
    path = out / "scores.npy"
    np.save(path, scores, allow_pickle=False)
    dump(out / "complete.json", dict(rows=len(rows), tasks=list(TASKS), scores=scores.size,
         scores_sha256=digest(path), x_sha256=digest(out / "X.npy"),
         mean=scores.mean(axis=0).tolist(), best=scores.max(axis=0).tolist()))
    print(f"Verified {len(rows)} unique rows and {scores.size} scores", flush=True)


def worker(rank, args):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from .evaluator import generate, install, score, tokenize

    torch.set_num_threads(4)
    torch.cuda.set_device(rank)
    torch.manual_seed(SEED)
    device = torch.device("cuda", rank)
    gpu = torch.cuda.get_device_name(rank)
    if "H100" not in gpu:
        raise RuntimeError(f"Expected H100, got {gpu}")
    print(f"worker {rank}: {gpu}", flush=True)
    points = np.load(args.out / "X.npy", mmap_mode="r", allow_pickle=False)
    _, examples = splits(args.bbh, snapshot(LOCK["dialogsum"], dataset=True))
    root = snapshot(LOCK["base"])
    paths = [adapter_dir(args.adapter_root, i) for i in range(COUNT)]
    with torch.inference_mode():
        tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, truncation_side="right")
        batches = tokenize(tokenizer, examples, device)
        base = AutoModelForSeq2SeqLM.from_pretrained(
            root, local_files_only=True, torch_dtype=torch.bfloat16).to(device).eval()
        model, fusion = install(base, paths)

        def evaluate(i):
            fusion.apply(torch.tensor(points[i]))
            scores = {}
            for task in TASKS:
                ids = generate(model, batches[task], task)
                predictions = tokenizer.batch_decode(ids, skip_special_tokens=True)
                scores[task] = score(task, examples[task], predictions)["score"]
            return scores

        score_rows(*shard(args.out, rank, args.workers), evaluate)


def verify_gate(args):
    from .evaluator import LIMITS, MAX_INPUT, PROMPTS

    gate = json.loads((args.gate / "manifest.json").read_bytes())
    decision = json.loads((args.gate / "decision.json").read_bytes())
    if decision.get("status") != "passed" or decision.get("bound") != BOUND:
        raise ValueError("Gate does not approve this bound")
    ids, examples = splits(args.bbh, snapshot(LOCK["dialogsum"], dataset=True))
    # JSON object keys for BBH choice counts are strings on disk.
    ids = json.loads(json.dumps(ids))
    if ids != json.loads((args.gate / "splits.json").read_bytes()):
        raise ValueError("Different split IDs")
    expected_counts = dict(date_understanding=250,
                           reasoning_about_colored_objects=250, dialogsum=500)
    if {task: len(examples[task]) for task in TASKS} != expected_counts:
        raise ValueError("Expected full BBH and DialogSum validation data")
    versions = {p: importlib.metadata.version(p) for p in gate["versions"]}
    expected = dict(assets=LOCK, versions=versions, split_seed=SEED, prompts=PROMPTS,
                    max_input=MAX_INPUT, truncation="right", max_new_tokens=LIMITS,
                    precision="bfloat16", batch_size=expected_counts,
                    do_sample=False, num_beams=1)
    for key, value in expected.items():
        if gate[key] != value:
            raise ValueError(f"Gate mismatch: {key}")
    verify_files([adapter_dir(args.adapter_root, i) for i in range(COUNT)])
    config = dict(**expected, splits=ids, gate_code=gate["code"], workers=args.workers,
                  code=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  x_sha256=args.sha256)
    meta = args.out / "evaluation.json"
    if meta.exists() and json.loads(meta.read_bytes()) != config:
        raise ValueError("Evaluation configuration changed on resume")
    dump(meta, config)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bbh", "gate", "adapter-root", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    if torch.cuda.device_count() < args.workers:
        raise RuntimeError("Insufficient GPUs")
    sha = freeze(args.out, args.sha256)
    print(f"X.npy shape=({N}, {COUNT}) sha256={sha}", flush=True)
    verify_gate(args)
    torch.multiprocessing.spawn(worker, args=(args,), nprocs=args.workers, join=True)
    freeze(args.out, args.sha256)
    finalize(args.out, args.workers)


if __name__ == "__main__":
    main()
