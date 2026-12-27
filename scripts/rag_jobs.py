"""GPU-job entry points for the RAG task: build the HotpotQA retrieval cache, then evaluate Sobol designs.

    python scripts/rag_jobs.py data     OUT   # sample questions, pool the corpus, truncate passages
    python scripts/rag_jobs.py hyde     OUT   # vLLM: HyDE passages + generator diagnostic
    python scripts/rag_jobs.py cache    OUT   # BM25, encoders, candidate pools, reranker -> cache.npz
    python scripts/rag_jobs.py evaluate OUT RESULTS --shard K --n-shards N [--start S | --indices I,J]   # resumable
    python scripts/rag_jobs.py evaluate OUT RESULTS --designs D.npy   # a method's candidates (rag_methods.py)
    python scripts/rag_jobs.py routes   OUT   # each retrieval route alone, per-question F1 (PLAN 6)

Models and the dataset must be listed in the job's hf_models / hf_datasets (pinned in rag_spec).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from collections import Counter
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src" / "llm_design_bench"
# shortcut: stub the package roots so the RAG modules load without the optimizer stack, which the
# vLLM image lacks; drop once the RAG task is registered as a package Task.
for _name, _path in (("llm_design_bench", SRC), ("llm_design_bench.tasks", SRC / "tasks")):
    _module = types.ModuleType(_name)
    _module.__path__ = [str(_path)]
    sys.modules[_name] = _module

from llm_design_bench.tasks import rag_spec as spec  # noqa: E402
from llm_design_bench.tasks.rag_data import build_hotpotqa  # noqa: E402
from llm_design_bench.tasks.rag_harness import (  # noqa: E402
    answer_from_output,
    build_messages,
    evaluate,
    hotpotqa_scores,
    vllm_generator,
)
from llm_design_bench.tasks.rag_retrieval import (  # noqa: E402
    BM25Index,
    bm25_pool_cache,
    bm25_scores,
    build_pool,
    pool_stats,
    rank_passages,
    tokenize,
)


def hf_path(repo_id: str) -> str:
    paths = json.loads(os.environ["HUB_HF_PATHS"])
    matches = [path for key, path in paths.items() if key.split("@")[0] == repo_id]
    if len(matches) != 1:
        raise KeyError(f"{repo_id} not in HUB_HF_PATHS: {sorted(paths)}")
    return matches[0]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("a") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)


def report(out: Path, key: str, value) -> None:
    path = out / "build_report.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[key] = value
    path.write_text(json.dumps(data, indent=2, default=float))
    print(key, json.dumps(value, default=float), flush=True)


def cmd_data(out: Path) -> None:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    ds = spec.DATASETS["hotpotqa"]
    root = Path(hf_path(ds["hf_dataset"]))
    files = sorted(str(f) for f in root.rglob("*.parquet") if ds["config"] in f.parts and f.name.startswith(ds["split"]))
    if not files:
        raise FileNotFoundError(f"no {ds['config']}/{ds['split']} parquet under {root}")
    rows = load_dataset("parquet", data_files=files, split="train").to_list()
    questions, corpus = build_hotpotqa(rows, ds["n_queries"], ds["sample_seed"])

    tokenizer = AutoTokenizer.from_pretrained(hf_path(spec.MODELS["generator"][0]))
    limit = spec.GENERATION["passage_max_tokens"]
    token_ids = tokenizer([p["text"] for p in corpus], add_special_tokens=False)["input_ids"]
    n_truncated = 0
    for passage, ids in zip(corpus, token_ids):
        if len(ids) > limit:
            passage["text"] = tokenizer.decode(ids[:limit])
            n_truncated += 1

    out.mkdir(parents=True, exist_ok=True)
    for name, rows_out in (("questions", questions), ("corpus", corpus)):
        (out / f"{name}.jsonl").unlink(missing_ok=True)
        append_jsonl(out / f"{name}.jsonl", rows_out)
    report(
        out,
        "data",
        {
            "dataset_files": files,
            "n_dev_questions": len(rows),
            "n_questions": len(questions),
            "question_types": Counter(q["type"] for q in questions),
            "n_passages": len(corpus),
            "n_truncated_passages": n_truncated,
        },
    )


def make_generator():
    return vllm_generator(hf_path(spec.MODELS["generator"][0]))


def cmd_hyde(out: Path) -> None:
    questions, corpus = read_jsonl(out / "questions.jsonl"), read_jsonl(out / "corpus.jsonl")
    generate = make_generator()
    prompts = [[{"role": "user", "content": spec.HYDE_PROMPT.format(question=q["question"])}] for q in questions]
    hyde = generate(prompts, max_tokens=spec.GENERATION["hyde_max_new_tokens"])
    (out / "hyde.jsonl").unlink(missing_ok=True)
    append_jsonl(out / "hyde.jsonl", [{"id": q["id"], "text": text.strip()} for q, text in zip(questions, hyde)])

    # Generator diagnostic (PLAN 2.3): the closed-book vs gold-context gap is the room retrieval can use.
    diagnostic = {}
    for name, contexts in (
        ("closed_book", [[] for _ in questions]),
        ("gold_context", [[corpus[i] for i in q["gold_passages"]] for q in questions]),
    ):
        outputs = generate([build_messages(q["question"], ctx) for q, ctx in zip(questions, contexts)])
        scores = np.array([hotpotqa_scores(answer_from_output(o), q["answer"]) for o, q in zip(outputs, questions)])
        diagnostic[name] = {
            "f1": scores[:, 0].mean(),
            "em": scores[:, 1].mean(),
            "examples": [[q["question"], q["answer"], o] for q, o in zip(questions[:5], outputs)],
        }
    diagnostic["gap_f1_points"] = 100 * (diagnostic["gold_context"]["f1"] - diagnostic["closed_book"]["f1"])
    report(out, "generator_diagnostic", diagnostic)


def cmd_cache(out: Path) -> None:
    import torch
    from transformers import AutoModel, AutoModelForMaskedLM, AutoModelForSequenceClassification, AutoTokenizer

    questions, corpus = read_jsonl(out / "questions.jsonl"), read_jsonl(out / "corpus.jsonl")
    hyde = [row["text"] for row in read_jsonl(out / "hyde.jsonl")]
    enc = spec.ENCODING
    passages = [enc["passage_format"].format(**p) for p in corpus]
    queries = [q["question"] for q in questions]
    gold = [q["gold_passages"] for q in questions]
    k = spec.RETRIEVAL["pool_top_k_per_route"]

    def load(auto, key, **kwargs):
        path = hf_path(spec.MODELS[key][0])
        return AutoTokenizer.from_pretrained(path, **kwargs), auto.from_pretrained(path).cuda().eval()

    @torch.no_grad()
    def encode(tokenizer, model, texts, pool, then=None, batch=64):
        """Pooled outputs, or then(pooled) concatenated along the last axis when ``then`` is given."""
        parts = []
        for i in range(0, len(texts), batch):
            feat = tokenizer(
                texts[i : i + batch], padding=True, truncation=True, max_length=enc["max_length"], return_tensors="pt"
            ).to("cuda")
            pooled = pool(model(**feat), feat)
            parts.append((then(pooled) if then else pooled).float().cpu())
        return torch.cat(parts, dim=-1 if then else 0)

    def unit(x):
        return torch.nn.functional.normalize(x.float(), dim=-1)

    scores = {}
    tokenizer, model = load(AutoModel, "dense_s")
    cls = lambda o, f: unit(o.last_hidden_state[:, 0])  # noqa: E731
    docs = encode(tokenizer, model, passages, cls)
    scores["dense_s"] = encode(tokenizer, model, [enc["dense_s_query_prefix"] + q for q in queries], cls) @ docs.T
    scores["hyde"] = encode(tokenizer, model, hyde, cls) @ docs.T
    del model

    tokenizer, model = load(AutoModel, "dense_l", padding_side="left")
    model = model.to(torch.bfloat16)
    last = lambda o, f: o.last_hidden_state[:, -1]  # noqa: E731  (left padding)
    docs = encode(tokenizer, model, passages, last, batch=32)
    query_vecs = encode(tokenizer, model, [enc["dense_l_query_prefix"] + q for q in queries], last)
    for dim in spec.DENSE_L_DIM_CHOICES:
        scores[f"dense_l_{dim}"] = unit(query_vecs[:, :dim]) @ unit(docs[:, :dim]).T
    del model, docs

    tokenizer, model = load(AutoModelForMaskedLM, "sparse")
    special = torch.tensor(tokenizer.all_special_ids, device="cuda")

    def sparse(o, f):
        values = torch.log1p(torch.relu((o.logits * f["attention_mask"].unsqueeze(-1)).amax(dim=1)))
        values[:, special] = 0
        return values

    query_vecs = encode(tokenizer, model, queries, sparse).cuda()
    scores["sparse"] = encode(tokenizer, model, passages, sparse, then=lambda d: query_vecs @ d.T, batch=32)
    del model, query_vecs
    torch.cuda.empty_cache()
    scores = {route: s.numpy() for route, s in scores.items()}

    index = BM25Index([tokenize(p) for p in passages])
    query_tokens = [tokenize(q) for q in queries]
    grid = [(k1, b) for k1 in spec.RETRIEVAL["pool_bm25_k1_grid"] for b in spec.RETRIEVAL["pool_bm25_b_grid"]]
    bm25_rankings = [[index.top_k(tokens, k1, b, k) for k1, b in grid] for tokens in query_tokens]
    rankings = {route: np.argsort(-s, axis=1, kind="stable")[:, :k] for route, s in scores.items()}

    def recall(ranked, at):
        return float(np.mean([np.isin(g, r[:at]).mean() for r, g in zip(ranked, gold)]))

    route_recall = {route: {"r@10": recall(r, 10), "r@100": recall(r, 100)} for route, r in rankings.items()}
    bm25_default = [r[grid.index((1.2, 0.75))] for r in bm25_rankings]
    route_recall["bm25_k1=1.2_b=0.75"] = {"r@10": recall(bm25_default, 10), "r@100": recall(bm25_default, 100)}
    report(out, "route_recall", route_recall)

    pools = [build_pool([*bm25_rankings[i], *(r[i] for r in rankings.values())]) for i in range(len(queries))]
    report(out, "pool", pool_stats(pools, gold))
    cache = bm25_pool_cache(index, query_tokens, pools)
    ids = cache["passage_ids"]
    valid, safe = ids >= 0, np.maximum(ids, 0)
    for route, s in scores.items():
        cache[route] = np.where(valid, np.take_along_axis(s, safe, 1), 0.0).astype(np.float32)

    tokenizer, model = load(AutoModelForSequenceClassification, "reranker")
    model = model.half()
    rows, cols = np.nonzero(valid)
    pairs = [(queries[i], passages[ids[i, j]]) for i, j in zip(rows, cols)]
    rerank = np.zeros(ids.shape, np.float32)
    with torch.no_grad():
        for start in range(0, len(pairs), 128):
            chunk = pairs[start : start + 128]
            feat = tokenizer(
                [q for q, _ in chunk], [p for _, p in chunk],
                padding=True, truncation=True, max_length=enc["max_length"], return_tensors="pt",
            ).to("cuda")
            rerank[rows[start : start + 128], cols[start : start + 128]] = model(**feat).logits.view(-1).float().cpu()
    cache["rerank"] = rerank
    np.savez(out / "cache.npz", **cache)
    report(out, "cache", {key: list(value.shape) for key, value in cache.items()})


def cmd_evaluate(
    out: Path, results: Path, shard: int, n_shards: int, n_points: int, start: int, chunk: int, indices: list[int] | None,
    designs: Path | None = None,
) -> None:
    cache = dict(np.load(out / "cache.npz"))
    questions, corpus = read_jsonl(out / "questions.jsonl"), read_jsonl(out / "corpus.jsonl")
    if designs is None:
        unit_designs = spec.offline_unit_designs(n_points)  # designs before --start are carried over from Stage A
    else:  # a method's candidates (scripts/rag_methods.py propose)
        unit_designs = np.load(designs)
        n_points = len(unit_designs)

    results.mkdir(parents=True, exist_ok=True)
    rows_path, memo_path = results / f"shard{shard:03d}.jsonl", results / f"memo{shard:03d}.jsonl"
    previous = read_jsonl(rows_path) if rows_path.exists() else []
    done = set()
    for row in previous:
        i = row["index"]
        if type(i) is not int or not 0 <= i < n_points or i in done:
            raise ValueError(f"Invalid or duplicate candidate index in {rows_path}")
        if designs is not None and not np.array_equal(row["unit"], unit_designs[i]):
            raise ValueError(f"Candidate {i} changed. Use a fresh results directory.")
        done.add(i)
    memo = {(m["qid"], tuple(m["ctx"])): m["answer"] for m in read_jsonl(memo_path)} if memo_path.exists() else {}
    todo = [i for i in (indices or range(start + shard, n_points, n_shards)) if i not in done]
    print(f"shard {shard}/{n_shards}: {len(todo)} configs to run, {len(done)} done, {len(memo)} memoized", flush=True)
    if not todo:
        return

    generate = make_generator()
    for start in range(0, len(todo), chunk):
        index = todo[start : start + chunk]
        configs = spec.decode_unit_designs(unit_designs[index])
        before, tic = len(memo), time.perf_counter()
        scores = evaluate(configs, cache, questions, corpus, generate, memo)
        new = list(memo.items())[before:]
        append_jsonl(memo_path, [{"qid": qid, "ctx": list(ctx), "answer": a} for (qid, ctx), a in new])  # memo first
        append_jsonl(
            rows_path,
            [{"index": i, "unit": unit_designs[i].tolist(), "config": c, **s} for i, c, s in zip(index, configs, scores)],
        )
        print(
            f"shard {shard}: {start + len(index)}/{len(todo)} configs, {len(new)} new generations, "
            f"{time.perf_counter() - tic:.0f}s, best f1 so far in chunk {max(s['f1'] for s in scores):.4f}",
            flush=True,
        )


def cmd_routes(out: Path) -> None:
    """Each retrieval route alone (raw scores, no rerank, ctx_k 5): mean and per-question F1 (PLAN 6)."""

    cache = dict(np.load(out / "cache.npz"))
    questions, corpus = read_jsonl(out / "questions.jsonl"), read_jsonl(out / "corpus.jsonl")
    bm25 = bm25_scores(cache["bm25_tf"], cache["bm25_doc_len"], cache["bm25_term_weight"], float(cache["bm25_avgdl"]), 1.2, 0.75)
    routes = {"bm25": bm25, "sparse": cache["sparse"], "dense_s": cache["dense_s"], "dense_l_1024": cache["dense_l_1024"],
              "hyde": cache["hyde"]}
    config = {**spec.decode_unit_designs(np.zeros((1, spec.DIMENSION)))[0], "ctx_k": 5}  # every weight off, no rerank
    generate, memo, f1 = make_generator(), {}, {}
    for name, scores in routes.items():
        routed = {**cache, "dense_s": scores}  # rank_passages always adds the Dense-S anchor: put this route in its slot
        evaluate([config], routed, questions, corpus, generate, memo)
        keys = [(q["id"], tuple([int(p) for p in row if p >= 0][:5])) for q, row in zip(questions, rank_passages(routed, config))]
        f1[name] = [hotpotqa_scores(memo[key], q["answer"])[0] for key, q in zip(keys, questions)]
    table = np.array(list(f1.values()))
    best = table == table.max(axis=0)
    contested = ~best.all(axis=0)
    report(out, "single_routes", {
        "ctx_k": 5,
        "mean_f1": {name: float(np.mean(v)) for name, v in f1.items()},
        "all_routes_tied_share": float(1 - contested.mean()),
        "best_share_of_contested": {name: float(best[i, contested].mean()) for i, name in enumerate(f1)},
        "unique_best_share": {name: float((best[i] & (best.sum(axis=0) == 1)).mean()) for i, name in enumerate(f1)},
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["data", "hyde", "cache", "evaluate", "routes"])
    parser.add_argument("out", type=Path)
    parser.add_argument("results", type=Path, nargs="?")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--n-shards", type=int, default=1)
    parser.add_argument("--n-points", type=int, default=spec.OFFLINE_DATA["stage_a_evaluations"])
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--chunk", type=int, default=25)
    parser.add_argument("--indices", type=lambda text: [int(i) for i in text.split(",")])
    parser.add_argument("--designs", type=Path, help="evaluate these unit designs (.npy) instead of the Sobol points")
    args = parser.parse_args()
    if args.command == "evaluate":
        if args.results is None:
            parser.error("evaluate needs RESULTS")
        cmd_evaluate(args.out, args.results, args.shard, args.n_shards, args.n_points, args.start, args.chunk, args.indices, args.designs)
    else:
        {"data": cmd_data, "hyde": cmd_hyde, "cache": cmd_cache, "routes": cmd_routes}[args.command](args.out)


if __name__ == "__main__":
    main()
