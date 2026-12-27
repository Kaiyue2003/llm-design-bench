"""Report for the RAG offline dataset (PLAN 4.2 and 6).

    python scripts/rag_analyze.py /data/rag_bench/hotpotqa

Builds the offline dataset in the current space (ctx_k 3..10) as dataset.jsonl: the Stage A points with
ctx_k >= 3 re-encoded as designs 0..799, then stageB/shard*.jsonl, and the released low half as
release.jsonl. Writes offline_report.json: score
distribution, oracle noise (smoke repeats and memo keys generated in more than one shard),
top-5% configurations (boundary check), interaction share on several subsets with a null calibration,
a fANOVA-style variance decomposition, oracle noise from noise/*/shard000.jsonl reruns, and the learning-curve check (surrogates trained on the released low half, ranked on the top half).
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import OneHotEncoder

from rag_jobs import spec  # reuses its package stubs

NAMES = ("bm25_k1", "bm25_b", "w_bm25", "w_sparse", "w_dense_l", "w_hyde", "norm", "dense_l_dim",
         "rerank_depth", "rerank_alpha", "ctx_k")  # same order as rag_spec.VARIABLE_NAMES


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_shards(stage: Path, first: int = 0) -> list[dict]:
    rows = sorted((row for f in sorted(stage.glob("shard*.jsonl")) for row in read_jsonl(f)), key=lambda r: r["index"])
    if [r["index"] for r in rows] != list(range(first, first + len(rows))):
        raise ValueError(f"{stage} has missing or duplicate indices")
    return rows


def quantiles(values) -> dict:
    q = np.percentile(values, [0, 5, 25, 50, 75, 95, 100])
    return dict(zip(("min", "p5", "p25", "p50", "p75", "p95", "max"), np.round(q, 4).tolist()))


def summarize(name: str, values: list) -> dict:
    if name in ("norm", "dense_l_dim", "ctx_k"):
        return dict(Counter(values))
    summary = quantiles(values)
    if name.startswith("w_") or name == "rerank_depth":
        summary["off_share"] = float(np.mean(np.array(values) == 0))
    return summary


def boosting(interaction_cst):
    return HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, min_samples_leaf=10, interaction_cst=interaction_cst, random_state=0
    )


def gp(seed=0):
    kernel = ConstantKernel() * Matern(length_scale=np.ones(len(NAMES)), nu=2.5) + WhiteKernel(1e-3)
    return GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=2, random_state=seed)


class MLPEnsemble:
    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, x, y):
        self.mean, self.scale = y.mean(), y.std() + 1e-12
        self.models = [
            MLPRegressor(hidden_layer_sizes=(64, 64), alpha=1e-3, max_iter=3000, random_state=5 * self.seed + s)
            .fit(x, (y - self.mean) / self.scale)
            for s in range(5)
        ]
        return self

    def predict(self, x):
        return np.mean([m.predict(x) for m in self.models], axis=0) * self.scale + self.mean


def main(root: Path) -> None:
    stage = root / "stageA"
    stage_a = read_shards(stage)
    (stage / "stageA.jsonl").write_text("".join(json.dumps(r) + "\n" for r in stage_a))
    carried = [r for r in stage_a if r["config"]["ctx_k"] >= 3]
    carried = [{**r, "index": i, "unit": u.tolist(), "stage_a_index": r["index"]}
               for i, (r, u) in enumerate(zip(carried, spec.v1_to_current([r["unit"] for r in stage_a])))]
    rows = carried + read_shards(root / "stageB", first=len(carried))
    x = np.array([r["unit"] for r in rows])
    if not np.array_equal(x, spec.offline_unit_designs(len(rows))) or [r["config"] for r in rows] != spec.decode_unit_designs(x):
        raise ValueError("merged designs do not match offline_unit_designs or their stored configs")
    (root / "dataset.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    y = np.array([r["f1"] for r in rows])
    report = {"n": len(rows), "f1": quantiles(y), "f1_std": float(y.std()), "em": quantiles([r["em"] for r in rows])}
    report["spearman_f1_vs_ndcg10"] = float(spearmanr(y, [r["ndcg@10"] for r in rows]).statistic)
    order = np.argsort(-y)
    report["top10"] = [{"index": int(i), "f1": round(float(y[i]), 4), "config": rows[i]["config"]} for i in order[:10]]

    # Oracle noise: the 4 smoke configs ran again inside Stage A with different batches.
    smoke = {r["index"]: r["f1"] for r in read_jsonl(root / "smoke" / "shard000.jsonl")}
    report["smoke_repeat_f1_diff"] = {i: round(stage_a[i]["f1"] - f, 4) for i, f in smoke.items()}
    answers = defaultdict(list)
    for f in [*sorted(stage.glob("memo*.jsonl")), root / "smoke" / "memo000.jsonl"]:
        for m in read_jsonl(f):
            answers[(m["qid"], tuple(m["ctx"]))].append(m["answer"])
    repeated = [a for a in answers.values() if len(a) > 1]
    report["memo"] = {
        "unique_contexts": len(answers),
        "contexts_generated_in_2plus_runs": len(repeated),
        "answer_differs_rate": float(np.mean([len(set(a)) > 1 for a in repeated])) if repeated else None,
    }

    # Boundary check on the top 5%.
    top = [rows[i]["config"] for i in order[: len(rows) // 20]]
    report["top5pct"] = {name: summarize(name, [c[name] for c in top]) for name in NAMES}
    report["mean_f1_by"] = {
        name: {str(k): round(float(y[[c["config"][name] == k for c in rows]].mean()), 4)
               for k in sorted({c["config"][name] for c in rows})}
        for name in ("norm", "dense_l_dim", "ctx_k")
    }
    report["mean_f1_by"]["rerank"] = {
        on: round(float(y[[(c["config"]["rerank_depth"] > 0) == (on == "on") for c in rows]].mean()), 4)
        for on in ("off", "on")
    }

    # Interaction share = 1 - R2(additive) / R2(full), 5-fold CV, estimated two ways: 10-bin ridge vs.
    # extra trees, and gradient boosting with vs. without interactions (same learner, so binning and
    # model-family differences cancel). "null" reruns it on a purely additive copy of y (additive fit +
    # Gaussian residual), with the same subset rule, so its share is that method's bias on that subset.
    folds = KFold(5, shuffle=True, random_state=0)

    def shares(xs, ys):
        def cv(model, features):
            return cross_val_score(model, features, ys, cv=folds).mean()

        bins = OneHotEncoder().fit_transform(np.minimum((xs * 10).astype(int), 9))
        binned = 1 - cv(RidgeCV(np.logspace(-3, 3, 13)), bins) / cv(ExtraTreesRegressor(300, random_state=0, n_jobs=-1), xs)
        boosted = 1 - cv(boosting("no_interactions"), xs) / cv(boosting(None), xs)
        return {"binned_ridge_vs_trees": round(float(binned), 3), "boosting_constrained_vs_free": round(float(boosted), 3)}

    additive = boosting("no_interactions").fit(x, y).predict(x)
    y_null = additive + np.random.default_rng(1).normal(0, (y - additive).std(), len(y))
    ctx_k = np.array([r["config"]["ctx_k"] for r in rows])
    subsets = {
        "all": lambda v: np.ones(len(v), bool),
        "ctx_k>=5": lambda v: ctx_k >= 5,
        "top_half_by_f1": lambda v: v >= np.median(v),  # selected on the outcome
    }
    report["interaction_share"] = {
        name: {"n": int(pick(y).sum()), "f1_std": round(float(y[pick(y)].std()), 4),
               "real": shares(x[pick(y)], y[pick(y)]), "null": shares(x[pick(y_null)], y_null[pick(y_null)])}
        for name, pick in subsets.items()
    }

    # fANOVA-style decomposition (PLAN 6): Sobol indices of a random forest fitted on every point, taken over the
    # uniform design cube by Monte Carlo instead of fANOVA's exact tree marginals. Interaction share = 1 - sum(S1).
    from SALib.analyze import sobol as sobol_analyze
    from SALib.sample import sobol as sobol_sample

    problem = {"num_vars": len(NAMES), "names": list(NAMES), "bounds": [[0.0, 1.0]] * len(NAMES)}
    probe = sobol_sample.sample(problem, 2**13, calc_second_order=False, seed=0)

    def decomposition(ys):
        forest = RandomForestRegressor(300, min_samples_leaf=3, random_state=0, n_jobs=-1)
        r2 = cross_val_score(forest, x, ys, cv=folds).mean()
        si = sobol_analyze.analyze(problem, forest.fit(x, ys).predict(probe), calc_second_order=False, seed=0)
        return {"forest_cv_r2": round(float(r2), 3), "interaction_share": round(float(1 - si["S1"].sum()), 3),
                "S1": dict(zip(NAMES, np.round(si["S1"], 3).tolist())), "ST": dict(zip(NAMES, np.round(si["ST"], 3).tolist()))}

    report["variance_decomposition"] = {"real": decomposition(y), "null": decomposition(y_null)}

    # Oracle noise (PLAN 2.5): fixed designs rerun with a fresh memo under other batch sizes and GPU types.
    reruns = {d.name: {r["index"]: r["f1"] for r in read_jsonl(d / "shard000.jsonl")}
              for d in sorted((root / "noise").glob("*")) if (d / "shard000.jsonl").exists()}
    if reruns:
        picked = sorted(set.intersection(*map(set, reruns.values())))
        f1s = np.array([y[picked], *[[run[i] for i in picked] for run in reruns.values()]])  # dataset first
        report["oracle_noise"] = {
            "n_configs": len(picked),
            "max_abs_diff_vs_dataset": {k: round(float(np.abs(f1s[j + 1] - f1s[0]).max()), 4) for j, k in enumerate(reruns)},
            "spearman_vs_dataset": {k: round(float(spearmanr(f1s[j + 1], f1s[0]).statistic), 3) for j, k in enumerate(reruns)},
            "per_config_std_across_settings": quantiles(f1s.std(0)),
            "per_config_range_max": round(float(np.ptp(f1s, 0).max()), 4),
        }

    # Learning curve (PLAN 4.2): train on the low half, rank the unreleased top half. 5 repeats per size; at full
    # size the training set is fixed, so its spread is model seeds only.
    low, high = order[len(rows) // 2 :], order[: len(rows) // 2]
    report["truncation"] = {"D_best": float(y[low].max()), "y_max": float(y.max()), "y_min": float(y.min()),
                            "D_best_normalized": float((y[low].max() - y.min()) / (y.max() - y.min()))}
    # Is the dataset big enough: how much do y_max and the release's best move as the Sobol prefix grows.
    report["truncation"]["by_n"] = {n: {"y_max": float(y[:n].max()), "D_best": float(np.sort(y[:n])[n // 2 - 1]),
                                        "y_min": float(y[:n].min())} for n in (500, 1000, 1500, len(rows))}
    if [spec.OFFLINE_DATA[k] for k in ("y_min", "y_max", "d_best")] != [float(y.min()), float(y.max()), float(y[low].max())]:
        raise ValueError("rag_spec.OFFLINE_DATA normalization constants do not match the dataset")
    fields = ("index", "unit", "config", "f1", "em", "ndcg@10")
    (root / "release.jsonl").write_text("".join(json.dumps({k: rows[i][k] for k in fields}) + "\n" for i in sorted(low)))
    rng = np.random.default_rng(0)
    curve = {}
    for name, make in (("gp", gp), ("mlp_ensemble", MLPEnsemble)):
        for n in (len(low) // 4, len(low) // 2, len(low)):
            rhos = []
            for seed in range(5):
                train = rng.choice(low, n, replace=False)
                model = make(seed).fit(x[train], y[train])
                rhos.append(spearmanr(model.predict(x[high]), y[high]).statistic)
            curve[f"{name}_n{n}"] = {"mean": round(float(np.mean(rhos)), 4), "std": round(float(np.std(rhos)), 4)}
    report["learning_curve_spearman_on_top_half"] = curve

    (root / "offline_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
