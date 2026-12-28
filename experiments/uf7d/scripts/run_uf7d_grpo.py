#!/usr/bin/env python
"""Build the frozen 512-point UltraFeedback/GRPO BBO oracle.

The script is deliberately shardable.  Each invocation owns ``[x_start, x_end)``
and writes one directory per x.  The fixed prompt manifest and reward
normalization are written once and reused by every shard.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset, load_dataset
from transformers import Qwen3ForCausalLM
from trl import GRPOTrainer

PROTOCOL = "uf7d-v1.7"
PROMPT_SELECTION_SEED = 50042
X_SAMPLING_SEED = 43
TRAIN_SEED = 102027
ORDER_SEED = 102027
MODEL_ID = "Qwen/Qwen3-0.6B"
REWARD_ID = "RLHFlow/ArmoRM-Llama3-8B-v0.1"
UF_ID = "openbmb/UltraFeedback"
UF_REVISION = "40b436560ca83a8dba36114c22ab3c66e43f6d5e"
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
REWARD_REVISION = "eb2676d20da2f2d41082289d23c59b9f7427f955"
SOURCES = ("sharegpt", "ultrachat", "truthful_qa", "false_qa")
SOURCE_QUOTA = 125
TRAIN_COUNT = len(SOURCES) * SOURCE_QUOTA
N_X = 512
N_D = 7
GROUP_SIZE = 8
PROMPTS_PER_STEP = 5
ACCUMULATION = GROUP_SIZE * PROMPTS_PER_STEP
PROMPT_HASH = "05ebd991c627f88192a01a9a6766aec0c0ff888fb5d60713f64d885ffd2a36a1"
NORMALIZATION_HASH = "f5545f15c7d606d4f85cd58bb2d9702d6c1078a22a35987b47eb6e23a8a38334"
MAX_REWARD_LENGTH = 4096

# ArmoRM-Llama3-8B-v0.1 objective order.  Index 5 is the aggregate
# ultrafeedback-overall_score and is intentionally excluded.  The seven
# dimensions below use the two corresponding helpfulness/correctness heads as
# averaged pairs, following the task specification.
RAW_HEADS = {
    "hs_helpfulness": 0,
    "hs_correctness": 1,
    "hs_coherence": 2,
    "hs_complexity": 3,
    "hs_verbosity": 4,
    "uf_helpfulness": 9,
    "uf_instruction_following": 6,
    "uf_honesty": 8,
    "uf_truthfulness": 7,
}

# The seven reward dimensions, in the order of the x columns.
DIMENSIONS = {
    "helpfulness": ("hs_helpfulness", "uf_helpfulness"),
    "correctness": ("hs_correctness", "uf_truthfulness"),
    "instruction_following": ("uf_instruction_following",),
    "honesty": ("uf_honesty",),
    "coherence": ("hs_coherence",),
    "complexity": ("hs_complexity",),
    "verbosity": ("hs_verbosity",),
}

GRPO_SETTINGS = dict(
    learning_rate=1e-6, lr_scheduler_type="cosine", warmup_ratio=0.03,
    per_device_train_batch_size=1, gradient_accumulation_steps=ACCUMULATION,
    num_generations=GROUP_SIZE, max_prompt_length=1024, max_completion_length=1024,
    temperature=0.7, top_p=0.8, top_k=20, beta=0.04, epsilon=0.2,
    max_grad_norm=1.0, num_train_epochs=1, seed=TRAIN_SEED, data_seed=ORDER_SEED,
    shuffle_dataset=False, bf16=True, use_vllm=False,
)
LORA_SETTINGS = dict(r=16, lora_alpha=32, lora_dropout=0.05,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                     task_type="CAUSAL_LM")
PACKAGES = ("torch", "transformers", "trl", "peft", "accelerate", "datasets")


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def digest(obj: Any) -> str:
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def schedule(n: int) -> list[dict]:
    if n <= 0 or n % PROMPTS_PER_STEP:
        raise ValueError("Need complete groups of five prompts")
    generator = torch.Generator(device="cpu").manual_seed(ORDER_SEED)
    return [{"prompt_id": pid} for pid in torch.randperm(n, generator=generator).tolist()]


class FixedGRPOTrainer(GRPOTrainer):
    """Single-GPU TRL 0.17.0, one generation batch per optimizer step."""

    def __init__(self, *args, plan, **kwargs):
        self.plan = plan
        super().__init__(*args, **kwargs)
        if (self.accelerator.num_processes != 1 or self.use_vllm or self.shuffle_dataset
                or self.num_iterations != 1 or self.num_generations != GROUP_SIZE
                or self.args.gradient_accumulation_steps != ACCUMULATION
                or self.args.per_device_train_batch_size != 1):
            raise ValueError("Trainer is incompatible with the frozen rollout schedule")

    def _generate_and_score_completions(self, inputs):
        step = self.state.global_step
        first = step * PROMPTS_PER_STEP
        batch = self.plan[first:first + PROMPTS_PER_STEP]
        expected = [row["prompt_id"] for row in batch for _ in range(GROUP_SIZE)]
        if len(batch) != PROMPTS_PER_STEP or [row["prompt_id"] for row in inputs] != expected:
            raise RuntimeError(f"Unexpected GRPO prompt order at step {step}")
        return super()._generate_and_score_completions(inputs)


def build_x() -> np.ndarray:
    frozen = Path(__file__).resolve().parent.parent / "x.npy"
    if frozen.is_file():
        if hashlib.sha256(frozen.read_bytes()).hexdigest() != "b048906299e1553d4bb99e059fc9a7a0f3d189da4954a2cfa87de215ed1b5e09":
            raise ValueError("Unexpected frozen weight table")
        return np.load(frozen, allow_pickle=False)
    rng = np.random.default_rng(X_SAMPLING_SEED)
    points: list[np.ndarray] = []
    points.extend(np.eye(N_D, dtype=np.float64))
    for i in range(N_D):
        for j in range(i + 1, N_D):
            z = np.zeros(N_D, dtype=np.float64)
            z[i] = z[j] = 0.5
            points.append(z)
    points.append(np.full(N_D, 1.0 / N_D, dtype=np.float64))
    for alpha in (0.3, 1.0, 3.0):
        points.extend(rng.dirichlet(np.full(N_D, alpha), size=161))
    x = np.asarray(points)
    assert x.shape == (N_X, N_D)
    assert np.allclose(x.sum(axis=1), 1.0)
    return x


def completion_text(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        for key in ("response", "content", "text", "completion"):
            if key in item:
                value = item[key]
                if isinstance(value, list):
                    return "\n".join(completion_text(v) for v in value)
                return str(value)
    return str(item)


def is_code_prompt(text: str) -> bool:
    t = text.lower()
    needles = ("write code", "python", "javascript", "c++", "programming", "debug", "代码", "编程")
    return any(n in t for n in needles)


def eligible_rows():
    # MCP jobs run with HF offline mode.  The job declaration pre-caches this
    # dataset, so resolve its local snapshot instead of asking datasets to
    # contact the Hub by repo id.
    from huggingface_hub import snapshot_download
    local_dataset = snapshot_download(UF_ID, repo_type="dataset", revision=UF_REVISION, local_files_only=True)
    ds = load_dataset(local_dataset, split="train")
    for row in ds:
        raw_source = str(row.get("source", "")).lower()
        # Collapse version suffixes only for the four selected sources.
        source = next((s for s in SOURCES if raw_source == s or raw_source.startswith(s + "_")), raw_source)
        if source not in SOURCES:
            continue
        prompt = row.get("instruction", row.get("prompt", ""))
        prompt = str(prompt)
        completions = row.get("completions", [])
        if not prompt or not isinstance(completions, list) or len(completions) < 4:
            continue
        item = {"prompt": prompt, "source": source, "completions": completions[:4]}
        if not is_code_prompt(prompt):
            yield item


def select_prompts(quota: int) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = {s: [] for s in SOURCES}
    for item in eligible_rows():
        buckets[item["source"]].append(item)
    rng = np.random.default_rng(PROMPT_SELECTION_SEED)
    chosen: list[dict[str, Any]] = []
    for source in SOURCES:
        if len(buckets[source]) < quota:
            raise RuntimeError(f"source={source} has only {len(buckets[source])} eligible rows, need {quota}")
        order = rng.permutation(len(buckets[source]))[:quota]
        chosen.extend(buckets[source][int(i)] for i in order)
    for i, row in enumerate(chosen):
        row["prompt_id"] = i
        row["completions"] = [completion_text(c) for c in row["completions"]]
    return chosen


def validate_prompts(prompts, n):
    expected = [s for s in SOURCES for _ in range(n // len(SOURCES))]
    if ([p["source"] for p in prompts] != expected
            or [p["prompt_id"] for p in prompts] != list(range(n))
            or any(len(p["completions"]) != 4 for p in prompts)):
        raise ValueError("Unexpected prompt sources, IDs or calibration counts")


class Armo7D:
    def __init__(self, device: str):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(REWARD_ID, revision=REWARD_REVISION, trust_remote_code=True)
        rm_device_map = "auto" if torch.cuda.is_available() else None
        rm_max_memory = {0: "24GiB", "cpu": "96GiB"} if torch.cuda.is_available() else None
        self.model = AutoModelForSequenceClassification.from_pretrained(
            REWARD_ID, revision=REWARD_REVISION,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map=rm_device_map,
            max_memory=rm_max_memory,
        ).eval()

    @torch.inference_mode()
    def raw(self, prompts: list[str], answers: list[str]) -> np.ndarray:
        pieces = []
        batch_size = 8
        for start in range(0, len(prompts), batch_size):
            p_batch = prompts[start:start + batch_size]
            a_batch = answers[start:start + batch_size]
            chats = [[{"role": "user", "content": p}, {"role": "assistant", "content": a}] for p, a in zip(p_batch, a_batch)]
            toks = self.tokenizer.apply_chat_template(
                chats, tokenize=True, return_tensors="pt", padding=True, truncation=True,
                max_length=MAX_REWARD_LENGTH, add_generation_prompt=False,
            ).to(self.model.device)
            out = self.model(input_ids=toks)
            values = getattr(out, "rewards", None)
            if values is None:
                values = getattr(out, "logits", None)
            if values is None:
                raise RuntimeError("ArmoRM output has neither rewards nor logits")
            pieces.append(values.detach().float().cpu().numpy())
            del toks, out, values
        return np.concatenate(pieces, axis=0)

    def seven_pre(self, raw: np.ndarray) -> np.ndarray:
        """Standardize the raw heads and combine them, before the final standardization."""
        if raw.shape[1] <= max(RAW_HEADS.values()):
            raise RuntimeError(f"expected at least 10 ArmoRM heads, got {raw.shape}")
        z = (raw - self.raw_mu) / self.raw_sd
        return np.stack([sum(z[:, RAW_HEADS[h]] for h in heads) / len(heads)
                         for heads in DIMENSIONS.values()], axis=1)

    def seven(self, raw: np.ndarray) -> np.ndarray:
        return (self.seven_pre(raw) - self.final_mu) / self.final_sd

    def fit(self, prompts: list[dict[str, Any]], out_path: Path) -> None:
        ps, ans = [], []
        for row in prompts:
            for a in row["completions"]:
                ps.append(row["prompt"])
                ans.append(a)
        raw = self.raw(ps, ans)
        self.raw_mu = raw.mean(axis=0)
        self.raw_sd = raw.std(axis=0) + 1e-6
        # Assign the raw calibration statistics before deriving the final seven.
        tmp = self.seven_pre(raw)
        self.final_mu = tmp.mean(axis=0)
        self.final_sd = tmp.std(axis=0) + 1e-6
        np.savez(out_path, raw_mu=self.raw_mu, raw_sd=self.raw_sd,
                 final_mu=self.final_mu, final_sd=self.final_sd)

    def load_norm(self, path: Path) -> None:
        d = np.load(path)
        self.raw_mu, self.raw_sd = d["raw_mu"], d["raw_sd"]
        self.final_mu, self.final_sd = d["final_mu"], d["final_sd"]


def run_x(record: dict, prompts: list[dict[str, Any]], plan: list[dict], reward: Armo7D, out_dir: Path) -> None:
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import GRPOConfig

    x = np.asarray(record["x"])
    seed_all(TRAIN_SEED)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = Qwen3ForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, torch_dtype=torch.bfloat16, device_map="auto",
    )
    rows = Dataset.from_list([
        {"prompt": tokenizer.apply_chat_template(
            [{"role": "user", "content": r["prompt"]}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False),
         "original_prompt": r["prompt"], "prompt_id": r["prompt_id"]}
        for r in (prompts[item["prompt_id"]] for item in plan)
    ])

    def reward_fn(completions, **kwargs):
        original = kwargs["original_prompt"]
        answers = [completion_text(c) for c in completions]
        raw = reward.raw(list(original), answers)
        vals = reward.seven(raw) @ x
        return [float(v) for v in vals]

    cfg = GRPOConfig(
        **GRPO_SETTINGS, output_dir=str(out_dir), max_steps=record["max_steps"] or -1,
        logging_steps=1, save_strategy="no", report_to=[], remove_unused_columns=False,
    )
    seed_all(TRAIN_SEED)
    trainer = FixedGRPOTrainer(
        plan=plan, model=model, reward_funcs=[reward_fn], args=cfg, train_dataset=rows,
        processing_class=tokenizer,
        peft_config=LoraConfig(**LORA_SETTINGS),
    )
    trainer.train()
    expected = record["max_steps"] or len(plan) // PROMPTS_PER_STEP
    if trainer.state.global_step != expected:
        raise RuntimeError("Incomplete GRPO run")
    trainer.save_model(str(out_dir / "adapter"))
    (out_dir / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def freeze_json(path: Path, value: Any) -> None:
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError(f"Incompatible {path}. Use a fresh output directory.")
        return
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)


def training_settings() -> dict:
    """Everything that shapes training but is not part of the hashed training_config.json."""
    return dict(
        protocol=PROTOCOL,
        revisions={MODEL_ID: MODEL_REVISION, REWARD_ID: REWARD_REVISION, UF_ID: UF_REVISION},
        grpo=GRPO_SETTINGS, lora=LORA_SETTINGS, enable_thinking=False,
        max_reward_length=MAX_REWARD_LENGTH,
        reward_heads={name: {h: RAW_HEADS[h] for h in heads} for name, heads in DIMENSIONS.items()},
        # Drop local build tags such as +cu124, so that builds of one release agree.
        packages={name: version(name).split("+")[0] for name in PACKAGES},
    )


def check_hash(name: str, actual: str, expected: str) -> None:
    if actual != expected:
        raise ValueError(f"Unexpected {name} hash {actual}. The frozen hash is {expected}")


def reuse_v16(source: Path, plan: list[dict]):
    """Import frozen inputs only. A v1.6 policy or training config is never resumed."""
    prompts = json.loads((source / "prompt_manifest.json").read_text(encoding="utf-8"))
    old = json.loads((source / "schedule.json").read_text(encoding="utf-8"))
    norm = (source / "reward_normalization.npz").read_bytes()
    if (old["protocol"] != "uf7d-v1.6" or old["prompt_hash"] != PROMPT_HASH
            or digest(prompts) != PROMPT_HASH or hashlib.sha256(norm).hexdigest() != NORMALIZATION_HASH
            or [item["prompt_id"] for item in old["order"]] != [item["prompt_id"] for item in plan]):
        raise ValueError("Expected the original 500 prompts, order and ArmoRM normalization")
    return prompts, norm


def prepare_schedule(root: Path, limit: int | None, reuse: bool, v16: Path | None = None):
    manifest = root / "prompt_manifest.json"
    if (reuse or (root / "schedule.json").exists()) and not manifest.is_file():
        raise FileNotFoundError(manifest)
    if not (root / "schedule.json").exists() and (reuse or manifest.exists()
            or (root / "reward_normalization.npz").exists() or any(root.glob("x_*/run.json"))):
        raise ValueError(f"Missing {PROTOCOL} schedule in {root}. Keep legacy results separate.")
    n = TRAIN_COUNT if limit is None else limit
    plan = schedule(n)
    if v16 is not None:
        prompts, norm = reuse_v16(v16, plan)
    else:
        prompts = (json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists()
                   else select_prompts(n // len(SOURCES)))
    validate_prompts(prompts, n)
    if n == TRAIN_COUNT:  # Smoke runs with fewer prompts have no frozen hash.
        check_hash("training prompt", digest(prompts), PROMPT_HASH)
    meta = dict(protocol=PROTOCOL, seed=TRAIN_SEED, order_seed=ORDER_SEED,
                sampling="transformers_native", prompts_per_step=PROMPTS_PER_STEP,
                prompt_selection_seed=PROMPT_SELECTION_SEED,
                x_sampling_seed=X_SAMPLING_SEED, prompt_hash=digest(prompts),
                calibration_hash=digest(prompts), calibration_count=n,
                schedule_hash=digest(plan), model=MODEL_ID, reward_model=REWARD_ID,
                prompt_count=n, responses_per_prompt=GROUP_SIZE)
    root.mkdir(parents=True, exist_ok=True)
    freeze_json(manifest, prompts)
    freeze_json(root / "schedule.json", {**meta, "order": plan})
    if v16 is not None:
        target = root / "reward_normalization.npz"
        if target.exists():
            if target.read_bytes() != norm:
                raise ValueError("Conflicting ArmoRM normalization in output directory")
        else:
            with target.open("xb") as f:
                f.write(norm)
    return prompts, plan, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, required=True)
    inputs = ap.add_mutually_exclusive_group()
    inputs.add_argument("--reuse-v16", type=Path, help="Reuse the frozen v1.6 prompts, order and calibration")
    inputs.add_argument("--assets-dir", type=Path, help=f"Reuse an existing {PROTOCOL} workload and calibration")
    ap.add_argument("--x-start", type=int, default=0)
    ap.add_argument("--x-end", type=int, default=N_X)
    ap.add_argument("--prompt-limit", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not (0 <= args.x_start < args.x_end <= N_X):
        raise ValueError("invalid x shard")
    n = TRAIN_COUNT if args.prompt_limit is None else args.prompt_limit
    if n <= 0 or n > TRAIN_COUNT or n % len(SOURCES) or n % PROMPTS_PER_STEP:
        ap.error(f"--prompt-limit must be a positive multiple of 20 up to {TRAIN_COUNT}")
    if args.max_steps is not None and not 1 <= args.max_steps <= n // PROMPTS_PER_STEP:
        ap.error("--max-steps must fit in one epoch")
    for package, pinned in (("trl", "0.17.0"), ("transformers", "4.51.3")):
        if version(package) != pinned:
            raise RuntimeError(f"{PROTOCOL} requires {package}=={pinned}")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    seed_all(TRAIN_SEED)
    xs = build_x()
    assets = args.assets_dir or args.output_dir
    prompts, plan, meta = prepare_schedule(assets, args.prompt_limit, args.assets_dir is not None, args.reuse_v16)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    x_path = args.output_dir / "x.npy"
    if x_path.exists():
        if not np.array_equal(np.load(x_path), xs):
            raise ValueError("Incompatible x table")
    else:
        np.save(x_path, xs)
    if args.dry_run and not args.reuse_v16:
        print(json.dumps({**meta, "x_shape": list(xs.shape), "prompt_count": n, "shard": [args.x_start, args.x_end]}))
        return
    norm_path = assets / "reward_normalization.npz"
    if not norm_path.exists():
        if args.assets_dir:
            raise FileNotFoundError(norm_path)
        reward = Armo7D(args.device)
        reward.fit(prompts, norm_path)
    else:
        reward = None
    meta["normalization_hash"] = hashlib.sha256(norm_path.read_bytes()).hexdigest()
    if n == TRAIN_COUNT:
        check_hash("ArmoRM normalization", meta["normalization_hash"], NORMALIZATION_HASH)
    meta["max_steps"] = args.max_steps
    settings = training_settings()
    if args.assets_dir:
        source = json.loads((assets / "training_config.json").read_text(encoding="utf-8"))
        if source != meta:
            raise ValueError("Shared training configuration or calibration differs from the original shard")
        shared = assets / "training_settings.json"  # Absent from assets built before this file existed.
        if shared.exists() and json.loads(shared.read_text(encoding="utf-8")) != settings:
            raise ValueError(f"Training settings differ from {shared}")
    freeze_json(args.output_dir / "training_config.json", meta)
    freeze_json(args.output_dir / "training_settings.json", settings)
    print("UF7D_CONFIG", json.dumps(meta, sort_keys=True), flush=True)
    if args.dry_run:
        return
    for x_id in range(args.x_start, args.x_end):
        out = args.output_dir / f"x_{x_id:04d}"
        record = {**meta, "x_id": x_id, "x": xs[x_id].tolist()}
        if (out / "run.json").exists():
            freeze_json(out / "run.json", record)
            if not (out / "adapter" / "adapter_model.safetensors").is_file():
                raise FileNotFoundError(f"Missing adapter for x={x_id}")
            continue
        if reward is None:
            reward = Armo7D(args.device)
            reward.load_norm(norm_path)
        out.mkdir(parents=True, exist_ok=True)
        print("UF7D_START", x_id, flush=True)
        run_x(record, prompts, plan, reward, out)
        gc.collect()
        torch.cuda.empty_cache()
        print("UF7D_DONE", x_id, flush=True)


if __name__ == "__main__":
    main()
