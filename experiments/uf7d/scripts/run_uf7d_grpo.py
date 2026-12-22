#!/usr/bin/env python
"""Build the frozen 512-point UltraFeedback/GRPO BBO oracle.

The script is deliberately shardable.  Each invocation owns ``[x_start, x_end)``
and writes one directory per x.  The fixed prompt manifest and reward
normalization are written once and reused by every shard.
"""
from __future__ import annotations

import argparse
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

PROTOCOL = "uf7d-v1.2"
PROMPT_SELECTION_SEED = 42
X_SAMPLING_SEED = 43
TRAIN_SEED = 102027
ORDER_SEED = 102027
ROLLOUT_SEED = 2027
MODEL_ID = "Qwen/Qwen3-1.7B"
REWARD_ID = "RLHFlow/ArmoRM-Llama3-8B-v0.1"
UF_ID = "openbmb/UltraFeedback"
SOURCES = ("sharegpt", "ultrachat", "truthful_qa", "false_qa")
SOURCE_QUOTA = 500
N_X = 512
N_D = 7
GROUP_SIZE = 8
ACCUMULATION = 32
PROMPTS_PER_STEP = ACCUMULATION // GROUP_SIZE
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


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def digest(obj: Any) -> str:
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def response_seed(step: int, prompt_id: int, member: int) -> int:
    seq = np.random.SeedSequence([ROLLOUT_SEED, 21, step, prompt_id, member])
    return int(seq.generate_state(1, dtype=np.uint32)[0])


def schedule(n: int) -> list[dict]:
    if n <= 0 or n % PROMPTS_PER_STEP:
        raise ValueError("Need complete groups of four prompts")
    # Reproduce the original x0 sampler order explicitly, before TRL batching.
    generator = torch.Generator(device="cpu").manual_seed(ORDER_SEED)
    order = torch.randperm(n, generator=generator, device="cpu").tolist()
    return [
        {"prompt_id": pid, "seeds": [response_seed(i // PROMPTS_PER_STEP, pid, k)
                                     for k in range(GROUP_SIZE)]}
        for i, pid in enumerate(order)
    ]


class ResponseSampler:
    """One independent stream per response, with all rows still decoded in parallel."""

    def __init__(self, seeds, length, device):
        draws = [np.random.Generator(np.random.PCG64(s)).random(length, dtype=np.float32)
                 for s in seeds]
        self.draws = torch.from_numpy(np.stack(draws, axis=1)).to(device)
        self.position = 0

    def __call__(self, input_ids, scores):
        # Called after temperature, top-k and top-p. Draw from the filtered
        # distribution and leave only that token for HF's multinomial step.
        if scores.shape[0] != self.draws.shape[1]:
            raise RuntimeError("Rollout batch changed during decoding")
        cdf = scores.float().softmax(dim=-1).cumsum(dim=-1)
        u = self.draws[self.position, :, None]
        self.position += 1
        target = u * cdf[:, -1:]
        token = torch.searchsorted(cdf, target, right=True)
        return torch.full_like(scores, -torch.inf).scatter_(1, token, 0.0)


class SeededQwen3(Qwen3ForCausalLM):
    response_sampler = None

    def _get_logits_processor(self, *args, **kwargs):
        processors = super()._get_logits_processor(*args, **kwargs)
        if self.response_sampler is not None:
            processors.append(self.response_sampler)
        return processors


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
        expected = [row["prompt_id"] for row in batch for _ in row["seeds"]]
        if len(batch) != PROMPTS_PER_STEP or [row["prompt_id"] for row in inputs] != expected:
            raise RuntimeError(f"Unexpected GRPO prompt order at step {step}")
        policy = self.accelerator.unwrap_model(self.model).get_base_model()
        seeds = [s for row in batch for s in row["seeds"]]
        sampler = ResponseSampler(seeds, self.max_completion_length, self.accelerator.device)
        # Isolate generation RNG from LoRA dropout even when EOS lengths vary.
        with torch.random.fork_rng():
            torch.manual_seed(ROLLOUT_SEED + step)
            policy.response_sampler = sampler
            try:
                result = super()._generate_and_score_completions(inputs)
            finally:
                policy.response_sampler = None
        if sampler.position != result["completion_ids"].shape[1] or not sampler.position:
            raise RuntimeError("Transformers did not use the scheduled response sampler")
        return result

    def _prepare_inputs(self, inputs):
        microstep = self._step
        result = super()._prepare_inputs(inputs)
        # Different padded lengths can otherwise shift subsequent dropout draws.
        torch.manual_seed(TRAIN_SEED + microstep)
        return result


def build_x() -> np.ndarray:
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


def select_prompts(limit: int | None = None) -> list[dict[str, Any]]:
    # MCP jobs run with HF offline mode.  The job declaration pre-caches this
    # dataset, so resolve its local snapshot instead of asking datasets to
    # contact the Hub by repo id.
    from huggingface_hub import snapshot_download
    local_dataset = snapshot_download(UF_ID, repo_type="dataset", local_files_only=True)
    ds = load_dataset(local_dataset, split="train")
    buckets: dict[str, list[dict[str, Any]]] = {s: [] for s in SOURCES}
    for row in ds:
        raw_source = str(row.get("source", "")).lower()
        # Collapse version suffixes only for the four selected sources.
        source = next((s for s in SOURCES if raw_source == s or raw_source.startswith(s + "_")), raw_source)
        if source not in buckets:
            continue
        prompt = row.get("instruction", row.get("prompt", ""))
        prompt = str(prompt)
        completions = row.get("completions", [])
        if not prompt or not isinstance(completions, list) or len(completions) < 4:
            continue
        item = {"prompt": prompt, "source": source, "completions": completions[:4]}
        if not is_code_prompt(prompt):
            buckets[source].append(item)
    quota = SOURCE_QUOTA if limit is None else limit // len(SOURCES)
    rng = np.random.default_rng(PROMPT_SELECTION_SEED)
    chosen: list[dict[str, Any]] = []
    for source in SOURCES:
        if len(buckets[source]) < quota:
            raise RuntimeError(f"source={source} has only {len(buckets[source])} eligible rows, need {quota}")
        order = rng.permutation(len(buckets[source]))[:quota]
        chosen.extend(buckets[source][int(i)] for i in order)
    if limit is not None:
        chosen = chosen[:limit]
    assert len(chosen) == (SOURCE_QUOTA * len(SOURCES) if limit is None else limit)
    for i, row in enumerate(chosen):
        row["prompt_id"] = i
        row["completions"] = [completion_text(c) for c in row["completions"]]
    return chosen


class Armo7D:
    def __init__(self, device: str):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(REWARD_ID, trust_remote_code=True)
        rm_device_map = "auto" if torch.cuda.is_available() else None
        rm_max_memory = {0: "24GiB", "cpu": "96GiB"} if torch.cuda.is_available() else None
        self.model = AutoModelForSequenceClassification.from_pretrained(
            REWARD_ID,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map=rm_device_map,
            max_memory=rm_max_memory,
        ).eval()
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None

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

    def seven(self, raw: np.ndarray) -> np.ndarray:
        if raw.shape[1] <= max(RAW_HEADS.values()):
            raise RuntimeError(f"expected at least 10 ArmoRM heads, got {raw.shape}")
        z = (raw - self.raw_mu) / self.raw_sd
        out = np.stack([
            (z[:, RAW_HEADS["hs_helpfulness"]] + z[:, RAW_HEADS["uf_helpfulness"]]) / 2,
            (z[:, RAW_HEADS["hs_correctness"]] + z[:, RAW_HEADS["uf_truthfulness"]]) / 2,
            z[:, RAW_HEADS["uf_instruction_following"]],
            z[:, RAW_HEADS["uf_honesty"]],
            z[:, RAW_HEADS["hs_coherence"]],
            z[:, RAW_HEADS["hs_complexity"]],
            z[:, RAW_HEADS["hs_verbosity"]],
        ], axis=1)
        return (out - self.final_mu) / self.final_sd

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
        self.mu, self.sd = self.final_mu, self.final_sd
        np.savez(out_path, raw_mu=self.raw_mu, raw_sd=self.raw_sd,
                 final_mu=self.final_mu, final_sd=self.final_sd)

    def seven_pre(self, raw: np.ndarray) -> np.ndarray:
        z = (raw - self.raw_mu) / self.raw_sd
        return np.stack([
            (z[:, RAW_HEADS["hs_helpfulness"]] + z[:, RAW_HEADS["uf_helpfulness"]]) / 2,
            (z[:, RAW_HEADS["hs_correctness"]] + z[:, RAW_HEADS["uf_truthfulness"]]) / 2,
            z[:, RAW_HEADS["uf_instruction_following"]],
            z[:, RAW_HEADS["uf_honesty"]],
            z[:, RAW_HEADS["hs_coherence"]],
            z[:, RAW_HEADS["hs_complexity"]],
            z[:, RAW_HEADS["hs_verbosity"]],
        ], axis=1)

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
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = SeededQwen3.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto",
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
        output_dir=str(out_dir), learning_rate=1e-6, lr_scheduler_type="cosine",
        warmup_ratio=0.03, per_device_train_batch_size=1, gradient_accumulation_steps=ACCUMULATION,
        num_generations=GROUP_SIZE, max_prompt_length=1024, max_completion_length=1024,
        temperature=0.7, top_p=0.8, top_k=20, beta=0.04, epsilon=0.2,
        max_grad_norm=1.0, num_train_epochs=1, max_steps=record["max_steps"] or -1,
        logging_steps=1, save_strategy="no", report_to=[], seed=TRAIN_SEED, data_seed=ORDER_SEED,
        shuffle_dataset=False,
        bf16=True, use_vllm=False, remove_unused_columns=False,
    )
    seed_all(TRAIN_SEED)
    trainer = FixedGRPOTrainer(
        plan=plan, model=model, reward_funcs=[reward_fn], args=cfg, train_dataset=rows,
        processing_class=tokenizer,
        peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                               target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                               task_type="CAUSAL_LM"),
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


def prepare_schedule(root: Path, limit: int | None, reuse: bool):
    manifest = root / "prompt_manifest.json"
    if reuse and not manifest.is_file():
        raise FileNotFoundError(manifest)
    if not (root / "schedule.json").exists() and (reuse or manifest.exists()
            or (root / "reward_normalization.npz").exists() or any(root.glob("x_*/run.json"))):
        raise ValueError(f"Missing v1.2 schedule in {root}. Keep legacy results separate.")
    prompts = (json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists()
               else select_prompts(limit))
    n = limit or len(SOURCES) * SOURCE_QUOTA
    if len(prompts) != n or [p["prompt_id"] for p in prompts] != list(range(n)):
        raise ValueError("Prompt count or IDs differ from the requested workload")
    plan = schedule(n)
    meta = dict(protocol=PROTOCOL, seed=TRAIN_SEED, order_seed=ORDER_SEED,
                rollout_seed=ROLLOUT_SEED, prompt_selection_seed=PROMPT_SELECTION_SEED,
                x_sampling_seed=X_SAMPLING_SEED, prompt_hash=digest(prompts),
                schedule_hash=digest(plan), model=MODEL_ID, reward_model=REWARD_ID,
                prompt_count=n, responses_per_prompt=GROUP_SIZE)
    root.mkdir(parents=True, exist_ok=True)
    freeze_json(root / "schedule.json", {**meta, "order": plan})
    if not manifest.exists():
        freeze_json(manifest, prompts)
    return prompts, plan, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--assets-dir", type=Path, help="Reuse an existing v1.2 workload and calibration")
    ap.add_argument("--x-start", type=int, default=0)
    ap.add_argument("--x-end", type=int, default=N_X)
    ap.add_argument("--prompt-limit", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not (0 <= args.x_start < args.x_end <= N_X):
        raise ValueError("invalid x shard")
    n = len(SOURCES) * SOURCE_QUOTA if args.prompt_limit is None else args.prompt_limit
    if n <= 0 or n > len(SOURCES) * SOURCE_QUOTA or n % len(SOURCES):
        ap.error("--prompt-limit must be a positive multiple of four up to 2000")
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
    prompts, plan, meta = prepare_schedule(assets, args.prompt_limit, args.assets_dir is not None)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    x_path = args.output_dir / "x.npy"
    if x_path.exists():
        if not np.array_equal(np.load(x_path), xs):
            raise ValueError("Incompatible x table")
    else:
        np.save(x_path, xs)
    if args.dry_run:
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
    meta["max_steps"] = args.max_steps
    if args.assets_dir:
        source = json.loads((assets / "training_config.json").read_text(encoding="utf-8"))
        if source != meta:
            raise ValueError("Shared training configuration or calibration differs from the original shard")
    freeze_json(args.output_dir / "training_config.json", meta)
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
        run_x(record, prompts, plan, reward, out)


if __name__ == "__main__":
    main()
