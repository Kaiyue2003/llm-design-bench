"""Build UltraFeedback Held-out-200 and evaluate each UF7D adapter with Skywork."""
from __future__ import annotations

import argparse
import json
import math
import os
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import run_uf7d_grpo as train

PROTOCOL = "uf7d-v1.8"
SKYWORK = "Skywork/Skywork-Reward-V2-Llama-3.1-8B"
REVISION = "cba2f842f3f1af2f1b2f0d35e794d789976390c5"
SEED = 6201
QUOTA = 50
MAX_NEW_TOKENS = 1024
HELDOUT_HASH = "ef20a5b5b0aedbc1d3b69753df227d58e77db934cbc114d7b2113a6b36d790b7"
WEIGHTS = tuple(train.DIMENSIONS)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def grams(text):
    return {text[i:i+3] for i in range(max(1, len(text) - 2))}


def overlaps(candidate, seen):
    # Jaccard >= 0.8 is equivalent to 9 * intersection >= 4 * (a + b).
    a = len(candidate)
    for other in seen:
        b = len(other)
        if 5 * min(a, b) >= 4 * max(a, b) and 9 * len(candidate & other) >= 4 * (a + b):
            return True
    return False


def select_holdout(training, rows):
    pools = {s: [] for s in train.SOURCES}
    for row in rows:
        pools[row["source"]].append(row["prompt"])
    exact = {normalized(r["prompt"]) for r in training}
    seen = [grams(t) for t in exact]
    rng = np.random.default_rng(SEED)
    selected = []
    for source, pool in pools.items():
        count = 0
        for i in rng.permutation(len(pool)):
            prompt = pool[i]
            key = normalized(prompt)
            if not key or key in exact:
                continue
            features = grams(key)
            if overlaps(features, seen):
                continue
            selected.append(dict(eval_id=len(selected), source=source, prompt=prompt))
            seen.append(features)
            exact.add(key)
            count += 1
            if count == QUOTA:
                break
        if count != QUOTA:
            raise ValueError(f"{source}: only {count} eligible held-out prompts, need {QUOTA}")
    return selected


def prepare(assets, output):
    config = read(assets / "training_config.json")
    training = read(assets / "prompt_manifest.json")
    train.validate_prompts(training, train.TRAIN_COUNT)
    if (config["protocol"] != train.PROTOCOL or config["model"] != train.MODEL_ID
            or config["sampling"] != "transformers_native" or config["prompts_per_step"] != train.PROMPTS_PER_STEP
            or config["responses_per_prompt"] != train.GROUP_SIZE
            or config["schedule_hash"] != train.digest(train.schedule(train.TRAIN_COUNT))
            or config["max_steps"] not in (None, train.TRAIN_COUNT // train.PROMPTS_PER_STEP)
            or config["prompt_hash"] != train.digest(training)
            or config["calibration_hash"] != config["prompt_hash"]
            or config["calibration_count"] != train.TRAIN_COUNT
            or config["prompt_selection_seed"] != train.PROMPT_SELECTION_SEED):
        raise ValueError("Expected matching full training and calibration manifests for Qwen3-0.6B")
    train.check_hash("training prompt", config["prompt_hash"], train.PROMPT_HASH)
    train.check_hash("ArmoRM normalization", config["normalization_hash"], train.NORMALIZATION_HASH)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "heldout_200.json"
    if path.exists():
        prompts = read(path)
        if not (output / "eval_config.json").exists():
            raise ValueError("Unverified held-out manifest. Prepare a fresh evaluation directory.")
    else:
        prompts = select_holdout(training, train.eligible_rows())
    train.check_hash("held-out prompt", train.digest(prompts), HELDOUT_HASH)
    train.freeze_json(path, prompts)
    if Counter(p["source"] for p in prompts) != dict.fromkeys(train.SOURCES, QUOTA):
        raise ValueError("Invalid held-out source counts")
    metadata = dict(protocol=PROTOCOL, training_hash=train.digest(config),
                    heldout_hash=train.digest(prompts), seed=SEED, model=train.MODEL_ID,
                    evaluator=SKYWORK, revision=REVISION, max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False, num_beams=1, enable_thinking=False,
                    metric="y_mean_reward", dedup="NFKC/lower/space + char3 Jaccard >= 0.8")
    train.freeze_json(output / "eval_config.json", metadata)
    return config, prompts, train.digest(metadata)


def generate(policy, tokenizer, prompt):
    chat = [{"role": "user", "content": prompt}]
    ids = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True,
                                        enable_thinking=False, return_tensors="pt").to(policy.device)
    result = policy.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                             do_sample=False, num_beams=1, max_new_tokens=MAX_NEW_TOKENS,
                             pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(result[0, ids.shape[1]:], skip_special_tokens=True)


def score(model, tokenizer, prompt, answer):
    chat = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=False)
    if tokenizer.bos_token:
        text = text.removeprefix(tokenizer.bos_token)
    inputs = tokenizer(text, return_tensors="pt", return_token_type_ids=False).to(model.device)
    logits = model(**inputs).logits
    if logits.shape != (1, 1) or not math.isfinite(logits.item()):
        raise ValueError("Expected a single finite Skywork reward")
    return logits.item()


def mean_reward(records):
    if [r["eval_id"] for r in records] != list(range(QUOTA * len(train.SOURCES))):
        raise ValueError("Expected one score for every held-out prompt in order")
    values = [r["reward"] for r in records]
    if not all(map(math.isfinite, values)):
        raise ValueError("Non-finite reward")
    return math.fsum(values) / len(values)


@torch.inference_mode()
def evaluate(oracle, output, config, prompts, evaluation_hash, ids):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

    if ids != [None] and read(oracle / "training_config.json") != config:
        raise ValueError("Shard configuration differs from the shared training assets")
    train.seed_all(SEED)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    options = dict(torch_dtype=torch.bfloat16, device_map={"": device})
    tokenizer = AutoTokenizer.from_pretrained(train.MODEL_ID, revision=train.MODEL_REVISION)
    base = AutoModelForCausalLM.from_pretrained(train.MODEL_ID, revision=train.MODEL_REVISION, **options).eval()
    judge_tokenizer = AutoTokenizer.from_pretrained(SKYWORK, revision=REVISION)
    judge = AutoModelForSequenceClassification.from_pretrained(SKYWORK, revision=REVISION, **options).eval()
    xs = train.build_x()
    policy = base
    previous = None
    for x_id in ids:
        name = "baseline" if x_id is None else f"x_{x_id:04d}"
        row = dict(evaluation_hash=evaluation_hash, x_id=x_id)
        if x_id is not None:
            run = read(oracle / name / "run.json")
            if run != {**config, "x_id": x_id, "x": xs[x_id].tolist()}:
                raise ValueError(f"Incompatible training record for {name}")
            row["x"] = dict(zip(WEIGHTS, run["x"]))
            adapter = oracle / name / "adapter"
            if previous is None:
                policy = PeftModel.from_pretrained(base, adapter, adapter_name=name)
            else:
                policy.load_adapter(adapter, adapter_name=name)
                policy.set_adapter(name)
                policy.delete_adapter(previous)
            policy.eval()
            previous = name
        records = []
        for item in prompts:
            answer = generate(policy, tokenizer, item["prompt"])
            reward = score(judge, judge_tokenizer, item["prompt"], answer)
            records.append(dict(eval_id=item["eval_id"], answer=answer, reward=reward))
        row.update(y_mean_reward=mean_reward(records), status="complete")
        train.freeze_json(output / f"{name}.json", {**row, "records": records})
        print(json.dumps(row), flush=True)


def collect(output, config, evaluation_hash):
    rows = []
    for x_id, x in enumerate(train.build_x()):
        row = read(output / f"x_{x_id:04d}.json")
        mean = mean_reward(row.pop("records"))
        if row != dict(evaluation_hash=evaluation_hash, x_id=x_id, x=dict(zip(WEIGHTS, x.tolist())),
                       y_mean_reward=mean, status="complete"):
            raise ValueError(f"Inconsistent evaluation for x_id={x_id}")
        rows.append({**row, **{k: config[k] for k in ("seed", "order_seed", "sampling", "prompts_per_step")}})
    target = output / "offline_bbo" / "ultrafeedback_7d_grpo_skywork.jsonl"
    target.parent.mkdir(exist_ok=True)
    with target.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle-dir", required=True, type=Path, help="Training shard with adapters")
    parser.add_argument("--assets-dir", type=Path, help="Shared assets with the frozen training manifest")
    parser.add_argument("--output-dir", required=True, type=Path, help="Shared evaluation directory")
    parser.add_argument("--x-start", type=int, default=0)
    parser.add_argument("--x-end", type=int, default=train.N_X)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--baseline", action="store_true")
    mode.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.x_start < args.x_end <= train.N_X:
        parser.error("Invalid x shard")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    config, prompts, evaluation_hash = prepare(args.assets_dir or args.oracle_dir, args.output_dir)
    if args.prepare_only:
        print(f"Frozen {len(prompts)} prompts, evaluation hash {evaluation_hash}")
    elif args.collect:
        collect(args.output_dir, config, evaluation_hash)
    else:
        ids = [None] if args.baseline else range(args.x_start, args.x_end)
        evaluate(args.oracle_dir, args.output_dir, config, prompts, evaluation_hash, ids)


if __name__ == "__main__":
    main()
