#!/usr/bin/env python
"""Generate fixed AlpacaEval-2.0 candidate outputs for trained x adapters.

The prompt file must be the released AlpacaEval 2.0 instruction manifest, one
JSON object per line, with an ``instruction`` field.  This script never calls
the judge.  It only creates deterministic candidate files; run the official
AlpacaEval 2.0 evaluator on those files afterwards.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

MODEL_ID = "Qwen/Qwen3-1.7B"
EVAL_SEED = 6201


def read_prompts(path: Path) -> list[str]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                rows.append(str(obj.get("instruction", obj.get("prompt", ""))))
    if not rows or any(not x for x in rows):
        raise ValueError("prompt file must contain non-empty instruction fields")
    return rows


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle-dir", type=Path, required=True)
    ap.add_argument("--prompt-file", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--x-start", type=int, default=0)
    ap.add_argument("--x-end", type=int, default=512)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    args = ap.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    seed_all(EVAL_SEED)
    prompts = read_prompts(args.prompt_file)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for x_id in range(args.x_start, args.x_end):
        adapter = args.oracle_dir / f"x_{x_id:04d}" / "adapter"
        if not adapter.exists():
            raise FileNotFoundError(adapter)
        model = PeftModel.from_pretrained(base, adapter).eval()
        outputs = []
        for instruction in prompts:
            messages = [{"role": "user", "content": instruction}]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inputs = tokenizer(text, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                ids = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new_tokens,
                                     pad_token_id=tokenizer.eos_token_id)
            answer = tokenizer.decode(ids[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            outputs.append({"instruction": instruction, "output": answer, "generator": f"uf7d_x_{x_id:04d}"})
        with (args.output_dir / f"x_{x_id:04d}.json").open("w", encoding="utf-8") as f:
            json.dump(outputs, f, ensure_ascii=False, indent=2)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
