# UltraFeedback 7D oracle scripts

Run these commands from the experiments/uf7d directory. See the [benchmark specification](ultrafeedback_7d_grpo_skywork_bbo_spec.md) for the shared seed schedule.

The uf7d-v1.7 policy is `Qwen/Qwen3-0.6B` with `enable_thinking=False`.
Use one GPU per process and the pinned versions in [requirements.txt](requirements.txt)
(`pip install -r requirements.txt`). Start with a fresh directory. Keep adapters
and results from earlier policy versions separate.

Use the original 500 training prompts, their exact order and the saved ArmoRM
statistics from the first v1.6 run. Keep x.npy in this directory. The runner
checks the v1.6 hashes and writes a separate v1.7 schedule and configuration.

```bash
python scripts/run_uf7d_grpo.py \
  --reuse-v16 results/uf7d_v16_0000 --output-dir results/uf7d_v17_assets --dry-run
python scripts/run_uf7d_grpo.py \
  --assets-dir results/uf7d_v17_assets --output-dir results/uf7d_v17_0008 \
  --x-start 8 --x-end 15
```

Each range is half-open. An isolated job can also use --reuse-v16 directly
with its own output directory. All shards must share the same training_config.json.
Runs with all 500 prompts stop unless the prompts and the ArmoRM normalization match
the frozen hashes. Each output directory also gets training_settings.json with the
GRPO and LoRA settings, pinned revisions, reward heads and package versions, which
the hashed training_config.json does not contain. A shard stops if it differs from
the one in the assets directory.
The first batch has eight A100 jobs, each covering seven consecutive IDs starting
at 8, 15, 22, 29, 36, 43, 50 or 57. IDs 0–7 remain v1.6 pilots and cannot be
combined with this training protocol in one frozen table.

Native Transformers sampling uses the global seed 102027. The trainer checks
that each update sees five consecutive prompts from the frozen order, with
eight responses each and a 1,024-token completion limit. With microbatch size 1
and gradient accumulation 40, one epoch gives 100 updates per policy.

For an isolated smoke test use a new output directory with
`--prompt-limit 20 --max-steps 2 --x-start 8 --x-end 9` and the cached
UltraFeedback dataset. Run `python scripts/check_uf7d_seeds.py` for CPU checks.

## Evaluate on UltraFeedback Held-out-200

Evaluation protocol uf7d-v1.8 uses the existing full uf7d-v1.7 Qwen3-0.6B training runs.
Use a fresh output directory for the baseline and all adapters to keep the new scores separate from earlier evaluations.
Use the same cached UltraFeedback snapshot used for training. The script
checks the training manifest hash, excludes exact and near matches to the 500
training prompts, and selects 50 prompts per source with seed 6201.

```bash
assets=results/uf7d_v17_assets
out=results/uf7d_v18_skywork
python scripts/evaluate_uf7d.py --oracle-dir "$assets" --output-dir "$out" --prepare-only
```

Cache `Qwen/Qwen3-0.6B` and `Skywork/Skywork-Reward-V2-Llama-3.1-8B`
(Skywork revision `cba2f842f3f1af2f1b2f0d35e794d789976390c5`) for GPU evaluation.
No API key is needed. Run the baseline once, then evaluate the trained adapters.

```bash
python scripts/evaluate_uf7d.py --oracle-dir "$assets" --output-dir "$out" --baseline
python scripts/evaluate_uf7d.py --oracle-dir results/uf7d_v17_0008 --assets-dir "$assets" \
  --output-dir "$out" --x-start 8 --x-end 15
```

Use the same heldout_200.json and eval_config.json in every job. If the jobs
run separately, copy those two files into each evaluation directory before
launch and gather the resulting x_XXXX.json files together for export.
Each result stores 200 greedy answers (up to 1,024 new tokens each), individual
Skywork scores and their arithmetic mean `y_mean_reward`. Higher is better.
The baseline stays in baseline.json. Export after all 512 results are present.

```bash
python scripts/evaluate_uf7d.py --oracle-dir "$assets" --output-dir "$out" --collect
```

The table is written to `$out/offline_bbo/ultrafeedback_7d_grpo_skywork.jsonl`.
Run `python scripts/check_uf7d_eval.py` for local offline evaluation tests.
