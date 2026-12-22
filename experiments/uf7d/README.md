# UltraFeedback 7D oracle scripts

Run these commands from the experiments/uf7d directory. See the [benchmark specification](ultrafeedback_7d_grpo_alpacaeval_bbo_spec.md) for the shared seed schedule.

For uf7d-v1.2 use one GPU per process, PyTorch 2.6.0, Transformers 4.51.3,
TRL 0.17.0, PEFT 0.15.2, Accelerate 1.6.0 and datasets 3.5.0. Start with
a fresh directory. Older x0 results used a different rollout sampler.

```bash
python scripts/run_uf7d_grpo.py \
  --output-dir results/uf7d_v12_0000 \
  --x-start 0 --x-end 1
```

Reuse the first run's prompt_manifest.json, schedule.json,
reward_normalization.npz and training_config.json together. For separate
jobs, point --assets-dir at the persisted directory containing these files.

```bash
python scripts/run_uf7d_grpo.py \
  --assets-dir results/uf7d_v12_0000 \
  --output-dir results/uf7d_v12_0001 \
  --x-start 1 --x-end 2
```

Training and prompt order use seed 102027. Every prompt member has its own
stream derived from 2027, the step, prompt ID and member index. The only
variable inputs are the seven weights. Compare training_config.json before
combining x_XXXX folders. All shards must agree on every field.

For a separate smoke run add `--prompt-limit 16 --max-steps 2` to the first
command with a different output directory. For a local CPU check run
`python scripts/check_uf7d_seeds.py`. Full runs use 2,000 prompts, eight responses
each, a 1,024-token completion limit and 500 optimizer updates.

After adapters are complete, prepare the official AlpacaEval 2.0 instruction
manifest as JSONL and run:

```bash
python scripts/generate_alpacaeval_candidates.py \
  --oracle-dir results/uf7d_v12_0000 \
  --prompt-file manifests/alpacaeval_2.0_instructions.jsonl \
  --output-dir results/alpacaeval_candidates \
  --x-start 0 --x-end 1
```

Run the official AlpacaEval 2.0 command on each `x_XXXX.json` candidate file.
The resulting length-controlled win rate is the benchmark `y`; the judge is
never called by the BBO method itself.
