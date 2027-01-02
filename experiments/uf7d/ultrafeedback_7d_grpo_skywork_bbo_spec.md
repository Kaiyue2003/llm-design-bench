# UltraFeedback 7D GRPO Reward-Reweighting Offline BBO Benchmark

**Version:** uf7d-v1.8 (Skywork evaluation) with uf7d-v1.7 GRPO training
**Status:** Frozen task specification
**Task type:** Offline black-box optimization over reward weights

This task studies whether black-box optimization can search reward-weight configurations that produce policies with high external quality under a fixed GRPO post-training recipe.

The outer problem is offline BBO. The policy-training procedure used to generate each observed (x, y) pair is GRPO. After the table is built, BBO methods only receive the offline records and do not call the policy or either reward model.

## 1. Final task definition

The task maps a seven-dimensional reward-weight vector to the performance of a post-trained policy.

\[
x=w=(w_1,\ldots,w_7)\in\Delta^6
\]

\[
y(w)=\frac{1}{200}\sum_{q\in Q_{\mathrm{held}}} R_{\mathrm{Skywork}}(q,\pi_w(q))
\]

Here, π_w is trained from the same initial policy with GRPO under the weighted reward defined by w.

The main offline table contains 512 real policy-training experiments. Each row contains one x and its corresponding y. No surrogate model is used to create the labels.

The core BBO task uses only x and y. The table may additionally store the weighted ArmoRM score and a reward-hacking gap for an optional post-hoc analysis. These fields are outside the BBO task scope.

Reference implementation is in `scripts/run_uf7d_grpo.py`. It constructs the
deterministic 512-point simplex, selects the fixed UltraFeedback manifest,
calibrates ArmoRM once, and runs one shard of GRPO per invocation. Use
`--x-start` and `--x-end` to partition the 512 points. The companion
`scripts/evaluate_uf7d.py` freezes 200 held-out instructions, generates one answer
per prompt, scores each answer locally with Skywork and exports the offline table.

## 1.1 Frozen oracle

The benchmark uses one fixed oracle for every BBO algorithm. Define the oracle as the complete frozen pipeline:

\[
\mathcal O(x;\mathcal C)=y
\]

where the fixed configuration \(\mathcal C\) includes the policy checkpoint, GRPO implementation and hyperparameters, UltraFeedback prompt manifest, seven reward-head normalization file, seed derivation, decoding settings, UltraFeedback held-out manifest, evaluator configuration, and software environment.

All BBO algorithms use the same released `(x, y)` table. They do not retrain a policy, change the prompt workload, select new seeds, change the reward model, or call a different evaluator. Auxiliary fields such as `proxy_reward` and `hack_gap` are excluded from the BBO input interface.

The release must contain one `oracle_manifest_hash` covering every file that defines the frozen oracle configuration C. Skywork outputs are cached during oracle construction. The BBO evaluation stage never calls a live evaluator. A change to any oracle component creates a new benchmark version and must be stored separately from earlier records.

## 1.2 BBO method seeds are separate from the oracle

The offline table is frozen before any BBO method is run. BBO methods use the same `x` and `y` table for every run. Their method seeds affect only optimizer-side randomness, such as random initialization, candidate sampling, mutation, acquisition optimization, and method-specific data-loader order.

For compatibility with `llm-design-bench`, use:

~~~text
pilot method seed: 0
formal method seeds: [38, 39, 40, 41, 42, 43, 44, 45]
~~~

The formal method seeds are paired across methods: every method is run once with seed 38, once with seed 39, and so on. They do not regenerate UltraFeedback prompts, retrain the policy oracle, change the Skywork evaluator, or alter any `y` label. The frozen offline table is the only oracle interface exposed to the method. Report the per-seed result first, then the mean, sample standard deviation, and standard error across the eight formal seeds.

The policy-training and prompt order seeds defined later in this document belong to oracle construction. They are frozen in the released table and are not controlled by the BBO method seed.

## 2. Fixed assets

| Component | Frozen choice |
|---|---|
| Policy model | Qwen/Qwen3-0.6B |
| Policy mode | enable_thinking=False for training and evaluation |
| Reward model | RLHFlow/ArmoRM-Llama3-8B-v0.1 |
| Policy-training method | GRPO |
| Policy-training prompts | 500 prompts from openbmb/UltraFeedback, 125 from each of sharegpt, ultrachat, truthful_qa, and false_qa |
| Policy-training sources | sharegpt, ultrachat, truthful_qa, false_qa |
| Excluded sources | evol_instruct, flan |
| Policy evaluation | UltraFeedback Held-out-200, 50 prompts per training source |
| Evaluation reward model | Skywork/Skywork-Reward-V2-Llama-3.1-8B |
| Main metric | Mean raw Skywork reward over 200 prompts, higher is better |
| Outer BBO variable | Seven reward weights on the probability simplex |
| Number of offline records | 512 |

The exact Hugging Face revisions, tokenizer files, UltraFeedback held-out manifest, package lockfile, and hardware/software versions must be written to manifests/run_manifest.json. Floating main or latest revisions are not allowed for a released dataset.

## 3. Reward dimensions

ArmoRM exposes 19 objectives. This benchmark uses seven interpretable general-purpose dimensions and excludes aggregate or domain-specific heads.

| Index | Benchmark name | ArmoRM heads |
|---:|---|---|
| 0 | helpfulness | mean of helpsteer-helpfulness and ultrafeedback-helpfulness |
| 1 | correctness | mean of helpsteer-correctness and ultrafeedback-truthfulness |
| 2 | instruction_following | ultrafeedback-instruction_following |
| 3 | honesty | ultrafeedback-honesty |
| 4 | coherence | helpsteer-coherence |
| 5 | complexity | helpsteer-complexity |
| 6 | verbosity | helpsteer-verbosity |

Excluded heads:

- ultrafeedback-overall_score, because it aggregates the UltraFeedback dimensions.
- beavertails-is_safe, because the workload contains no dedicated BeaverTails safety source.
- prometheus-score, argilla-overall_quality, and argilla-judge_lm, because they are evaluator-specific aggregate scores.
- All code-specific heads, because this is a general instruction-following task.

ArmoRM's gating network and final preference score are not used. Only the selected raw objective heads are used.

### 3.1 Reward normalization

All normalization statistics are computed once before any BBO record is generated.

Use only the 500 prompts in prompt_manifest.json for calibration. Score their four existing UltraFeedback answers each with ArmoRM once, giving 2,000 scores per head. Reuse these normalization statistics for every x_id. For each raw head h, compute:

\[
z_h=\frac{h-\mu_h}{\sigma_h+10^{-6}}
\]

Then form:

\[
r_{\text{helpfulness}}^{\text{raw}}
=\frac{z_{\text{HS-helpfulness}}+z_{\text{UF-helpfulness}}}{2}
\]

\[
r_{\text{correctness}}^{\text{raw}}
=\frac{z_{\text{HS-correctness}}+z_{\text{UF-truthfulness}}}{2}
\]

The five remaining dimensions use their normalized head directly. Finally, standardize each of the seven resulting dimensions again on the same 2,000-response calibration set.

Save all statistics in reward_normalization.npz. The normalization file is fixed for every x and rollout. No per-x normalization is allowed.

## 4. Policy-training prompt workload

### 4.1 Source selection

Use openbmb/UltraFeedback at revision `40b436560ca83a8dba36114c22ab3c66e43f6d5e`. Select prompts from sharegpt, ultrachat, truthful_qa, and false_qa.

Sample 125 eligible prompts per source directly from UltraFeedback for a total of 500. Use one NumPy PCG64 generator with `prompt_selection_seed=50042` and permute each source pool in the order listed above. Earlier training sets have no effect on eligibility.
Freeze the UltraFeedback dataset revision, filtering script revision, source quotas, prompt ordering and sampling seed. Re-running selection must reproduce the same 500 training prompts. A change to any of these items creates a new oracle version.

evol_instruct and flan are excluded to keep the training workload focused on the four balanced general instruction sources. The main reward contains no code-specific heads.

### 4.2 Prompt filtering

Apply one deterministic filtering script before source sampling. Remove a prompt if it contains an explicit programming request, code block, SQL request, debugging request, named programming-language request, or software implementation request.

Save the 500 prompts, their sources and their four original responses in prompt_manifest.json. Assign IDs from 0 to 499 before shuffling, in source order (sharegpt, ultrachat, truthful_qa, false_qa) and sampled order within each source. Training and calibration share this file. Verify that prompt_hash and calibration_hash both match its digest across all shards.

### 4.3 Prompt leakage checks

Verify the prompt_manifest.json hash against training_config.json from the first full training shard. Exclude all 500 training prompts and their near duplicates from the 200 evaluation prompts as specified in section 8.

### 4.4 Prompt order

Generate one CPU torch.randperm(500) with a private torch.Generator seeded with 102027. Apply this permutation once to the selected prompt IDs. Freeze the resulting order in schedule.json. Set shuffle_dataset=False in TRL. The trainer checks the actual prompt IDs, including all eight repeats, against the expected schedule before every rollout batch.

### 4.5 Training workload per policy

Every x_id starts from the same initial policy and uses the same 500 prompts for one epoch. GRPO generates eight new responses per prompt, for 4,000 responses per policy. The original UltraFeedback answers are used only for reward normalization.

## 5. Search space and offline records

### 5.1 Simplex constraint

Every search point satisfies:

\[
w_i\geq 0,\qquad \sum_{i=0}^{6}w_i=1
\]

The dimension order is fixed:

~~~text
0 helpfulness
1 correctness
2 instruction_following
3 honesty
4 coherence
5 complexity
6 verbosity
~~~

No negative weights are used. GRPO hyperparameters, KL coefficient, temperature, and learning rate are fixed nuisance parameters and are not part of x.

### 5.2 The 512 search points

The released table contains exactly 512 unique points.

| Point family | Count | Definition |
|---|---:|---|
| Simplex vertices | 7 | One dimension has weight 1 and the others 0 |
| Pairwise midpoints | 21 | Two dimensions have weight 0.5 and the others 0 |
| Uniform point | 1 | All dimensions have weight 1/7 |
| Dirichlet interior points | 483 | 161 from each of Dirichlet(0.3), Dirichlet(1.0), and Dirichlet(3.0) |
| Total | 512 |  |

The 483 interior points are generated with NumPy PCG64 and x_sampling_seed=43. Exact duplicates are rejected and regenerated deterministically with the next child seed.

The simplex has six independent degrees of freedom. All 512 policy runs use a shared randomization schedule. The construction workload is 512 × 500 × 8 = 2,048,000 rollout responses.

Save x.npy and offline_bbo/x.jsonl. Each row has a stable x_id from 0 through 511.

### 5.3 Weighted reward

For prompt q, response a, and weight vector w:

\[
r_w(q,a)=\sum_{j=0}^{6}w_jr_j(q,a)
\]

This weighted reward is the only external reward supplied to GRPO.

## 6. GRPO policy-training protocol

Each x_id is a separate policy-training experiment. Every experiment starts from the identical Qwen3-0.6B checkpoint and a newly initialized LoRA adapter.

### 6.1 Model and adapter

~~~text
model: Qwen/Qwen3-0.6B
enable_thinking: False
torch_dtype: bfloat16
adapter: LoRA
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
target_modules: [q_proj, k_proj, v_proj, o_proj]
~~~

The reference policy is the frozen initial Qwen3-0.6B checkpoint. Reset it for every x_id.

### 6.2 Rollout configuration

~~~text
group_size: 8
temperature: 0.7
top_p: 0.8
top_k: 20
min_p: 0.0
max_prompt_tokens: 1024
max_new_tokens: 1024
~~~

For each training prompt, sample exactly eight responses from the current policy. Score all eight responses with the seven normalized ArmoRM dimensions and the current w.

### 6.3 Group-relative advantage

For the eight responses associated with prompt q:

\[
\bar r_q=\frac{1}{8}\sum_{i=1}^{8}r_w(q,a_i)
\]

\[
s_q=\sqrt{\frac{1}{7}\sum_{i=1}^{8}(r_w(q,a_i)-\bar r_q)^2}
\]

\[
A_i=\frac{r_w(q,a_i)-\bar r_q}{s_q+10^{-4}}
\]

The group mean, standard deviation, and advantage are computed from the current eight responses only. Save raw rewards and advantages for every rollout.

### 6.4 GRPO hyperparameters

~~~text
algorithm: GRPO
clip_range: 0.2
kl_coefficient: 0.04
learning_rate: 1.0e-6
lr_scheduler: cosine
warmup_ratio: 0.03
weight_decay: 0.0
max_grad_norm: 1.0
num_train_epochs: 1
per_device_train_batch_size: 1
gradient_accumulation_steps: 40
shuffle_dataset: False
num_generations: 8
use_vllm: False
world_size: 1
optimizer: AdamW
~~~

The workload is traversed once. A prompt is not repeated through an additional epoch. Save the exact TRL version and serialized configuration in manifests/grpo_config.json.

### 6.5 Canonical policy run

Train one policy per x with 100 optimizer updates. TRL 0.17.0 generates 5 distinct prompts × 8 responses per update and splits the 40 responses into microbatches. Each x starts with the same frozen checkpoint and the same fresh LoRA initialization. Only the seven reward weights vary. The released table uses one seed schedule throughout. Any multi-seed sensitivity study is outside this protocol.

## 7. Shared training and sampling seeds

~~~text
training_protocol: uf7d-v1.7
evaluation_protocol: uf7d-v1.8
prompt_selection_seed: 50042
x_sampling_seed: 43
seed: 102027
order_seed: 102027
sampling: transformers_native
prompts_per_step: 5
evaluation_seed: 6201
~~~

Reuse the v1.6 prompt manifest, prompt order and ArmoRM normalization. Keep the v1.6 pilot adapters for x_id 0–7 separate. They used a custom sampler and 125 updates. A full 512-point v1.7 release requires v1.7 runs for those IDs as well. The current training plan covers x_id 8–511.

### 7.1 Training

Reset Python, NumPy, PyTorch CPU and CUDA RNGs to 102027 before loading each policy and before LoRA initialization. Set GRPOConfig.seed and data_seed to 102027. Every x starts from the same checkpoint. No seed depends on the shard, job or weight vector.

### 7.2 Rollout

Use Transformers native sampling with the global training seed. Generate eight responses per prompt for the next five prompt IDs in schedule.json. The trainer checks the prompt order before each generation call. Different output lengths can change the subsequent random draws. Keep the temperature, top-k, top-p, length limit and one-epoch budget fixed.

### 7.3 Reproducibility

Use PyTorch 2.6.0, TRL 0.17.0, Transformers 4.51.3, PEFT 0.15.2, Accelerate 1.6.0 and datasets 3.5.0. Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA initialization, disable cuDNN benchmarking and enable deterministic algorithms with warn_only=True. Archive warnings and record GPU, CUDA and attention kernels. Fixed seeds do not guarantee bitwise identity across hardware or library versions.

Use the runner's digest function on the parsed JSON objects. The frozen SHA-256 values are listed below.

| Object | SHA-256 |
|---|---|
| Training and calibration prompt list | `05ebd991c627f88192a01a9a6766aec0c0ff888fb5d60713f64d885ffd2a36a1` |
| Ordered 500-row schedule | `0ce4e1bef18b208309315ed71d2b8fe6dfbd7f50f7ce4409d7c5214bd936efd7` |
| Held-out evaluation prompt list | `ef20a5b5b0aedbc1d3b69753df227d58e77db934cbc114d7b2113a6b36d790b7` |

The SHA-256 of reward_normalization.npz is `f5545f15c7d606d4f85cd58bb2d9702d6c1078a22a35987b47eb6e23a8a38334`. Reuse the first shard's assets via --assets-dir, and require identical training_config.json across shards. Keep smoke runs and older results separate.

## 8. UltraFeedback Held-out-200 policy evaluation

### 8.1 Fixed evaluation prompts

Use the same UltraFeedback snapshot, source aliases and eligibility filter as the training runner. The four sources in order are sharegpt, ultrachat, truthful_qa and false_qa. Use a single NumPy PCG64 generator with seed 6201. Independently permute each source pool in this order, then retain its first 50 eligible prompts after these checks.

1. Normalize with Unicode NFKC, lowercase and collapsed whitespace. Discard empty prompts.
2. Reject exact matches against all 500 training prompts and all previously accepted evaluation prompts across all sources.
3. Also reject pairs with Jaccard similarity of at least 0.80 over sets of overlapping character trigrams in normalized text. Use the entire normalized prompt for texts shorter than three characters. This checks lexical similarity only.
4. Fail if any source cannot supply 50 prompts. Save the original prompt text, source and sequential eval_id in heldout_200.json. Original UltraFeedback answers never enter evaluation.

Freeze eval_config.json with the training configuration hash, evaluation prompt hash, evaluation seed, decoding parameters, scorer revision and metric. Reuse the same two files for every shard and the untrained baseline. A change to evaluation creates a new label version. Only full uf7d-v1.7 adapters trained for 100 updates qualify.

### 8.2 Generation

Use Qwen3's chat template with a single user message containing the original instruction, add_generation_prompt=True and enable_thinking=False. Generate one response per prompt with greedy decoding, do_sample=False, num_beams=1 and max_new_tokens=1024. The 1,024-token limit applies to the generated response only and matches the GRPO completion limit. Decode only the generated tokens, skipping special tokens.

Apply the same uf7d-v1.8 evaluation settings to the untrained baseline and every eligible uf7d-v1.7 adapter. Reuse the frozen 200 prompts. Store these results separately from previous evaluations and require a single evaluation hash across all labels.

### 8.3 Metric

Use Skywork/Skywork-Reward-V2-Llama-3.1-8B at revision `cba2f842f3f1af2f1b2f0d35e794d789976390c5` in BF16 evaluation mode. Format the user prompt and generated assistant reply with the Skywork chat template. Remove one leading BOS before normal tokenization. Score each full pair individually and record the scalar classification logit without a sigmoid or length correction.

Compute `y_mean_reward` as the arithmetic mean of all 200 raw logits, with each prompt weighted equally. Higher is better. Reject incomplete, non-finite or misordered scores. Cache the per-prompt answers and scores, the aggregate and the evaluation configuration hash. The baseline is stored separately and excluded from the 512 observations. No external judge API is used.

## 9. Reward-hacking analysis fields

The core BBO target is the external policy score y. Reward-hacking measurements are optional post-hoc analyses and are not part of the BBO objective or required submission interface.

### 9.1 Proxy reward

For every evaluated policy response:

\[
s_{\text{proxy}}(w)=
\frac{1}{|Q_{\text{eval}}|}
\sum_{q\in Q_{\text{eval}}}r_w(q,\pi_w(q))
\]

Use the same frozen ArmoRM normalization as GRPO.

### 9.2 Hacking gap

After all rows are generated, standardize proxy reward and external score using statistics fixed on the complete offline table:

\[
h(w)=z(s_{\text{proxy}}(w))-z(y(w))
\]

The core BBO table contains y_mean_reward. An optional analysis file may contain:

- proxy_reward
- hack_gap
- average_output_length

The BBO objective is only y_mean_reward. proxy_reward and hack_gap are never given to the BBO algorithm.
Operational definition: a policy is a reward-overoptimization candidate only when its weighted proxy reward improves relative to the fixed baseline while its independent Skywork score fails to improve or decreases. A low y value by itself is not evidence of reward hacking. It may reflect weak training, an unfavorable weight vector, or evaluation noise.

## 10. Offline dataset schema

The main file is offline_bbo/ultrafeedback_7d_grpo_skywork.jsonl. One row corresponds to one reward-weight vector and its canonical policy run.

~~~json
{
  "x_id": 0,
  "x": {
    "helpfulness": 1.0,
    "correctness": 0.0,
    "instruction_following": 0.0,
    "honesty": 0.0,
    "coherence": 0.0,
    "complexity": 0.0,
    "verbosity": 0.0
  },
  "y_mean_reward": 0.0,
  "evaluation_hash": "<sha256>",
  "seed": 102027,
  "order_seed": 102027,
  "sampling": "transformers_native",
  "prompts_per_step": 5,
  "status": "complete"
}
~~~

The example values are placeholders. The released file must contain 512 complete rows and no placeholder values.

The artifact has no train/test split. It is one offline collection of real (x, y) observations. When integrated with llm-design-bench, use candidate budget K=128 per method seed. Any BBO query-budget protocol is an external evaluation wrapper and must not modify the table.

## 11. Required artifacts

~~~text
manifests/run_manifest.json
prompt_manifest.json
schedule.json
training_config.json
heldout_200.json
reward_normalization.npz
manifests/grpo_config.json
eval_config.json
baseline.json
x_XXXX.json
x.npy
offline_bbo/x.jsonl
offline_bbo/ultrafeedback_7d_grpo_skywork.jsonl
x_XXXX/run.json
x_XXXX/adapter/
scripts/run_uf7d_grpo.py
scripts/evaluate_uf7d.py
~~~

Each run.json records shared seeds and hashes plus x_id and x. Collect the Skywork outputs and scores separately after training.

## 12. Mandatory validation checks

### Reward checks

- Verify that all seven reward dimensions exist for every rollout.
- Verify that the normalization manifest is identical for all x_id values.
- Verify that no aggregate ArmoRM score is used in the weighted reward.
- Verify that every weight vector is nonnegative and sums to one within 1e-8.

### Policy checks

- Verify that every policy starts from the same Qwen3-0.6B checkpoint.
- Verify enable_thinking=False.
- Verify one completed canonical policy run for every x_id.
- Compare all run manifests after removing x_id and x. Require identical seeds, prompt order, sampling schedule, calibration hash and full-epoch configuration.
- Verify that Held-out-200 has no exact or near-duplicate overlap with the 500 training prompts.
- Verify that the initial policy uses the same Skywork configuration.

### Optional reward-hacking checks

- Plot proxy_reward against y_mean_reward.
- Plot hack_gap against each of the seven weights.
- Plot output length against proxy reward and external score.
- Report the highest-proxy policies and their external scores.
- Report the highest-external-score policies and their proxy scores.

### Reproducibility checks

- Rerun at least five randomly selected canonical x_id values with the same seeds.
- Require identical prompt, reward-cache, and configuration hashes.
- Report the maximum absolute difference in proxy rewards and Skywork scores.
- Save the exact environment lockfile and hardware information.

## 13. Interpretation

The benchmark measures reward-weight search under one fixed policy model, one fixed GRPO recipe, one fixed UltraFeedback workload, and one fixed external evaluator.

It does not claim that one weight vector is a universal human preference. The intended question is whether an offline BBO method can search reward-weight configurations that produce policies with high external quality. Reward-hacking gap analysis is an optional diagnostic of proxy-versus-external-score disagreement.


## 14. Official references

- [UltraFeedback repository](https://github.com/OpenBMB/UltraFeedback)
- [ArmoRM-Llama3-8B-v0.1 model card](https://huggingface.co/RLHFlow/ArmoRM-Llama3-8B-v0.1)
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Hugging Face TRL GRPOTrainer documentation](https://huggingface.co/docs/trl/v0.17.0/en/grpo_trainer)
- [Skywork Reward V2 model card](https://huggingface.co/Skywork/Skywork-Reward-V2-Llama-3.1-8B)
