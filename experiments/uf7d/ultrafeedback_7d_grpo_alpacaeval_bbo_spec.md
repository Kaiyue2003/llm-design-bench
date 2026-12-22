# UltraFeedback 7D GRPO Reward-Reweighting Offline BBO Benchmark

**Version:** v1.2
**Status:** Frozen task specification
**Task type:** Offline black-box optimization over reward weights

This task studies whether black-box optimization can search reward-weight configurations that produce policies with high external quality under a fixed GRPO post-training recipe.

The outer problem is offline BBO. The policy-training procedure used to generate each observed (x, y) pair is GRPO. After the table is built, BBO methods only receive the offline records and do not call the policy, reward model, or AlpacaEval.

## 1. Final task definition

The task maps a seven-dimensional reward-weight vector to the performance of a post-trained policy.

\[
x=w=(w_1,\ldots,w_7)\in\Delta^6
\]

\[
y(w)=\operatorname{LCWinRate}_{\text{AlpacaEval 2.0}}(\pi_w)
\]

Here, π_w is trained from the same initial policy with GRPO under the weighted reward defined by w.

The main offline table contains 512 real policy-training experiments. Each row contains one x and its corresponding y. No surrogate model is used to create the labels.

The core BBO task uses only x and y. The table may additionally store the weighted ArmoRM score and a reward-hacking gap for an optional post-hoc analysis. These fields are outside the BBO task scope.

Reference implementation is in `scripts/run_uf7d_grpo.py`. It constructs the
deterministic 512-point simplex, selects the fixed UltraFeedback manifest,
calibrates ArmoRM once, and runs one shard of GRPO per invocation. Use
`--x-start` and `--x-end` to partition the 512 points. The companion
`scripts/generate_alpacaeval_candidates.py` generates fixed Qwen3 outputs for
the released AlpacaEval 2.0 prompt manifest. The official AlpacaEval evaluator
then supplies the length-controlled win-rate y labels.

## 1.1 Frozen oracle

The benchmark uses one fixed oracle for every BBO algorithm. Define the oracle as the complete frozen pipeline:

\[
\mathcal O(x;\mathcal C)=y
\]

where the fixed configuration \(\mathcal C\) includes the policy checkpoint, GRPO implementation and hyperparameters, UltraFeedback prompt manifest, seven reward-head normalization file, seed derivation, decoding settings, AlpacaEval prompt manifest, evaluator configuration, and software environment.

All BBO algorithms use the same released `(x, y)` table. They do not retrain a policy, change the prompt workload, select new seeds, change the reward model, or call a different evaluator. Auxiliary fields such as `proxy_reward` and `hack_gap` are excluded from the BBO input interface.

The release must contain one `oracle_manifest_hash` covering every file that defines the frozen oracle configuration C. AlpacaEval judge outputs are cached during oracle construction. The BBO evaluation stage never calls a live evaluator. A change to any oracle component creates a new benchmark version and must be stored separately from earlier records.

## 1.2 BBO method seeds are separate from the oracle

The offline table is frozen before any BBO method is run. BBO methods use the same `x` and `y` table for every run. Their method seeds affect only optimizer-side randomness, such as random initialization, candidate sampling, mutation, acquisition optimization, and method-specific data-loader order.

For compatibility with `llm-design-bench`, use:

~~~text
pilot method seed: 0
formal method seeds: [38, 39, 40, 41, 42, 43, 44, 45]
~~~

The formal method seeds are paired across methods: every method is run once with seed 38, once with seed 39, and so on. They do not regenerate UltraFeedback prompts, retrain the policy oracle, change the AlpacaEval evaluator, or alter any `y` label. The frozen offline table is the only oracle interface exposed to the method. Report the per-seed result first, then the mean, sample standard deviation, and standard error across the eight formal seeds.

The policy-training and rollout seeds defined later in this document belong to oracle construction. They are frozen in the released table and are not controlled by the BBO method seed.

## 2. Fixed assets

| Component | Frozen choice |
|---|---|
| Policy model | Qwen/Qwen3-1.7B |
| Policy mode | enable_thinking=False for training and evaluation |
| Reward model | RLHFlow/ArmoRM-Llama3-8B-v0.1 |
| Policy-training method | GRPO |
| Policy-training prompts | 2,000 prompts from openbmb/UltraFeedback, 500 from each of sharegpt, ultrachat, truthful_qa, and false_qa |
| Policy-training sources | sharegpt, ultrachat, truthful_qa, false_qa |
| Excluded sources | evol_instruct, flan |
| Policy evaluation | AlpacaEval 2.0 |
| Main metric | Length-controlled win rate |
| Outer BBO variable | Seven reward weights on the probability simplex |
| Number of offline records | 512 |

The exact Hugging Face revisions, tokenizer files, AlpacaEval prompt manifest, package lockfile, and hardware/software versions must be written to manifests/run_manifest.json. Floating main or latest revisions are not allowed for a released dataset.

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

The calibration set is the four original UltraFeedback completions for every selected training prompt, giving 8,000 calibration responses. For each raw head h, compute:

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

The five remaining dimensions use their normalized head directly. Finally, standardize each of the seven resulting dimensions again on the same 8,000-response calibration set.

Save all statistics in reward_normalization.npz. The normalization file is fixed for every x and rollout. No per-x normalization is allowed.

## 4. Policy-training prompt workload

### 4.1 Source selection

Use the official openbmb/UltraFeedback dataset at a pinned revision. Select prompts from sharegpt, ultrachat, truthful_qa, and false_qa.

Select exactly 500 prompts from each source, for 2,000 prompts in total. The source quotas are fixed and source-balanced.
The UltraFeedback dataset revision, filtering script revision, source quotas, prompt ordering, and `prompt_selection_seed=42` are all part of the frozen oracle. Re-running prompt selection with the same dataset revision and script must produce the same 2,000 prompt IDs. A change to any of these items creates a new oracle version.

evol_instruct and flan are excluded to keep the training workload focused on the four balanced general instruction sources. The main reward contains no code-specific heads.

### 4.2 Prompt filtering

Apply one deterministic filtering script before source sampling. Remove a prompt if it contains an explicit programming request, code block, SQL request, debugging request, named programming-language request, or software implementation request.

Save the selected rows, original responses, and zero-based prompt IDs in prompt_manifest.json. The runner assigns IDs before shuffling, in source order (sharegpt, ultrachat, truthful_qa, false_qa) and sampled order within each source. Use the same manifest for every shard.

### 4.3 Prompt leakage checks

Before freezing the workload:

1. Normalize prompt text with Unicode NFKC, lowercase, and whitespace collapsing.
2. Remove exact normalized-text matches with AlpacaEval 2.0 prompts.
3. Verify that every final prompt has a unique normalized hash.
4. Save removed IDs and normalization hashes.

No AlpacaEval 2.0 prompt may appear in the GRPO training workload.

### 4.4 Prompt order

Generate one CPU torch.randperm(2000) with a private torch.Generator seeded with 102027. Apply this permutation once to the selected prompt IDs. Freeze the resulting order and all member seeds in schedule.json. Set shuffle_dataset=False in TRL. The trainer checks the actual prompt IDs, including all eight repeats, against the expected schedule before every rollout batch.

### 4.5 Meaning of the 2,000 prompts

The 2,000 prompts are the fixed GRPO policy-training workload for every x_id. Each x_id starts from the same initial policy and runs GRPO on this same prompt list. GRPO generates new responses online during training. The four original UltraFeedback completions are used only to compute the frozen reward-normalization statistics; they are not used as chosen/rejected policy-training examples.

Thus, the 2,000 prompts are training prompts for every policy experiment, not 2,000 separate benchmark tasks and not a train/test split.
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

The simplex has six independent degrees of freedom. All 512 policy runs use a shared randomization schedule. The construction workload is 512 × 2,000 × 8 = 8,192,000 rollout responses.

Save x.npy and offline_bbo/x.jsonl. Each row has a stable x_id from 0 through 511.

### 5.3 Weighted reward

For prompt q, response a, and weight vector w:

\[
r_w(q,a)=\sum_{j=0}^{6}w_jr_j(q,a)
\]

This weighted reward is the only external reward supplied to GRPO.

## 6. GRPO policy-training protocol

Each x_id is a separate policy-training experiment. Every experiment starts from the identical Qwen3-1.7B checkpoint and a newly initialized LoRA adapter.

### 6.1 Model and adapter

~~~text
model: Qwen/Qwen3-1.7B
enable_thinking: False
torch_dtype: bfloat16
adapter: LoRA
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
target_modules: [q_proj, k_proj, v_proj, o_proj]
~~~

The reference policy is the frozen initial Qwen3-1.7B checkpoint. Reset it for every x_id.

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
gradient_accumulation_steps: 32
shuffle_dataset: False
num_generations: 8
use_vllm: False
world_size: 1
optimizer: AdamW
~~~

The workload is traversed once. A prompt is not repeated through an additional epoch. Save the exact TRL version and serialized configuration in manifests/grpo_config.json.

### 6.5 Canonical policy run

Train one policy per x with 500 optimizer updates. TRL 0.17.0 generates 4 distinct prompts × 8 responses per update and splits the 32 responses into microbatches. Each x starts with the same frozen checkpoint and the same fresh LoRA initialization. Only the seven reward weights vary. The released table uses one seed schedule throughout. Any multi-seed sensitivity study is outside this protocol.

## 7. Shared training and sampling seeds

~~~text
protocol: uf7d-v1.2
prompt_selection_seed: 42
x_sampling_seed: 43
seed: 102027
order_seed: 102027
rollout_seed: 2027
evaluation_seed: 6201
~~~

The training and order seeds match the former x0 initialization and sampler seed. No seed depends on x_id, weights, shard boundaries, job ID, or BBO method seed. Keep the earlier x0 adapter as a historical comparison. It used a different rollout sampler and must be regenerated for v1.2.

### 7.1 Training

Reset Python, NumPy, PyTorch CPU and CUDA RNGs to 102027 before loading the policy and before LoRA initialization. Set GRPOConfig.seed and data_seed to 102027. Before each training microbatch forward pass reset PyTorch to 102027 + zero-based microstep so that variable sequence lengths cannot shift later dropout streams.

### 7.2 Rollout

For each zero-based optimizer step, use its four scheduled prompt IDs. For each prompt use member indices 0 through 7.

~~~python
def response_seed(step, prompt_id, member):
    seq = np.random.SeedSequence([2027, 21, step, prompt_id, member])
    return int(seq.generate_state(1, dtype=np.uint32)[0])
~~~

For each member, generate 1,024 float32 uniforms using NumPy Generator(PCG64(response_seed)). At each token position use that member's uniform for inverse-CDF sampling in token ID order after the standard Transformers temperature, top-k and top-p processors. Keep all 32 responses batched. Isolate PyTorch generation in fork_rng with seed 2027 + step. The same prompt, member and token position use identical random draws across x even if other responses stop early. Generated text may diverge as each policy learns.

### 7.3 Reproducibility

Use PyTorch 2.6.0, TRL 0.17.0, Transformers 4.51.3, PEFT 0.15.2, Accelerate 1.6.0 and datasets 3.5.0. Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA initialization, disable cuDNN benchmarking and enable deterministic algorithms with warn_only=True. Archive warnings and record GPU, CUDA and attention kernels. Fixed seeds do not guarantee bitwise identity across hardware or library versions.

The 2,000-row schedule SHA-256 is bd617414230fa16c8f08ca39eccaf1a940530d05dae4d8b40f8c335eac00d96c. Compute hashes of the prompt list and ordered plan with the runner's digest function. Store the normalization file SHA-256 separately. Reuse the first shard's assets via --assets-dir, and require identical training_config.json across shards. Keep smoke runs and older results separate.

## 8. AlpacaEval 2.0 policy evaluation

### 8.1 Evaluation set

Use the official AlpacaEval 2.0 prompt manifest at a pinned revision. Save
`manifests/alpacaeval2_prompt_manifest.json`. No AlpacaEval prompt may appear
in the GRPO training workload.

The prompt set is never used in GRPO training. Check exact normalized-text overlap before evaluation.

### 8.2 Generation configuration

All final policies use:

~~~text
enable_thinking: False
do_sample: False
num_beams: 1
max_new_tokens: 1024
temperature: not used
top_p: not used
top_k: not used
~~~

Greedy decoding removes sampling variance from y. Evaluate the initial untrained Qwen3 checkpoint with the same configuration.

### 8.3 Metric

Use the official AlpacaEval 2.0 weighted evaluator
`weighted_alpaca_eval_gpt4_turbo` and the official `gpt4_turbo` reference
configuration. Pin the AlpacaEval package, evaluator configuration, reference
model identifier, and API/model revision in
`manifests/alpacaeval_config.json`.

\[
y(w)=\operatorname{LCWinRate}(\pi_{w,\text{canonical}})
\]

Store the canonical raw win rate, canonical length-controlled win rate, average
output length, and evaluator failure count.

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

The core BBO table contains y_lc_winrate. An optional analysis file may contain:

- proxy_reward
- hack_gap
- average_output_length

The BBO objective is only y_lc_winrate. proxy_reward and hack_gap are never given to the BBO algorithm.
Operational definition: a policy is a reward-overoptimization candidate only when its weighted proxy reward improves relative to the fixed baseline while its independent AlpacaEval 2.0 score fails to improve or decreases. A low y value by itself is not evidence of reward hacking. It may reflect weak training, an unfavorable weight vector, or evaluation noise.

## 10. Offline dataset schema

The main file is offline_bbo/ultrafeedback_7d_grpo_alpacaeval.jsonl. One row corresponds to one reward-weight vector and its canonical policy run.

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
  "y_lc_winrate": 0.0,
  "seed": 102027,
  "order_seed": 102027,
  "rollout_seed": 2027,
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
manifests/alpacaeval2_prompt_manifest.json
reward_normalization.npz
manifests/grpo_config.json
manifests/alpacaeval_config.json
x.npy
offline_bbo/x.jsonl
offline_bbo/ultrafeedback_7d_grpo_alpacaeval.jsonl
x_XXXX/run.json
x_XXXX/adapter/
scripts/run_uf7d_grpo.py
scripts/generate_alpacaeval_candidates.py
~~~

Each run.json records shared seeds and hashes plus x_id and x. Collect the AlpacaEval outputs and scores separately after training.

## 12. Mandatory validation checks

### Reward checks

- Verify that all seven reward dimensions exist for every rollout.
- Verify that the normalization manifest is identical for all x_id values.
- Verify that no aggregate ArmoRM score is used in the weighted reward.
- Verify that every weight vector is nonnegative and sums to one within 1e-8.

### Policy checks

- Verify that every policy starts from the same Qwen3-1.7B checkpoint.
- Verify enable_thinking=False.
- Verify one completed canonical policy run for every x_id.
- Compare all run manifests after removing x_id and x. Require identical seeds, prompt order, sampling schedule, calibration hash and full-epoch configuration.
- Verify no exact normalized prompt overlap with AlpacaEval 2.0.
- Verify that the initial policy uses the same AlpacaEval 2.0 configuration.

### Reward-hacking checks

- Plot proxy_reward against y_lc_winrate.
- Plot hack_gap against each of the seven weights.
- Plot output length against proxy reward and external score.
- Report the highest-proxy policies and their external scores.
- Report the highest-external-score policies and their proxy scores.

### Reproducibility checks

- Rerun at least five randomly selected canonical x_id values with the same seeds.
- Require identical prompt, reward-cache, and configuration hashes.
- Report the maximum absolute difference in proxy rewards and AlpacaEval 2.0 scores.
- Save the exact environment lockfile and hardware information.

## 13. Interpretation

The benchmark measures reward-weight search under one fixed policy model, one fixed GRPO recipe, one fixed UltraFeedback workload, and one fixed external evaluator.

It does not claim that one weight vector is a universal human preference. The intended question is whether an offline BBO method can search reward-weight configurations that produce policies with high external quality. Reward-hacking gap analysis is an optional diagnostic of proxy-versus-external-score disagreement.


## 14. Official references

- [UltraFeedback repository](https://github.com/OpenBMB/UltraFeedback)
- [ArmoRM-Llama3-8B-v0.1 model card](https://huggingface.co/RLHFlow/ArmoRM-Llama3-8B-v0.1)
- [Qwen3-1.7B model card](https://huggingface.co/Qwen/Qwen3-1.7B)
- [Hugging Face TRL GRPOTrainer documentation](https://huggingface.co/docs/trl/v0.17.0/en/grpo_trainer)
- [AlpacaEval 2.0 repository](https://github.com/tatsu-lab/alpaca_eval)
