# LoRAHub evaluator and offline dataset

Both stages run on the evaluator side. Neither calls an optimizer or uses a
separate test split.

For offline optimization on Date and Color, see the
[benchmark workflow](../../docs/LORAHUB.md).

## Preflight

Use Python 3.11 with PyTorch 2.6.0 and a compatible CUDA runtime. From the
repository root, create an isolated environment, then run

```bash
python -m pip install -r experiments/lorahub/requirements.txt pytest
python -m pytest -q experiments/lorahub
python -m experiments.lorahub.assets --bbh results/bbh
python -m experiments.lorahub.gate --bbh results/bbh --out results/gate0 --require-h100
```

Use a new output directory per run. For jobs MCP, push the commit, then run

```bash
python -m experiments.lorahub.assets --bbh results/jobs/lorahub-bbh
python -m experiments.lorahub.jobs --root results/jobs
```

To generate an A100 request, add `--gpu-type a100`. H100 requests keep an
explicit runtime GPU check, while A100 requests use the same evaluator without
that H100-only guard.

Check that jobs MCP `list_data` can access storage. Pass each entry of
`results/jobs/upload_to_data.json` to `upload_to_data` on this machine,
waiting for each unpack to finish before uploading the next part. Skip
already verified parts. The eight directories are each under 500 MB.
Keeping them in /data avoids accumulating pending job uploads.
After all parts are present, pass `results/jobs/submit_job.json` to
`submit_job`. The job fetches the pinned base and DialogSum and verifies the
ordered adapter files before loading. Use `--reuse` to verify the staged
files and refresh the job after a new push. The generated job includes
benchmark questions and absolute paths. Keep it under the ignored results directory.
The service caches the Python dependencies and model revisions. The named
environment is recreated inside each container.

The ordered pool comes from [LoRAHub](https://github.com/sail-sg/lorahub/blob/df73afe5f38d9ff0fd1cd43774be51c79c581cc3/lorahub/constant.py).
Name checks cannot rule out training overlap. [BBH](https://github.com/suzgunmirac/BIG-Bench-Hard)
uses stratified sampling by option count with largest remainders.
[DialogSum](https://huggingface.co/datasets/knkarthick/dialogsum) validation and
test dialogues are deduplicated. Only test IDs ending in _1 are reserved.
Source checksums and revisions are pinned. The formal dataset uses all 250
examples from each BBH task and all 500 rows from DialogSum validation.
There is no Val/Test split in this run. splits.json records every source
row as val and an empty test list.

Both BBH tasks use the zero-shot prompts from
[LoRAHub v0.1](https://github.com/sail-sg/lorahub/releases/download/0.1/data_bbh.zip).
The task instruction precedes a blank line, then `Q:` introduces the original
question and options. The prompt ends with `A:`. We keep the eight-token
generation limit and exact-match scoring. Check `prompts` in each run's
`manifest.json` before comparing scores across runs.

At each projection PEFT applies 2 times the product of separately mixed B
and A factors, following [LoRAHub](https://github.com/sail-sg/lorahub/blob/df73afe5f38d9ff0fd1cd43774be51c79c581cc3/lorahub/algorithm.py).
The checks require identical generated tokens and compare logits at every
generated step. The first expert is the direct PEFT reference. Indices
0, 65 and 130 are fixed controls and lie outside boxes with radius below 1.

The same 50 scrambled Sobol points are rescaled to each radius. The proposed
rule rejects a radius if any task has a constant bottom 20, no higher score,
or at least 90% malformed outputs. A malformed BBH answer fails to name a
valid option after normalization. For DialogSum this counts outputs with no
ASCII letters or digits. Among eligible radii maximize the smallest distinct
bottom-20 count across tasks, then the sum of score gaps from the 20th to
best point, then prefer smaller radii. If none pass, decision.json requests
a retest. Inspect distributions.json and queries.jsonl before building.
cost.json uses the 250 timed queries per task after warmup and excludes controls.

## Uniform dataset

After the full-data preflight passes, freeze the design locally with
the pinned NumPy version. Use the printed hash in the remote command.

```bash
python -c "from experiments.lorahub.build_dataset import Path, freeze; print(freeze(Path('results/uniform42')))"
bash experiments/lorahub/run_h100.sh build --workers 4 --gate /workspace/gate0 \
  --adapter-root "$ADAPTER_ROOT" --out "$DATASET_DIR" --sha256 "$X_SHA256"
```

Use the same BBH files, pip dependencies, HF snapshots and adapter root as
the preflight. Provide its manifest.json, decision.json and splits.json in
/workspace/gate0. Use a dedicated persistent output directory for one job.
The driver creates the entire PCG64 seed-42 uniform design before scoring all
250/250/500 task examples.
It checks its hash and the preflight settings. Workers process disjoint
zero-based row ranges on separate H100s. Each line records one row and its
three Val-50 scores. For recovery rerun the same commit, command and worker
count after the previous job has stopped. A worker retries a failed row up
to three attempts and never substitutes another point.

Only complete.json indicates a successful build. X.npy and scores.npy use
identical row order. Score columns follow the tasks array in dataset_manifest.json.
Keep this directory on the evaluator side. No filtering or optimizer runs
are part of this stage.
