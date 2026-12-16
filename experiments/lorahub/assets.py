"""Pinned public inputs for the evaluator. No benchmark samples live in git."""
import argparse
import csv
import hashlib
import json
import re
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download, snapshot_download

LOCK = json.loads(Path(__file__).with_name("assets.json").read_text())
BBH = ("date_understanding", "reasoning_about_colored_objects")
TASKS = (*BBH, "dialogsum")
SEED = 17
COUNT = 196
PART_SIZE = 25


def dump(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def check_pool(refs):
    names = [ref.split("@")[0] for ref in refs]
    if len(set(names)) != COUNT or len(names) != COUNT:
        raise ValueError("Expected 196 distinct LoRA IDs")
    normalized = [re.sub("[^a-z0-9]", "", name.lower()) for name in names]
    return {task: [name for name, key in zip(names, normalized)
                   if task.replace("_", "") in key] for task in TASKS}


def adapter_dir(root, index):
    return root / f"lorahub-part-{index // PART_SIZE:02d}" / f"{index:03d}"


def verify_files(paths):
    audit = []
    checksum = hashlib.sha256()
    for ref, path in zip(LOCK["adapters"], paths, strict=True):
        weights = digest(path / "adapter_model.bin")
        config = digest(path / "adapter_config.json")
        checksum.update((weights + config).encode())
        audit.append(dict(ref=ref, weights_sha256=weights, config_sha256=config))
    if checksum.hexdigest() != LOCK["adapter_files_sha256"]:
        raise ValueError("Unexpected adapter contents or order")
    return audit


def stage_adapters(root):
    paths = []
    for i, ref in enumerate(LOCK["adapters"]):
        source = snapshot(ref)
        dest = adapter_dir(root, i)
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("adapter_config.json", "adapter_model.bin"):
            shutil.copyfile(source / name, dest / name)
        paths.append(dest)
    return verify_files(paths)


def download_bbh(root):
    import requests

    root.mkdir(parents=True, exist_ok=True)
    for task in BBH:
        path = root / f"{task}.json"
        response = requests.get(LOCK["bbh_url"] + path.name, timeout=60)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != LOCK["sha256"][path.name]:
            raise ValueError(f"Unexpected source for {task}")
        path.write_bytes(response.content)


def snapshot(ref, *, dataset=False, offline=True):
    repo, revision = ref.split("@")
    kind = "dataset" if dataset else "model"
    if offline:
        return Path(snapshot_download(repo, repo_type=kind, revision=revision,
                                      local_files_only=True))
    if dataset:
        files = ["validation.csv", "test.csv"]
    elif ref == LOCK["base"]:
        files = ["model.safetensors", "spiece.model", "tokenizer.json", "config.json",
                 "generation_config.json", "tokenizer_config.json", "special_tokens_map.json"]
    else:
        files = ["adapter_config.json", "adapter_model.bin"]
    for filename in files:
        hf_hub_download(repo, filename, repo_type=kind, revision=revision)
    return snapshot(ref, dataset=dataset)


def stratify(rows, rng):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        choices = re.findall(r"^\([A-Z]\)", row["input"], flags=re.M)
        if len(choices) < 2 or row["target"] not in choices:
            raise ValueError(f"Invalid BBH options at {i}")
        groups[len(choices)].append(i)
    quotas = {k: len(v) * 50 / len(rows) for k, v in groups.items()}
    counts = {k: int(q) for k, q in quotas.items()}
    order = sorted(groups, key=lambda k: (counts[k] - quotas[k], k))
    for k in order[:50 - sum(counts.values())]:
        counts[k] += 1
    val = [int(i) for k in sorted(groups)
           for i in rng.permutation(groups[k])[:counts[k]]]
    test = sorted(set(range(len(rows))) - set(val))
    return val, test, counts


def splits(bbh, dialog):
    for name, expected in LOCK["sha256"].items():
        if digest((dialog if name.endswith(".csv") else bbh) / name) != expected:
            raise ValueError(f"Source checksum mismatch: {name}")
    rng = np.random.default_rng(SEED)
    ids, examples = {}, {}
    for task in BBH:
        rows = json.loads((bbh / f"{task}.json").read_bytes())["examples"]
        val, test, counts = stratify(rows, rng)
        if len(test) != 200 or len({r["input"] for r in rows}) != 250:
            raise ValueError(f"Unexpected BBH split for {task}")
        ids[task] = dict(val=val, test=test, val_by_option_count=counts)
        examples[task] = [(rows[i]["input"], rows[i]["target"]) for i in val]

    used = set()
    ids["dialogsum"] = {}
    for split, name, n in (("val", "validation.csv", 50), ("test", "test.csv", 200)):
        with (dialog / name).open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        picked = []
        for i in rng.permutation(len(rows)):
            row = rows[i]
            if split == "test" and not row["id"].endswith("_1"):
                continue
            key = " ".join(row["dialogue"].split())
            if key and key not in used:
                picked.append(row)
                used.add(key)
            if len(picked) == n:
                break
        keys = [r["id"] for r in picked]
        if len(set(keys)) != n:
            raise ValueError(f"Insufficient unique DialogSum {split} examples")
        ids["dialogsum"][split] = keys
        if split == "val":
            examples["dialogsum"] = [(r["dialogue"], r["summary"]) for r in picked]
    return ids, examples


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bbh", type=Path, required=True)
    parser.add_argument("--bbh-only", action="store_true")
    args = parser.parse_args()
    download_bbh(args.bbh)
    if not args.bbh_only:
        snapshot(LOCK["dialogsum"], dataset=True, offline=False)
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda r: snapshot(r, offline=False), [LOCK["base"], *LOCK["adapters"]]))
