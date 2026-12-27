"""Pinned FLAN-T5, adapter, BBH and DialogSum inputs used by LoRAHub oracles."""

import hashlib
import json
from pathlib import Path

from llm_design_bench.tasks.lorahub import DIMENSION, LORAHUB_TASKS, QUESTIONS

ASSET_FILE = Path(__file__).with_name("lorahub_assets.json")
LOCK = json.loads(ASSET_FILE.read_bytes())
PART_SIZE = 25
_BASE_FILES = (
    "config.json",
    "generation_config.json",
    "special_tokens_map.json",
    "spiece.model",
    "tokenizer_config.json",
    "tokenizer.json",
)
_BASE_WEIGHTS = ("model.safetensors", "pytorch_model.bin")
_ADAPTER_FILES = ("adapter_model.bin", "adapter_config.json")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def snapshot(
    ref: str, *, required_files: tuple[str, ...], weight_files: tuple[str, ...] = ()
) -> Path:
    """Reuse a complete cached snapshot or fetch the needed files at its revision."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    repo, revision = ref.split("@")

    def complete(path: Path) -> bool:
        return all((path / name).is_file() for name in required_files) and (
            not weight_files or any((path / name).is_file() for name in weight_files)
        )

    try:
        path = Path(snapshot_download(repo, revision=revision, local_files_only=True))
    except LocalEntryNotFoundError:
        pass
    else:
        if complete(path):
            return path

    path = Path(
        snapshot_download(
            repo,
            revision=revision,
            allow_patterns=[*required_files, *weight_files[:1]],
        )
    )
    if not complete(path):
        raise FileNotFoundError(f"Incomplete Hugging Face snapshot for {ref}: {path}")
    return path


def base_model_path() -> Path:
    return snapshot(LOCK["base"], required_files=_BASE_FILES, weight_files=_BASE_WEIGHTS)


def adapter_paths(root: Path | None) -> list[Path]:
    """Check the ordered weight/config pairs before loading any adapter."""
    refs = LOCK["adapters"]
    if len(refs) != DIMENSION or len(set(refs)) != DIMENSION:
        raise ValueError("Expected 196 distinct LoRA adapters")
    paths = []
    checksum = hashlib.sha256()
    for i, ref in enumerate(refs):
        if root is None:
            path = snapshot(ref, required_files=_ADAPTER_FILES)
        else:
            path = root / f"lorahub-part-{i // PART_SIZE:02d}" / f"{i:03d}"
        for name in _ADAPTER_FILES:
            checksum.update(digest(path / name).encode())
        paths.append(path)
    if checksum.hexdigest() != LOCK["adapter_files_sha256"]:
        raise ValueError("Unexpected adapter contents or order")
    return paths


def bbh_examples(root: Path, name: str) -> list[tuple[str, str]]:
    task = LORAHUB_TASKS[name].bbh_name
    path = root / f"{task}.json"
    if digest(path) != LOCK["sha256"][path.name]:
        raise ValueError(f"Source checksum mismatch: {path.name}")
    rows = json.loads(path.read_bytes())["examples"]
    if len(rows) != QUESTIONS or len({row["input"] for row in rows}) != QUESTIONS:
        raise ValueError(f"Unexpected BBH data for {task}")
    return [(row["input"], row["target"]) for row in rows]
