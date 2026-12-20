"""Prepare local MCP inputs. This command does not submit or reserve a GPU."""
import argparse
import subprocess
from pathlib import Path

from .assets import (BBH, COUNT, LOCK, adapter_dir, dump, splits, snapshot, stage_adapters,
                     verify_files)

DEST = "lorahub/" + LOCK["adapter_files_sha256"][:16]


def upload_specs(root):
    folders = sorted({str(adapter_dir(root.resolve(), i).parent) for i in range(COUNT)})
    return [dict(local_dir=folder, dest=DEST) for folder in folders]


def job_spec(root, commit, gpu_type="h100"):
    root = root.resolve()
    bbh = root / "lorahub-bbh"
    splits(bbh, snapshot(LOCK["dialogsum"], dataset=True))
    requirements = Path(__file__).with_name("requirements.txt").read_text().splitlines()
    if gpu_type not in {"a100", "h100"}:
        raise ValueError(f"Unsupported GPU type: {gpu_type}")
    guard = "REQUIRE_H100=1 " if gpu_type == "h100" else ""
    return dict(
        name=f"lorahub-gate0-{gpu_type}", repo="https://github.com/Kaiyue2003/llm-design-bench.git",
        ref=commit, gpus=1, gpu_type=gpu_type, cpus=8, mem="48G", time_limit="01:00:00",
        command=f"{guard}bash experiments/lorahub/run_h100.sh --adapter-root /data/{DEST}",
        hf_models=[LOCK["base"]], hf_datasets=[LOCK["dialogsum"]], pip=requirements,
        files={f"bbh/{task}.json": (bbh / f"{task}.json").read_bytes().decode() for task in BBH},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--gpu-type", choices=("h100", "a100"), default="h100")
    args = parser.parse_args()
    if args.reuse:
        audit = verify_files([adapter_dir(args.root, i) for i in range(COUNT)])
    else:
        audit = stage_adapters(args.root)
    dump(args.root / "audit.json", audit)
    dump(args.root / "upload_to_data.json", upload_specs(args.root))
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dump(args.root / "submit_job.json", job_spec(args.root, commit, args.gpu_type))
