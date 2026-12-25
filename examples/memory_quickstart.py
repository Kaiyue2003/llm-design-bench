"""Run the shared task API on invented logs from a source checkout.

Use a fresh output directory. This exercises replay and resume without external
data, model training, or an API key. The scores have no scientific meaning.
"""

import argparse
import json
from pathlib import Path
import runpy

from llm_design_bench import make_task, run_task
from llm_design_bench.evaluation.memory_protocol import (
    MemorySplitConfig,
    prepare_memory_manifest,
    save_memory_manifest,
)
from llm_design_bench.tasks.memory_retrieval import load_memory_dataset


def main(output: Path) -> None:
    fixture = Path(__file__).resolve().parents[1] / "tests" / "memory_fixtures.py"
    write_release = runpy.run_path(str(fixture))["write_memory_release"]
    output.mkdir(parents=True, exist_ok=False)
    dataset = load_memory_dataset(write_release(output))
    # These proportions apply to this tiny fixture only.
    split = MemorySplitConfig(train_fraction=0.5, validation_fraction=0.25, split_seed=7)
    manifest = prepare_memory_manifest(dataset, split)
    save_memory_manifest(manifest, output / "manifest.json")

    task = make_task("memory", dataset=dataset, manifest=manifest, partition="validation")
    options = dict(
        methods=task.method_ids,
        seeds=(0, 1),
        results_dir=output / "runs",
        experiment_id="invented-memory-quickstart",
    )
    first = run_task(task, **options)
    resumed = run_task(task, **options, resume=True)
    if not all(row.reused for row in resumed) or (
        [row.report for row in resumed] != [row.report for row in first]
    ):
        raise RuntimeError("saved choices or replay results changed on resume")

    summary = {
        "invented_data": True,
        "scientific_result": False,
        "task_id": task.task_id,
        "methods": task.method_ids,
        "seeds": options["seeds"],
        "completed_runs": len(first),
        "verified_reused_runs": len(resumed),
    }
    message = json.dumps(summary, indent=2)
    (output / "demo.json").write_text(message + "\n", encoding="utf-8")
    print(message)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New demo directory")
    main(parser.parse_args().output)
