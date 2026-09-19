"""Small, completely synthetic, checksummed memory release fixtures."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

RELEASE_NAME = "memory-retrieval-data-v1-20260915"
AGENTS = ("deepseek", "sol")
MEMORY_IDS = tuple(f"memory-{index:02d}" for index in range(50))


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False) + "\n").encode("utf-8")


def jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return b"".join(json_bytes(row) for row in rows)


def read_rows(files: dict[str, bytes], path: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in files[path].splitlines()]


def refresh_collection_counts(files: dict[str, bytes], agent: str) -> None:
    """Keep declared counts coherent after intentionally changing fixture rows."""
    prefix = f"datasets/{agent}/"
    collection = json.loads(files[prefix + "collection.json"])
    evaluations = read_rows(files, prefix + "evaluations.jsonl")
    contexts = read_rows(files, prefix + "contexts.jsonl")
    collection["inventory"].update(
        contexts=len(contexts),
        parent_trajectories=len({p for c in contexts for p in c["parent_episode_ids"]})
        + len(collection["excluded_parent_ids_without_branch_context"]),
        evaluations=len(evaluations),
        original_evaluations=sum(
            row["collection_phase"] == "original" for row in evaluations
        ),
        extension_evaluations=sum(
            row["collection_phase"] == "reranker_extension" for row in evaluations
        ),
        scheduled_missing=len(read_rows(files, prefix + "missing_evaluations.jsonl")),
    )
    collection["evaluations_by_subset_size"] = {
        str(size): sum(len(row["selected_memory_ids"]) == size for row in evaluations)
        for size in range(3)
    }
    files[prefix + "collection.json"] = json_bytes(collection)


def memory_release_files(
    *, task_count: int = 8, sol_missing: bool = False
) -> dict[str, bytes]:
    """Return relative archive members without SHA256SUMS.

    Each agent/task has one parent at rollout 0, seed 3000, all ten canonical
    original actions, an original rank-nine singleton and an extension rank-ten
    singleton. Only train/task-0 overlaps the memory source roster. With
    sol_missing, Sol's task-1 rank-one observation is a scheduled missing row.
    """
    if task_count < 2:
        raise ValueError("the synthetic fixture requires at least two tasks")
    tasks = [f"train/task-{index}" for index in range(task_count)]
    files = {
        "README.md": b"Synthetic fixture; no real task answers.\n",
        "DATA_DICTIONARY.md": b"Synthetic memory release fixture.\n",
        "inventory.csv": b"dataset,tasks\n",
        "provenance.json": json_bytes({}),
        "validation.json": json_bytes({}),
        "example.py": b"raise RuntimeError('archive code must never execute')\n",
        "reward.py": b"raise RuntimeError('archive code must never execute')\n",
        "verify.py": b"raise RuntimeError('archive code must never execute')\n",
        "shared/tasks.jsonl": b"PRIVILEGED_ANSWER_KEYS_NOT_JSON\n",
        "shared/memory_source_trajectories.jsonl": b"PRIVILEGED_FUTURE_TRAJECTORIES_NOT_JSON\n",
        "shared/memories.jsonl": jsonl_bytes(
            [
                {
                    "memory_id": memory,
                    "text": f"Memory text {index}",
                    "title": f"Title {index}",
                    "source_task_id": tasks[0] if index == 0 else "train/source-only",
                    "source_episode_id": f"source-parent-{index}",
                    "source_step_range": [2, 3],
                    "format": "title_paragraph_v3",
                }
                for index, memory in enumerate(MEMORY_IDS)
            ]
        ),
    }
    for agent in AGENTS:
        prefix = f"datasets/{agent}/"
        contexts = []
        evaluations = []
        missing = []
        for index, task in enumerate(tasks):
            context = f"{agent}:context-{index}"
            parent = f"{agent}-parent-{index}"
            contexts.append(
                {
                    "context_id": context,
                    "task_id": task,
                    "context_text": f"Question {index}? Visible context.",
                    "decision_idx": 1,
                    "candidate_memory_ids": list(MEMORY_IDS),
                    "parent_episode_ids": [parent],
                    "pool_policy": "contriever_top50",
                }
            )
            actions = [
                [],
                *[[memory] for memory in MEMORY_IDS[:8]],
                list(MEMORY_IDS[:2]),
                [MEMORY_IDS[8]],
                [MEMORY_IDS[9]],
            ]
            for action_index, action in enumerate(actions):
                reward = 0.25 if action_index == 0 else (action_index % 5) / 4
                row = {
                    "evaluation_id": f"{agent}:evaluation-{index}-{action_index}",
                    "context_id": context,
                    "task_id": task,
                    "parent_episode_id": parent,
                    "selected_memory_ids": action,
                    "reward": reward,
                    "reward_type": "answer_f1",
                    "answer_em": float(reward == 1),
                    "prediction": "PRIVILEGED_PREDICTION",
                    "rollout_index": 0,
                    "seed": 3000,
                    "baseline_evaluation_id": f"{agent}:evaluation-{index}-0",
                    "reward_minus_paired_empty": reward - 0.25,
                    "collection_phase": "reranker_extension"
                    if action_index == 11
                    else "original",
                    "status": "completed",
                    "source_inclusion_probability": 1.0,
                    "original_plan_inclusion_probability": 1.0,
                    "combined_plan_inclusion_probability": 1.0,
                }
                if sol_missing and agent == "sol" and index == 1 and action_index == 1:
                    missing.append(
                        {
                            key: row[key]
                            for key in (
                                "task_id",
                                "context_id",
                                "parent_episode_id",
                                "selected_memory_ids",
                                "seed",
                                "rollout_index",
                            )
                        }
                        | {
                            "collection_phase": "schedule",
                            "reason": "Scheduled without a completed observation.",
                        }
                    )
                else:
                    evaluations.append(row)
        files[prefix + "contexts.jsonl"] = jsonl_bytes(contexts)
        files[prefix + "evaluations.jsonl"] = jsonl_bytes(evaluations)
        files[prefix + "missing_evaluations.jsonl"] = jsonl_bytes(missing)
        files[prefix + "extension_selections.jsonl"] = (
            b"PRIVILEGED_RERANKER_LABELS_NOT_JSON\n"
        )
        files[prefix + "trajectories.jsonl"] = (
            b"PRIVILEGED_FUTURE_TRAJECTORIES_NOT_JSON\n"
        )
        files[prefix + "parents.jsonl"] = b"PRIVILEGED_PARENT_TRAJECTORIES_NOT_JSON\n"
        files[prefix + "splits.json"] = json_bytes(
            {
                "task_ids": tasks,
                "memory_source_task_overlap": [tasks[0]],
                "benchmark_train_validation_test_split": None,
            }
        )
        files[prefix + "collection.json"] = json_bytes(
            {
                "agents": [
                    {
                        "agent_config": "deepseek_v4pro"
                        if agent == "deepseek"
                        else "openai_sol_chatgpt"
                    }
                ],
                "branch_decision_idx": 1,
                "read_cap": 1,
                "max_memory_subset_size_observed": 2,
                "pool_policy": "contriever_top50",
                "excluded_parent_ids_without_branch_context": [],
                "inventory": {
                    "dataset": f"hotpotqa-{agent}",
                    "tasks": task_count,
                    "memory_pool_size": 50,
                    "shared_memory_store_size": 50,
                },
            }
        )
        refresh_collection_counts(files, agent)
    return files


def write_memory_release(
    tmp_path: Path,
    *,
    files: dict[str, bytes] | None = None,
    task_count: int = 8,
    sol_missing: bool = False,
    name: str = "memory.zip",
) -> Path:
    """Write a tiny archive with a fresh checksum manifest over every member."""
    if files is None:
        files = memory_release_files(task_count=task_count, sol_missing=sol_missing)
    path = tmp_path / name
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for member, content in files.items():
            archive.writestr(f"{RELEASE_NAME}/{member}", content)
        manifest = "".join(
            f"{hashlib.sha256(content).hexdigest()}  {member}\n"
            for member, content in sorted(files.items())
        )
        archive.writestr(f"{RELEASE_NAME}/SHA256SUMS", manifest.encode("utf-8"))
    return path
