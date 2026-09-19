"""Memory adapter integrity, linkage, and selector isolation tests."""

from __future__ import annotations

import hashlib
import json
from dataclasses import FrozenInstanceError, asdict
from zipfile import ZIP_DEFLATED, ZipFile

import pytest
from memory_fixtures import (
    MEMORY_IDS,
    RELEASE_NAME,
    json_bytes,
    jsonl_bytes,
    memory_release_files,
    read_rows,
    refresh_collection_counts,
    write_memory_release,
)

from llm_design_bench.tasks.memory_retrieval import load_memory_dataset


def test_complete_release_preserves_raw_rows_order_and_native_rewards(tmp_path):
    path = write_memory_release(tmp_path)
    dataset = load_memory_dataset(
        path, expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
    )
    assert dataset.release_name == RELEASE_NAME
    assert len(dataset.memories) == 50
    assert set(dataset.corpora) == {"deepseek", "sol"}
    assert len(dataset.file_sha256) == 27
    assert len(dataset.dataset_id) == 64
    assert dataset.source_task_ids == ("train/source-only", "train/task-0")
    for corpus in dataset.corpora.values():
        assert len(corpus.contexts) == 8
        assert len(corpus.evaluations) == 96
        assert corpus.source_overlap_task_ids == ("train/task-0",)
        assert (
            corpus.contexts[f"{corpus.agent}:context-0"].candidate_memory_ids
            == MEMORY_IDS
        )
        assert corpus.evaluations[9].selected_memory_ids == MEMORY_IDS[:2]
        assert corpus.evaluations[10].selected_memory_ids == (MEMORY_IDS[8],)
        assert corpus.evaluations[11].collection_phase == "reranker_extension"
        assert {row.reward for row in corpus.evaluations} == {0, 0.25, 0.5, 0.75, 1}
        assert (
            corpus.evaluations[0].baseline_evaluation_id
            == corpus.evaluations[0].evaluation_id
        )
        assert not corpus.missing_evaluations


def test_scheduled_missing_is_explicit_and_has_no_imputed_reward(tmp_path):
    dataset = load_memory_dataset(write_memory_release(tmp_path, sol_missing=True))
    corpus = dataset.corpora["sol"]
    assert len(corpus.evaluations) == 95
    assert len(corpus.missing_evaluations) == 1
    missing = corpus.missing_evaluations[0]
    assert missing.collection_phase == "schedule"
    assert missing.selected_memory_ids == (MEMORY_IDS[0],)
    assert not hasattr(missing, "reward")
    assert all(row.evaluation_id != "sol:evaluation-1-1" for row in corpus.evaluations)


def test_query_allowlist_and_immutability_ignore_privileged_raw_fields(tmp_path):
    files = memory_release_files()
    for path in (
        "shared/memories.jsonl",
        "datasets/deepseek/contexts.jsonl",
        "datasets/deepseek/evaluations.jsonl",
    ):
        rows = read_rows(files, path)
        for row in rows:
            row.update(
                {
                    "answer": "SECRET_GOLD",
                    "future_trajectory": "SECRET_FUTURE",
                    "reranker_score": 999.0,
                    "metadata": {"secret": "SECRET_METADATA"},
                }
            )
        files[path] = jsonl_bytes(rows)
    dataset = load_memory_dataset(write_memory_release(tmp_path, files=files))
    query = dataset.query("deepseek", "deepseek:context-0")
    public = asdict(query)
    assert set(public) == {
        "agent",
        "context_id",
        "task_id",
        "context_text",
        "candidates",
    }
    assert set(public["candidates"][0]) == {"memory_id", "text", "title"}
    assert "SECRET" not in json.dumps(public)
    assert "PRIVILEGED" not in json.dumps(public)
    assert not hasattr(dataset.corpora["deepseek"].evaluations[0], "metadata")
    with pytest.raises(TypeError):
        dataset.memories["new"] = dataset.memories[MEMORY_IDS[0]]
    with pytest.raises(TypeError):
        dataset.corpora["deepseek"].contexts["new"] = next(
            iter(dataset.corpora["deepseek"].contexts.values())
        )
    with pytest.raises(FrozenInstanceError):
        query.context_text = "modified"
    with pytest.raises(FrozenInstanceError):
        query.candidates[0].text = "modified"


@pytest.mark.parametrize(
    "file,field,value,match",
    [
        ("contexts", "context_id", "sol:wrong-agent", "agent prefix"),
        ("contexts", "task_id", "train/unknown", "task roster"),
        ("contexts", "decision_idx", True, "integer"),
        ("contexts", "decision_idx", 0, "decision_idx"),
        ("contexts", "context_text", None, "string"),
        ("contexts", "candidate_memory_ids", list(MEMORY_IDS[:49]), "exactly 50"),
        ("contexts", "candidate_memory_ids", [MEMORY_IDS[0]] * 50, "duplicate IDs"),
        (
            "contexts",
            "candidate_memory_ids",
            [*MEMORY_IDS[:49], "unknown"],
            "unknown candidate",
        ),
        ("contexts", "parent_episode_ids", [], "must not be empty"),
        ("evaluations", "evaluation_id", "sol:wrong-agent", "agent prefix"),
        ("evaluations", "context_id", "deepseek:unknown", "unknown context"),
        ("evaluations", "task_id", "train/task-1", "task/parent"),
        ("evaluations", "parent_episode_id", "deepseek-parent-1", "task/parent"),
        ("evaluations", "seed", True, "integer"),
        ("evaluations", "rollout_index", 0.0, "integer"),
        ("evaluations", "reward", True, "finite number"),
        ("evaluations", "reward", -0.1, "finite number"),
        ("evaluations", "reward", 1.1, "finite number"),
        ("evaluations", "reward", float("nan"), "non-finite"),
        ("evaluations", "answer_em", 0.5, "answer_em"),
        ("evaluations", "answer_em", False, "finite number"),
        ("evaluations", "reward_type", "relevance", "reward_type"),
        ("evaluations", "selected_memory_ids", ["unknown"], "outside"),
        ("evaluations", "selected_memory_ids", [*MEMORY_IDS[:3]], "outside"),
        (
            "evaluations",
            "selected_memory_ids",
            [MEMORY_IDS[1], MEMORY_IDS[0]],
            "ordered first two",
        ),
        ("evaluations", "collection_phase", "schedule", "collection_phase"),
        ("evaluations", "collection_phase", "reranker_extension", "exactly one"),
        ("evaluations", "status", "failed", "status"),
        (
            "evaluations",
            "baseline_evaluation_id",
            "deepseek:unknown",
            "unknown baseline",
        ),
        (
            "evaluations",
            "baseline_evaluation_id",
            "deepseek:evaluation-1-0",
            "same-parent",
        ),
        ("evaluations", "reward_minus_paired_empty", 0.1, "incorrect reward_minus"),
    ],
)
def test_malformed_primitive_or_reference_is_rejected(
    tmp_path, file, field, value, match
):
    files = memory_release_files()
    path = f"datasets/deepseek/{file}.jsonl"
    rows = read_rows(files, path)
    rows[0][field] = value
    files[path] = jsonl_bytes(rows)
    with pytest.raises(ValueError, match=match):
        load_memory_dataset(write_memory_release(tmp_path, files=files))


@pytest.mark.parametrize(
    "path",
    [
        "shared/memories.jsonl",
        "datasets/deepseek/contexts.jsonl",
        "datasets/deepseek/evaluations.jsonl",
    ],
)
def test_duplicate_ids_are_rejected(tmp_path, path):
    files = memory_release_files()
    rows = read_rows(files, path)
    files[path] = jsonl_bytes([*rows, rows[0]])
    with pytest.raises(ValueError, match="duplicate"):
        load_memory_dataset(write_memory_release(tmp_path, files=files))


def test_duplicate_observation_cannot_hide_behind_new_id_or_phase(tmp_path):
    files = memory_release_files()
    path = "datasets/deepseek/evaluations.jsonl"
    rows = read_rows(files, path)
    rows.append(
        rows[1]
        | {
            "evaluation_id": "deepseek:another",
            "collection_phase": "reranker_extension",
        }
    )
    files[path] = jsonl_bytes(rows)
    with pytest.raises(ValueError, match="duplicate observation"):
        load_memory_dataset(write_memory_release(tmp_path, files=files))


def test_parent_cannot_belong_to_two_contexts(tmp_path):
    files = memory_release_files()
    path = "datasets/deepseek/contexts.jsonl"
    rows = read_rows(files, path)
    rows[1]["parent_episode_ids"] = rows[0]["parent_episode_ids"]
    files[path] = jsonl_bytes(rows)
    with pytest.raises(ValueError, match="multiple contexts"):
        load_memory_dataset(write_memory_release(tmp_path, files=files))


@pytest.mark.parametrize(
    "change,match",
    [("reward", "fabricated"), ("collision", "collision"), ("duplicate", "duplicate")],
)
def test_invalid_missing_rows_are_rejected(tmp_path, change, match):
    files = memory_release_files(sol_missing=True)
    path = "datasets/sol/missing_evaluations.jsonl"
    rows = read_rows(files, path)
    if change == "reward":
        rows[0]["reward"] = 0
    elif change == "collision":
        rows[0]["selected_memory_ids"] = []
    else:
        rows.append(dict(rows[0]))
    files[path] = jsonl_bytes(rows)
    with pytest.raises(ValueError, match=match):
        load_memory_dataset(write_memory_release(tmp_path, files=files))


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("memory_source_task_overlap", [], "overlap"),
        ("task_ids", ["train/task-0"] * 8, "duplicate"),
        ("task_ids", [f"train/task-{i}" for i in range(9)], "task roster"),
    ],
)
def test_split_metadata_must_match_actual_records(tmp_path, field, value, match):
    files = memory_release_files()
    path = "datasets/deepseek/splits.json"
    splits = json.loads(files[path])
    splits[field] = value
    files[path] = json_bytes(splits)
    with pytest.raises(ValueError, match=match):
        load_memory_dataset(write_memory_release(tmp_path, files=files))


def test_agent_rosters_must_agree_even_when_each_is_internally_valid(tmp_path):
    files = memory_release_files()
    for path in list(files):
        if path.startswith("datasets/sol/"):
            files[path] = files[path].replace(b"train/task-7", b"train/different-task")
    with pytest.raises(ValueError, match="share the same task roster"):
        load_memory_dataset(write_memory_release(tmp_path, files=files))


@pytest.mark.parametrize(
    "field",
    [
        "evaluations",
        "original_evaluations",
        "extension_evaluations",
        "scheduled_missing",
        "shared_memory_store_size",
        "parent_trajectories",
    ],
)
def test_declared_collection_counts_are_validated(tmp_path, field):
    files = memory_release_files()
    path = "datasets/deepseek/collection.json"
    collection = json.loads(files[path])
    collection["inventory"][field] += 1
    files[path] = json_bytes(collection)
    with pytest.raises(ValueError, match=field):
        load_memory_dataset(write_memory_release(tmp_path, files=files))


def test_truncated_observations_are_preserved_and_excluded_parents_counted(tmp_path):
    files = memory_release_files()
    path = "datasets/deepseek/evaluations.jsonl"
    rows = read_rows(files, path)
    rows[1]["status"] = "truncated"
    files[path] = jsonl_bytes(rows)
    path = "datasets/deepseek/collection.json"
    collection = json.loads(files[path])
    collection["excluded_parent_ids_without_branch_context"] = ["excluded-parent"]
    files[path] = json_bytes(collection)
    refresh_collection_counts(files, "deepseek")
    dataset = load_memory_dataset(write_memory_release(tmp_path, files=files))
    assert dataset.corpora["deepseek"].evaluations[1].status == "truncated"
    assert len(dataset.corpora["deepseek"].evaluations) == 96


def test_required_fields_are_not_defaulted(tmp_path):
    files = memory_release_files()
    path = "datasets/deepseek/evaluations.jsonl"
    rows = read_rows(files, path)
    del rows[0]["reward"]
    files[path] = jsonl_bytes(rows)
    with pytest.raises(ValueError, match="missing required field 'reward'"):
        load_memory_dataset(write_memory_release(tmp_path, files=files))


@pytest.mark.parametrize(
    "raw", [b'{"memory_id":"a","memory_id":"b"}\n', b"[]\n", b"\xff\n"]
)
def test_json_rows_reject_duplicate_keys_nonobjects_and_invalid_encoding(tmp_path, raw):
    files = memory_release_files()
    files["shared/memories.jsonl"] = raw
    with pytest.raises(ValueError, match="JSON|UTF-8"):
        load_memory_dataset(write_memory_release(tmp_path, files=files))


def test_archive_pin_and_internal_checksum_tampering_are_rejected(tmp_path):
    path = write_memory_release(tmp_path)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_memory_dataset(path, expected_sha256="0" * 64)
    with ZipFile(path) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    entries[f"{RELEASE_NAME}/shared/tasks.jsonl"] += b"tampered privileged file\n"
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_memory_dataset(path)


def test_required_compact_member_must_exist_even_with_valid_manifest(tmp_path):
    files = memory_release_files()
    del files["datasets/sol/evaluations.jsonl"]
    with pytest.raises(ValueError, match="missing or unverified"):
        load_memory_dataset(write_memory_release(tmp_path, files=files))
