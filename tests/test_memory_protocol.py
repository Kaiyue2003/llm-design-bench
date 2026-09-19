from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, asdict, fields, replace
from threading import Barrier

import pytest
from memory_fixtures import (
    jsonl_bytes,
    memory_release_files,
    read_rows,
    refresh_collection_counts,
    write_memory_release,
)

from llm_design_bench.evaluation.memory_protocol import (
    MemorySplitConfig,
    load_memory_manifest,
    prepare_memory_manifest,
    save_memory_manifest,
    selector_view,
    validate_memory_manifest,
)
from llm_design_bench.evaluation.run_artifacts import result_directory_lock
from llm_design_bench.tasks.memory_retrieval import load_memory_dataset


@pytest.fixture
def dataset(tmp_path):
    return load_memory_dataset(write_memory_release(tmp_path, sol_missing=True))


@pytest.fixture
def config():
    return MemorySplitConfig(0.5, 0.25, 31, ("deepseek", "sol"))


def _scope(manifest, agent, partition):
    agent_scope = next(item for item in manifest.agent_scopes if item.agent == agent)
    return next(item for item in agent_scope.partitions if item.partition == partition)


def _resign(payload):
    content = {name: value for name, value in payload.items() if name != "manifest_id"}
    payload["manifest_id"] = hashlib.sha256(
        json.dumps(
            content,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def test_split_configuration_requires_fractions_and_seed():
    with pytest.raises(TypeError):
        MemorySplitConfig()
    with pytest.raises(TypeError):
        MemorySplitConfig(0.5, 0.25)
    assert MemorySplitConfig(0.5, 0.25, 0).agents == ("deepseek",)


@pytest.mark.parametrize(
    "train,validation,seed",
    [
        (0, 0.25, 0),
        (1, 0.25, 0),
        (-0.1, 0.25, 0),
        (0.5, 0, 0),
        (0.5, 0.5, 0),
        (0.5, 0.6, 0),
        (float("nan"), 0.25, 0),
        (0.5, float("inf"), 0),
        (True, 0.25, 0),
        (0.5, False, 0),
        (0.5, 0.25, True),
        (0.5, 0.25, -1),
        (0.5, 0.25, 1.0),
        ("0.5", 0.25, 0),
    ],
)
def test_invalid_or_coerced_split_inputs_rejected(train, validation, seed):
    with pytest.raises(ValueError):
        MemorySplitConfig(train, validation, seed)


@pytest.mark.parametrize("agents", [(), ("unknown",), ("sol", "sol"), ["sol"], (True,)])
def test_invalid_agents_rejected(agents):
    with pytest.raises(ValueError, match="agents"):
        MemorySplitConfig(0.5, 0.25, 1, agents)


def test_all_three_partitions_must_be_nonempty(dataset):
    with pytest.raises(ValueError, match="nonempty"):
        prepare_memory_manifest(dataset, MemorySplitConfig(0.01, 0.25, 1))
    with pytest.raises(ValueError, match="nonempty"):
        prepare_memory_manifest(dataset, MemorySplitConfig(0.5, 0.01, 1))


def test_shared_task_grouping_and_overlap_quarantine(dataset, config):
    manifest = prepare_memory_manifest(dataset, config)
    groups = [
        set(getattr(manifest, f"{partition}_task_ids"))
        for partition in ("train", "validation", "holdout")
    ]
    assert list(map(len, groups)) == [3, 1, 3]
    assert manifest.quarantined_task_ids == ("train/task-0",)
    assert set.union(*groups) == set(manifest.task_ids) - {"train/task-0"}
    assert all(
        not left & right
        for index, left in enumerate(groups)
        for right in groups[index + 1 :]
    )
    for partition in ("train", "validation", "holdout", "quarantine"):
        expected = set(
            manifest.quarantined_task_ids
            if partition == "quarantine"
            else getattr(manifest, f"{partition}_task_ids")
        )
        for agent in ("deepseek", "sol"):
            scope = _scope(manifest, agent, partition)
            corpus = dataset.corpora[agent]
            contexts = [corpus.contexts[context_id] for context_id in scope.context_ids]
            rows = [
                row
                for row in corpus.evaluations
                if row.evaluation_id in scope.evaluation_ids
            ]
            assert {context.task_id for context in contexts} == expected
            assert {row.task_id for row in rows} == expected
            assert {key.task_id for key in scope.missing_keys} <= expected
            assert all(
                row.parent_episode_id
                in corpus.contexts[row.context_id].parent_episode_ids
                for row in rows
            )
    # Quarantining a query task does not remove that task's memories from pools.
    assert len(dataset.memories) == 50
    queries = selector_view(dataset, manifest, "holdout").queries
    assert all(len(query.candidates) == 50 for query in queries)
    assert any(
        dataset.memories[candidate.memory_id].source_task_id == "train/task-0"
        for candidate in queries[0].candidates
    )


def test_protocol_exact_source_scope_and_missing_are_auditable(dataset, config):
    manifest = prepare_memory_manifest(dataset, config)
    assert manifest.stage == "development_replay"
    assert manifest.utility == "answer_f1"
    assert manifest.collection_phase == "original"
    assert manifest.action_ranks == (
        (),
        (1,),
        (2,),
        (3,),
        (4,),
        (5,),
        (6,),
        (7,),
        (8,),
        (1, 2),
    )
    assert manifest.source.archive_sha256 == dataset.archive_sha256
    assert dict(manifest.source.file_sha256) == dict(dataset.file_sha256)
    assert manifest.source.dataset_id == dataset.dataset_id
    for agent_scope in manifest.agent_scopes:
        corpus = dataset.corpora[agent_scope.agent]
        assert agent_scope.source_task_count == 8
        assert agent_scope.source_context_count == 8
        assert agent_scope.source_evaluation_count == len(corpus.evaluations)
        assert agent_scope.source_missing_count == len(corpus.missing_evaluations)
        selected = {
            evaluation_id
            for scope in agent_scope.partitions
            for evaluation_id in scope.evaluation_ids
        }
        missing = [
            key for scope in agent_scope.partitions for key in scope.missing_keys
        ]
        assert len(selected) == (80 if agent_scope.agent == "deepseek" else 79)
        assert len(missing) == (0 if agent_scope.agent == "deepseek" else 1)
        for scope in agent_scope.partitions:
            assert scope.context_count == len(scope.context_ids)
            assert scope.evaluation_count == len(scope.evaluation_ids)
            assert scope.missing_count == len(scope.missing_keys)
        for row in corpus.evaluations:
            if row.evaluation_id in selected:
                assert row.collection_phase == "original"
                assert row.selected_memory_ids in (
                    (),
                    *((f"memory-{i:02d}",) for i in range(8)),
                    ("memory-00", "memory-01"),
                )
            else:
                assert (
                    row.collection_phase == "reranker_extension"
                    or row.selected_memory_ids == ("memory-08",)
                )
        if missing:
            key = missing[0]
            assert (key.task_id, key.selected_memory_ids, key.collection_phase) == (
                "train/task-1",
                ("memory-00",),
                "schedule",
            )
    encoded = json.dumps(asdict(manifest))
    for forbidden in (
        "prediction",
        "answer_em",
        "reward",
        "reward_minus_paired_empty",
        "reason",
    ):
        assert f'"{forbidden}":' not in encoded


def test_input_order_and_agent_selection_cannot_resplit_tasks(dataset, config):
    original = prepare_memory_manifest(dataset, config)
    shuffled = replace(
        dataset,
        file_sha256=dict(reversed(list(dataset.file_sha256.items()))),
        source_task_ids=tuple(reversed(dataset.source_task_ids)),
        corpora={
            agent: replace(
                corpus,
                contexts=dict(reversed(list(corpus.contexts.items()))),
                evaluations=tuple(reversed(corpus.evaluations)),
                missing_evaluations=tuple(reversed(corpus.missing_evaluations)),
                task_ids=tuple(reversed(corpus.task_ids)),
            )
            for agent, corpus in reversed(list(dataset.corpora.items()))
        },
    )
    assert (
        prepare_memory_manifest(shuffled, replace(config, agents=("sol", "deepseek")))
        == original
    )
    for agents in (("sol",), ("deepseek",)):
        single = prepare_memory_manifest(dataset, replace(config, agents=agents))
        assert single.train_task_ids == original.train_task_ids
        assert single.validation_task_ids == original.validation_task_ids
        assert single.holdout_task_ids == original.holdout_task_ids
    assert selector_view(shuffled, original, "train") == selector_view(
        dataset, original, "train"
    )


def test_manifest_hash_is_unchanged_by_protocol_helper_refactor(dataset, config):
    # ZIP entry timestamps vary between test runs. Normalize only the synthetic
    # transport hash; the fixture member hashes and all protocol content remain.
    stable = replace(dataset, archive_sha256="0" * 64)
    assert prepare_memory_manifest(stable, config).manifest_id == (
        "87bcf108c6dfbef3e43119b82ed34c6d8aa362a44992d49cbb823fb7db9f495b"
    )


def test_task_roster_disagreement_is_not_silently_intersected(dataset, config):
    corpora = dict(dataset.corpora)
    corpora["sol"] = replace(corpora["sol"], task_ids=corpora["sol"].task_ids[1:])
    with pytest.raises(ValueError, match="rosters must agree"):
        prepare_memory_manifest(replace(dataset, corpora=corpora), config)


def test_task_grouping_holds_for_extra_contexts_parents_and_rollouts(dataset, config):
    corpora = {}
    for agent, corpus in dataset.corpora.items():
        original = corpus.contexts[f"{agent}:context-2"]
        extra = replace(
            original,
            context_id=f"{agent}:extra-context",
            parent_episode_ids=(f"{agent}-extra-parent",),
        )
        contexts = dict(corpus.contexts)
        contexts[extra.context_id] = extra
        original_rows = tuple(
            row
            for row in corpus.evaluations
            if row.context_id == original.context_id
            and row.collection_phase == "original"
        )
        extra_rows = tuple(
            replace(
                row,
                context_id=extra.context_id,
                parent_episode_id=extra.parent_episode_ids[0],
                evaluation_id=f"{agent}:extra-evaluation-{index}",
                baseline_evaluation_id=f"{agent}:extra-evaluation-0",
                rollout_index=1,
            )
            for index, row in enumerate(original_rows)
        )
        corpora[agent] = replace(
            corpus, contexts=contexts, evaluations=(*corpus.evaluations, *extra_rows)
        )
    expanded = replace(dataset, corpora=corpora)
    manifest = prepare_memory_manifest(expanded, config)
    partition = next(
        name
        for name in ("train", "validation", "holdout")
        if "train/task-2" in getattr(manifest, f"{name}_task_ids")
    )
    for agent in corpora:
        scope = _scope(manifest, agent, partition)
        assert f"{agent}:context-2" in scope.context_ids
        assert f"{agent}:extra-context" in scope.context_ids
        assert f"{agent}:extra-evaluation-0" in scope.evaluation_ids


@pytest.mark.parametrize("case", ["undocumented", "scheduled", "extension"])
def test_canonical_gap_requires_explicit_missing_record(tmp_path, config, case):
    files = memory_release_files()
    prefix = "datasets/deepseek/"
    rows = read_rows(files, prefix + "evaluations.jsonl")
    removed = next(
        row for row in rows if row["evaluation_id"] == "deepseek:evaluation-1-1"
    )
    rows.remove(removed)
    if case == "scheduled":
        missing = {
            field: removed[field]
            for field in (
                "task_id",
                "context_id",
                "parent_episode_id",
                "selected_memory_ids",
                "seed",
                "rollout_index",
            )
        }
        missing.update(
            collection_phase="schedule",
            reason="Explicitly recorded missing observation.",
        )
        files[prefix + "missing_evaluations.jsonl"] = jsonl_bytes([missing])
    elif case == "extension":
        rows.append(
            {
                **removed,
                "evaluation_id": "deepseek:replacement-extension",
                "collection_phase": "reranker_extension",
            }
        )
    files[prefix + "evaluations.jsonl"] = jsonl_bytes(rows)
    refresh_collection_counts(files, "deepseek")
    loaded = load_memory_dataset(write_memory_release(tmp_path, files=files))
    if case == "scheduled":
        manifest = prepare_memory_manifest(loaded, config)
        scopes = next(
            scope for scope in manifest.agent_scopes if scope.agent == "deepseek"
        ).partitions
        assert sum(scope.evaluation_count for scope in scopes) == 79
        assert sum(scope.missing_count for scope in scopes) == 1
    else:
        with pytest.raises(ValueError, match="incomplete canonical10 coverage"):
            prepare_memory_manifest(loaded, config)


def test_every_declared_parent_requires_original_or_scheduled_evidence(
    tmp_path, config
):
    files = memory_release_files()
    path = "datasets/deepseek/contexts.jsonl"
    contexts = read_rows(files, path)
    contexts[1]["parent_episode_ids"].append("deepseek-parent-no-observations")
    files[path] = jsonl_bytes(contexts)
    refresh_collection_counts(files, "deepseek")
    loaded = load_memory_dataset(write_memory_release(tmp_path, files=files))
    with pytest.raises(ValueError, match="parent has no original/scheduled evidence"):
        prepare_memory_manifest(loaded, config)


@pytest.mark.parametrize(
    "action,phase",
    [
        (("memory-00",), "original"),
        (("memory-08",), "original"),
        (("memory-08",), "schedule"),
    ],
)
def test_each_evidenced_rollout_must_account_for_all_canonical_actions(
    dataset, config, action, phase
):
    corpus = dataset.corpora["deepseek"]
    if phase == "original":
        row = next(
            row
            for row in corpus.evaluations
            if row.task_id == "train/task-1" and row.selected_memory_ids == action
        )
        changed = replace(
            corpus,
            evaluations=(
                *corpus.evaluations,
                replace(
                    row,
                    evaluation_id="deepseek:incomplete-extra-rollout",
                    rollout_index=9,
                ),
            ),
        )
    else:
        missing = dataset.corpora["sol"].missing_evaluations[0]
        changed = replace(
            corpus,
            missing_evaluations=(
                *corpus.missing_evaluations,
                replace(
                    missing,
                    agent="deepseek",
                    context_id="deepseek:context-1",
                    parent_episode_id="deepseek-parent-1",
                    selected_memory_ids=action,
                    rollout_index=9,
                ),
            ),
        )
    with pytest.raises(ValueError, match="incomplete canonical10 coverage"):
        prepare_memory_manifest(
            replace(dataset, corpora={**dataset.corpora, "deepseek": changed}), config
        )


def test_phase_and_order_are_enforced_even_for_otherwise_canonical_rows(
    dataset, config
):
    original_manifest = prepare_memory_manifest(dataset, config)
    corpus = dataset.corpora["deepseek"]
    task_id = original_manifest.train_task_ids[0]
    row = next(
        row
        for row in corpus.evaluations
        if row.task_id == task_id and row.selected_memory_ids == ("memory-00",)
    )
    extra_rows = (
        replace(
            row,
            evaluation_id="deepseek:extension-same-action",
            collection_phase="reranker_extension",
        ),
        replace(
            row,
            evaluation_id="deepseek:reversed-pair",
            selected_memory_ids=("memory-01", "memory-00"),
        ),
    )
    updated = replace(
        corpus,
        evaluations=tuple(
            replace(item, status="truncated") if item == row else item
            for item in corpus.evaluations
        )
        + extra_rows,
    )
    mutated = replace(dataset, corpora={**dataset.corpora, "deepseek": updated})
    manifest = prepare_memory_manifest(mutated, config)
    assert _scope(manifest, "deepseek", "train") == _scope(
        original_manifest, "deepseek", "train"
    )
    assert row.evaluation_id in _scope(manifest, "deepseek", "train").evaluation_ids
    assert selector_view(mutated, manifest, "train") == selector_view(
        dataset, original_manifest, "train"
    )


def test_selector_visible_schema_is_narrow_and_labels_train_only(dataset, config):
    manifest = prepare_memory_manifest(dataset, config)
    for partition in ("train", "validation", "holdout"):
        view = selector_view(dataset, manifest, partition)
        assert {field.name for field in fields(view)} == {
            "queries",
            "training_examples",
        }
        for query in view.queries:
            assert {field.name for field in fields(query)} == {
                "agent",
                "context_id",
                "task_id",
                "context_text",
                "candidates",
            }
            assert query.task_id in getattr(manifest, f"{partition}_task_ids")
            assert {field.name for field in fields(query.candidates[0])} == {
                "memory_id",
                "text",
                "title",
            }
            with pytest.raises(FrozenInstanceError):
                query.candidates[0].text = "altered"
            assert not hasattr(query, "__dict__")
        if partition != "train":
            assert view.training_examples == ()
        else:
            assert len(view.training_examples) == sum(
                _scope(manifest, agent, "train").evaluation_count
                for agent in config.agents
            )
            for example in view.training_examples:
                assert {field.name for field in fields(example)} == {
                    "query",
                    "selected_memory_ids",
                    "reward",
                }
                assert example.query in view.queries
                with pytest.raises(FrozenInstanceError):
                    example.reward = -1
    with pytest.raises(ValueError, match="partition"):
        selector_view(dataset, manifest, "quarantine")


def test_hidden_outcome_changes_cannot_change_queries_or_manifest(dataset, config):
    manifest = prepare_memory_manifest(dataset, config)
    mutated = replace(
        dataset,
        corpora={
            agent: replace(
                corpus,
                evaluations=tuple(
                    replace(
                        row,
                        reward=0.9876,
                        answer_em=0.1234,
                        prediction="private altered answer",
                        reward_minus_paired_empty=-0.2,
                        status="truncated",
                    )
                    for row in corpus.evaluations
                ),
            )
            for agent, corpus in dataset.corpora.items()
        },
    )
    assert prepare_memory_manifest(mutated, config) == manifest
    for partition in ("train", "validation", "holdout"):
        before = selector_view(dataset, manifest, partition)
        after = selector_view(mutated, manifest, partition)
        assert after.queries == before.queries
        if partition == "train":
            assert all(example.reward == 0.9876 for example in after.training_examples)
        else:
            assert after == before


def test_manifest_roundtrip_immutability_and_no_overwrite(dataset, config, tmp_path):
    manifest = prepare_memory_manifest(dataset, config)
    path = tmp_path / "manifest.json"
    assert save_memory_manifest(manifest, path) == path
    assert load_memory_manifest(path, dataset) == manifest
    with pytest.raises(FileExistsError):
        save_memory_manifest(manifest, path)
    with pytest.raises(FrozenInstanceError):
        manifest.config.split_seed = 999
    with pytest.raises(FrozenInstanceError):
        manifest.agent_scopes[0].partitions[0].evaluation_count = 0
    assert not hasattr(manifest, "__dict__")
    with pytest.raises(ValueError, match="hash"):
        save_memory_manifest(
            replace(manifest, train_task_ids=()), tmp_path / "bad.json"
        )


def test_manifest_save_respects_directory_lock(dataset, config, tmp_path):
    manifest = prepare_memory_manifest(dataset, config)
    with (
        result_directory_lock(tmp_path),
        pytest.raises(RuntimeError, match="another worker"),
    ):
        save_memory_manifest(manifest, tmp_path / "blocked.json")
    assert not (tmp_path / "blocked.json").exists()


def test_concurrent_manifest_writers_never_overwrite(dataset, config, tmp_path):
    manifests = [
        prepare_memory_manifest(dataset, replace(config, split_seed=seed))
        for seed in (11, 12)
    ]
    path = tmp_path / "race.json"
    barrier = Barrier(2)

    def write(manifest):
        barrier.wait(timeout=10)
        try:
            save_memory_manifest(manifest, path)
            return manifest
        except (FileExistsError, RuntimeError):
            return None

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(write, manifests))
    winners = [result for result in results if result is not None]
    assert len(winners) == 1
    assert load_memory_manifest(path, dataset) == winners[0]


@pytest.mark.parametrize(
    "mutation",
    [
        "count",
        "bool_count",
        "float_count",
        "tasks",
        "evaluation",
        "missing",
        "unknown",
        "nested_unknown",
        "source",
        "stage",
        "actions",
        "seed_type",
        "fraction_type",
    ],
)
def test_resigned_manifest_tampering_is_rejected(dataset, config, tmp_path, mutation):
    path = save_memory_manifest(
        prepare_memory_manifest(dataset, config), tmp_path / "manifest.json"
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    scope = payload["agent_scopes"][0]["partitions"][0]
    if mutation == "count":
        scope["evaluation_count"] += 1
    elif mutation == "bool_count":
        payload["agent_scopes"][1]["source_missing_count"] = True
    elif mutation == "float_count":
        scope["evaluation_count"] = float(scope["evaluation_count"])
    elif mutation == "tasks":
        payload["train_task_ids"][0], payload["holdout_task_ids"][0] = (
            payload["holdout_task_ids"][0],
            payload["train_task_ids"][0],
        )
    elif mutation == "evaluation":
        scope["evaluation_ids"][0] = "deepseek:invented-evaluation"
    elif mutation == "missing":
        next(
            scope
            for scope in payload["agent_scopes"][1]["partitions"]
            if scope["missing_keys"]
        )["missing_keys"][0]["seed"] = 999
    elif mutation == "unknown":
        payload["unknown"] = None
    elif mutation == "nested_unknown":
        scope["unknown"] = 0
    elif mutation == "source":
        payload["source"]["file_sha256"][0][0] = "../external.json"
    elif mutation == "stage":
        payload["stage"] = "formal_evaluation"
    elif mutation == "actions":
        payload["action_ranks"][-1] = [2, 1]
    elif mutation == "seed_type":
        payload["config"]["split_seed"] = 31.0
    elif mutation == "fraction_type":
        payload["config"]["train_fraction"] = True
    _resign(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        load_memory_manifest(path, dataset)


def test_in_memory_scope_tamper_and_changed_source_are_rejected(dataset, config):
    manifest = prepare_memory_manifest(dataset, config)
    tampered = replace(manifest, train_task_ids=manifest.holdout_task_ids)
    payload = asdict(tampered)
    _resign(payload)
    tampered = replace(tampered, manifest_id=payload["manifest_id"])
    with pytest.raises(ValueError, match="assignments"):
        selector_view(dataset, tampered, "train")
    with pytest.raises(ValueError, match="source"):
        validate_memory_manifest(manifest, replace(dataset, archive_sha256="0" * 64))


@pytest.mark.parametrize(
    "text",
    [
        '{"schema_version":1,"schema_version":1}',
        '{"schema_version":true}',
        '{"schema_version":2}',
        '{"schema_version":NaN}',
        '{"schema_version":Infinity}',
    ],
)
def test_duplicate_unknown_or_nonfinite_json_schema_rejected(dataset, tmp_path, text):
    path = tmp_path / "invalid.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_memory_manifest(path, dataset)
