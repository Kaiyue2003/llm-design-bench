"""Outcome-blind actions, stable baseline choices and pre-score commitments."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, replace

import pytest
from memory_fixtures import write_memory_release

from llm_design_bench.evaluation.memory_decisions import (
    load_memory_decisions,
    prepare_memory_decisions,
    save_memory_decisions,
    validate_decision_batch,
)
from llm_design_bench.evaluation.memory_protocol import (
    MemorySplitConfig,
    prepare_memory_manifest,
    selector_view,
)
from llm_design_bench.evaluation.memory_replay_types import MemoryDecision
from llm_design_bench.evaluation.run_artifacts import result_directory_lock
from llm_design_bench.optimizers.memory_baselines import (
    MEMORY_BASELINE_IDS,
    select_memory_baseline,
)
from llm_design_bench.tasks.memory_actions import (
    CANONICAL_MEMORY_ACTION_RANKS,
    canonical_memory_actions,
    validate_memory_action,
)
from llm_design_bench.tasks.memory_retrieval import load_memory_dataset


@pytest.fixture
def prepared(tmp_path):
    dataset = load_memory_dataset(write_memory_release(tmp_path, sol_missing=True))
    manifest = prepare_memory_manifest(
        dataset, MemorySplitConfig(0.5, 0.25, 5, ("deepseek", "sol"))
    )
    view = selector_view(dataset, manifest, "holdout")
    decisions = select_memory_baseline(view.queries, method_id="rank1")
    batch = prepare_memory_decisions(
        dataset,
        manifest,
        partition="holdout",
        method_id="rank1",
        method_seed=0,
        decisions=decisions,
    )
    return dataset, manifest, view, batch


def test_public_actions_are_exact_ordered_canonical10(prepared):
    _, manifest, view, _ = prepared
    query = view.queries[0]
    actions = canonical_memory_actions(query)
    assert manifest.action_ranks == CANONICAL_MEMORY_ACTION_RANKS
    assert len(actions) == 10
    assert actions[0] == ()
    assert actions[1:9] == tuple(
        (candidate.memory_id,) for candidate in query.candidates[:8]
    )
    assert actions[9] == tuple(
        candidate.memory_id for candidate in query.candidates[:2]
    )
    for action in actions:
        validate_memory_action(query, action)


@pytest.mark.parametrize("value", ["", {}, set(), iter(()), None, [1], [""]])
def test_wrong_action_container_cannot_silently_become_empty(prepared, value):
    dataset, manifest, _, batch = prepared
    with pytest.raises(ValueError, match="tuple/list"):
        first = MemoryDecision(
            batch.decisions[0].agent, batch.decisions[0].context_id, value
        )
        prepare_memory_decisions(
            dataset,
            manifest,
            partition=batch.partition,
            method_id="empty",
            method_seed=0,
            decisions=(first, *batch.decisions[1:]),
        )


@pytest.mark.parametrize(
    "action",
    [
        ("memory-08",),
        ("unknown",),
        ("memory-01", "memory-00"),
        ("memory-00", "memory-02"),
        ("memory-00", "memory-00"),
        ("memory-00", "memory-01", "memory-02"),
        ["memory-00"],
        (1,),
    ],
)
def test_illegal_actions_are_rejected_not_scored_zero(prepared, action):
    with pytest.raises(ValueError, match="canonical10"):
        validate_memory_action(prepared[2].queries[0], action)


def test_action_space_rejects_missing_or_duplicate_pool_members(prepared):
    query = prepared[2].queries[0]
    for candidates in (query.candidates[:8], (query.candidates[0],) * 50):
        with pytest.raises(ValueError, match="50 unique"):
            canonical_memory_actions(replace(query, candidates=candidates))


@pytest.mark.parametrize("method_id", MEMORY_BASELINE_IDS)
def test_baseline_choices_are_legal_and_query_order_independent(prepared, method_id):
    _, _, view, _ = prepared
    before = random.getstate()
    selected = select_memory_baseline(view.queries, method_id=method_id, method_seed=38)
    assert random.getstate() == before
    assert selected == select_memory_baseline(
        tuple(reversed(view.queries)), method_id=method_id, method_seed=38
    )
    sharded = tuple(
        decision
        for query in view.queries
        for decision in select_memory_baseline(
            (query,), method_id=method_id, method_seed=38
        )
    )
    assert selected == tuple(
        sorted(sharded, key=lambda row: (row.agent, row.context_id))
    )
    for query, decision in zip(view.queries, selected, strict=True):
        actions = canonical_memory_actions(query)
        assert decision.selected_memory_ids in actions
        if method_id != "uniform":
            assert (
                decision.selected_memory_ids
                == actions[{"empty": 0, "rank1": 1, "top2": 9}[method_id]]
            )


def test_uniform_varies_with_method_seed_and_never_changes_global_rng(prepared):
    queries = prepared[2].queries
    choices = {
        select_memory_baseline(queries, method_id="uniform", method_seed=seed)
        for seed in range(8)
    }
    assert len(choices) > 1


@pytest.mark.parametrize("seed", [True, -1, 1.5, "0"])
def test_baseline_seed_is_not_coerced(prepared, seed):
    with pytest.raises(ValueError, match="method_seed"):
        select_memory_baseline(
            prepared[2].queries, method_id="uniform", method_seed=seed
        )


def test_unknown_baseline_and_duplicate_queries_rejected(prepared):
    query = prepared[2].queries[0]
    with pytest.raises(ValueError, match="unknown memory baseline"):
        select_memory_baseline((query,), method_id="best_test_reward")
    with pytest.raises(ValueError, match="duplicate"):
        select_memory_baseline((query, query), method_id="rank1")


def test_builder_normalizes_order_and_binds_complete_partition(prepared):
    dataset, manifest, _, batch = prepared
    rebuilt = prepare_memory_decisions(
        dataset,
        manifest,
        partition=batch.partition,
        method_id=batch.method_id,
        method_seed=batch.method_seed,
        decisions=reversed(batch.decisions),
    )
    assert rebuilt == batch
    assert rebuilt.decision_id == batch.decision_id
    assert replace(batch, method_seed=1).decision_id != batch.decision_id
    assert len(batch.decision_id) == 64


@pytest.mark.parametrize(
    "change",
    [
        {"manifest_id": "0" * 64},
        {"schema_version": True},
        {"schema_version": 9},
        {"partition": "quarantine"},
        {"partition": "train"},
        {"action_space_id": "all50"},
        {"method_id": "../unsafe"},
        {"method_id": ""},
        {"method_seed": True},
        {"method_seed": -1},
    ],
)
def test_batch_header_and_partition_scope_rejected(prepared, change):
    dataset, manifest, _, batch = prepared
    with pytest.raises(ValueError):
        validate_decision_batch(dataset, manifest, replace(batch, **change))


def test_missing_duplicate_foreign_and_unsorted_decisions_rejected(prepared):
    dataset, manifest, _, batch = prepared
    variants = [
        batch.decisions[:-1],
        batch.decisions + batch.decisions[:1],
        tuple(reversed(batch.decisions)),
        (MemoryDecision("sol", "sol:outside", ()), *batch.decisions[1:]),
        (
            replace(batch.decisions[0], selected_memory_ids=("memory-08",)),
            *batch.decisions[1:],
        ),
    ]
    for decisions in variants:
        with pytest.raises(ValueError):
            validate_decision_batch(
                dataset, manifest, replace(batch, decisions=decisions)
            )


def test_commit_roundtrip_no_overwrite_and_no_scores(prepared, tmp_path):
    dataset, manifest, _, batch = prepared
    path = tmp_path / "decisions.json"
    save_memory_decisions(batch, path, dataset=dataset, manifest=manifest)
    assert load_memory_decisions(path, dataset=dataset, manifest=manifest) == batch
    raw = json.loads(path.read_text())
    assert set(raw) == {*asdict(batch), "decision_id"}
    assert all(
        set(row) == {"agent", "context_id", "selected_memory_ids"}
        for row in raw["decisions"]
    )
    with pytest.raises(FileExistsError):
        save_memory_decisions(batch, path, dataset=dataset, manifest=manifest)
    with (
        result_directory_lock(tmp_path),
        pytest.raises(RuntimeError, match="another worker"),
    ):
        save_memory_decisions(
            batch, tmp_path / "second.json", dataset=dataset, manifest=manifest
        )


@pytest.mark.parametrize(
    "mutation", ["hash", "unknown", "illegal", "duplicate_key", "nan"]
)
def test_modified_decision_files_fail_closed(prepared, tmp_path, mutation):
    dataset, manifest, _, batch = prepared
    path = save_memory_decisions(
        batch, tmp_path / "decisions.json", dataset=dataset, manifest=manifest
    )
    raw = json.loads(path.read_text())
    if mutation == "hash":
        raw["method_seed"] += 1
    elif mutation == "unknown":
        raw["extra"] = "not accepted"
    elif mutation == "illegal":
        raw["decisions"][0]["selected_memory_ids"] = ["memory-08"]
    elif mutation == "nan":
        raw["method_seed"] = float("nan")
    encoded = json.dumps(raw)
    if mutation == "duplicate_key":
        encoded = encoded.replace(
            '"method_seed": 0', '"method_seed": 0, "method_seed": 0'
        )
    path.write_text(encoded, encoding="utf-8")
    with pytest.raises(ValueError):
        load_memory_decisions(path, dataset=dataset, manifest=manifest)
