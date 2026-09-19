"""Load validated, immutable observations from the memory-retrieval ZIP.

The shared answer keys, trajectories, reranker labels, and archive Python files
are never parsed or executed. All archive bytes are checksum verified by the
archive reader before this module parses the compact data tables.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from os import PathLike
from typing import Any

from . import _memory_validation as v
from ._memory_archive import VerifiedMemoryArchive
from .memory_types import (
    MemoryContext,
    MemoryCorpus,
    MemoryDataset,
    MemoryEvaluation,
    MemoryUnit,
    MissingMemoryEvaluation,
)

_AGENTS = ("deepseek", "sol")
_AGENT_CONFIGS = {"deepseek": "deepseek_v4pro", "sol": "openai_sol_chatgpt"}
_PHASES = ("original", "reranker_extension")


def _memories(archive: VerifiedMemoryArchive) -> dict[str, MemoryUnit]:
    result: dict[str, MemoryUnit] = {}
    for row in archive.json_rows("shared/memories.jsonl"):
        memory = MemoryUnit(
            memory_id=v.string(row, "memory_id"),
            text=v.string(row, "text"),
            title=v.string(row, "title", empty=True),
            source_task_id=v.string(row, "source_task_id"),
            source_episode_id=v.string(row, "source_episode_id"),
        )
        if memory.memory_id in result:
            raise ValueError(f"duplicate memory_id: {memory.memory_id}")
        result[memory.memory_id] = memory
    if not result:
        raise ValueError("the shared memory store is empty")
    return result


def _contexts(
    archive: VerifiedMemoryArchive,
    agent: str,
    memories: Mapping[str, MemoryUnit],
    task_ids: tuple[str, ...],
) -> dict[str, MemoryContext]:
    result: dict[str, MemoryContext] = {}
    parents: dict[str, str] = {}
    roster = set(task_ids)
    for row in archive.json_rows(f"datasets/{agent}/contexts.jsonl"):
        context = MemoryContext(
            agent=agent,
            context_id=v.agent_id(row, "context_id", agent),
            task_id=v.string(row, "task_id"),
            context_text=v.string(row, "context_text"),
            candidate_memory_ids=v.strings(row, "candidate_memory_ids"),
            parent_episode_ids=v.strings(row, "parent_episode_ids", nonempty=True),
            decision_idx=v.integer(row, "decision_idx"),
            pool_policy=v.string(row, "pool_policy"),
        )
        if context.context_id in result:
            raise ValueError(f"duplicate context_id: {context.context_id}")
        if context.task_id not in roster:
            raise ValueError(f"context task_id is not in the {agent} task roster")
        if context.decision_idx != 1 or context.pool_policy != "contriever_top50":
            raise ValueError("unsupported context decision_idx or pool_policy")
        if len(context.candidate_memory_ids) != 50:
            raise ValueError(
                "candidate_memory_ids must contain exactly 50 unique memories"
            )
        if any(memory_id not in memories for memory_id in context.candidate_memory_ids):
            raise ValueError(
                f"unknown candidate memory in context {context.context_id}"
            )
        for parent in context.parent_episode_ids:
            if parent in parents:
                raise ValueError(
                    f"parent_episode_id maps to multiple contexts: {parent}"
                )
            parents[parent] = context.context_id
        result[context.context_id] = context
    if not result:
        raise ValueError(f"{agent} has no contexts")
    if {context.task_id for context in result.values()} != roster:
        raise ValueError(f"{agent} context task IDs disagree with its task roster")
    return result


def _observation_fields(
    row: Mapping[str, Any],
    agent: str,
    contexts: Mapping[str, MemoryContext],
    *,
    missing: bool,
) -> dict[str, Any]:
    context_id = v.agent_id(row, "context_id", agent)
    context = contexts.get(context_id)
    if context is None:
        raise ValueError(f"unknown context_id: {context_id}")
    task_id = v.string(row, "task_id")
    parent = v.string(row, "parent_episode_id")
    if task_id != context.task_id or parent not in context.parent_episode_ids:
        raise ValueError(f"observation task/parent does not match context {context_id}")
    selected = v.strings(row, "selected_memory_ids")
    phase = v.choice(
        row, "collection_phase", (*_PHASES, "schedule") if missing else _PHASES
    )
    if len(selected) > 2 or any(
        memory not in context.candidate_memory_ids for memory in selected
    ):
        raise ValueError(
            f"selected_memory_ids is outside the context pool or action support: {context_id}"
        )
    if len(selected) == 2 and selected != context.candidate_memory_ids[:2]:
        raise ValueError(
            "the only supported double selection is the ordered first two pool members"
        )
    if phase == "reranker_extension" and len(selected) != 1:
        raise ValueError(
            "reranker_extension observations must select exactly one memory"
        )
    return {
        "agent": agent,
        "context_id": context_id,
        "task_id": task_id,
        "parent_episode_id": parent,
        "selected_memory_ids": selected,
        "seed": v.integer(row, "seed"),
        "rollout_index": v.integer(row, "rollout_index"),
        "collection_phase": phase,
    }


def _observation_key(
    row: MemoryEvaluation | MissingMemoryEvaluation,
) -> tuple[Any, ...]:
    # Phase is deliberately excluded: a reused observation is not a new rollout.
    return (row.parent_episode_id, row.selected_memory_ids, row.seed, row.rollout_index)


def _evaluations(
    archive: VerifiedMemoryArchive, agent: str, contexts: Mapping[str, MemoryContext]
) -> tuple[tuple[MemoryEvaluation, ...], set[tuple[Any, ...]]]:
    result: dict[str, MemoryEvaluation] = {}
    keys: set[tuple[Any, ...]] = set()
    for row in archive.json_rows(f"datasets/{agent}/evaluations.jsonl"):
        fields = _observation_fields(row, agent, contexts, missing=False)
        v.choice(row, "reward_type", ("answer_f1",))
        em = v.number(row, "answer_em", low=0, high=1)
        if em not in (0, 1):
            raise ValueError("answer_em must be 0 or 1")
        evaluation = MemoryEvaluation(
            **fields,
            evaluation_id=v.agent_id(row, "evaluation_id", agent),
            reward=v.number(row, "reward", low=0, high=1),
            answer_em=em,
            prediction=v.string(row, "prediction", empty=True),
            baseline_evaluation_id=v.agent_id(row, "baseline_evaluation_id", agent),
            reward_minus_paired_empty=v.number(
                row, "reward_minus_paired_empty", low=-1, high=1
            ),
            status=v.choice(row, "status", ("completed", "truncated")),
        )
        key = _observation_key(evaluation)
        if evaluation.evaluation_id in result:
            raise ValueError(f"duplicate evaluation_id: {evaluation.evaluation_id}")
        if key in keys:
            raise ValueError(f"duplicate observation key: {evaluation.evaluation_id}")
        keys.add(key)
        result[evaluation.evaluation_id] = evaluation
    for evaluation in result.values():
        baseline = result.get(evaluation.baseline_evaluation_id)
        if baseline is None:
            raise ValueError(
                f"unknown baseline_evaluation_id: {evaluation.baseline_evaluation_id}"
            )
        paired = ("task_id", "context_id", "parent_episode_id", "seed", "rollout_index")
        if baseline.selected_memory_ids or any(
            getattr(baseline, field) != getattr(evaluation, field) for field in paired
        ):
            raise ValueError(
                f"baseline is not the same-parent empty observation: {evaluation.evaluation_id}"
            )
        if not math.isclose(
            evaluation.reward_minus_paired_empty,
            evaluation.reward - baseline.reward,
            rel_tol=0,
            abs_tol=1e-12,
        ):
            raise ValueError(
                f"incorrect reward_minus_paired_empty: {evaluation.evaluation_id}"
            )
    return tuple(result.values()), keys


def _missing(
    archive: VerifiedMemoryArchive,
    agent: str,
    contexts: Mapping[str, MemoryContext],
    observed_keys: set[tuple[Any, ...]],
) -> tuple[MissingMemoryEvaluation, ...]:
    result: list[MissingMemoryEvaluation] = []
    keys = set(observed_keys)
    for row in archive.json_rows(f"datasets/{agent}/missing_evaluations.jsonl"):
        if any(
            field in row
            for field in ("reward", "answer_em", "reward_minus_paired_empty")
        ):
            raise ValueError("missing evaluations must not carry a fabricated reward")
        missing = MissingMemoryEvaluation(
            **_observation_fields(row, agent, contexts, missing=True),
            reason=v.string(row, "reason"),
        )
        key = _observation_key(missing)
        if key in keys:
            raise ValueError(
                "duplicate missing observation or collision with a completed evaluation"
            )
        keys.add(key)
        result.append(missing)
    return tuple(result)


def _validate_collection(
    collection: Mapping[str, Any], corpus: MemoryCorpus, memory_count: int
) -> None:
    agent = corpus.agent
    agent_rows = v.required(collection, "agents")
    if (
        not isinstance(agent_rows, list)
        or len(agent_rows) != 1
        or not isinstance(agent_rows[0], dict)
    ):
        raise ValueError("collection agents must contain exactly one agent identity")
    if v.string(agent_rows[0], "agent_config") != _AGENT_CONFIGS[agent]:
        raise ValueError(f"collection agent identity does not match {agent}")
    for field, expected in (
        ("branch_decision_idx", 1),
        ("read_cap", 1),
        ("max_memory_subset_size_observed", 2),
    ):
        if v.integer(collection, field) != expected:
            raise ValueError(f"unsupported collection {field}")
    if v.string(collection, "pool_policy") != "contriever_top50":
        raise ValueError("unsupported collection pool_policy")
    excluded = v.strings(collection, "excluded_parent_ids_without_branch_context")
    parents = {
        parent
        for context in corpus.contexts.values()
        for parent in context.parent_episode_ids
    }
    if parents.intersection(excluded):
        raise ValueError("excluded parent IDs must not appear in a branch context")
    inventory = v.mapping(collection, "inventory")
    if v.string(inventory, "dataset") != f"hotpotqa-{agent}":
        raise ValueError("collection inventory has the wrong agent dataset")
    phases = Counter(row.collection_phase for row in corpus.evaluations)
    counts = {
        "tasks": len(corpus.task_ids),
        "contexts": len(corpus.contexts),
        "parent_trajectories": len(parents) + len(excluded),
        "evaluations": len(corpus.evaluations),
        "original_evaluations": phases["original"],
        "extension_evaluations": phases["reranker_extension"],
        "scheduled_missing": len(corpus.missing_evaluations),
        "memory_pool_size": 50,
        "shared_memory_store_size": memory_count,
    }
    for field, expected in counts.items():
        if v.integer(inventory, field) != expected:
            raise ValueError(
                f"collection inventory {field} disagrees with loaded rows for {agent}"
            )
    if "evaluations_by_subset_size" in collection:
        declared = v.mapping(collection, "evaluations_by_subset_size")
        actual = Counter(
            str(len(row.selected_memory_ids)) for row in corpus.evaluations
        )
        if any(
            v.integer(declared, str(size)) != actual[str(size)] for size in range(3)
        ):
            raise ValueError(
                "collection evaluations_by_subset_size disagrees with loaded rows"
            )


def load_memory_dataset(
    path: str | PathLike[str], *, expected_sha256: str | None = None
) -> MemoryDataset:
    """Verify and load both recorded agent corpora, with no reward filtering.

    A checksum supplied by the caller pins the complete ZIP; the included
    SHA256SUMS always validates every member. Checksums provide integrity, not
    proof of publisher identity. Only an explicit field allowlist enters the
    returned data types; use ``dataset.query`` for sanitized selector inputs.
    """
    with VerifiedMemoryArchive(path, expected_sha256=expected_sha256) as archive:
        memories = _memories(archive)
        source_ids = tuple(
            sorted({memory.source_task_id for memory in memories.values()})
        )
        corpora: dict[str, MemoryCorpus] = {}
        for agent in _AGENTS:
            splits = archive.json_document(f"datasets/{agent}/splits.json")
            task_ids = v.strings(splits, "task_ids", nonempty=True)
            overlap = v.strings(splits, "memory_source_task_overlap")
            if set(overlap) != set(task_ids).intersection(source_ids):
                raise ValueError(
                    f"{agent} memory-source task overlap disagrees with actual memory provenance"
                )
            contexts = _contexts(archive, agent, memories, task_ids)
            evaluations, keys = _evaluations(archive, agent, contexts)
            corpus = MemoryCorpus(
                agent=agent,
                contexts=contexts,
                evaluations=evaluations,
                missing_evaluations=_missing(archive, agent, contexts, keys),
                task_ids=task_ids,
                source_overlap_task_ids=overlap,
            )
            _validate_collection(
                archive.json_document(f"datasets/{agent}/collection.json"),
                corpus,
                len(memories),
            )
            corpora[agent] = corpus
        if set(corpora["deepseek"].task_ids) != set(corpora["sol"].task_ids):
            raise ValueError("agent corpora must share the same task roster")
        return MemoryDataset(
            release_name=archive.release_name,
            archive_sha256=archive.archive_sha256,
            file_sha256=archive.file_sha256,
            memories=memories,
            corpora=corpora,
            source_task_ids=source_ids,
        )
