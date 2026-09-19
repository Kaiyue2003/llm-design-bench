"""Outcome-blind memory baselines, separate from continuous BBO optimizers."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence

from llm_design_bench.evaluation.memory_replay_types import MemoryDecision
from llm_design_bench.tasks.memory_actions import canonical_memory_actions
from llm_design_bench.tasks.memory_types import MemoryQuery

MEMORY_BASELINE_IDS = ("empty", "rank1", "top2", "uniform")
MEMORY_BASELINE_VERSION = "memory-outcome-blind-baselines-v1"


def select_memory_baseline(
    queries: Sequence[MemoryQuery],
    *,
    method_id: str,
    method_seed: int = 0,
) -> tuple[MemoryDecision, ...]:
    """Choose from public actions only, independent of query order or sharding.

    Uniform uses a private per-context PRNG, not global RNG state. Its seed is a
    hash of the baseline version, method seed, agent, and context ID. Deterministic
    baselines accept seeds for identity, but do not create new environment runs.
    """
    if method_id not in MEMORY_BASELINE_IDS:
        raise ValueError(f"unknown memory baseline: {method_id}")
    if type(method_seed) is not int or method_seed < 0:
        raise ValueError("method_seed must be a nonnegative integer, not boolean")
    result = []
    identities = set()
    for query in queries:
        if (
            type(query) is not MemoryQuery
            or type(query.agent) is not str
            or not query.agent
            or type(query.context_id) is not str
            or not query.context_id
        ):
            raise ValueError("baseline requires typed queries with string identities")
        identity = (query.agent, query.context_id)
        if identity in identities:
            raise ValueError("duplicate baseline query")
        identities.add(identity)
        actions = canonical_memory_actions(query)
        if method_id == "uniform":
            encoded = json.dumps(
                [MEMORY_BASELINE_VERSION, method_seed, *identity],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
            seed = int.from_bytes(hashlib.sha256(encoded).digest(), "big")
            action_index = random.Random(seed).randrange(len(actions))
        else:
            action_index = {"empty": 0, "rank1": 1, "top2": 9}[method_id]
        result.append(MemoryDecision(*identity, actions[action_index]))
    return tuple(sorted(result, key=lambda row: (row.agent, row.context_id)))
