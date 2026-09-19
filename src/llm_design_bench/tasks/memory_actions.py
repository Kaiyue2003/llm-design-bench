"""Public, outcome-free action support for the memory canonical10 task."""

from __future__ import annotations

from llm_design_bench.tasks.memory_types import MemoryQuery

MEMORY_ACTION_SPACE_ID = "memory-canonical10-v1"
CANONICAL_MEMORY_ACTION_RANKS = ((), *((rank,) for rank in range(1, 9)), (1, 2))


def canonical_memory_actions(query: MemoryQuery) -> tuple[tuple[str, ...], ...]:
    """Map public one-based pool ranks to legal ordered memory ID tuples."""
    ids = tuple(candidate.memory_id for candidate in query.candidates)
    if (
        len(ids) != 50
        or any(type(value) is not str or not value for value in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("canonical10 requires the original 50 unique candidate IDs")
    return tuple(
        tuple(ids[rank - 1] for rank in action)
        for action in CANONICAL_MEMORY_ACTION_RANKS
    )


def validate_memory_action(query: MemoryQuery, selected: tuple[str, ...]) -> None:
    if (
        type(selected) is not tuple
        or any(type(value) is not str for value in selected)
        or selected not in canonical_memory_actions(query)
    ):
        raise ValueError("selection is not an ordered canonical10 action")
