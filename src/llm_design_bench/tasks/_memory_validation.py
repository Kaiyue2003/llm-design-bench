"""Strict validation helpers for the recorded memory-retrieval release."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any


def required(row: Mapping[str, Any], key: str) -> Any:
    if key not in row:
        raise ValueError(f"missing required field {key!r}")
    return row[key]


def string(row: Mapping[str, Any], key: str, *, empty: bool = False) -> str:
    value = required(row, key)
    if not isinstance(value, str) or (not empty and not value):
        raise ValueError(f"{key} must be {'a' if empty else 'a nonempty'} string")
    return value


def integer(row: Mapping[str, Any], key: str, *, minimum: int = 0) -> int:
    value = required(row, key)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}")
    return value


def number(row: Mapping[str, Any], key: str, *, low: float, high: float) -> float:
    value = required(row, key)
    if type(value) not in (int, float):
        raise ValueError(f"{key} must be a finite number in [{low}, {high}]")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{key} must be finite") from exc
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{key} must be a finite number in [{low}, {high}]")
    return value


def strings(
    row: Mapping[str, Any], key: str, *, nonempty: bool = False
) -> tuple[str, ...]:
    value = required(row, key)
    if not isinstance(value, list) or any(
        not isinstance(x, str) or not x for x in value
    ):
        raise ValueError(f"{key} must be a list of nonempty strings")
    if len(set(value)) != len(value):
        raise ValueError(f"{key} contains duplicate IDs")
    if nonempty and not value:
        raise ValueError(f"{key} must not be empty")
    return tuple(value)


def mapping(row: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = required(row, key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be an object")  # noqa: TRY004 - invalid serialized data
    return value


def agent_id(row: Mapping[str, Any], key: str, agent: str) -> str:
    value = string(row, key)
    if not value.startswith(f"{agent}:") or value == f"{agent}:":
        raise ValueError(f"{key} must use the {agent!r} agent prefix")
    return value


def choice(row: Mapping[str, Any], key: str, choices: tuple[str, ...]) -> str:
    value = string(row, key)
    if value not in choices:
        raise ValueError(f"unsupported {key}: {value!r}; expected one of {choices}")
    return value
