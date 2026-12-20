"""Single-fidelity LoRAHub tasks. Optimizers only need the visible archive."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from llm_design_bench.types import CandidateBatch

TASKS = ("date", "color")
DIMENSION = 196
BOUND = 0.2
TOTAL = 10_000
VISIBLE = 4_000
QUESTIONS = 250
Oracle = Callable[[str, np.ndarray], np.ndarray]


def validate_accuracy(values: np.ndarray, count: int) -> None:
    if (
        values.shape != (count,)
        or not np.isfinite(values).all()
        or np.any((values < 0) | (values > 1))
        or not np.allclose(values * QUESTIONS, np.rint(values * QUESTIONS), rtol=0, atol=1e-10)
    ):
        raise ValueError(f"Expected {count} exact-match accuracies on {QUESTIONS} questions")


class LoRAHubTask:
    mixture_dim = DIMENSION
    target_model_scale = 1.0
    target_training_steps = 1.0

    def __init__(self, task: str, *, data_root: str | Path, oracle: Oracle | None = None):
        if task not in TASKS:
            raise ValueError(f"Unknown LoRAHub task: {task}")
        self.task = task
        self.name = f"lorahub_{task}"
        self.design_bounds = np.tile([-BOUND, BOUND], (DIMENSION, 1))
        self._oracle = oracle
        self.root = Path(data_root)
        with np.load(self.root / "visible" / f"{task}.npz", allow_pickle=False) as data:
            designs = data["designs"]
            if data["task"].item() != task or designs.shape != (VISIBLE, DIMENSION):
                raise ValueError("Wrong LoRAHub task or design shape")
            self.logged_x = self.at_target_fidelity(designs)
            self.logged_y = data["utility"]
        y = self.logged_y
        if y.shape != (VISIBLE,) or not np.isfinite(y).all() or not 0 == y.min() < y.max() < 1:
            raise ValueError("Invalid normalized Bottom 40% utility")

    def validate(self, batch: CandidateBatch) -> None:
        x = batch.mixtures
        if (
            x.ndim != 2
            or x.shape[1] != DIMENSION
            or not len(x)
            or not np.isfinite(x).all()
            or np.any(np.abs(x) > BOUND)
        ):
            raise ValueError("Expected finite 196-dimensional weights in [-0.2, 0.2]")
        for context in (batch.model_scales, batch.training_steps):
            if context.shape != (len(x),) or not np.all(context == 1):
                raise ValueError("LoRAHub uses a single fixed fidelity")

    def at_target_fidelity(self, designs: np.ndarray) -> CandidateBatch:
        batch = CandidateBatch.at_fidelity(designs, 1.0, 1.0)
        self.validate(batch)
        return batch

    def cost(self, batch: CandidateBatch) -> np.ndarray:
        self.validate(batch)
        return np.ones(len(batch))

    def accuracy(self, batch: CandidateBatch) -> np.ndarray:
        self.validate(batch)
        if self._oracle is None:
            raise RuntimeError("Scoring requires the evaluator-side BBHOracle")
        raw = np.asarray(self._oracle(self.task, batch.mixtures), dtype=np.float64)
        validate_accuracy(raw, len(batch))
        return raw

    def reference(self) -> np.ndarray:
        raw = np.load(self.root / "evaluator" / f"{self.task}.npy", allow_pickle=False)
        validate_accuracy(raw, TOTAL)
        if raw.min() == raw.max():
            raise ValueError("Degenerate LoRAHub reference")
        return raw

    def predict(self, batch: CandidateBatch) -> np.ndarray:
        """Return full-reference min-max utility, including extrapolation above 1."""
        reference = self.reference()
        return (self.accuracy(batch) - reference.min()) / np.ptp(reference)
