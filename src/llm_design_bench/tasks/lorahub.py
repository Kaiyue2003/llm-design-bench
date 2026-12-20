"""Single-fidelity LoRAHub tasks backed by the bundled log or a frozen visible split."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from llm_design_bench.tasks.base import MetricSpec
from llm_design_bench.types import CandidateBatch


@dataclass(frozen=True)
class LoRAHubTaskSpec:
    """Names used by the registry, BBH source files and reports."""

    key: str
    bbh_name: str
    display_name: str

    @property
    def task_id(self) -> str:
        return f"lorahub_{self.key}"

    @property
    def registry_name(self) -> str:
        return f"lorahub-{self.key}"

    @property
    def score_column(self) -> str:
        return f"{self.key}_accuracy"


LORAHUB_TASKS = {
    spec.key: spec
    for spec in (
        LoRAHubTaskSpec("date", "date_understanding", "LoRAHub Date"),
        LoRAHubTaskSpec("color", "reasoning_about_colored_objects", "LoRAHub Color"),
    )
}
TASKS = tuple(LORAHUB_TASKS)
DIMENSION = 196
BOUND = 0.2
TOTAL = 10_000
VISIBLE = 4_000
QUESTIONS = 250
TIE_SEED = 43
BUNDLED_LOG = Path(__file__).with_name("lorahub_10k.npz")
BUNDLED_SHA256 = "07c7312ca8779dad4f0586ecc04087d18947693f22953a1c631ac7f3484d3fa2"
Oracle = Callable[[str, np.ndarray], np.ndarray]


def validate_accuracy(values: np.ndarray, count: int) -> None:
    if (
        values.shape != (count,)
        or not np.isfinite(values).all()
        or np.any((values < 0) | (values > 1))
        or not np.allclose(values * QUESTIONS, np.rint(values * QUESTIONS), rtol=0, atol=1e-10)
    ):
        raise ValueError(f"Expected {count} exact-match accuracies on {QUESTIONS} questions")


def normalize_accuracy(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Use the full task log, allowing scores beyond its observed range."""
    width = np.ptp(reference)
    if width <= 0:
        raise ValueError("Degenerate LoRAHub reference")
    return (values - reference.min()) / width


def validate_weights(weights: np.ndarray) -> None:
    if (
        weights.ndim != 2
        or weights.shape[1] != DIMENSION
        or not len(weights)
        or not np.isfinite(weights).all()
        or np.any(np.abs(weights) > BOUND)
    ):
        raise ValueError(f"Expected finite {DIMENSION}-dimensional weights in [{-BOUND}, {BOUND}]")


def bottom40(raw: np.ndarray) -> tuple[np.ndarray, dict]:
    """Keep exactly 4,000 rows, sampling boundary ties independently of method seeds."""
    validate_accuracy(raw, TOTAL)
    cutoff = np.partition(raw, VISIBLE - 1)[VISIBLE - 1]
    below = np.flatnonzero(raw < cutoff)
    tied = np.flatnonzero(raw == cutoff)
    if not len(below) or cutoff >= raw.max():
        raise ValueError("Need variable visible utility and hidden higher scores")
    count = VISIBLE - len(below)
    rng = np.random.Generator(np.random.PCG64(TIE_SEED))
    ids = np.sort(np.concatenate((below, rng.choice(tied, count, replace=False))))
    return ids, {
        "cutoff": float(cutoff),
        "ties": len(tied),
        "selected_ties": count,
        "minimum": float(raw.min()),
        "maximum": float(raw.max()),
    }


def open_bundled_log() -> np.lib.npyio.NpzFile:
    """Verify the original row alignment and scores before opening the NumPy archive."""
    with BUNDLED_LOG.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != BUNDLED_SHA256:
            raise ValueError("Bundled LoRAHub log checksum mismatch")
    return np.load(BUNDLED_LOG, allow_pickle=False)


class LoRAHubTask:
    """Expose only the task-specific Bottom 40% through logged_x and logged_y."""

    category = "bbh"
    category_display_name = "BIG-Bench Hard"
    max_training_steps = 1.0
    mixture_dim = DIMENSION
    target_model_scale = 1.0
    target_training_steps = 1.0

    def __init__(
        self, task: str, *, data_root: str | Path | None = None, oracle: Oracle | None = None
    ):
        if task not in TASKS:
            raise ValueError(f"Unknown LoRAHub task: {task}")
        self.task = task
        self.spec = LORAHUB_TASKS[task]
        self.name = self.spec.task_id
        self.display_name = self.spec.display_name
        self.metric = MetricSpec("exact_match_accuracy", self.spec.score_column, True)
        self.design_bounds = np.tile([-BOUND, BOUND], (DIMENSION, 1))
        self._oracle = oracle
        self.root = Path(data_root).expanduser().resolve() if data_root is not None else None
        if self.root is None:
            with open_bundled_log() as log:
                raw = log[self.spec.score_column]
                ids, _ = bottom40(raw)
                # Advanced indexing copies selected designs, releasing the full log.
                designs = log["designs"][ids]
                utility = normalize_accuracy(raw[ids], raw)
        else:
            with np.load(self.root / "visible" / f"{task}.npz", allow_pickle=False) as data:
                if data["task"].item() != task:
                    raise ValueError("Wrong LoRAHub task")
                designs, utility = data["designs"], data["utility"]
        if designs.shape != (VISIBLE, DIMENSION):
            raise ValueError("Wrong LoRAHub design shape")
        self._logged_x = self.at_target_fidelity(designs)
        self._logged_y = utility
        y = self.logged_y
        if y.shape != (VISIBLE,) or not np.isfinite(y).all() or y.min() != 0 or not 0 < y.max() < 1:
            raise ValueError("Invalid normalized Bottom 40% utility")

    @property
    def logged_x(self) -> CandidateBatch:
        return self._logged_x

    @property
    def logged_y(self) -> np.ndarray:
        return self._logged_y

    def validate(self, batch: CandidateBatch) -> None:
        validate_weights(batch.mixtures)
        for context, target in (
            (batch.model_scales, self.target_model_scale),
            (batch.training_steps, self.target_training_steps),
        ):
            if context.shape != (len(batch),) or not np.all(context == target):
                raise ValueError("LoRAHub uses a single fixed fidelity")

    def at_target_fidelity(self, designs: np.ndarray) -> CandidateBatch:
        batch = CandidateBatch.at_fidelity(
            designs, self.target_model_scale, self.target_training_steps
        )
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
        """Evaluator-only raw scores. Never included in OfflineProblem."""
        if self.root is None:
            with open_bundled_log() as log:
                raw = log[self.spec.score_column]
        else:
            raw = np.load(self.root / "evaluator" / f"{self.task}.npy", allow_pickle=False)
        validate_accuracy(raw, TOTAL)
        if raw.min() == raw.max():
            raise ValueError("Degenerate LoRAHub reference")
        return raw

    def predict(self, batch: CandidateBatch) -> np.ndarray:
        """Return full-reference min-max utility, including extrapolation above 1."""
        reference = self.reference()
        return normalize_accuracy(self.accuracy(batch), reference)
