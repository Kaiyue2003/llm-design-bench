"""Single-fidelity LoRAHub tasks backed by the bundled log or a frozen visible split."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from llm_design_bench.problem import TaskDescription
from llm_design_bench.tasks.base import MetricSpec
from llm_design_bench.types import CandidateBatch


@dataclass(frozen=True)
class LoRAHubTaskSpec:
    """Names used by the registry, BBH source files and reports."""

    key: str
    bbh_name: str
    display_name: str
    metric_name: str
    score_column_name: str
    discrete_questions: int | None = None

    @property
    def task_id(self) -> str:
        return f"lorahub_{self.key}"

    @property
    def registry_name(self) -> str:
        return f"lorahub-{self.key}"

    @property
    def score_column(self) -> str:
        return self.score_column_name

    @property
    def metric(self) -> MetricSpec:
        return MetricSpec(self.metric_name, self.score_column, True)

    def description(self) -> TaskDescription:
        objective = {
            "date": "answering questions about dates",
            "color": "reasoning about colored objects",
            "dialogsum": "summarizing dialogues",
        }[self.key]
        metric = (
            "mean ROUGE-L F1 across dialogues and references"
            if self.key == "dialogsum" else "exact-match accuracy"
        )
        return TaskDescription(
            summary=(
                f"Combine low-rank adapters for {objective}. Each row specifies one "
                "set of signed weights applied to the adapter factors. The model "
                "and evaluation examples are fixed across configurations."
            ),
            design_variables=tuple(
                f"Coefficient of adapter {i + 1} in the fixed adapter order."
                for i in range(DIMENSION)
            ),
            context_variables=("Unused model scale.", "Unused training steps."),
            utility=f"Min-max normalized {metric}. Higher is better.",
        )

    @property
    def category(self) -> str:
        return "summarization" if self.key == "dialogsum" else "bbh"

    @property
    def category_display_name(self) -> str:
        return "Summarization" if self.key == "dialogsum" else "BIG-Bench Hard"


LORAHUB_TASKS = {
    spec.key: spec
    for spec in (
        LoRAHubTaskSpec(
            "date", "date_understanding", "LoRAHub Date",
            "exact_match_accuracy", "date_accuracy", 250,
        ),
        LoRAHubTaskSpec(
            "color", "reasoning_about_colored_objects", "LoRAHub Color",
            "exact_match_accuracy", "color_accuracy", 250,
        ),
        LoRAHubTaskSpec(
            "dialogsum", "dialogsum", "LoRAHub DialogSum",
            "rougeL_f1", "dialogsum_rougeL_f1",
        ),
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
BUNDLED_SHA256 = "6a7716dc32d938f36f3af809150d713f5345658565e354d4025f10875d171bcd"
Oracle = Callable[[str, np.ndarray], np.ndarray]


def validate_scores(
    values: np.ndarray, count: int, *, discrete_questions: int | None = None
) -> None:
    if (
        values.shape != (count,)
        or not np.isfinite(values).all()
        or np.any((values < 0) | (values > 1))
        or (
            discrete_questions is not None
            and not np.allclose(
                values * discrete_questions,
                np.rint(values * discrete_questions),
                rtol=0,
                atol=1e-10,
            )
        )
    ):
        kind = (
            f"exact-match accuracies on {discrete_questions} questions"
            if discrete_questions is not None
            else "scores in [0, 1]"
        )
        raise ValueError(f"Expected {count} {kind}")


def validate_accuracy(values: np.ndarray, count: int) -> None:
    """Backward-compatible validator for exact-match LoRAHub tasks."""
    validate_scores(values, count, discrete_questions=QUESTIONS)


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


def bottom40(
    raw: np.ndarray, *, discrete_questions: int | None = QUESTIONS
) -> tuple[np.ndarray, dict]:
    """Keep exactly 4,000 rows, sampling boundary ties independently of method seeds."""
    validate_scores(raw, TOTAL, discrete_questions=discrete_questions)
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
        self.description = self.spec.description()
        self.name = self.spec.task_id
        self.display_name = self.spec.display_name
        self.metric = self.spec.metric
        self.category = self.spec.category
        self.category_display_name = self.spec.category_display_name
        self.design_bounds = np.tile([-BOUND, BOUND], (DIMENSION, 1))
        self._oracle = oracle
        self.root = Path(data_root).expanduser().resolve() if data_root is not None else None
        if self.root is None:
            with open_bundled_log() as log:
                raw = log[self.spec.score_column]
                ids, _ = bottom40(raw, discrete_questions=self.spec.discrete_questions)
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
        validate_scores(raw, len(batch), discrete_questions=self.spec.discrete_questions)
        return raw

    def reference(self) -> np.ndarray:
        """Evaluator-only raw scores. Never included in OfflineProblem."""
        if self.root is None:
            with open_bundled_log() as log:
                raw = log[self.spec.score_column]
        else:
            raw = np.load(self.root / "evaluator" / f"{self.task}.npy", allow_pickle=False)
        validate_scores(raw, TOTAL, discrete_questions=self.spec.discrete_questions)
        if raw.min() == raw.max():
            raise ValueError("Degenerate LoRAHub reference")
        return raw

    def predict(self, batch: CandidateBatch) -> np.ndarray:
        """Return full-reference min-max utility, including extrapolation above 1."""
        reference = self.reference()
        return normalize_accuracy(self.accuracy(batch), reference)
