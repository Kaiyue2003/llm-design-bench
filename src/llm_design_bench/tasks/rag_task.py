"""HotpotQA RAG configuration task (rag-v1) behind the package Task protocol."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from llm_design_bench.problem import TaskDescription
from llm_design_bench.types import CandidateBatch

from . import rag_spec as spec
from .rag_harness import evaluate, vllm_generator


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class RagTask:
    """Offline RAG configuration optimization on HotpotQA.

    A design is a point in [0, 1]^11 that ``rag_spec.decode_unit_designs`` maps to a retrieval configuration;
    its utility is the official answer F1 of the frozen generator on 500 questions. ``logged_x`` / ``logged_y``
    are the released low half of the 2,000 evaluated designs (``root/release.jsonl``). ``predict`` runs the
    live harness on ``root``'s retrieval cache and, unless ``generate`` is given, loads the pinned generator
    with vLLM, which needs a GPU.
    """

    name = "rag-hotpotqa"
    mixture_dim = spec.DIMENSION
    design_bounds = spec.DESIGN_BOUNDS
    target_model_scale = 1.0
    target_training_steps = 1.0
    description = TaskDescription(
        summary=(
            "Choose a retrieval configuration for multi-hop question answering. Each "
            "row represents one configuration evaluated with the same frozen generator. "
            "All inputs are unit coordinates. Route weights switch off near zero and "
            "otherwise increase logarithmically."
        ),
        design_variables=(
            "BM25 term-frequency saturation.",
            "BM25 document length normalization.",
            "Weight of BM25 retrieval.",
            "Weight of sparse neural retrieval.",
            "Weight of the large dense encoder.",
            "Weight of hypothetical-document retrieval.",
            "Score normalization, in order: raw, min-max, z-score or reciprocal rank.",
            "Embedding dimension of the large dense encoder, in increasing bins.",
            "Number of passages reranked, in increasing bins.",
            "Reranker weight relative to fused retrieval scores.",
            "Number of passages shown to the generator, in increasing bins.",
        ),
        context_variables=("Unused model scale.", "Unused training steps."),
        utility="Mean answer F1 across the fixed questions. Higher is better.",
    )

    def __init__(self, root: str | Path, generate: Callable[..., list[str]] | None = None) -> None:
        self.root = Path(root)
        rows = _read_jsonl(self.root / "release.jsonl")
        self._logged_x = self.at_target_fidelity(np.array([r["unit"] for r in rows]))
        self.validate(self._logged_x)
        self._logged_y = np.array([r["f1"] for r in rows], dtype=float)
        if self._logged_y.shape != (len(rows),) or not np.all(
            (self._logged_y >= 0) & (self._logged_y <= 1)
        ):
            raise ValueError("Each released configuration requires one F1 score in [0, 1]")
        self._generate = generate
        self._harness: tuple | None = None
        self.memo: dict = {}  # (question id, ordered passage ids) -> answer, shared by every predict call

    @property
    def logged_x(self) -> CandidateBatch:
        return self._logged_x

    @property
    def logged_y(self) -> np.ndarray:
        return self._logged_y

    def at_target_fidelity(self, designs: np.ndarray) -> CandidateBatch:
        return CandidateBatch.at_fidelity(designs, self.target_model_scale, self.target_training_steps)

    def validate(self, batch: CandidateBatch) -> None:
        designs = np.asarray(batch.mixtures, dtype=float)
        if designs.ndim != 2 or designs.shape[1] != self.mixture_dim:
            raise ValueError(f"designs must have shape (n, {self.mixture_dim})")
        if not np.all(np.isfinite(designs)):
            raise ValueError("designs must be finite")
        if np.any(designs < self.design_bounds[:, 0]) or np.any(designs > self.design_bounds[:, 1]):
            raise ValueError("designs are outside the task bounds")

    def predict(self, batch: CandidateBatch) -> np.ndarray:
        self.validate(batch)
        if self._harness is None:
            cache = dict(np.load(self.root / "cache.npz"))
            self._harness = (cache, _read_jsonl(self.root / "questions.jsonl"), _read_jsonl(self.root / "corpus.jsonl"))
        if self._generate is None:
            self._generate = vllm_generator(*spec.MODELS["generator"])
        scores = evaluate(spec.decode_unit_designs(batch.mixtures), *self._harness, self._generate, self.memo)
        return np.array([s["f1"] for s in scores])

    def cost(self, batch: CandidateBatch) -> np.ndarray:
        self.validate(batch)
        return np.ones(len(batch), dtype=float)

    @staticmethod
    def normalize(y: np.ndarray) -> dict[str, np.ndarray]:
        """Design-Bench normalized score, and the share of the gap from the best released F1 to y_max closed."""

        y, d = np.asarray(y, dtype=float), spec.OFFLINE_DATA
        return {
            "normalized": (y - d["y_min"]) / (d["y_max"] - d["y_min"]),
            "gap_closed": (y - d["d_best"]) / (d["y_max"] - d["d_best"]),
        }
