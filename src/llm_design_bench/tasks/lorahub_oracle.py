"""Evaluator-only FLAN-T5 inference. Share the model, never candidate scores."""

from pathlib import Path

import numpy as np
import torch

from llm_design_bench.tasks.lorahub import (
    DIMENSION,
    LORAHUB_TASKS,
    QUESTIONS,
    validate_weights,
)


class BBHOracle:
    def __init__(
        self,
        bbh: str | Path,
        *,
        adapter_root: str | Path | None = None,
        device: str | torch.device = "cuda",
        batch_size: int = QUESTIONS,
    ) -> None:
        if not 1 <= batch_size <= QUESTIONS:
            raise ValueError(f"Expected batch_size in [1, {QUESTIONS}]")
        self.bbh = Path(bbh)
        self.adapter_root = Path(adapter_root) if adapter_root is not None else None
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.model = None
        self.inputs = {}

    def _load(self) -> None:
        import transformers
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        from experiments.lorahub.assets import LOCK, adapter_dir, snapshot, verify_files
        from experiments.lorahub.evaluator import install

        if transformers.__version__ != "4.50.3":
            raise RuntimeError("Use transformers==4.50.3 for the verified T5 padding masks")
        paths = (
            [adapter_dir(self.adapter_root, i) for i in range(DIMENSION)]
            if self.adapter_root
            else [snapshot(ref) for ref in LOCK["adapters"]]
        )
        verify_files(paths)
        root = snapshot(LOCK["base"])
        self.tokenizer = AutoTokenizer.from_pretrained(
            root, local_files_only=True, truncation_side="right"
        )
        dtype = torch.float32 if self.device.type == "cpu" else torch.bfloat16
        base = (
            AutoModelForSeq2SeqLM.from_pretrained(
                root, local_files_only=True, torch_dtype=dtype, low_cpu_mem_usage=True
            )
            .to(self.device)
            .eval()
        )
        self.model, self.fusion = install(base, paths)

    @torch.inference_mode()
    def __call__(self, name: str, weights: np.ndarray) -> np.ndarray:
        from experiments.lorahub.assets import bbh_examples
        from experiments.lorahub.evaluator import generate, score, tokenize

        task = LORAHUB_TASKS[name].bbh_name
        weights = np.asarray(weights)
        validate_weights(weights)
        if task not in self.inputs:
            examples = bbh_examples(self.bbh, task)
            if self.model is None:
                self._load()
            batch = tokenize(self.tokenizer, {task: examples}, self.device)[task]
            self.inputs[task] = examples, batch
        examples, batch = self.inputs[task]
        accuracies = []
        for w in weights:
            self.fusion.apply(torch.tensor(w))
            predictions = []
            for start in range(0, len(examples), self.batch_size):
                chunk = {k: v[start : start + self.batch_size] for k, v in batch.items()}
                ids = generate(self.model, chunk, task)
                predictions.extend(self.tokenizer.batch_decode(ids, skip_special_tokens=True))
            accuracies.append(score(task, examples, predictions)["score"])
        return np.asarray(accuracies, dtype=np.float64)
