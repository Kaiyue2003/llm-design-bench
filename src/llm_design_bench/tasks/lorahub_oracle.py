"""Evaluator-only FLAN-T5 inference. Share the model, never candidate scores."""

import json
from pathlib import Path

import numpy as np
import torch

from llm_design_bench.tasks.lorahub import (
    DIMENSION,
    QUESTIONS,
    validate_weights,
)
from llm_design_bench.tasks.lorahub_assets import (
    LOCK,
    adapter_paths,
    bbh_examples,
    snapshot,
)

PROMPTS = {
    "date": "Infer the date from context.\n\nQ: {text}\nA:",
    "color": (
        "Answer extremely simple questions about the colors of objects on a surface.\n\n"
        "Q: {text}\nA:"
    ),
}


def normalize(text: str) -> str:
    return text.strip().lower().replace(".", "")


def generate(model, batch, *, trace: bool = False):
    return model.generate(
        **batch,
        do_sample=False,
        num_beams=1,
        max_new_tokens=8,
        return_dict_in_generate=trace,
        output_logits=trace,
    )


def validate_config(config):
    expected = {
        "base_model_name_or_path": LOCK["base"].split("@")[0],
        "r": 16,
        "lora_alpha": 32,
        "peft_type": "LORA",
        "bias": "none",
        "task_type": "SEQ_2_SEQ_LM",
    }
    if (
        any(config.get(k) != v for k, v in expected.items())
        or set(config["target_modules"]) != {"q", "v"}
        or any(
            config.get(k)
            for k in (
                "use_rslora",
                "use_dora",
                "modules_to_save",
                "rank_pattern",
                "alpha_pattern",
                "fan_in_fan_out",
            )
        )
    ):
        raise ValueError(f"Incompatible LoRA config: {config}")


def targets(model):
    slots = {}
    for name, module in model.named_modules():
        if not hasattr(module, "lora_A"):
            continue
        if name.split(".")[-1] not in {"q", "v"} or module.scaling["default"] != 2:
            raise ValueError(f"Unexpected PEFT layer {name}")
        for side in ("lora_A", "lora_B"):
            slots[f"{name}.{side}.weight"] = getattr(module, side)["default"].weight
    return slots


class Fusion:
    """One row per expert, concatenating all A and B matrices in PEFT key order."""

    def __init__(self, slots, count):
        self.slots = slots
        self.sizes = [p.numel() for p in slots.values()]
        first = next(iter(slots.values()))
        self.bank = torch.empty((count, sum(self.sizes)), device=first.device, dtype=first.dtype)

    def load(self, i, state):
        if state.keys() != self.slots.keys():
            raise ValueError(f"LoRA key mismatch at {i}")
        for key, param in self.slots.items():
            if state[key].shape != param.shape:
                raise ValueError(f"Shape mismatch at {i} for {key}")
        flat = torch.cat([state[k].flatten() for k in self.slots])
        if not torch.isfinite(flat).all():
            raise ValueError(f"Non-finite weights at {i}")
        self.bank[i].copy_(flat)

    @torch.no_grad()
    def apply(self, w):
        if w.shape != (len(self.bank),) or not torch.isfinite(w).all():
            raise ValueError("Expected one finite weight per expert")
        mixed = w.to(self.bank) @ self.bank
        torch._foreach_copy_(
            list(self.slots.values()),
            [v.view_as(p) for v, p in zip(mixed.split(self.sizes), self.slots.values())],
        )


def install(base, paths):
    from peft import PeftModel

    if len(paths) != DIMENSION:
        raise ValueError("Incomplete LoRA pool")
    for path in paths:
        validate_config(json.loads((path / "adapter_config.json").read_bytes()))
    model = PeftModel.from_pretrained(
        base, str(paths[0]), local_files_only=True, autocast_adapter_dtype=False
    ).eval()
    slots = targets(model)
    if len(slots) != 288 or any(
        tuple(p.shape) != ((16, 1024) if ".lora_A." in k else (1024, 16)) for k, p in slots.items()
    ):
        raise ValueError("Expected 144 q/v projections of FLAN-T5-large")
    fusion = Fusion(slots, DIMENSION)
    for i, path in enumerate(paths):
        file = path / "adapter_model.bin"
        state = torch.load(file, map_location="cpu", weights_only=True)
        fusion.load(i, state)
        if (i + 1) % 20 == 0 or i == DIMENSION - 1:
            print(f"Validated {i + 1}/{DIMENSION} adapters", flush=True)
    return model, fusion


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

        if transformers.__version__ != "4.50.3":
            raise RuntimeError("Use transformers==4.50.3 for the verified T5 padding masks")
        paths = adapter_paths(self.adapter_root)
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
        weights = np.asarray(weights)
        validate_weights(weights)
        if name not in self.inputs:
            examples = bbh_examples(self.bbh, name)
            if self.model is None:
                self._load()
            batch = self.tokenizer(
                [PROMPTS[name].format(text=text) for text, _ in examples],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)
            self.inputs[name] = examples, batch
        examples, batch = self.inputs[name]
        accuracies = []
        for w in weights:
            self.fusion.apply(torch.tensor(w))
            predictions = []
            for start in range(0, len(examples), self.batch_size):
                chunk = {k: v[start : start + self.batch_size] for k, v in batch.items()}
                ids = generate(self.model, chunk)
                predictions.extend(self.tokenizer.batch_decode(ids, skip_special_tokens=True))
            matches = sum(
                normalize(answer) == normalize(target)
                for (_, target), answer in zip(examples, predictions, strict=True)
            )
            accuracies.append(matches / len(examples))
        return np.asarray(accuracies, dtype=np.float64)
