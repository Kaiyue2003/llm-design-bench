"""GPU-resident LoRAHub factor fusion and fixed greedy generation."""
import json
import re

import torch
from peft import PeftModel
from rouge_score.rouge_scorer import RougeScorer

from .assets import COUNT, LOCK

LIMITS = {"date_understanding": 8, "reasoning_about_colored_objects": 8, "dialogsum": 64}
# LoRAHub v0.1 zero_shot.jsonl contexts wrap the raw BBH question and options.
PROMPTS = {
    "date_understanding": "Infer the date from context.\n\nQ: {text}\nA:",
    "reasoning_about_colored_objects": (
        "Answer extremely simple questions about the colors of objects on a surface.\n\n"
        "Q: {text}\nA:"
    ),
    "dialogsum": "Summarize the following dialogue:\n{text}\nSummary:",
}
MAX_INPUT = 512
EXPERTS = (0, 65, 130)
ROUGE = RougeScorer(["rougeL"], use_stemmer=False)


def normalize(text):
    return text.strip().lower().replace(".", "")


def score(task, examples, predictions):
    pairs = list(zip(examples, predictions, strict=True))
    if task == "dialogsum":
        scores = [ROUGE.score(target, p)["rougeL"].fmeasure for (_, target), p in pairs]
        invalid = sum(not re.search(r"[a-z0-9]", p.lower()) for p in predictions)
    else:
        scores = [normalize(p) == normalize(target) for (_, target), p in pairs]
        invalid = sum(normalize(p) not in re.findall(r"^\([a-z]\)", text.lower(), re.M)
                      for (text, _), p in pairs)
    return dict(score=sum(scores) / len(pairs), invalid=invalid,
                empty=sum(not p.strip() for p in predictions),
                unique_outputs=len(set(predictions)))


def validate_config(config):
    expected = dict(base_model_name_or_path=LOCK["base"].split("@")[0], r=16,
                    lora_alpha=32, peft_type="LORA", bias="none", task_type="SEQ_2_SEQ_LM")
    if (any(config.get(k) != v for k, v in expected.items())
            or set(config["target_modules"]) != {"q", "v"}
            or any(config.get(k) for k in ("use_rslora", "use_dora", "modules_to_save",
                                           "rank_pattern", "alpha_pattern", "fan_in_fan_out"))):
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
        torch._foreach_copy_(list(self.slots.values()),
                             [v.view_as(p) for v, p in zip(mixed.split(self.sizes),
                                                           self.slots.values())])


def install(base, paths):
    if len(paths) != COUNT:
        raise ValueError("Incomplete LoRA pool")
    for path in paths:
        validate_config(json.loads((path / "adapter_config.json").read_bytes()))
    model = PeftModel.from_pretrained(base, str(paths[EXPERTS[0]]), local_files_only=True,
                                      autocast_adapter_dtype=False).eval()
    slots = targets(model)
    if len(slots) != 288 or any(
        tuple(p.shape) != ((16, 1024) if ".lora_A." in k else (1024, 16))
        for k, p in slots.items()
    ):
        raise ValueError("Expected 144 q/v projections of FLAN-T5-large")
    fusion = Fusion(slots, COUNT)
    for i, path in enumerate(paths):
        file = path / "adapter_model.bin"
        state = torch.load(file, map_location="cpu", weights_only=True)
        fusion.load(i, state)
        if (i + 1) % 20 == 0 or i == COUNT - 1:
            print(f"Validated {i+1}/{COUNT} adapters", flush=True)
    return model, fusion


def tokenize(tokenizer, examples, device):
    return {task: tokenizer([PROMPTS[task].format(text=text) for text, _ in rows],
                            padding=True, truncation=True, max_length=MAX_INPUT,
                            return_tensors="pt").to(device)
            for task, rows in examples.items()}


def generate(model, batch, task, trace=False):
    result = model.generate(**batch, do_sample=False, num_beams=1, max_new_tokens=LIMITS[task],
                            return_dict_in_generate=trace, output_logits=trace)
    if trace:
        return result.sequences.cpu(), torch.stack(result.logits).cpu()
    return result


def compare(expected, actual):
    tokens, logits = expected
    other_tokens, other_logits = actual
    if not torch.equal(tokens, other_tokens):
        raise AssertionError("Greedy token mismatch")
    if not torch.isfinite(other_logits).all():
        raise AssertionError("Non-finite logits")
    torch.testing.assert_close(logits, other_logits, rtol=0, atol=1e-5)
    return float((logits - other_logits).abs().max())
