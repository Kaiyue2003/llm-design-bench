"""Offline regression for transformers#36293 in both LoRAHub generation paths."""

import pytest
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import T5Config, T5ForConditionalGeneration

from .evaluator import generate


@pytest.mark.parametrize("with_lora", [False, True])
@torch.inference_mode()
def test_t5_ignores_right_padding(with_lora):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        base = T5ForConditionalGeneration(T5Config(
            vocab_size=32, d_model=16, d_kv=8, d_ff=32, num_layers=1, num_heads=2,
            decoder_start_token_id=0, pad_token_id=0, eos_token_id=1,
        ))
        model = base
        if with_lora:
            config = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=2, target_modules=["q", "v"])
            model = get_peft_model(base, config)
    model.eval()
    # Only the number of right-padding tokens differs between the two calls.
    ids = torch.tensor([[5, 7, 1], [3, 8, 1]])
    batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    padded = {key: torch.nn.functional.pad(value, (0, 12)) for key, value in batch.items()}
    tokens, logits = generate(model, batch, "dialogsum", trace=True)
    padded_tokens, padded_logits = generate(model, padded, "dialogsum", trace=True)
    torch.testing.assert_close(padded_logits, logits, rtol=1e-4, atol=1e-5)
    assert torch.equal(padded_tokens, tokens)
