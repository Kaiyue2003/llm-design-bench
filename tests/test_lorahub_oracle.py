from unittest.mock import Mock, call

import numpy as np
import pytest
import torch

from llm_design_bench.tasks import lorahub_oracle as evaluator
from llm_design_bench.tasks.lorahub_oracle import BBHOracle


def test_each_weight_reapplies_fusion_and_generates_all_questions(monkeypatch, tmp_path):
    oracle = BBHOracle(tmp_path, device="cpu", batch_size=100)
    examples = [("(A) red", "(A)")] * 250
    oracle.inputs["color"] = examples, {"input_ids": torch.arange(250)[:, None]}
    oracle.model, oracle.fusion, oracle.tokenizer = Mock(), Mock(), Mock()
    oracle.tokenizer.batch_decode.side_effect = lambda ids, **kwargs: [
        "(A)" if i < 125 else "(B)" for i in ids
    ]
    seen = []

    def generate(model, chunk):
        assert model is oracle.model
        ids = chunk["input_ids"].flatten().tolist()
        seen.extend(ids)
        return ids

    monkeypatch.setattr(evaluator, "generate", generate)
    weights = np.full((2, 196), 0.1)
    np.testing.assert_array_equal(oracle("color", weights), [0.5, 0.5])
    assert seen == list(range(250)) * 2
    assert oracle.fusion.apply.call_count == 2
    for args, _ in oracle.fusion.apply.call_args_list:
        torch.testing.assert_close(args[0], torch.tensor(weights[0]))


def test_factor_fusion():
    slots = {"A": torch.empty(1, 2), "B": torch.empty(2, 1)}
    fusion = evaluator.Fusion(slots, 2)
    for i in range(2):
        fusion.load(i, {"A": torch.tensor([[1.0, float(i)]]), "B": torch.tensor([[i], [1.0]])})
    for w in (torch.tensor([0.5, -0.25]), torch.zeros(2), torch.tensor([-0.5, 0.25])):
        fusion.apply(w)
        delta = slots["B"] @ slots["A"]
        expected = (
            torch.tensor([[-0.0625, 0.0625], [0.0625, -0.0625]]) if w.any() else torch.zeros(2, 2)
        )
        torch.testing.assert_close(delta, expected)
    with pytest.raises(ValueError):
        fusion.apply(torch.tensor([float("nan"), 0.0]))
    with pytest.raises(ValueError):
        fusion.load(0, {"A": torch.ones(1, 2)})
    with pytest.raises(ValueError):
        fusion.load(0, {"A": torch.ones(1, 2), "B": torch.ones(1, 2)})


@pytest.mark.parametrize(
    ("name", "instruction"),
    [
        ("date", "Infer the date from context."),
        ("color", "Answer extremely simple questions about the colors of objects on a surface."),
    ],
)
def test_from_question_to_exact_match(name, instruction, monkeypatch, tmp_path):
    question = "Which option?\nOptions:\n(A) First\n(B) Second"
    monkeypatch.setattr(evaluator, "bbh_examples", lambda *_: [(question, "(A)")] * 250)
    oracle = BBHOracle(tmp_path, device="cpu")
    oracle.model, oracle.fusion, oracle.tokenizer = Mock(), Mock(), Mock()
    oracle.tokenizer.return_value.to.return_value = {"input_ids": torch.zeros((250, 1))}
    oracle.tokenizer.batch_decode.return_value = [" (a). "] * 125 + ["A"] * 125
    assert oracle(name, np.zeros((1, 196))).item() == 0.5
    oracle.tokenizer.assert_called_once_with(
        [f"{instruction}\n\nQ: {question}\nA:"] * 250,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )
    kwargs = oracle.model.generate.call_args.kwargs
    assert kwargs["max_new_tokens"] == 8 and kwargs["num_beams"] == 1
    assert not kwargs["do_sample"]


def test_dialogsum_prompt_matches_10k_test_run(monkeypatch, tmp_path):
    oracle = BBHOracle(tmp_path, device="cpu")
    dialogue = "#Person1#: Hello.\n#Person2#: Hi!"
    monkeypatch.setattr(oracle, "_load_dialogsum", lambda: (["test_0"], [dialogue], [{}]))
    oracle.tokenizer = Mock()
    oracle.tokenizer.return_value.input_ids = [[1, 2]]

    oracle._prepare_dialogsum()

    # Pin the measured prompt independently of the oracle's asset manifest.
    expected = f"Summarize the following dialogue:\n{dialogue}\nSummary:"
    lengths, batch = oracle.tokenizer.call_args_list
    assert lengths.args[0] == [expected]
    assert batch.args[0] == [expected]


def test_pinned_assets_and_corruption(tmp_path):
    from llm_design_bench.tasks.lorahub_assets import LOCK, adapter_paths, bbh_examples

    assert len(set(LOCK["adapters"])) == 196
    for name, filename in (
        ("date", "date_understanding"),
        ("color", "reasoning_about_colored_objects"),
    ):
        path = tmp_path / f"{filename}.json"
        path.write_bytes(b"wrong")
        with pytest.raises(ValueError, match="checksum mismatch"):
            bbh_examples(tmp_path, name)
    for i in range(196):
        folder = tmp_path / f"lorahub-part-{i // 25:02d}" / f"{i:03d}"
        folder.mkdir(parents=True)
        for filename in ("adapter_model.bin", "adapter_config.json"):
            (folder / filename).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="contents or order"):
        adapter_paths(tmp_path)


@pytest.mark.parametrize("cache_state", ["complete", "missing", "partial"])
def test_snapshot_uses_cache_before_downloading(monkeypatch, tmp_path, cache_state):
    hub = pytest.importorskip("huggingface_hub")
    from huggingface_hub.errors import LocalEntryNotFoundError

    from llm_design_bench.tasks.lorahub_assets import snapshot

    repo = "test/adapter"
    revision = "a" * 40
    files = ("adapter_config.json", "adapter_model.bin")
    if cache_state != "missing":
        (tmp_path / files[0]).touch()
    if cache_state == "complete":
        (tmp_path / files[1]).touch()

    def download(repo_id, **kwargs):
        if kwargs.get("local_files_only"):
            if cache_state == "missing":
                raise LocalEntryNotFoundError("No cached revision")
        else:
            for name in files:
                (tmp_path / name).touch()
        return str(tmp_path)

    downloader = Mock(side_effect=download)
    monkeypatch.setattr(hub, "snapshot_download", downloader)

    assert snapshot(f"{repo}@{revision}", required_files=files) == tmp_path
    expected = [call(repo, revision=revision, local_files_only=True)]
    if cache_state != "complete":
        expected.append(call(repo, revision=revision, allow_patterns=list(files)))
    assert downloader.call_args_list == expected


@pytest.mark.parametrize("with_lora", [False, True])
@torch.inference_mode()
def test_t5_ignores_right_padding(with_lora):
    pytest.importorskip("peft")
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import T5Config, T5ForConditionalGeneration

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        base = T5ForConditionalGeneration(
            T5Config(
                vocab_size=32,
                d_model=16,
                d_kv=8,
                d_ff=32,
                num_layers=1,
                num_heads=2,
                decoder_start_token_id=0,
                pad_token_id=0,
                eos_token_id=1,
            )
        )
        model = base
        if with_lora:
            config = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=2, target_modules=["q", "v"])
            model = get_peft_model(base, config)
    model.eval()
    # Only the number of right-padding tokens differs between the two calls.
    ids = torch.tensor([[5, 7, 1], [3, 8, 1]])
    batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    padded = {key: torch.nn.functional.pad(value, (0, 12)) for key, value in batch.items()}
    raw = evaluator.generate(model, batch, trace=True)
    other = evaluator.generate(model, padded, trace=True)
    torch.testing.assert_close(
        torch.stack(other.logits), torch.stack(raw.logits), rtol=1e-4, atol=1e-5
    )
    assert torch.equal(other.sequences, raw.sequences)
