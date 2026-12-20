from unittest.mock import Mock

import numpy as np
import pytest
import torch

from experiments.lorahub.assets import BBH
from llm_design_bench.tasks.lorahub_oracle import BBHOracle


def test_each_weight_reapplies_fusion_and_generates_all_questions(monkeypatch, tmp_path):
    evaluator = pytest.importorskip("experiments.lorahub.evaluator")
    oracle = BBHOracle(tmp_path, device="cpu", batch_size=100)
    examples = [("(A) red", "(A)")] * 250
    oracle.inputs[BBH[1]] = examples, {"input_ids": torch.arange(250)[:, None]}
    oracle.model, oracle.fusion, oracle.tokenizer = Mock(), Mock(), Mock()
    oracle.tokenizer.batch_decode.side_effect = lambda ids, **kwargs: [
        "(A)" if i < 125 else "(B)" for i in ids
    ]
    seen = []

    def generate(model, chunk, task):
        assert model is oracle.model and task == BBH[1]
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
