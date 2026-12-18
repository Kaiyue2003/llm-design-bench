"""Offline tests. Run with python -m pytest experiments/lorahub."""
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from .assets import BBH, COUNT, LOCK, TASKS, adapter_dir, check_pool, stratify, verify_files
from .evaluator import Fusion, compare, score, tokenize, validate_config
from .gate import BOUNDS, cost, select_bound, sobol, summarize
from .jobs import DEST, upload_specs


def test_pool():
    refs = LOCK["adapters"]
    assert not any(check_pool(refs).values())
    with pytest.raises(ValueError):
        check_pool(refs[:-1] + refs[:1])
    assert check_pool(["lorahub/flan_t5_large-Dialog_Sum@abc", *refs[1:]])["dialogsum"]
    with pytest.raises(ValueError):
        validate_config({"r": 8})


def test_split():
    rows = [{"input": "(A) a\n(B) b" + ("\n(C) c" if i < 38 else ""), "target": "(B)"}
            for i in range(250)]
    val, test, counts = stratify(rows, np.random.default_rng(1))
    assert counts == {2: 42, 3: 8}
    assert not set(val).intersection(test)
    assert sorted(val + test) == list(range(250))


def test_staging(tmp_path):
    paths = [adapter_dir(tmp_path, i) for i in range(COUNT)]
    assert len(set(paths)) == COUNT
    assert len({p.parent for p in paths}) == 8
    uploads = upload_specs(tmp_path)
    assert {d["local_dir"] for d in uploads} == {str(p.parent) for p in paths}
    assert {d["dest"] for d in uploads} == {DEST}
    for name in ("adapter_model.bin", "adapter_config.json"):
        (tmp_path / name).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="contents or order"):
        verify_files([tmp_path] * COUNT)


@pytest.mark.parametrize(("task", "instruction"), [
    ("date_understanding", "Infer the date from context."),
    ("reasoning_about_colored_objects",
     "Answer extremely simple questions about the colors of objects on a surface."),
])
def test_lorahub_zero_shot_prompt(task, instruction):
    tokenizer = Mock()
    question = "Which option?\nOptions:\n(A) First\n(B) Second"
    tokenize(tokenizer, {task: [(question, "(B)")]}, "cpu")
    assert tokenizer.call_args.args[0] == [f"{instruction}\n\nQ: {question}\nA:"]


def test_scores():
    rows = [("(A) One\n(B) Two", "(A)")] * 2
    metrics = score(BBH[0], rows, [" (a). ", "A"])
    assert metrics["score"] == 0.5 and metrics["invalid"] == 1
    assert score("dialogsum", [("", "a b"), ("", "c d")], ["a b", "c"])["score"] == pytest.approx(5/6)
    with pytest.raises(ValueError):
        score(BBH[1], rows, ["(A)"])


def test_factor_fusion():
    slots = {"A": torch.empty(1, 2), "B": torch.empty(2, 1)}
    fusion = Fusion(slots, 2)
    for i in range(2):
        fusion.load(i, {"A": torch.tensor([[1., float(i)]]), "B": torch.tensor([[i], [1.]])})
    for w in (torch.tensor([0.5, -0.25]), torch.zeros(2), torch.tensor([-0.5, 0.25])):
        fusion.apply(w)
        delta = slots["B"] @ slots["A"]
        expected = torch.tensor([[-.0625, .0625], [.0625, -.0625]]) if w.any() else torch.zeros(2, 2)
        torch.testing.assert_close(delta, expected)
    with pytest.raises(ValueError):
        fusion.apply(torch.tensor([float("nan"), 0.]))
    with pytest.raises(ValueError):
        fusion.load(0, {"A": torch.ones(1, 2)})
    with pytest.raises(ValueError):
        fusion.load(0, {"A": torch.ones(1, 2), "B": torch.ones(1, 2)})


def test_trace():
    trace = torch.tensor([1]), torch.tensor([0.25])
    assert compare(trace, trace) == 0
    with pytest.raises(AssertionError):
        compare(trace, (torch.tensor([2]), trace[1]))
    with pytest.raises(AssertionError):
        compare(trace, (trace[0], torch.tensor([0.26])))


def test_diagnostics():
    points = sobol()
    assert points.shape == (50, COUNT) and np.max(np.abs(points)) <= 1
    np.testing.assert_array_equal(points, sobol())
    rows = [dict(score=i / 50, invalid=0, empty=0, unique_outputs=5, seconds=2, peak_bytes=1)
            for i in range(50)]
    assert cost(rows)["final_seconds"] == 256
    summary = {a: {t: summarize(rows) for t in TASKS} for a in BOUNDS}
    assert select_bound(summary) == min(BOUNDS)
    for a in BOUNDS:
        summary[a]["dialogsum"] = summarize([rows[0]] * 20 + rows[20:])
    assert select_bound(summary) is None
