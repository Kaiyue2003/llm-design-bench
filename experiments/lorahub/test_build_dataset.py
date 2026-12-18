import json

import numpy as np
import pytest

from . import build_dataset as build
from .assets import TASKS


def test_design_is_frozen(tmp_path):
    sha = build.freeze(tmp_path)
    assert build.freeze(tmp_path, sha) == sha
    rng = np.random.Generator(np.random.PCG64(42))
    x = np.load(tmp_path / "X.npy")
    np.testing.assert_array_equal(x, rng.uniform(-0.2, 0.2, (10000, 196)))
    with (tmp_path / "X.npy").open("ab") as f:
        f.write(b"corrupted")
    with pytest.raises(ValueError, match="frozen design"):
        build.freeze(tmp_path, sha)
    with pytest.raises(ValueError, match="manifest mismatch"):
        build.freeze(tmp_path)


def test_resume_and_merge(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "N", 11)
    build.freeze(tmp_path)
    seen = []

    def evaluate(i):
        seen.append(i)
        if i == 1 and seen.count(i) == 1:
            raise RuntimeError("temporary")
        return dict.fromkeys(TASKS, i / 11)

    path, start, stop = build.shard(tmp_path, 0, 4)
    build.score_rows(path, start, start + 1, evaluate)
    with path.open("ab") as f:
        f.write(b'{"id":')
    for rank in range(4):
        build.score_rows(*build.shard(tmp_path, rank, 4), evaluate)
    assert seen == [0, 1, *range(1, 11)]
    build.finalize(tmp_path, 4)
    scores = np.load(tmp_path / "scores.npy")
    assert scores.shape == (11, 3)
    np.testing.assert_array_equal(scores[:, 1], np.arange(11) / 11)
    assert json.loads((tmp_path / "complete.json").read_bytes())["scores"] == 33
    with path.open("ab") as f:
        f.write(path.read_bytes().splitlines()[0] + b"\n")
    with pytest.raises(ValueError, match="unexpected row ID"):
        build.finalize(tmp_path, 4)


def test_bad_score_stops_on_same_id(tmp_path):
    calls = []

    def evaluate(i):
        calls.append(i)
        return dict.fromkeys(TASKS, float("nan"))

    path = tmp_path / "rows.jsonl"
    with pytest.raises(ValueError, match="Invalid score"):
        build.score_rows(path, 0, 10, evaluate)
    assert calls == [0, 0, 0]
    assert not path.read_bytes()
    with pytest.raises(ValueError, match="Incomplete shard"):
        build.read_rows(path, 0, 10)
