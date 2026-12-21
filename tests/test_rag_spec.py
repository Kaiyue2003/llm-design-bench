import numpy as np
import pytest

from llm_design_bench.tasks import rag_spec


def test_corners_decode_to_range_ends():
    low, high = rag_spec.decode_unit_designs(np.array([[0.0] * 11, [1.0] * 11]))
    assert low == {
        "bm25_k1": 0.3, "bm25_b": 0.0,
        "w_bm25": 0.0, "w_sparse": 0.0, "w_dense_l": 0.0, "w_hyde": 0.0,
        "norm": "raw", "dense_l_dim": 128, "rerank_depth": 0, "rerank_alpha": 0.0, "ctx_k": 3,
    }
    assert high["bm25_k1"] == pytest.approx(2.0)
    assert all(high[name] == pytest.approx(10.0) for name in rag_spec.WEIGHT_NAMES)
    assert (high["norm"], high["dense_l_dim"], high["rerank_depth"], high["ctx_k"]) == ("rrf", 1024, 100, 10)


def test_weight_switches_on_at_threshold():
    unit = np.full((2, 11), 0.5)
    unit[:, 2] = [np.nextafter(0.1, 0.0), 0.1]
    off, on = rag_spec.decode_unit_designs(unit)
    assert off["w_bm25"] == 0.0
    assert on["w_bm25"] == pytest.approx(0.01)


def test_discrete_variables_cover_every_value_with_equal_bins():
    unit = np.full((10_000, 11), 0.5)
    grid = (np.arange(10_000) + 0.5) / 10_000
    unit[:, [6, 7, 8, 10]] = grid[:, None]
    configs = rag_spec.decode_unit_designs(unit)
    for name, values in [
        ("norm", rag_spec.NORM_CHOICES),
        ("dense_l_dim", rag_spec.DENSE_L_DIM_CHOICES),
        ("rerank_depth", range(101)),
        ("ctx_k", range(3, 11)),
    ]:
        counts = {v: 0 for v in values}
        for config in configs:
            counts[config[name]] += 1
        assert set(counts) == set(values)
        assert max(counts.values()) - min(counts.values()) <= 1


@pytest.mark.parametrize(
    "bad",
    [np.zeros((2, 10)), np.full((1, 11), 1.5), np.full((1, 11), np.nan), np.zeros(11)],
)
def test_rejects_invalid_designs(bad):
    with pytest.raises(ValueError):
        rag_spec.decode_unit_designs(bad)


def test_v1_designs_keep_their_configs_after_reencoding():
    unit = np.random.default_rng(0).random((500, 11))
    v1_ctx_k = np.floor(unit[:, 10] * 10).astype(int) + 1
    kept = rag_spec.v1_to_current(unit)
    assert len(kept) == (v1_ctx_k >= 3).sum()
    np.testing.assert_array_equal(kept[:, :10], unit[v1_ctx_k >= 3, :10])
    assert [c["ctx_k"] for c in rag_spec.decode_unit_designs(kept)] == v1_ctx_k[v1_ctx_k >= 3].tolist()


def test_offline_designs_start_with_stage_a_points():
    qmc = pytest.importorskip("scipy.stats.qmc")
    stage_a = qmc.Sobol(11, scramble=True, seed=rag_spec.OFFLINE_DATA["sobol_seed"]).random(1024)[:1000]  # Stage A drew 1000
    designs = rag_spec.offline_unit_designs(2000)
    assert designs.shape == (2000, 11) and designs.min() >= 0.0 and designs.max() <= 1.0
    np.testing.assert_array_equal(designs[:800], rag_spec.v1_to_current(stage_a))
