"""The shared optimizer boundary and reports use different accuracy units."""

import json

import numpy as np
import pytest
import torch
from typer.testing import CliRunner

from llm_design_bench import BoxSpace, OfflineProblem, make, make_task, run_task
from llm_design_bench.evaluation import make_lorahub_task_spec
from llm_design_bench.evaluation.lorahub import bottom40, freeze_lorahub, verify_lorahub
from llm_design_bench.evaluation.lorahub_manifest import read_lorahub_scores
from llm_design_bench.evaluation.run_artifacts import verify_successful_attempt
from llm_design_bench.llmdm_cli import app
from llm_design_bench.tasks import LORAHUB_TASKS


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("bbh") / "bundle"
    x = np.random.default_rng(123).uniform(-0.2, 0.2, (10000, 196))
    # Nonzero minima, different extrema, and a tie spanning row 4,000.
    date = np.repeat([0.04, 0.12, 0.16, 0.4], [1000, 2700, 600, 5700])
    color = date[::-1] * 2
    dialogsum = np.linspace(0.08, 0.32, 10000)
    freeze_lorahub(
        root, x, {"date": date, "color": color, "dialogsum": dialogsum}, source={}
    )
    return root


@pytest.mark.parametrize("name", ["date", "color", "dialogsum"])
def test_registered_task_preserves_metric_and_split(bundle, name, tmp_path):
    calls = []

    def score(key, weights):
        calls.append((key, weights.shape))
        return np.full(len(weights), 0.2)

    task = make_task(f"lorahub-{name}", data_root=bundle, oracle=score)
    problem = task.build_problem(0)
    assert not calls and problem.train_designs.shape == (4000, 196)
    description = problem.metadata.description
    assert task.description == problem.description == description
    assert len(description.design_variables) == 196
    assert ("ROUGE-L" if name == "dialogsum" else "exact-match") in description.utility
    report = run_task(
        task, methods=("random_search",), seeds=(0,), candidate_budget=2,
        results_dir=tmp_path / "run", experiment_id="trial",
    )
    assert calls == [(name, (2, 196))]
    row = report.per_seed.iloc[0]
    assert row["status"] == "success" and row["task_id"] == f"lorahub_{name}"
    assert row["raw_max_utility"] == pytest.approx(0.2)
    reference = np.load(bundle / "evaluator" / f"{name}.npy")
    expected = (0.2 - reference.min()) / np.ptp(reference)
    assert row["refnorm_max_score"] == pytest.approx(expected)


@pytest.mark.parametrize("name", ["date", "color"])
def test_visible_and_reference(bundle, name):
    task = make(f"lorahub-{name}", data_root=bundle)
    with np.load(bundle / "visible" / f"{name}.npz") as f:
        assert set(f.files) == {"task", "designs", "utility"}
    problem = OfflineProblem.from_task(task)
    assert task.spec is LORAHUB_TASKS[name]
    assert task.spec.registry_name == f"lorahub-{name}"
    assert problem.metadata.task_name == f"lorahub_{name}"
    assert problem.metadata.objective_name == "exact_match_accuracy"
    assert task.metric.maximize
    assert isinstance(problem.design_space, BoxSpace)
    assert problem.train_designs.shape == (4000, 196)
    assert problem.train_utility.max().item() == pytest.approx(1 / 3)
    ids, stats = bottom40(task.reference())
    assert stats["selected_ties"] == 300
    assert len(set(ids)) == 4000
    ties = np.flatnonzero(task.reference() == stats["cutoff"])
    expected = np.random.Generator(np.random.PCG64(43)).choice(ties, 300, replace=False)
    np.testing.assert_array_equal(np.intersect1d(ids, ties), np.sort(expected))
    with pytest.raises(RuntimeError, match="BBHOracle"):
        task.predict(task.logged_x)
    for bad in (np.nan, np.inf, 0.21, -0.201):
        with pytest.raises(ValueError):
            task.at_target_fidelity(np.full((1, 196), bad))
    with pytest.raises(ValueError):
        task.at_target_fidelity(np.zeros((1, 195)))


def test_predict_repeats_and_extrapolates(bundle):
    calls = []

    def oracle(name, x):
        calls.append((name, x))
        return np.array([0.76, 0.76])

    task = make("lorahub-date", data_root=bundle, oracle=oracle)
    batch = task.at_target_fidelity(np.repeat(task.logged_x.mixtures[:1], 2, axis=0))
    np.testing.assert_allclose(task.predict(batch), [2, 2])
    assert len(calls) == 1 and calls[0][1].shape == (2, 196)
    trial = make_lorahub_task_spec("date", data_root=bundle, oracle=oracle).trial_factory(38)
    assert trial.reference_utility.shape == (10000,)
    assert trial.d_best_utility == 0.16
    assert trial.problem.metadata.extra == {"training_utility_transform": "reference_minmax"}
    assert trial.dataset_seed is None and trial.split_seed is None
    assert len(calls) == 1


def test_bad_reference_and_csv(tmp_path):
    for value in (np.nan, 0.123, 1.4, 0.2):
        with pytest.raises(ValueError):
            bottom40(np.full(10000, value))
    path = tmp_path / "scores.csv"
    path.write_text("point_id,date_accuracy,color_accuracy\n1,0.1,0.2\n")
    with pytest.raises(ValueError, match="point_id"):
        read_lorahub_scores(path, {})


def test_completed_scores_require_matching_design(tmp_path):
    from llm_design_bench.evaluation.run_artifacts import file_sha256

    path = tmp_path / "scores.npy"
    values = np.tile([0.2, 0.4, 0.6], (10000, 1))
    np.save(path, values[:, [2, 1, 0]])
    source = {
        "sha256": "design",
        "tasks": ["dialogsum", "reasoning_about_colored_objects", "date_understanding"],
    }
    complete = {"x_sha256": "design", "tasks": source["tasks"], "scores_sha256": file_sha256(path)}
    (tmp_path / "complete.json").write_text(json.dumps(complete))
    data = read_lorahub_scores(path, source)
    assert set(data) == {"date", "color", "dialogsum"}
    np.testing.assert_array_equal(data["date"], values[:, 0])
    np.testing.assert_array_equal(data["color"], values[:, 1])
    np.testing.assert_array_equal(data["dialogsum"], values[:, 2])
    with pytest.raises(ValueError, match="completed design"):
        read_lorahub_scores(path, dict(source, sha256="other"))


def test_tampering_is_detected(bundle, tmp_path):
    import shutil

    root = tmp_path / "copy"
    shutil.copytree(bundle, root)
    with (root / "visible/date.npz").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_lorahub(root)


@pytest.mark.parametrize("gpu", ["NVIDIA A100-SXM4-80GB", "NVIDIA H100 80GB HBM3"])
def test_cli_pilot_and_formal(bundle, tmp_path, monkeypatch, gpu):
    from llm_design_bench.tasks import lorahub_oracle as oracle

    calls = []

    def score(name, weights):
        assert weights.shape == (128, 196)
        assert np.all(np.abs(weights) <= 0.2)
        calls.append(name)
        return np.full(len(weights), 0.76)

    monkeypatch.setattr(oracle, "BBHOracle", lambda *a, **kw: score)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_: gpu)
    methods = tmp_path / "methods.json"
    methods.write_text('[{"method_id":"random_search","run_id":"001","kwargs":{}}]')
    plan = tmp_path / "plan.json"
    runner = CliRunner()

    def invoke(*args):
        result = runner.invoke(app, ["lorahub", *map(str, args), "--data-bundle", str(bundle)])
        if result.exception:
            raise result.exception
        assert result.exit_code == 0, result.output

    invoke("freeze", "--methods-file", methods, "--experiment-id", "test", "--output", plan)
    assert not calls
    pilot = tmp_path / "pilot"
    opts = ("run", "--plan", plan, "--bbh", tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "is_available", lambda: True)
        patch.setattr(torch.cuda, "manual_seed_all", lambda *_: None)
        invoke(*opts, "--phase", "pilot", "--results-dir", pilot)
        assert calls == ["date", "color", "dialogsum"]
        invoke(
            *opts,
            "--phase",
            "formal",
            "--results-dir",
            tmp_path / "formal",
            "--pilot-results",
            pilot,
            "--seed",
            38,
            "--task",
            "date",
        )
    assert calls == ["date", "color", "dialogsum", "date"]
    for path in pilot.rglob("evaluation.npz"):
        _, row = verify_successful_attempt(path.parent)
        assert json.loads(row["provenance_json"])["oracle_gpu"] == gpu
        is_date = row["task_id"] == "lorahub_date"
        is_color = row["task_id"] == "lorahub_color"
        expected_best = (
            0.16
            if is_date
            else 0.32
            if is_color
            else 0.08 + 3999 * (0.32 - 0.08) / 9999
        )
        expected_min = 0.04 if is_date else 0.08
        expected_max = 0.4 if is_date else 0.8 if is_color else 0.32
        assert row["d_best_utility"] == pytest.approx(expected_best)
        assert row["refnorm_d_best_score"] == pytest.approx(
            (expected_best - expected_min) / (expected_max - expected_min)
        )
        assert row["raw_max_utility"] == pytest.approx(0.76)
        expected_refnorm_max = (
            2 if is_date else 17 / 18 if is_color else (0.76 - 0.08) / (0.32 - 0.08)
        )
        assert row["refnorm_max_score"] == pytest.approx(expected_refnorm_max)
    assert len(list(pilot.rglob("evaluation.npz"))) == 3
    data = json.loads(plan.read_bytes())
    data["candidate_budget"] = 2
    plan.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="plan"):
        invoke(*opts, "--phase", "pilot", "--results-dir", pilot)


def test_visible_only_optimizer_loads_one_task(bundle, tmp_path):
    import shutil

    from llm_design_bench.evaluation.lorahub import make_lorahub_task_spec as original
    from llm_design_bench.evaluation.task_specs import make_lorahub_task_spec as factory

    assert factory is original is make_lorahub_task_spec
    visible = tmp_path / "visible"
    visible.mkdir()
    shutil.copyfile(bundle / "visible/date.npz", visible / "date.npz")
    task = make("lorahub-date", data_root=tmp_path)
    assert OfflineProblem.from_task(task).sample_count == 4000
    assert not (tmp_path / "evaluator").exists()


def test_plan_selection_and_frozen_data(bundle, tmp_path):
    from llm_design_bench.evaluation.lorahub_protocol import (
        freeze_method_plan,
        load_method_plan,
        run_frozen_experiment,
    )
    from llm_design_bench.evaluation.method_plan import (
        save_method_plan,
        select_method_specs,
    )

    methods = [{"method_id": key, "kwargs": {}} for key in ("coms", "random_search")]
    plan = freeze_method_plan(bundle, methods, experiment_id="paired")
    path = save_method_plan(plan, tmp_path / "plan.json")
    assert load_method_plan(path, bundle) == plan
    assert plan["tasks"] == ["date", "color", "dialogsum"]
    assert plan["candidate_budget"] == 128
    assert plan["pilot_seeds"] == [0] and plan["formal_seeds"] == list(range(38, 46))
    ordered = select_method_specs(plan["methods"], ["random_search", "coms"])
    assert [method.method_id for method in ordered] == ["random_search", "coms"]
    bad = dict(plan, candidate_budget=1)
    with pytest.raises(ValueError, match="plan"):
        run_frozen_experiment(bundle, bad, bbh=tmp_path, results_dir=tmp_path, phase="pilot")
    for seeds in ([], [38], [0, 0]):
        with pytest.raises(ValueError, match="seeds must"):
            run_frozen_experiment(
                bundle, plan, bbh=tmp_path, results_dir=tmp_path, phase="pilot", seeds=seeds
            )


@pytest.mark.parametrize(
    "name,column,maximum,cutoff,tie_count",
    [
        ("date", "date_accuracy", 0.464, 0.208, 97),
        ("color", "color_accuracy", 0.456, 0.364, 32),
        ("dialogsum", "dialogsum_rougeL_f1", 0.2998673685223331,
         0.2861764346560641, 1),
    ],
)
def test_bundled_offline_problem(name, column, maximum, cutoff, tie_count):
    from llm_design_bench import OfflineTensorDataset
    from llm_design_bench.tasks.lorahub import BUNDLED_LOG

    with np.load(BUNDLED_LOG, allow_pickle=False) as log:
        assert set(log.files) == {
            "designs", "date_accuracy", "color_accuracy", "dialogsum_rougeL_f1"
        }
        x, raw = log["designs"], log[column]
    assert x.shape == (10000, 196) and raw.shape == (10000,)
    assert x.dtype == raw.dtype == np.float64
    assert raw.max() == maximum
    # Compute the expected row selection independently from the task loader.
    ties = np.flatnonzero(raw == cutoff)
    selected = np.random.default_rng(43).choice(ties, tie_count, replace=False)
    ids = np.sort(np.concatenate([np.flatnonzero(raw < cutoff), selected]))
    assert len(ids) == 4000

    def no_oracle(*args):
        pytest.fail("offline training accessed the oracle")

    problem = OfflineProblem.from_task(make(f"lorahub-{name}"), dtype=torch.float64)
    dataset = OfflineTensorDataset.from_problem(problem)
    assert len(dataset) == 4000 and dataset.designs.shape == (4000, 196)
    np.testing.assert_array_equal(dataset.designs.numpy(), x[ids])
    normalized = (raw[ids] - raw.min()) / (raw.max() - raw.min())
    np.testing.assert_array_equal(dataset.utility.numpy(), normalized)
    assert dataset.utility.max().item() == pytest.approx(
        (cutoff - raw.min()) / (raw.max() - raw.min())
    )
    trial = make_lorahub_task_spec(name, oracle=no_oracle).trial_factory(0)
    np.testing.assert_array_equal(trial.reference_utility, raw)
    assert trial.d_best_utility == cutoff
    assert torch.equal(trial.problem.train_designs, problem.train_designs)
    assert torch.equal(trial.problem.train_utility, problem.train_utility)


def test_prepare_bundled_matches_default_tasks(tmp_path):
    output = tmp_path / "bundle"
    result = CliRunner().invoke(app, ["lorahub", "prepare", "--output", str(output)])
    assert result.exit_code == 0, result.exception
    verify_lorahub(output)
    for name in ("lorahub-date", "lorahub-color", "lorahub-dialogsum"):
        default = make(name)
        frozen = make(name, data_root=output)
        np.testing.assert_array_equal(default.logged_x.mixtures, frozen.logged_x.mixtures)
        np.testing.assert_array_equal(default.logged_y, frozen.logged_y)
        np.testing.assert_array_equal(default.reference(), frozen.reference())


def test_bundled_log_rejects_corruption(tmp_path, monkeypatch):
    from llm_design_bench.tasks import lorahub

    path = tmp_path / "corrupted.npz"
    path.write_bytes(b"wrong")
    monkeypatch.setattr(lorahub, "BUNDLED_LOG", path)
    with pytest.raises(ValueError, match="checksum mismatch"):
        make("lorahub-date")
