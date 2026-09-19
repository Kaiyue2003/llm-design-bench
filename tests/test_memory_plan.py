from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from threading import Barrier
from zipfile import Path as ZipPath
from zipfile import ZipFile

import pytest
from memory_fixtures import write_memory_release

from llm_design_bench.evaluation import memory_plan as module
from llm_design_bench.evaluation.memory_plan import (
    MEMORY_EXECUTION_POLICY,
    MemoryCodeFingerprint,
    MemoryMethodSpec,
    MemoryRunBudget,
    MemoryRuntimeRequirements,
    capture_memory_runtime,
    capture_memory_source,
    freeze_memory_plan,
    load_memory_plan,
    memory_plan_payload,
    save_memory_plan,
    validate_memory_plan,
)
from llm_design_bench.evaluation.memory_protocol import (
    MemorySplitConfig,
    prepare_memory_manifest,
)
from llm_design_bench.evaluation.run_artifacts import result_directory_lock
from llm_design_bench.tasks.memory_retrieval import load_memory_dataset


@pytest.fixture
def dataset(tmp_path):
    return load_memory_dataset(write_memory_release(tmp_path, sol_missing=True))


@pytest.fixture
def manifest(dataset):
    return prepare_memory_manifest(
        dataset, MemorySplitConfig(0.5, 0.25, 31, ("deepseek", "sol"))
    )


@pytest.fixture
def plan(dataset, manifest):
    return freeze_memory_plan(
        dataset,
        manifest,
        experiment_id="memory-development-v1",
        partition="holdout",
        methods=("empty", "rank1", "top2", "uniform"),
        method_seeds=(0, 38),
    )


def _freeze(dataset, manifest, **changes):
    kwargs = {
        "experiment_id": "test-memory",
        "partition": "validation",
        "methods": ("uniform",),
        "method_seeds": (0,),
    }
    kwargs.update(changes)
    return freeze_memory_plan(dataset, manifest, **kwargs)


def _digest(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _resign(payload):
    payload["plan_id"] = _digest(
        {name: value for name, value in payload.items() if name != "plan_id"}
    )


def _save_raw(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_explicit_queue_keeps_existing_split_and_has_fixed_budget(
    dataset, manifest, plan
):
    before = manifest.manifest_id, manifest.config, manifest.holdout_task_ids
    validate_memory_plan(plan, dataset, manifest)
    assert before == (manifest.manifest_id, manifest.config, manifest.holdout_task_ids)
    assert plan.manifest_id == manifest.manifest_id
    assert plan.stage == "development_replay"
    assert plan.execution_policy == MEMORY_EXECUTION_POLICY
    assert tuple(method.method_id for method in plan.methods) == (
        "empty",
        "rank1",
        "top2",
        "uniform",
    )
    assert plan.method_seeds == (0, 38)
    assert plan.budget == MemoryRunBudget(0, 1, 10, 0)
    assert plan.source == capture_memory_source()
    assert plan.runtime == capture_memory_runtime()
    assert plan.source.source_id == memory_plan_payload(plan)["source"]["source_id"]


@pytest.mark.parametrize(
    "missing", ["experiment_id", "partition", "methods", "method_seeds"]
)
def test_freeze_has_no_implicit_queue_inputs(dataset, manifest, missing):
    kwargs = {
        "experiment_id": "test-memory",
        "partition": "holdout",
        "methods": ("uniform",),
        "method_seeds": (0,),
    }
    del kwargs[missing]
    with pytest.raises(TypeError):
        freeze_memory_plan(dataset, manifest, **kwargs)


@pytest.mark.parametrize(
    "change",
    [
        {"experiment_id": ""},
        {"experiment_id": "../run"},
        {"experiment_id": "a/b"},
        {"experiment_id": "a\\b"},
        {"experiment_id": "a:b"},
        {"experiment_id": ".hidden"},
        {"experiment_id": "CON"},
        {"experiment_id": "lpt9"},
        {"experiment_id": "a" * 129},
        {"experiment_id": True},
        {"partition": "train"},
        {"partition": "test"},
        {"partition": None},
        {"methods": ()},
        {"methods": ["uniform"]},
        {"methods": "uniform"},
        {"methods": ("empty", "empty")},
        {"methods": ("coms",)},
        {"methods": (True,)},
        {"method_seeds": ()},
        {"method_seeds": [0]},
        {"method_seeds": (0, 0)},
        {"method_seeds": (-1,)},
        {"method_seeds": (True,)},
        {"method_seeds": (0.0,)},
        {"method_seeds": ("0",)},
    ],
)
def test_invalid_or_coerced_freeze_inputs_rejected(dataset, manifest, change):
    with pytest.raises(ValueError):
        _freeze(dataset, manifest, **change)


@pytest.mark.parametrize("config", [{"epochs": 1}, [], None, {"unknown": None}])
def test_baselines_reject_unknown_hyperparameters(config):
    with pytest.raises(ValueError, match="config"):
        MemoryMethodSpec("uniform", config)


def test_plan_and_nested_settings_are_immutable_snapshots(plan):
    config = {}
    method = MemoryMethodSpec("uniform", config)
    config["epochs"] = 100
    assert dict(method.config) == {}
    with pytest.raises(TypeError):
        method.config["epochs"] = 100
    with pytest.raises(FrozenInstanceError):
        plan.partition = "validation"
    detached = memory_plan_payload(plan)
    detached["methods"][0]["config"]["epochs"] = 100
    detached["method_seeds"].append(100)
    assert dict(plan.methods[0].config) == {}
    assert plan.method_seeds == (0, 38)


def test_roundtrip_and_stable_repeated_freeze(tmp_path, dataset, manifest, plan):
    again = freeze_memory_plan(
        dataset,
        manifest,
        experiment_id=plan.experiment_id,
        partition=plan.partition,
        methods=tuple(method.method_id for method in plan.methods),
        method_seeds=plan.method_seeds,
    )
    assert again == plan
    assert again.plan_id == plan.plan_id
    path = save_memory_plan(plan, tmp_path / "plans" / "plan.json")
    assert load_memory_plan(path, dataset, manifest) == plan
    assert json.loads(path.read_text(encoding="utf-8")) == memory_plan_payload(plan)
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        save_memory_plan(plan, path)
    assert path.read_bytes() == before


def test_distinct_queue_scope_has_distinct_identity(plan):
    changed = (
        replace(plan, method_seeds=(38, 0)),
        replace(plan, methods=tuple(reversed(plan.methods))),
        replace(plan, experiment_id="other-experiment"),
        replace(plan, partition="validation"),
    )
    assert len({plan.plan_id, *(item.plan_id for item in changed)}) == 5


def test_manifest_is_always_verified_even_for_archival_checks(dataset, manifest, plan):
    other = prepare_memory_manifest(dataset, replace(manifest.config, split_seed=99))
    with pytest.raises(ValueError, match="different manifest"):
        validate_memory_plan(plan, dataset, other, check_runtime=False)
    corrupt = replace(manifest, holdout_task_ids=manifest.train_task_ids)
    with pytest.raises(ValueError):
        validate_memory_plan(plan, dataset, corrupt, check_runtime=False)
    with pytest.raises(ValueError):
        _freeze(dataset, corrupt)


@pytest.mark.parametrize("check_runtime", [0, 1, None, "false"])
def test_archival_escape_hatch_requires_a_real_boolean(
    dataset, manifest, plan, check_runtime
):
    with pytest.raises(ValueError, match="boolean"):
        validate_memory_plan(plan, dataset, manifest, check_runtime=check_runtime)


@pytest.mark.parametrize(
    "field,value",
    [
        ("python_implementation", "PyPy"),
        ("python_version", "9.9.9"),
        ("package_version", "99.0.0"),
    ],
)
def test_execution_rejects_runtime_changes_but_archive_can_verify(
    tmp_path, dataset, manifest, plan, monkeypatch, field, value
):
    path = save_memory_plan(plan, tmp_path / "plan.json")
    monkeypatch.setattr(
        module,
        "capture_memory_runtime",
        lambda: replace(plan.runtime, **{field: value}),
    )
    with pytest.raises(ValueError, match="runtime changed"):
        validate_memory_plan(plan, dataset, manifest)
    with pytest.raises(ValueError, match="runtime changed"):
        load_memory_plan(path, dataset, manifest)
    assert load_memory_plan(path, dataset, manifest, check_runtime=False) == plan


def test_execution_rejects_changed_source_but_archive_never_follows_recorded_paths(
    tmp_path, dataset, manifest, plan, monkeypatch
):
    path = save_memory_plan(plan, tmp_path / "plan.json")
    changed = list(plan.source.files)
    changed[0] = (changed[0][0], "0" * 64)
    monkeypatch.setattr(
        module, "capture_memory_source", lambda: MemoryCodeFingerprint(tuple(changed))
    )
    with pytest.raises(ValueError, match="source changed"):
        load_memory_plan(path, dataset, manifest)

    # No code/environment discovery is needed when replaying archived choices.
    def must_not_capture():
        raise AssertionError("archival load must not capture the current installation")

    monkeypatch.setattr(module, "capture_memory_source", must_not_capture)
    monkeypatch.setattr(module, "capture_memory_runtime", must_not_capture)
    assert load_memory_plan(path, dataset, manifest, check_runtime=False) == plan


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", True),
        ("schema_version", 2),
        ("stage", "formal_test"),
        ("protocol_id", "any-action"),
        ("baseline_version", "unreviewed"),
        ("action_space_id", "arbitrary-subset"),
        ("aggregation_policy", "per-observation-mean"),
        ("comparison_policy", "drop-missing"),
        ("report_schema_version", 1.0),
        ("execution_policy", "online-search"),
    ],
)
def test_resigned_unknown_policies_rejected_even_for_archive(
    tmp_path, dataset, manifest, plan, field, value
):
    payload = memory_plan_payload(plan)
    payload[field] = value
    _resign(payload)
    path = tmp_path / "tampered.json"
    _save_raw(path, payload)
    with pytest.raises(ValueError, match="unsupported memory plan"):
        load_memory_plan(path, dataset, manifest, check_runtime=False)


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("budget", "fit_updates", 1),
        ("budget", "fit_updates", False),
        ("budget", "decisions_per_context", 2),
        ("budget", "legal_action_count", 11),
        ("budget", "online_evaluations", 1),
        ("budget", "new_setting", 10),
        ("runtime", "gpu", "cuda"),
        ("runtime", "python_version", True),
        ("runtime", "python_implementation", ""),
        ("source", "hash_policy", "raw-byte-other-v2"),
        ("source", "source_id", "0" * 64),
    ],
)
def test_resigned_nested_unknown_or_invalid_values_rejected(
    tmp_path, dataset, manifest, plan, section, field, value
):
    payload = memory_plan_payload(plan)
    payload[section][field] = value
    _resign(payload)
    path = tmp_path / "tampered.json"
    _save_raw(path, payload)
    with pytest.raises(ValueError):
        load_memory_plan(path, dataset, manifest, check_runtime=False)


@pytest.mark.parametrize(
    "field,value",
    [
        ("new_setting", 1),
        ("methods", [{"method_id": "uniform", "config": {"temperature": 2}}]),
        ("methods", [{"method_id": "coms", "config": {}}]),
        ("methods", [{"method_id": "uniform", "config": {}, "extra": 1}]),
        ("methods", {"uniform": {}}),
        ("method_seeds", "0"),
        ("method_seeds", [True]),
        ("methods", []),
    ],
)
def test_resigned_unknown_queue_schema_rejected(
    tmp_path, dataset, manifest, plan, field, value
):
    payload = memory_plan_payload(plan)
    payload[field] = value
    _resign(payload)
    path = tmp_path / "tampered.json"
    _save_raw(path, payload)
    with pytest.raises(ValueError):
        load_memory_plan(path, dataset, manifest, check_runtime=False)


def test_unresigned_mutation_rejected(tmp_path, dataset, manifest, plan):
    payload = memory_plan_payload(plan)
    payload["method_seeds"] = [99]
    path = tmp_path / "tampered.json"
    _save_raw(path, payload)
    with pytest.raises(ValueError, match="content hash mismatch"):
        load_memory_plan(path, dataset, manifest)


@pytest.mark.parametrize(
    "text",
    [
        '{"schema_version":1,"schema_version":1}',
        '{"nested":{"value":1,"value":2}}',
        '{"value":NaN}',
        '{"value":Infinity}',
        '{"value":1e999}',
        "[]",
    ],
)
def test_json_duplicate_keys_and_nonfinite_numbers_rejected(
    tmp_path, dataset, manifest, text
):
    path = tmp_path / "invalid.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_memory_plan(path, dataset, manifest)


@pytest.mark.parametrize(
    "mutation", ["unsafe", "nul-byte", "duplicate", "missing", "unsorted", "bad-hash"]
)
def test_source_inventory_strict_even_after_resigning(
    tmp_path, dataset, manifest, plan, mutation
):
    payload = memory_plan_payload(plan)
    entries = payload["source"]["files"]
    if mutation == "unsafe":
        entries[0][0] = "../../memory_untrusted.py"
    elif mutation == "nul-byte":
        entries[0][0] = "evaluation/memory_untrusted\x00.py"
    elif mutation == "duplicate":
        entries.append(entries[0])
    elif mutation == "missing":
        entries[:] = entries[1:]
    elif mutation == "unsorted":
        entries.reverse()
    else:
        entries[0][1] = "not-a-sha256"
    payload["source"]["source_id"] = _digest(
        {key: value for key, value in payload["source"].items() if key != "source_id"}
    )
    _resign(payload)
    path = tmp_path / "tampered.json"
    _save_raw(path, payload)
    with pytest.raises(ValueError):
        load_memory_plan(path, dataset, manifest, check_runtime=False)


def test_source_hashes_are_portable_checkout_wheel_and_lf_crlf(tmp_path, monkeypatch):
    inventory = capture_memory_source()
    root = tmp_path / "checkout" / "llm_design_bench"
    root.mkdir(parents=True)
    for relative, _ in inventory.files:
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"# package source\r\nVALUE = 1\r\n")
    monkeypatch.setattr(module.importlib.resources, "files", lambda package: root)
    checkout = capture_memory_source()
    wheel = tmp_path / "package.whl"
    with ZipFile(wheel, "w") as archive:
        for relative, _ in inventory.files:
            archive.writestr(
                f"llm_design_bench/{relative}", b"# package source\nVALUE = 1\n"
            )
        # Irrelevant files and compiled bytecode are not source requirements.
        archive.writestr("llm_design_bench/not_memory.py", b"irrelevant")
        archive.writestr("llm_design_bench/__pycache__/memory_types.pyc", b"bytecode")
    with ZipFile(wheel) as archive:
        monkeypatch.setattr(
            module.importlib.resources,
            "files",
            lambda package: ZipPath(archive, "llm_design_bench/"),
        )
        installed = capture_memory_source()
    assert checkout == installed
    assert checkout.source_id == installed.source_id
    assert all(not Path(name).is_absolute() for name, _ in installed.files)


def test_runtime_locks_python_patch_without_platform_or_compiler(monkeypatch):
    monkeypatch.setattr(module.platform, "python_implementation", lambda: "CPython")
    monkeypatch.setattr(module.platform, "python_version", lambda: "3.12.10")
    monkeypatch.setattr(module.importlib.metadata, "version", lambda name: "0.1.0")
    assert capture_memory_runtime() == MemoryRuntimeRequirements(
        "CPython", "3.12.10", "0.1.0"
    )


def test_locked_directory_rejects_plan_writer(tmp_path, plan):
    path = tmp_path / "locked" / "plan.json"
    with (
        result_directory_lock(path.parent),
        pytest.raises(RuntimeError, match="another"),
    ):
        save_memory_plan(plan, path)
    assert not path.exists()


def test_competing_writers_never_overwrite_plan(tmp_path, plan):
    path = tmp_path / "race" / "plan.json"
    barrier = Barrier(2)
    alternatives = (plan, replace(plan, experiment_id="different-plan"))

    def write(candidate):
        barrier.wait(timeout=10)
        try:
            save_memory_plan(candidate, path)
            return candidate.plan_id
        except (FileExistsError, RuntimeError):
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(write, alternatives))
    winners = [result for result in results if result is not None]
    assert len(winners) == 1
    assert json.loads(path.read_text(encoding="utf-8"))["plan_id"] == winners[0]
