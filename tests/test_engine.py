"""Behavioural contracts for actual learning, trace identity, state reuse and controls."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import io
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import pytest
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from neural_studio.catalog import CNN
from neural_studio.data import load_dataset, project_path, validate_npz_file
from neural_studio.engine import execute
from neural_studio.graph import compile_graph, execution_signature, validate_graph


def make_graph(task="classification", method="divide", architecture=None):
    return {"format_version": "0.2", "nodes": [
        {"id": "data", "type": "input", "parameters": {"train_dataset": "train", "validation_dataset": "valid", "run_dataset": "valid"}},
        {"id": "normalize", "type": "normalize", "parameters": {"method": method, "divisor": 16 if task == "classification" else 1}},
        {"id": "net", "type": "network", "parameters": {"task": task, **({"architecture": architecture} if architecture else {})}},
        {"id": "result", "type": "output", "parameters": {"task": task}},
    ], "edges": [{"id": str(i), "source": a, "source_port": "out", "target": b, "target_port": "in"} for i, (a, b) in enumerate([("data", "normalize"), ("normalize", "net"), ("net", "result")])]}


def save_dataset(root, name, X, y):
    arrays = {"X": np.asarray(X, dtype=np.float32), "ids": np.arange(len(X)).astype(str)}
    if y is not None:
        arrays["y"] = np.asarray(y)
    np.savez_compressed(root / f"{name}.npz", **arrays)
    return {"id": name, "kind": "npz", "path": f"{name}.npz", "options": {}}


def request(root, graph, datasets, run_id="train-1", mode="train", **overrides):
    # These existing tests intentionally inspect complete training trajectories.
    settings = {"epochs": 5, "batch_size": 64, "learning_rate": .01, "seed": 42, "device": "cpu", "save_model": True, "training_replay": True}
    settings.update(overrides.pop("settings", {}))
    return {"project_dir": str(root), "run_dir": str(root / "runs" / run_id), "graph": graph, "datasets": datasets,
            "run_id": run_id, "mode": mode,
            "settings": settings, **overrides}


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("trained-engine")
    digits = load_digits()
    train_ids, valid_ids = train_test_split(np.arange(len(digits.target)), test_size=.25, stratify=digits.target, random_state=42)
    train_ids, valid_ids = train_ids[:500], valid_ids[:150]
    datasets = [save_dataset(root, "train", digits.images[train_ids, None], digits.target[train_ids]), save_dataset(root, "valid", digits.images[valid_ids, None], digits.target[valid_ids])]
    graph = make_graph()
    events = []
    result = execute(request(root, graph, datasets), events.append)
    return root, graph, datasets, result, events


def read_rows(root, result, phase, epoch=None):
    files = [f for f in result["outputs"] if f["phase"] == phase and (epoch is None or f["epoch"] == epoch)]
    return [json.loads(line) for f in files for line in (root / f["path"]).read_text().splitlines()]


def test_real_classification_training_improves_and_reaches_outputs(trained):
    root, graph, datasets, result, events = trained
    history = [x for x in result["metrics"]["history"] if x["phase"] == "train"]
    assert history[-1]["loss"] < history[0]["loss"] * .5
    assert result["metrics"]["validation"]["accuracy"] > .75
    assert result["model_saved"] and (root / result["model_dir"] / "index.json").is_file()
    assert len(read_rows(root, result, "train", 5)) == 500
    assert len(read_rows(root, result, "validation", 5)) == 150
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    assert events[-1]["type"] == "run_finished"
    output = next(e for e in events if e["type"] == "sample_decided" and e["node_id"] == "result")
    assert output["details"]["end_to_end_ms"] >= 0
    assert output["details"]["latency_scope"] == "batch_pipeline_including_wait"
    assert all(stat["queue_depth"] == 0 and stat["active_samples"] == 0 for stat in result["node_stats"].values())
    assert all(e["details"]["queue_depth"] >= 0 for e in events if e["type"] == "node_stats")
    packets = {e["packet_id"]: e for e in events if e["type"] == "sample_emitted"}
    assert len(packets) == sum(e["type"] == "sample_emitted" for e in events)
    for child in packets.values():
        for parent_id in child["parent_packet_ids"]:
            parent = packets[parent_id]
            assert parent["seq"] < child["seq"]
            assert (parent["sample_id"], parent["phase"], parent["epoch"], parent["step"]) == (child["sample_id"], child["phase"], child["epoch"], child["step"])
    sample_id = next(e["sample_id"] for e in packets.values() if e["phase"] == "train")
    source_passes = [e for e in packets.values() if e["sample_id"] == sample_id and e["node_id"] == "data"]
    assert {e["epoch"] for e in source_passes} == {1, 2, 3, 4, 5}
    assert len({e["packet_id"] for e in source_passes}) == 5


def test_saved_model_predictions_match_training_validation(trained):
    root, graph, datasets, saved, events = trained
    observed = []
    result = execute(request(root, graph, datasets, "reload", "run", model_dir=str(root / saved["model_dir"])), observed.append)
    assert result["metrics"]["run"]["loss"] == saved["metrics"]["validation"]["loss"]
    old = {e["sample_id"]: e["details"]["probabilities"] for e in events if e["type"] == "sample_decided" and e["node_id"] == "net" and e["phase"] == "validation" and e["epoch"] == 5}
    new = {e["sample_id"]: e["details"]["probabilities"] for e in observed if e["type"] == "sample_decided" and e["node_id"] == "net"}
    assert old.keys() == new.keys()
    for key in old:
        np.testing.assert_allclose(old[key], new[key], atol=1e-7)


def test_unlabelled_inference_never_claims_correctness(trained):
    root, graph, datasets, saved, _ = trained
    values = load_dataset(root, datasets[1])
    unlabelled = save_dataset(root, "unlabelled", values.X[:6], None)
    changed = deepcopy(graph)
    changed["nodes"][0]["parameters"]["run_dataset"] = "unlabelled"
    events = []
    result = execute(request(root, changed, [*datasets, unlabelled], "unknown-labels", "run", model_dir=str(root / saved["model_dir"])), events.append)
    assert result["metrics"]["run"]["accuracy"] is None
    assert result["metrics"]["run"]["labelled_samples"] == 0
    decisions = [e for e in events if e["type"] == "sample_decided"]
    assert decisions and all(e["details"]["truth"] is None and e["details"]["correct"] is None for e in decisions)


def test_frozen_network_requires_weights_and_preserves_loaded_parameters(trained):
    root, original, datasets, saved, _ = trained
    graph = deepcopy(original)
    graph["nodes"][2]["parameters"]["frozen"] = True
    events = []
    with pytest.raises(ValueError, match="冻结"):
        execute(request(root, graph, datasets, "frozen-without-weights"), events.append)
    assert events[-1]["type"] == "run_failed" and events[-1]["node_id"] == "net"
    result = execute(request(root, graph, datasets, "frozen-loaded", model_dir=str(root / saved["model_dir"]),
                             settings={"epochs": 1, "batch_size": 64, "save_model": True}), lambda _: None)
    assert result["metrics"]["validation"]["loss"] == saved["metrics"]["validation"]["loss"]
    old_dir, new_dir = root / saved["model_dir"], root / result["model_dir"]
    old_index = json.loads((old_dir / "index.json").read_text())
    new_index = json.loads((new_dir / "index.json").read_text())
    with np.load(old_dir / old_index["states"]["net"]["weights"], allow_pickle=False) as before, np.load(new_dir / new_index["states"]["net"]["weights"], allow_pickle=False) as after:
        for name in before.files:
            np.testing.assert_array_equal(before[name], after[name])


def test_actual_class_routes_partition_samples_without_mixing_rows(trained):
    root, original, datasets, saved, _ = trained
    graph = deepcopy(original)
    graph["nodes"][-1]["id"] = "matched"
    graph["nodes"] += [{"id": "route", "type": "route", "parameters": {"classes": [0, 1, 2]}}, {"id": "other", "type": "output", "parameters": {}}]
    graph["edges"] = graph["edges"][:2] + [
        {"id": "r1", "source": "net", "source_port": "out", "target": "route", "target_port": "in"},
        {"id": "r2", "source": "route", "source_port": "match", "target": "matched", "target_port": "in"},
        {"id": "r3", "source": "route", "source_port": "other", "target": "other", "target_port": "in"},
    ]
    assert execution_signature(graph) == execution_signature(original)
    events = []
    result = execute(request(root, graph, datasets, "route-run", "run", model_dir=str(root / saved["model_dir"])), events.append)
    rows = read_rows(root, result, "run")
    assert len(rows) == 150 and len({x["sample_id"] for x in rows}) == 150
    chosen = {e["sample_id"]: e["output_port"] for e in events if e["type"] == "sample_decided" and e["node_id"] == "route"}
    for row in rows:
        assert chosen[row["sample_id"]] == ("match" if row["prediction"] in [0, 1, 2] else "other")
    emitted = {e["packet_id"]: e for e in events if e["type"] == "sample_emitted"}
    for event in emitted.values():
        for parent in event.get("parent_packet_ids", []):
            assert emitted[parent]["sample_id"] == event["sample_id"]
    assert all(stat["queue_depth"] == 0 and stat["active_samples"] == 0 for stat in result["node_stats"].values())


def test_capsule_stats_measure_whole_call_without_double_counting_broadcast(trained):
    root, original, datasets, saved, _ = trained
    graph = deepcopy(original)
    # The same one external stream broadcasts to two internal entry nodes.
    # One branch computes an extra transformation; the real exit remains net.
    graph["nodes"].append({"id": "side", "type": "flatten", "parameters": {}})
    graph["edges"].append({"id": "broadcast", "source": "data", "source_port": "out", "target": "side", "target_port": "in"})
    display = {"normalize": "capsule", "net": "capsule", "side": "capsule"}
    events = []
    result = execute(request(root, graph, datasets, "capsule-observation", "run", model_dir=str(root / saved["model_dir"]), display_nodes=display), events.append)
    outer = result["node_stats"]["capsule"]
    assert outer["timing_scope"] == "sum_internal_batch_service"
    assert outer["processed_samples"] == 150
    assert outer["queue_depth"] == outer["active_samples"] == 0
    observations = [e for e in events if e["type"] == "node_stats" and e["node_id"] == "capsule"]
    assert observations and max(e["details"]["queue_depth"] for e in observations) == 64
    assert max(e["details"]["active_samples"] for e in observations) == 64
    assert all("display_node_id" not in e for e in observations)
    totals = {}
    for event in events:
        if event["type"] == "node_finished" and event["node_id"] in display:
            totals[event["step"]] = totals.get(event["step"], 0.) + event["details"]["service_ms"]
    assert outer["mean_service_ms"] == pytest.approx(np.mean(list(totals.values())))
    assert outer["p95_service_ms"] == pytest.approx(np.percentile(list(totals.values()), 95))
    assert outer["last_service_ms"] == pytest.approx(totals[max(totals)])
    assert outer["last_batch_size"] == 22
    assert outer["p95_window_batches"] == 3
    boundaries = [e for e in events if e["type"] == "sample_emitted" and e.get("details", {}).get("module_boundary_output")]
    assert len(boundaries) == 150 and all(e["node_id"] == "net" for e in boundaries)


def test_standardization_only_fits_training_data(tmp_path):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 3)).astype(np.float32)
    labels = (X[:, 0] > 0).astype(int)
    datasets = [save_dataset(tmp_path, "train", X, labels), save_dataset(tmp_path, "valid", X[:20] + 100, labels[:20])]
    result = execute(request(tmp_path, make_graph(method="standard"), datasets, settings={"epochs": 1, "batch_size": 20, "save_model": True}), lambda _: None)
    directory = tmp_path / result["model_dir"]
    index = json.loads((directory / "index.json").read_text())
    with np.load(directory / index["states"]["normalize"]["weights"], allow_pickle=False) as state:
        np.testing.assert_allclose(state["mean"], X.mean(axis=0), atol=1e-6)
        assert np.max(np.abs(state["mean"])) < 1


def test_regression_learns_numeric_target_and_respects_no_model_save(tmp_path):
    rng = np.random.default_rng(12)
    X = rng.normal(size=(240, 2)).astype(np.float32)
    y = 2 * X[:, 0] - .7 * X[:, 1]
    datasets = [save_dataset(tmp_path, "train", X[:180], y[:180]), save_dataset(tmp_path, "valid", X[180:], y[180:])]
    arch = [{"type": "linear", "out_features": 24}, {"type": "tanh"}, {"type": "linear", "out_features": "auto"}]
    result = execute(request(tmp_path, make_graph("regression", architecture=arch), datasets,
                             settings={"epochs": 20, "batch_size": 30, "learning_rate": .02, "save_model": False}), lambda _: None)
    assert result["metrics"]["validation"]["rmse"] < .5
    assert not result["model_saved"] and result["model_dir"] is None
    assert not (tmp_path / "runs/train-1/model").exists()
    assert all(row["correct"] is None for row in read_rows(tmp_path, result, "validation", 20))


def test_cnn_has_real_forward_backward_and_bad_shapes_report_node(tmp_path):
    digits = load_digits()
    datasets = [save_dataset(tmp_path, "train", digits.images[:100, None], digits.target[:100]), save_dataset(tmp_path, "valid", digits.images[100:130, None], digits.target[100:130])]
    graph = make_graph(architecture=CNN)
    result = execute(request(tmp_path, graph, datasets, settings={"epochs": 1, "batch_size": 25}), lambda _: None)
    assert np.isfinite(result["metrics"]["train"]["loss"])
    wrong = deepcopy(graph)
    wrong["nodes"][2]["parameters"]["architecture"] = [{"type": "linear", "out_features": "auto"}]
    events = []
    with pytest.raises(ValueError, match="flatten"):
        execute(request(tmp_path, wrong, datasets, "wrong-shape"), events.append)
    assert events[-1]["type"] == "run_failed" and events[-1]["node_id"] == "net"


def test_pause_step_and_cancel_are_compute_safe_points(trained):
    root, graph, datasets, saved, _ = trained
    run_dir = root / "runs/controlled"
    run_dir.mkdir(parents=True)
    control = run_dir / "control.json"
    def set_control(state, token=0):
        temp = control.with_suffix(".new")
        temp.write_text(json.dumps({"state": state, "step_token": token}))
        temp.replace(control)
    def wait_for(predicate):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(.01)
        raise AssertionError("safe point not reached")
    set_control("paused")
    events = []
    req = request(root, graph, datasets, "controlled", "run", model_dir=str(root / saved["model_dir"]), control_path=str(control), settings={"batch_size": 16})
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(execute, req, events.append)
        try:
            wait_for(lambda: any(e["type"] == "run_paused" for e in events))
            assert not any(e["type"] == "sample_emitted" for e in events)
            set_control("paused", 1)
            wait_for(lambda: sum(e["type"] == "run_paused" for e in events) >= 2)
            outputs = [e for e in events if e["type"] == "sample_decided" and e.get("node_id") == "result"]
            assert len(outputs) == 16
            set_control("cancelled", 1)
            result = future.result(timeout=15)
            assert result["cancelled"] and events[-1]["type"] == "run_cancelled"
        finally:
            set_control("cancelled", 2)


@pytest.mark.parametrize("change", [
    lambda g: g["nodes"][0]["parameters"].update(train_dataset={"bad": 1}),
    lambda g: g["nodes"][1].update(parameters=[]),
    lambda g: g["nodes"][2]["parameters"].update(task=[]),
    lambda g: g["edges"][0].update(source_port=[]),
    lambda g: g["nodes"][3]["parameters"].update(output_dir="../other-project"),
    lambda g: g["nodes"][2]["parameters"].update(architecture=[{"type": []}]),
    lambda g: g["nodes"][0]["parameters"].update(test_dataset={"bad": 1}),
    lambda g: g["nodes"][2]["parameters"].update(frozen="false"),
    lambda g: g["nodes"][0]["parameters"].update(sample_mode="many-sources"),
])
def test_malformed_user_graph_returns_locatable_errors(change):
    graph = make_graph()
    change(graph)
    result = validate_graph(graph, datasets=[{"id": "train"}, {"id": "valid"}])
    assert result["valid"] is False and result["errors"]


def test_graph_signature_and_literal_source_safety(tmp_path):
    graph = make_graph()
    changed = deepcopy(graph)
    changed["nodes"][0]["parameters"]["run_dataset"] = "different"
    changed["nodes"][-1]["parameters"]["output_dir"] = "new-results"
    changed["nodes"][2]["name"] = "重命名"
    assert execution_signature(changed) == execution_signature(graph)
    marker = tmp_path / "injected"
    evil = f"x'); __import__('pathlib').Path({str(marker)!r}).write_text('bad'); #"
    graph["nodes"][1]["id"] = evil
    graph["edges"][0]["target"] = evil
    graph["edges"][1]["source"] = evil
    source = compile_graph(graph)
    namespace = {}
    exec(compile(source, "generated.py", "exec"), namespace)
    assert not marker.exists() and "def execute_batch" in source


@pytest.mark.parametrize("sample_mode,raw_shape,expected_shape", [
    ("scalar", (1, 1), [1]),
    ("vector", (2, 2), [4]),
    ("image", (4, 4), [1, 4, 4]),
])
def test_selected_input_modes_apply_to_real_train_validation_test_and_run(tmp_path, sample_mode, raw_shape, expected_shape):
    rng = np.random.default_rng(11)
    X = rng.normal(size=(64, *raw_shape)).astype(np.float32)
    y = np.arange(64) % 2
    # image mode treats HxW and CxHxW with C=1 consistently, without adding a
    # second channel dimension on subsequent passes.
    validation = X[32:48, None] if sample_mode == "image" else X[32:48]
    datasets = [save_dataset(tmp_path, "train", X[:32], y[:32]),
                save_dataset(tmp_path, "valid", validation, y[32:48]),
                save_dataset(tmp_path, "test", X[48:], y[48:])]
    graph = make_graph()
    graph["nodes"][0]["parameters"].update(sample_mode=sample_mode, test_dataset="test", run_dataset="test")
    assert execution_signature(graph) != execution_signature(make_graph())
    events = []
    saved = execute(request(tmp_path, graph, datasets, settings={"epochs": 1, "batch_size": 16}), events.append)
    assert {e["phase"] for e in events if e["type"] == "sample_emitted"} == {"train", "validation", "test"}
    input_events = [e for e in events if e["type"] == "sample_emitted" and e["node_id"] == "data"]
    assert input_events and all(e["preview"]["shape"] == expected_shape for e in input_events)
    for descriptor in datasets:
        expected = load_dataset(tmp_path, descriptor)
        emitted_ids = {e["sample_id"] for e in input_events if e["sample_id"].startswith(descriptor["id"] + ":")}
        assert emitted_ids == set(expected.sample_ids)
    model_dir = tmp_path / saved["model_dir"]
    index = json.loads((model_dir / "index.json").read_text())
    metadata = json.loads((model_dir / index["states"]["net"]["metadata"]).read_text())
    assert metadata["input_shape"] == expected_shape
    observed = []
    loaded = execute(request(tmp_path, graph, datasets, "mode-run", "run", model_dir=str(model_dir), settings={"batch_size": 16}), observed.append)
    assert loaded["metrics"]["run"]["loss"] == saved["metrics"]["test"]["loss"]
    assert all(e["preview"]["shape"] == expected_shape for e in observed if e["type"] == "sample_emitted" and e["node_id"] == "data")


@pytest.mark.parametrize("sample_mode", ["scalar", "image"])
def test_incompatible_input_mode_reports_source_node(tmp_path, sample_mode):
    X = np.arange(60, dtype=np.float32).reshape(20, 3)
    y = np.arange(20) % 2
    datasets = [save_dataset(tmp_path, "train", X[:12], y[:12]), save_dataset(tmp_path, "valid", X[12:], y[12:])]
    graph = make_graph()
    graph["nodes"][0]["parameters"]["sample_mode"] = sample_mode
    events = []
    with pytest.raises(ValueError, match="输入"):
        execute(request(tmp_path, graph, datasets), events.append)
    assert events[-1]["type"] == "run_failed" and events[-1]["node_id"] == "data"


def test_npz_header_cannot_claim_an_array_larger_than_archive_entry(tmp_path):
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, {"descr": "<f4", "fortran_order": False, "shape": (1_000_000_000, 1)})
    path = tmp_path / "forged.npz"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("X.npy", header.getvalue())
    with pytest.raises(ValueError, match="字节数量"):
        validate_npz_file(path)
    np.savez(tmp_path / "object.npz", X=np.asarray([object()], dtype=object))
    with pytest.raises(ValueError, match="反序列化"):
        validate_npz_file(tmp_path / "object.npz")


def test_image_labels_none_and_dataset_shape_errors(tmp_path):
    from PIL import Image
    folder = tmp_path / "images/container"
    folder.mkdir(parents=True)
    Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(folder / "a.png")
    descriptor = {"id": "pictures", "kind": "image_folder", "path": "images", "options": {"size": [8, 8], "labels_mode": "none"}}
    data = load_dataset(tmp_path, descriptor, require_labels=False)
    assert data.X.shape == (1, 1, 8, 8) and data.y is None
    with pytest.raises(ValueError, match="子文件夹"):
        load_dataset(tmp_path, descriptor, require_labels=True)
    np.savez(tmp_path / "bad.npz", X=np.ones((3, 2)), y=np.array(1))
    with pytest.raises(ValueError, match="标签"):
        load_dataset(tmp_path, {"id": "bad", "kind": "npz", "path": "bad.npz"})
    np.savez(tmp_path / "scalar.npz", X=np.array(1), y=np.array(1))
    with pytest.raises(ValueError, match="样本数组"):
        load_dataset(tmp_path, {"id": "bad", "kind": "npz", "path": "scalar.npz"})
    with pytest.raises(ValueError, match="相对路径"):
        project_path(tmp_path, "../other/results.json")

