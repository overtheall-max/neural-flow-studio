"""Training observation is optional; learning, outputs and run mode remain real."""
import io
import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from neural_studio.api import create_app
from neural_studio import engine
from neural_studio.projects import ProjectError, ProjectStore, sanitize_settings
from neural_studio.registry import ModuleRegistry
from neural_studio.runs import RunManager, RunState


def graph(bindings):
    return {"format_version": "0.2", "nodes": [
        {"id": "input", "type": "input", "parameters": {f"{phase}_dataset": name for phase, name in bindings.items()}},
        {"id": "net", "type": "network", "parameters": {"task": "classification", "architecture": [
            {"type": "flatten"}, {"type": "linear", "out_features": "auto"}]}},
        {"id": "output", "type": "output", "parameters": {"task": "classification"}},
    ], "edges": [
        {"id": "a", "source": "input", "source_port": "out", "target": "net", "target_port": "in"},
        {"id": "b", "source": "net", "source_port": "out", "target": "output", "target_port": "in"},
    ]}


def arrays(count):
    labels = np.arange(count) % 2
    return {"X": np.repeat(labels[:, None], 4, axis=1).reshape(count, 1, 2, 2).astype(np.float32),
            "y": labels.astype(np.int64), "ids": np.array([f"sample-{i}" for i in range(count)])}


def settings(replay=False, record=False):
    return {"epochs": 2, "batch_size": 4, "learning_rate": 0.01, "seed": 42,
            "device": "cpu", "training_replay": replay, "record_trace": record, "save_model": True}


def read_rows(root, result):
    return [json.loads(line) for output in result["outputs"] for line in (root / output["path"]).read_text().splitlines()]


def wait_run(client, pid, rid):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        response = client.get(f"/api/projects/{pid}/runs/{rid}")
        assert response.status_code == 200, response.text
        state = response.json()
        if state["status"] not in {"queued", "running", "paused"}:
            assert state["status"] == "completed", state
            return state
        time.sleep(.02)
    raise AssertionError("Real training worker did not finish")


def test_replay_defaults_off_and_strict_boolean(tmp_path):
    assert sanitize_settings(None)["training_replay"] is False
    assert sanitize_settings({"record_trace": True})["training_replay"] is False
    assert ProjectStore(tmp_path).create("默认不生成训练轨迹")["settings"]["training_replay"] is False
    for invalid in (0, 1, None, "false", [], {}):
        with pytest.raises(ProjectError, match="training_replay"):
            sanitize_settings({"training_replay": invalid})


def test_legacy_project_get_defaults_replay_off_without_rewriting(tmp_path):
    store = ProjectStore(tmp_path)
    project = store.create("旧项目设置默认关闭回放")
    del project["settings"]["training_replay"]
    path = store.directory(project["id"]) / "project.json"
    original = json.dumps(project, ensure_ascii=False)
    path.write_text(original)
    assert store.get(project["id"])["settings"]["training_replay"] is False
    assert path.read_text() == original


def test_disabled_replay_skips_trace_construction_without_changing_learning(tmp_path, monkeypatch):
    datasets = []
    for phase, count in (("train", 8), ("validation", 4), ("test", 4)):
        np.savez_compressed(tmp_path / f"{phase}.npz", **arrays(count))
        datasets.append({"id": phase, "kind": "npz", "path": f"{phase}.npz"})
    workflow = graph({"train": "train", "validation": "validation", "test": "test", "run": "test"})
    real_emit, real_preview = engine.ExecutionContext.emit, engine.preview_sample
    attempted, previews = [], []

    def observe_emit(self, kind, **fields):
        attempted.append((self.phase, kind))
        return real_emit(self, kind, **fields)

    def observe_preview(value):
        previews.append(1)
        return real_preview(value)

    monkeypatch.setattr(engine.ExecutionContext, "emit", observe_emit)
    monkeypatch.setattr(engine, "preview_sample", observe_preview)
    outcomes = {}
    for replay in (False, True):
        attempted.clear()
        previews.clear()
        events = []
        request = {"project_dir": str(tmp_path), "run_dir": str(tmp_path / "runs" / str(replay)),
                   "graph": workflow, "datasets": datasets, "run_id": str(replay), "mode": "train", "settings": settings(replay, True)}
        result = engine.execute(request, events.append)
        assert any(kind == "epoch_metrics" for _, kind in attempted)
        assert any(kind == "node_stats" for _, kind in attempted)
        assert any(phase == "train" and kind.startswith("sample_") for phase, kind in attempted) is replay
        assert {event["phase"] for event in events if event["type"].startswith("sample_")} == (
            {"train", "validation", "test"} if replay else {"validation", "test"}
        )
        assert [event["seq"] for event in events] == list(range(1, len(events) + 1))
        assert result["model_saved"] is True
        rows = read_rows(tmp_path, result)
        assert len(rows) == 28 and all(row["preview"] for row in rows)
        if replay:
            assert len(previews) > len(rows)
        else:
            # Train-phase intermediate previews are skipped while validation and
            # test phases still trace samples for U02 inspection.
            context = engine.ExecutionContext(request, events.append)
            context.emit("sample_emitted", sample_id="unexpected")
            assert context.seq == 0
        model_root = tmp_path / result["model_dir"]
        index = json.loads((model_root / "index.json").read_text())
        with np.load(model_root / index["states"]["net"]["weights"], allow_pickle=False) as saved:
            weights = {name: saved[name].copy() for name in saved.files}
        outcomes[replay] = (result, rows, weights, len(previews))
    assert outcomes[False][3] < outcomes[True][3]
    assert outcomes[False][0]["metrics"] == outcomes[True][0]["metrics"]
    assert [{key: value for key, value in row.items() if key != "latency_ms"} for row in outcomes[False][1]] == [
        {key: value for key, value in row.items() if key != "latency_ms"} for row in outcomes[True][1]]
    for name, weights in outcomes[False][2].items():
        np.testing.assert_array_equal(weights, outcomes[True][2][name])


@pytest.mark.parametrize("replay,record", [(False, False), (False, True), (True, False), (True, True)])
def test_real_worker_cache_spool_recording_matrix_and_run_mode(tmp_path, replay, record):
    app = create_app(tmp_path)
    with TestClient(app) as client:
        store, manager = app.state.store, app.state.manager
        project = store.create("回放与记录独立性验收")
        pid, bindings = project["id"], {}
        for phase, count in (("train", 8), ("validation", 4), ("test", 4)):
            data = io.BytesIO()
            np.savez_compressed(data, **arrays(count))
            bindings[phase] = store.add_dataset_bytes(pid, [(phase + ".npz", data.getvalue())], "npz")["id"]
        bindings["run"] = bindings["test"]
        project = store.update(pid, graph=graph(bindings))
        response = client.post(f"/api/projects/{pid}/runs", json={"mode": "train", "settings": settings(replay, record)})
        assert response.status_code == 201, response.text
        rid = response.json()["run_id"]
        result = wait_run(client, pid, rid)
        state = manager.states[(pid, rid)]
        state.thread.join(timeout=5)
        assert state.process.poll() == 0
        assert result["metrics"]["history"] and result["node_stats"]
        def assert_partition(meta, count):
            outputs = meta["result"]["outputs"]
            summary = read_rows(store.directory(pid), {"outputs": [item for item in outputs if item["node_id"] == "output"]})
            branches = read_rows(store.directory(pid), {"outputs": [item for item in outputs if item["node_id"] != "output"]})
            def identity(row):
                return row["sample_id"], row["phase"], row["epoch"]
            assert len(summary) == len(branches) == count
            assert len({identity(row) for row in summary}) == len({identity(row) for row in branches}) == count
            assert {identity(row): (row["prediction"], row["truth"], row["correct"]) for row in summary} == {
                identity(row): (row["prediction"], row["truth"], row["correct"]) for row in branches}
            return summary
        summary = assert_partition(result, 28)
        cached = list(state.events)
        expected_phases = {"train", "validation", "test"} if replay else {"validation", "test"}
        assert any(event["type"].startswith("sample_") and event.get("phase") == "train" for event in cached) is replay
        assert {event["phase"] for event in cached if event["type"].startswith("sample_")} == expected_phases
        # Force the API to read the complete observation spool rather than its
        # deque, so an apparently empty UI cannot mask retained sample traces.
        state.events.clear()
        response = client.get(f"/api/projects/{pid}/runs/{rid}/events", params={"limit": 2000})
        assert response.status_code == 200, response.text
        spooled = response.json()["events"]
        assert spooled == cached
        trace = state.directory / "trace.jsonl"
        assert trace.exists() is record
        if record:
            recorded = [json.loads(line) for line in trace.read_text().splitlines()]
            assert recorded == cached
            assert any(event["type"].startswith("sample_") and event.get("phase") == "train" for event in recorded) is replay
            assert {event["phase"] for event in recorded if event["type"].startswith("sample_")} == expected_phases
        # A saved model must still execute and emit sample trajectories in run
        # mode even when its training_replay setting is false.
        response = client.post(f"/api/projects/{pid}/runs", json={"mode": "run", "settings": settings(False, record)})
        assert response.status_code == 201, response.text
        run_id = response.json()["run_id"]
        inference = wait_run(client, pid, run_id)
        events = client.get(f"/api/projects/{pid}/runs/{run_id}/events", params={"limit": 2000}).json()["events"]
        assert {"sample_entered", "sample_decided", "sample_emitted"}.issubset({event["type"] for event in events})
        expected = {row["sample_id"]: row["prediction"] for row in summary if row["phase"] == "test"}
        assert {row["sample_id"]: row["prediction"] for row in assert_partition(inference, 4)} == expected


def test_recording_toggle_cannot_capture_unexpected_disabled_sample_event(tmp_path):
    store = ProjectStore(tmp_path)
    manager = RunManager(store, ModuleRegistry(store.home))
    project = store.create("拒收意外逐样本事件")
    state = RunState(manager, project, project["graph"], project["graph"], "train", sanitize_settings(None), None, {}, {})
    try:
        state.receive({"run_id": state.run_id, "seq": 1, "type": "run_started"})
        state.recording(True)
        for kind in ("sample_entered", "sample_decided", "sample_emitted", "sample_future_detail"):
            with pytest.raises(ProjectError, match="训练过程回放已关闭"):
                state.receive({"run_id": state.run_id, "seq": 2, "type": kind, "phase": "train", "sample_id": "unexpected"})
        assert state.meta["last_seq"] == 1 and state.meta["recorded_count"] == 0
        assert not (state.directory / "trace.jsonl").exists()
        assert [event["type"] for event in state.events] == ["run_started"]
        state.observation_spool.seek(0)
        assert "sample_" not in state.observation_spool.read()
        # Validation/test sample events remain allowed even when training_replay is false.
        state.receive({"run_id": state.run_id, "seq": 2, "type": "sample_decided", "phase": "validation", "sample_id": "val-0"})
        assert state.meta["last_seq"] == 2 and state.meta["recorded_count"] == 1
    finally:
        state.observation_spool.close()
        manager.close()
