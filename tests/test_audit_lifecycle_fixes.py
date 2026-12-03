"""Regression evidence for audit items 09/11/12/13/14, in temporary projects."""
from copy import deepcopy
import io
import json
from pathlib import Path
import time
import uuid
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from neural_studio.api import create_app
from neural_studio.classification import classification_outputs_graph
from neural_studio.custom_modules import port_names
from neural_studio.projects import ProjectError, ProjectStore, atomic_json, default_graph, sanitize_settings, zip_directory
from neural_studio.registry import ModuleRegistry
from neural_studio.runs import RunManager


def wait_state(client, pid, rid, predicate=None):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        response = client.get(f"/api/projects/{pid}/runs/{rid}")
        assert response.status_code == 200, response.text
        state = response.json()
        if predicate(state) if predicate else state["status"] not in {"queued", "running", "paused"}:
            return state
        time.sleep(.015)
    raise AssertionError("worker did not reach expected state")


def dataset(store, pid, values, labels):
    data = io.BytesIO()
    np.savez_compressed(data, X=np.asarray(values, np.float32), y=np.asarray(labels), ids=np.array([f"s-{i}" for i in range(len(values))]))
    return store.add_dataset_bytes(pid, [("data.npz", data.getvalue())], "npz")


def output_graph(binding, directory, format="jsonl"):
    return {"format_version": "0.2", "nodes": [
        {"id": "input", "type": "input", "parameters": {"run_dataset": binding}},
        {"id": "output", "type": "output", "parameters": {"task": "classification", "adapter": "argmax", "format": format, "output_dir": str(directory)}},
    ], "edges": [{"id": "a", "source": "input", "source_port": "out", "target": "output", "target_port": "in"}]}


def external_run(client, directory, format="jsonl"):
    store = client.app.state.store
    project = store.create("外部输出备份")
    data = dataset(store, project["id"], [[1, 0], [0, 1]], [0, 1])
    project = store.update(project["id"], graph=output_graph(data["id"], directory, format))
    response = client.post(f"/api/projects/{project['id']}/runs", json={"mode": "run", "settings": {"record_trace": True}})
    assert response.status_code == 201, response.text
    state = wait_state(client, project["id"], response.json()["run_id"])
    assert state["status"] == "completed", state
    return project, state


def test_cancelled_results_are_indexed_before_terminal_status_and_survive_restart(tmp_path):
    home = tmp_path / "home"
    with TestClient(create_app(home)) as client:
        project = client.post("/api/projects", json={"name": "取消部分结果", "template": "digits"}).json()
        pid = project["id"]
        response = client.post(f"/api/projects/{pid}/runs", json={"mode": "train", "settings": {"epochs": 500, "batch_size": 16, "training_replay": False}})
        rid = response.json()["run_id"]
        prefix = f"/api/projects/{pid}/runs/{rid}"
        assert client.post(prefix + "/control", json={"action": "pause"}).status_code == 200
        paused = wait_state(client, pid, rid, lambda s: s["status"] == "paused")
        assert client.post(prefix + "/control", json={"action": "step"}).status_code == 200
        wait_state(client, pid, rid, lambda s: s["status"] == "paused" and s["last_seq"] > paused["last_seq"])
        assert client.post(prefix + "/control", json={"action": "cancel"}).status_code == 200
        cancelled = wait_state(client, pid, rid)
        assert cancelled["status"] == "cancelled" and cancelled["result"]["cancelled"]
        assert cancelled["result"]["model_saved"] is False
        assert sum(item["count"] for item in cancelled["result"]["outputs"]) >= 16
        listed = {item["path"] for item in client.get(prefix + "/files").json()["files"]}
        assert {item["path"] for item in cancelled["result"]["outputs"]} <= listed
        assert client.get(prefix + "/classification").json()["summary"]["count"] >= 16
        assert client.get(f"/api/projects/{pid}").json()["active_model_run_id"] is None
        # Earlier releases wrote cancelled result.json but left run.json.result
        # null. Importing that older archive must repair it without a restart.
        legacy = io.BytesIO()
        raw_backup = zip_directory(client.app.state.store.directory(pid))
        with zipfile.ZipFile(io.BytesIO(raw_backup)) as original, zipfile.ZipFile(legacy, "w") as copied:
            for item in original.infolist():
                data = original.read(item.filename)
                if item.filename == f"runs/{rid}/run.json":
                    old_meta = json.loads(data)
                    old_meta["result"] = None
                    data = json.dumps(old_meta).encode()
                copied.writestr(item.filename, data)
        imported = client.post("/api/projects/import", files={"file": ("old-cancelled.nfproject", legacy.getvalue(), "application/zip")})
        assert imported.status_code == 201, imported.text
        imported_prefix = f"/api/projects/{imported.json()['id']}/runs/{rid}"
        assert client.get(imported_prefix).json()["result"]["cancelled"] is True
        assert client.get(imported_prefix + "/classification").json()["summary"]["count"] >= 16
    with TestClient(create_app(home)) as restarted:
        assert restarted.get(prefix).json()["result"]["cancelled"] is True
        assert restarted.get(prefix + "/classification").json()["summary"]["count"] >= 16


def test_legacy_cancelled_result_is_recovered_without_promoting_model(tmp_path):
    store = ProjectStore(tmp_path)
    project = store.create("旧取消记录")
    rid = uuid.uuid4().hex
    directory = store.directory(project["id"]) / "runs" / rid
    atomic_json(directory / "run.json", {"run_id": rid, "project_id": project["id"], "status": "cancelled", "result": None, "last_seq": 1})
    atomic_json(directory / "result.json", {"cancelled": True, "outputs": [{"path": "outputs/partial.jsonl", "count": 2}], "model_saved": False})
    manager = RunManager(store, ModuleRegistry(store.home))
    try:
        assert manager.get(project["id"], rid)["result"]["outputs"][0]["count"] == 2
        assert store.get(project["id"])["active_model_run_id"] is None
    finally:
        manager.close()


def test_batch_size_rejected_consistently_before_worker_start(tmp_path):
    assert sanitize_settings({"batch_size": 1024})["batch_size"] == 1024
    with TestClient(create_app(tmp_path)) as client:
        project = client.post("/api/projects", json={"name": "批次范围", "template": "regression"}).json()
        pid = project["id"]
        for value in (1025, 2048, 4096):
            for endpoint in ("validate", "runs"):
                response = client.post(f"/api/projects/{pid}/{endpoint}", json={"settings": {"batch_size": value}})
                assert response.status_code == 422 and "1024" in response.text
        assert client.get(f"/api/projects/{pid}/runs").json()["runs"] == []


@pytest.mark.parametrize("last_seq,expected_last", [(886, 3144), (4000, 4000)])
def test_crash_trace_recovery_pages_every_durable_event_and_preserves_unrecorded_gap(tmp_path, last_seq, expected_last):
    store = ProjectStore(tmp_path)
    project = store.create("异常轨迹恢复")
    pid, rid = project["id"], uuid.uuid4().hex
    directory = store.directory(pid) / "runs" / rid
    atomic_json(directory / "run.json", {"run_id": rid, "project_id": pid, "status": "running", "last_seq": last_seq, "recorded_count": 886, "recording": True})
    with (directory / "trace.jsonl").open("w") as trace:
        for seq in range(1, 3145):
            trace.write(json.dumps({"run_id": rid, "seq": seq, "type": "node_stats"}) + "\n")
        trace.write('{"run_id":')
    manager = RunManager(store, ModuleRegistry(store.home))
    try:
        recovered = manager.get(pid, rid)
        assert recovered["status"] == "interrupted" and recovered["last_seq"] == expected_last
        assert recovered["recorded_count"] == 3144
        events, after = [], 0
        while True:
            page = manager.events(pid, rid, after=after, limit=1000)
            events.extend(page["events"])
            assert page["partial"] is True
            if not page["has_more"]:
                break
            assert page["next_after"] > after
            after = page["next_after"]
        assert [item["seq"] for item in events] == list(range(1, 3145))
        assert page["next_after"] == expected_last
    finally:
        manager.close()


@pytest.mark.parametrize("classes", [17, 64])
def test_many_class_capsule_trains_exports_imports_and_runs_all_ports(tmp_path, classes):
    with TestClient(create_app(tmp_path)) as client:
        store = client.app.state.store
        project = store.create(f"{classes} 类真实封装")
        values = np.arange(classes * 2).reshape(-1, 1) / classes
        data = dataset(store, project["id"], values, np.arange(classes * 2) % classes)
        holdout = dataset(store, project["id"], values + .01, np.arange(classes * 2) % classes)
        bindings = {"train": data["id"], "test": holdout["id"]}
        graph = classification_outputs_graph(default_graph(dataset_ids=bindings), classes=list(range(classes)), preserve_output=False)
        store.update(project["id"], graph=graph)
        pid = project["id"]
        started = client.post(f"/api/projects/{pid}/runs", json={"mode": "train", "settings": {"epochs": 1, "batch_size": 64}})
        assert started.status_code == 201, started.text
        trained = wait_state(client, pid, started.json()["run_id"])
        assert trained["status"] == "completed", trained
        response = client.post(f"/api/projects/{pid}/modules", json={"name": "完整类别封装", "include_weights": True})
        assert response.status_code == 201, response.text
        module = response.json()
        assert len(module["outputs"]) == classes
        archive = client.get(f"/api/modules/{module['module_id']}/download").content
        imported = client.post("/api/modules/import", files={"file": ("all.nfmodule", archive, "application/zip")})
        assert imported.status_code == 201, imported.text
        module = imported.json()
        caller = {"format_version": "0.2", "nodes": [graph["nodes"][0], {"id": "capsule", "type": "module", "parameters": module["defaults"]}],
                  "edges": [{"id": "entry", "source": "input", "source_port": "out", "target": "capsule", "target_port": "in"}]}
        for index, port in enumerate(module["outputs"]):
            caller["nodes"].append({"id": f"out-{index}", "type": "output", "parameters": {"task": "classification"}})
            caller["edges"].append({"id": f"edge-{index}", "source": "capsule", "source_port": port["name"], "target": f"out-{index}", "target_port": "in"})
        started = client.post(f"/api/projects/{pid}/runs", json={"mode": "run", "graph": caller})
        assert started.status_code == 201, started.text
        ran = wait_state(client, pid, started.json()["run_id"])
        assert ran["status"] == "completed", ran
        assert len(ran["result"]["outputs"]) == classes
        assert sum(item["count"] for item in ran["result"]["outputs"]) == classes * 2
    with pytest.raises(ValueError, match="1 到 64"):
        port_names([f"out_{i}" for i in range(65)])


def test_module_boundary_limit_reports_quantity_without_claiming_bad_names(tmp_path):
    registry = ModuleRegistry(tmp_path)
    module = registry.create_code(name="接口数量", kind="algorithm", source="def transform(inputs, config):\n    return {'out': inputs['in']}\n", trusted=True)
    manifest = registry.get(module["module_id"])
    manifest["body"]["exits"] = [{"external_port": f"out_{i}", "node_id": "implementation", "port": "out"} for i in range(65)]
    with pytest.raises(ProjectError, match="1 到 64") as error:
        registry._validate_manifest(manifest, registry.directory(module["module_id"]))
    assert "重复" not in str(error.value)


@pytest.mark.parametrize("format", ["jsonl", "csv"])
def test_external_output_backup_is_self_contained_and_source_is_unchanged(tmp_path, format):
    with TestClient(create_app(tmp_path / "source")) as source:
        project, state = external_run(source, tmp_path / "external", format)
        pid, rid = project["id"], state["run_id"]
        original_path = Path(state["result"]["outputs"][0]["path"])
        original_bytes = original_path.read_bytes()
        run_file = source.app.state.store.directory(pid) / "runs" / rid / "run.json"
        original_meta = run_file.read_bytes()
        exported = source.get(f"/api/projects/{pid}/export")
        assert exported.status_code == 200, exported.text
        assert original_path.read_bytes() == original_bytes and run_file.read_bytes() == original_meta
        original_path.unlink()  # Only this temporary test's file; prove independence.
        with TestClient(create_app(tmp_path / "restored")) as restored:
            response = restored.post("/api/projects/import", files={"file": ("complete.nfproject", exported.content, "application/zip")})
            assert response.status_code == 201, response.text
            imported = response.json()
            new_id = imported["id"]
            prefix = f"/api/projects/{new_id}/runs/{rid}"
            history = restored.get(prefix).json()
            copied_path = history["result"]["outputs"][0]["path"]
            assert copied_path.startswith("outputs/backup-") and not Path(copied_path).is_absolute()
            downloaded = restored.get(f"/api/projects/{new_id}/file", params={"path": copied_path})
            assert downloaded.status_code == 200 and downloaded.content == original_bytes
            assert restored.get(prefix + "/classification").json()["summary"]["count"] == 2
            assert restored.get(prefix + "/classification").json()["summary"]["correct_count"] == 2
            events = restored.get(prefix + "/events", params={"limit": 2000}).json()["events"]
            assert any(event.get("details", {}).get("path") == copied_path for event in events)
            assert str(original_path) not in json.dumps(history) + json.dumps(events)
            assert restored.get(f"/api/projects/{new_id}/file", params={"path": str(original_path)}).status_code == 422
            next_run = restored.post(f"/api/projects/{new_id}/runs", json={"mode": "run"})
            assert next_run.status_code == 201, next_run.text
            assert wait_state(restored, new_id, next_run.json()["run_id"])["status"] == "completed"


def test_legacy_backup_marks_absent_external_history_and_never_reads_source_path(tmp_path):
    with TestClient(create_app(tmp_path / "source")) as source:
        project, state = external_run(source, tmp_path / "external")
        original_path = state["result"]["outputs"][0]["path"]
        legacy = zip_directory(source.app.state.store.directory(project["id"]), exclude_parts={"worker.log", "request.json", "control.json"})
    with TestClient(create_app(tmp_path / "restored")) as restored:
        response = restored.post("/api/projects/import", files={"file": ("old.nfproject", legacy, "application/zip")})
        assert response.status_code == 201, response.text
        pid = response.json()["id"]
        prefix = f"/api/projects/{pid}/runs/{state['run_id']}"
        meta = restored.get(prefix).json()
        assert meta["status"] == "completed" and meta["result"]["outputs"] == []
        assert meta["result"]["output_availability"] == "unavailable" and meta["warnings"]
        missing = meta["result"]["unavailable_outputs"][0]
        assert missing["original_path"] == original_path and "备份" in missing["reason"]
        result = restored.get(prefix + "/classification")
        assert result.status_code == 200, result.text
        assert result.json()["unavailable_outputs"] and result.json()["availability_message"]
        assert restored.get(f"/api/projects/{pid}/file", params={"path": original_path}).status_code == 422


def test_export_never_copies_another_projects_external_results(tmp_path):
    with TestClient(create_app(tmp_path / "home")) as client:
        project, state = external_run(client, tmp_path / "shared")
        other, other_state = external_run(client, tmp_path / "shared")
        store = client.app.state.store
        path = store.directory(project["id"]) / "runs" / state["run_id"] / "run.json"
        corrupted = json.loads(path.read_text())
        corrupted["result"]["outputs"][0]["path"] = other_state["result"]["outputs"][0]["path"]
        atomic_json(path, corrupted)
        with pytest.raises(ProjectError, match="不属于当前项目"):
            store.export(project["id"])
