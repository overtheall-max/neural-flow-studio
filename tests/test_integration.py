"""Real API-to-PyTorch acceptance tests, using isolated temporary project homes."""
from __future__ import annotations

import copy
import io
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from neural_studio.api import create_app


def wait_run(client: TestClient, pid: str, rid: str, timeout: float = 90) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/api/projects/{pid}/runs/{rid}")
        assert response.status_code == 200, response.text
        state = response.json()
        if state["status"] in {"completed", "failed", "cancelled", "interrupted"}:
            return state
        time.sleep(0.04)
    raise AssertionError("Real worker did not finish within acceptance timeout")


def collect_events(client, pid, rid, sample_id=None):
    after, events = 0, []
    for _ in range(1000):
        params = {"after": after, "limit": 1000}
        if sample_id:
            params["sample_id"] = sample_id
        response = client.get(f"/api/projects/{pid}/runs/{rid}/events", params=params)
        assert response.status_code == 200, response.text
        batch = response.json()
        events.extend(batch["events"])
        new_after = batch.get("next_after")
        if new_after is None:
            new_after = batch["events"][-1]["seq"] if batch["events"] else batch["last_seq"]
        if new_after <= after or new_after >= batch["last_seq"] or (not batch["events"] and not batch.get("has_more")):
            return events
        after = new_after
    raise AssertionError("Event pagination failed to terminate")


def outputs(client, pid, rid, state):
    records = []
    for item in state["result"]["outputs"]:
        if not item["path"].endswith(".jsonl"):
            continue
        data = client.get(f"/api/projects/{pid}/file", params={"path": item["path"]})
        assert data.status_code == 200, data.text
        records.extend(json.loads(line) for line in data.text.splitlines() if line.strip())
    return records


@pytest.fixture(scope="module")
def trained_project(tmp_path_factory):
    home = tmp_path_factory.mktemp("studio-real-acceptance")
    with TestClient(create_app(home)) as client:
        response = client.post("/api/projects", json={"name": "真实训练验收", "template": "digits"})
        assert response.status_code in {200, 201}, response.text
        project = response.json()
        pid = project["id"]
        settings = {**project["settings"], "epochs": 4, "batch_size": 64, "learning_rate": 0.01, "training_replay": True, "record_trace": True, "save_model": True}
        response = client.post(f"/api/projects/{pid}/runs", json={"mode": "train", "settings": settings})
        assert response.status_code in {200, 201}, response.text
        rid = response.json()["run_id"]
        state = wait_run(client, pid, rid)
        assert state["status"] == "completed", state
        assert state["result"]["model_saved"] is True
        yield client, home, pid, rid, state


def test_missing_data_highlights_input_and_blocks_execution(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        project = client.post("/api/projects", json={"name": "尚未选择地址", "template": "blank"}).json()
        pid = project["id"]
        response = client.post(f"/api/projects/{pid}/validate", json={"mode": "train"})
        assert response.status_code == 200
        check = response.json()
        assert check["valid"] is False
        assert any(e["node_id"] == "input" and "地址" in e["message"] for e in check["errors"])
        assert client.post(f"/api/projects/{pid}/runs", json={"mode": "train"}).status_code == 422


def test_real_training_events_and_saved_model(trained_project):
    client, home, pid, rid, state = trained_project
    events = collect_events(client, pid, rid)
    assert events and events[0]["type"] == "run_started"
    assert [e["seq"] for e in events] == list(range(1, events[-1]["seq"] + 1))
    assert any(e["type"] == "epoch_metrics" for e in events)
    decisions = [e for e in events if e["type"] == "sample_decided" and e.get("phase") == "test"]
    assert len(decisions) >= 200
    labelled = [e for e in decisions if e.get("details", {}).get("truth") is not None]
    assert labelled
    correct = sum(bool(e["details"].get("correct")) for e in labelled) / len(labelled)
    assert correct > 0.75, f"The demo network should learn digits; observed held-out accuracy {correct}"
    project = client.get(f"/api/projects/{pid}").json()
    assert project["active_model_run_id"] == rid
    assert (home / "projects" / pid / "runs" / rid / "model" / "index.json").is_file()
    assert state["node_stats"]


def test_capsule_reuse_matches_saved_model_and_uses_new_project_paths(trained_project, tmp_path):
    client, home, pid, rid, _ = trained_project
    run = client.post(f"/api/projects/{pid}/runs", json={"mode": "run"}).json()
    reference = wait_run(client, pid, run["run_id"])
    assert reference["status"] == "completed", reference
    original_records = outputs(client, pid, run["run_id"], reference)
    response = client.post(f"/api/projects/{pid}/modules", json={"name": "可复用数字识别", "include_weights": True})
    assert response.status_code in {200, 201}, response.text
    module = response.json()
    mid = module.get("module_id", module.get("id"))
    assert mid
    blob = client.get(f"/api/modules/{mid}/download")
    assert blob.status_code == 200
    with zipfile.ZipFile(io.BytesIO(blob.content)) as archive:
        all_json = "\n".join(archive.read(name).decode() for name in archive.namelist() if name.endswith(".json"))
        assert str(home / "projects" / pid) not in all_json
        assert "train_dataset" not in all_json
    # Import also exercises the portable callable package route.
    imported = client.post("/api/modules/import", files={"file": ("digits.nfmodule", blob.content, "application/zip")})
    assert imported.status_code in {200, 201}, imported.text
    imported_module = imported.json()
    new_mid = imported_module.get("module_id", imported_module.get("id"))
    second = client.post("/api/projects", json={"name": "独立复用项目", "template": "digits"}).json()
    sid = second["id"]
    inp = next(n for n in second["graph"]["nodes"] if n["type"] == "input")
    class_outputs = [n for n in second["graph"]["nodes"] if n["type"] == "output"]
    out = class_outputs[0]
    ports = imported_module["outputs"]
    assert len(ports) == len(class_outputs) == 10
    graph = {"format_version": "0.2", "nodes": [inp, {"id": "call", "type": "module", "name": "我的识别模块", "parameters": {"module_id": new_mid, "trainable": False}, "position": {"x": 360, "y": 100}}, *class_outputs],
             "edges": [{"id": "a", "source": inp["id"], "source_port": "out", "target": "call", "target_port": "in"}] + [
                 {"id": f"b-{index}", "source": "call", "source_port": port["name"], "target": output["id"], "target_port": "in"}
                 for index, (port, output) in enumerate(zip(ports, class_outputs))]}
    update = client.put(f"/api/projects/{sid}", json={"graph": graph, "expected_revision": second["revision"]})
    assert update.status_code == 200, update.text
    started = client.post(f"/api/projects/{sid}/runs", json={"mode": "run", "settings": {**second["settings"], "record_trace": True}})
    assert started.status_code in {200, 201}, started.text
    reused_id = started.json()["run_id"]
    reused = wait_run(client, sid, reused_id)
    assert reused["status"] == "completed", reused
    reused_records = outputs(client, sid, reused_id, reused)
    assert len(reused_records) == len(original_records) == 200
    assert [r["prediction"] for r in reused_records] == [r["prediction"] for r in original_records]
    for item in reused["result"]["outputs"]:
        assert (home / "projects" / sid / item["path"]).is_file()
        assert not (home / "projects" / pid / item["path"]).exists()
    events = collect_events(client, sid, reused_id)
    assert any(e.get("display_node_id") == "call" for e in events)

    # Training a capsule creates project-owned weights, and subsequent runs must
    # use those weights instead of silently reverting to the shared original.
    graph["nodes"][1]["parameters"]["trainable"] = True
    latest = client.get(f"/api/projects/{sid}").json()
    updated = client.put(f"/api/projects/{sid}", json={"graph": graph, "expected_revision": latest["revision"]})
    assert updated.status_code == 200, updated.text
    trained = client.post(f"/api/projects/{sid}/runs", json={"mode": "train", "settings": {**second["settings"], "epochs": 1, "batch_size": 64, "learning_rate": 0.025, "training_replay": True, "record_trace": True, "save_model": True}})
    assert trained.status_code == 201, trained.text
    learned_id = trained.json()["run_id"]
    learned = wait_run(client, sid, learned_id)
    assert learned["status"] == "completed", learned
    trained_test = [row for row in outputs(client, sid, learned_id, learned) if row["phase"] == "test"]
    after_training = client.post(f"/api/projects/{sid}/runs", json={"mode": "run", "settings": {**second["settings"], "batch_size": 64, "record_trace": True}})
    assert after_training.status_code == 201, after_training.text
    new_run_id = after_training.json()["run_id"]
    current = wait_run(client, sid, new_run_id)
    assert current["status"] == "completed", current
    current_records = outputs(client, sid, new_run_id, current)
    assert [row["prediction"] for row in current_records] == [row["prediction"] for row in trained_test]
    request = json.loads((home / "projects" / sid / "runs" / new_run_id / "request.json").read_text())
    assert Path(request["model_dir"]) == home / "projects" / sid / "runs" / learned_id / "model"
    learned_events = collect_events(client, sid, learned_id)
    current_events = collect_events(client, sid, new_run_id)
    def probabilities(items, phase):
        return [event["details"]["probabilities"] for event in items if event["type"] == "sample_decided" and event.get("phase") == phase and event.get("node_id") == out["id"]]
    np.testing.assert_allclose(probabilities(current_events, "run"), probabilities(learned_events, "test"), rtol=1e-5, atol=1e-7)
    assert not np.allclose(probabilities(current_events, "run"), probabilities(events, "run"), rtol=1e-5, atol=1e-7)

    # A project containing a shared capsule must be portable to a completely
    # empty application home, including the dependencies and its private state.
    backup = client.get(f"/api/projects/{sid}/export")
    assert backup.status_code == 200, backup.text
    with TestClient(create_app(tmp_path / "fresh-app-home")) as fresh:
        restored_response = fresh.post("/api/projects/import", files={"file": ("portable.nfproject", backup.content, "application/zip")})
        assert restored_response.status_code == 201, restored_response.text
        restored = restored_response.json()
        assert restored["id"] != sid
        assert restored["active_model_run_id"] == learned_id
        resumed = fresh.post(f"/api/projects/{restored['id']}/runs", json={"mode": "run"})
        assert resumed.status_code == 201, resumed.text
        restored_run = wait_run(fresh, restored["id"], resumed.json()["run_id"])
        assert restored_run["status"] == "completed", restored_run
        restored_records = outputs(fresh, restored["id"], resumed.json()["run_id"], restored_run)
        assert [row["prediction"] for row in restored_records] == [row["prediction"] for row in current_records]


def test_model_reuse_rejects_changed_architecture(trained_project):
    client, _, pid, _, _ = trained_project
    project = client.get(f"/api/projects/{pid}").json()
    altered = copy.deepcopy(project["graph"])
    next(n for n in altered["nodes"] if n["type"] == "network")["parameters"]["architecture"][1]["out_features"] = 37
    response = client.post(f"/api/projects/{pid}/runs", json={"mode": "run", "graph": altered})
    if response.status_code in {200, 201}:
        state = wait_run(client, pid, response.json()["run_id"])
        assert state["status"] == "failed", state
    else:
        assert response.status_code in {409, 422}, response.text


def test_unlabelled_csv_runtime_does_not_invent_truth(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        project = client.post("/api/projects", json={"name": "无标签数值输入", "template": "blank"}).json()
        pid = project["id"]
        response = client.post(f"/api/projects/{pid}/datasets/upload", data={"kind": "csv", "options": json.dumps({"label_column": None})}, files={"files": ("values.csv", b"id,x\na,3\nb,7\n", "text/csv")})
        assert response.status_code in {200, 201}, response.text
        dataset = response.json()
        graph = {"format_version": "0.2", "nodes": [
            {"id": "input", "type": "input", "parameters": {"run_dataset": dataset["id"]}, "position": {"x": 0, "y": 0}},
            {"id": "output", "type": "output", "parameters": {"task": "values", "output_dir": "outputs/numeric", "format": "jsonl"}, "position": {"x": 300, "y": 0}}],
            "edges": [{"id": "e", "source": "input", "source_port": "out", "target": "output", "target_port": "in"}]}
        started = client.post(f"/api/projects/{pid}/runs", json={"graph": graph, "mode": "run", "settings": {**project["settings"], "record_trace": True}})
        assert started.status_code in {200, 201}, started.text
        rid = started.json()["run_id"]
        state = wait_run(client, pid, rid)
        assert state["status"] == "completed", state
        events = collect_events(client, pid, rid)
        assert all(e.get("details", {}).get("truth") is None for e in events)
