"""Real per-class routing, truthful output summaries and opt-in old-graph conversion."""
from copy import deepcopy
import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from neural_studio.api import create_app
from neural_studio.catalog import node_ports
from neural_studio.classification import classification_outputs_graph
from neural_studio.engine import execute
from neural_studio.graph import execution_signature, validate_graph
from neural_studio.projects import ProjectError, ProjectStore, default_graph


def wait(client, pid, rid):
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        meta = client.get(f"/api/projects/{pid}/runs/{rid}").json()
        if meta["status"] in {"completed", "failed", "cancelled"}:
            assert meta["status"] == "completed", meta
            return meta
        time.sleep(.025)
    raise AssertionError("worker did not finish")


@pytest.mark.parametrize("labelled", [True, False])
def test_per_class_output_partitions_and_counts_real_truth_including_empty_outputs(tmp_path, labelled):
    np.savez(tmp_path / "scores.npz", X=np.eye(10, dtype=np.float32)[[0, 1, 1, 9]], ids=np.array(["a", "b", "c", "d"]), **({"y": np.array([0, 2, 1, 9])} if labelled else {}))
    graph = {"format_version": "0.2", "nodes": [
        {"id": "input", "type": "input", "parameters": {"run_dataset": "scores"}},
        {"id": "argmax", "type": "adapt", "parameters": {"task": "classification", "adapter": "argmax"}},
        {"id": "output", "type": "output"}], "edges": [
        {"id": "a", "source": "input", "source_port": "out", "target": "argmax", "target_port": "in"},
        {"id": "b", "source": "argmax", "source_port": "out", "target": "output", "target_port": "in"}]}
    graph = classification_outputs_graph(graph, "output", list(range(10)), preserve_output=False)
    assert validate_graph(graph, "run")["valid"]
    events = []
    result = execute({"project_dir": str(tmp_path), "run_dir": str(tmp_path / "runs" / "test"), "run_id": "test", "graph": graph,
        "datasets": [{"id": "scores", "kind": "npz", "path": "scores.npz", "options": {}}], "mode": "run", "settings": {"device": "cpu", "batch_size": 3}}, events.append)
    outputs = {record["class_label"]: record for record in result["outputs"]}
    assert len(outputs) == 10
    assert sum(record["count"] for record in outputs.values()) == 4
    assert outputs[1]["count"] == 2 and outputs[1]["correct_count"] == outputs[1]["incorrect_count"] == (1 if labelled else 0)
    assert outputs[1]["accuracy"] == (.5 if labelled else None)
    assert outputs[1]["unlabelled_count"] == (0 if labelled else 2)
    assert outputs[4]["count"] == outputs[4]["incorrect_count"] == 0 and outputs[4]["accuracy"] is None
    for label, record in outputs.items():
        rows = [json.loads(line) for line in (tmp_path / record["path"]).read_text().splitlines()]
        assert all(row["prediction"] == label and row["correct"] == ((row["prediction"] == row["truth"]) if labelled else None) for row in rows)
        assert all(row["preview"]["shape"] == [10] for row in rows)
        assert result["node_stats"][record["node_id"]]["output_summary"]["count"] == len(rows)
    chosen = {e["sample_id"]: e["output_port"] for e in events if e["type"] == "sample_decided" and e.get("node_id") == "classify_output"}
    assert chosen == {"scores:a": "class_0", "scores:b": "class_1", "scores:c": "class_1", "scores:d": "class_9"}
    entered = [e for e in events if e["type"] == "sample_entered" and e.get("node_id", "").startswith("output_")]
    emitted = {e["packet_id"]: e for e in events if e["type"] == "sample_emitted" and e.get("node_id") == "classify_output"}
    assert len(entered) == 4 and all(e["packet_id"] in emitted for e in entered)


def test_per_class_rejects_unknown_prediction_and_duplicate_configuration(tmp_path):
    graph = default_graph()
    graph = classification_outputs_graph(graph, "output", [0, 1], preserve_output=False)
    route = next(n for n in graph["nodes"] if n["type"] == "route")
    assert [p["name"] for p in node_ports(route, "outputs")] == ["class_0", "class_1"]
    route["parameters"]["classes"] = [1, 1]
    assert any(e["field"] == "classes" for e in validate_graph(graph)["errors"])
    with pytest.raises(ProjectError):
        classification_outputs_graph(default_graph(), "output", [0, 0])
    # A genuine class 2 prediction cannot disappear through a two-class router.
    # Exercise public engine execution instead of mocking the route result.
    graph["nodes"] = [
        {"id": "input", "type": "input", "parameters": {"run_dataset": "scores"}},
        {"id": "argmax", "type": "adapt", "parameters": {"task": "classification", "adapter": "argmax"}},
        {"id": "route", "type": "route", "parameters": {"mode": "per_class", "classes": [0, 1]}},
        {"id": "output", "type": "output"}, {"id": "other", "type": "output"}]
    graph["edges"] = [{"id": "a", "source": "input", "source_port": "out", "target": "argmax", "target_port": "in"},
        {"id": "b", "source": "argmax", "source_port": "out", "target": "route", "target_port": "in"},
        {"id": "c", "source": "route", "source_port": "class_0", "target": "output", "target_port": "in"},
        {"id": "d", "source": "route", "source_port": "class_1", "target": "other", "target_port": "in"}]
    np.savez(tmp_path / "scores.npz", X=np.array([[0, 0, 1]], dtype=np.float32))
    with pytest.raises(ValueError, match="预测类别未列入"):
        execute({"project_dir": str(tmp_path), "run_dir": str(tmp_path / "run"), "run_id": "unknown", "graph": graph,
            "datasets": [{"id": "scores", "kind": "npz", "path": "scores.npz", "options": {}}], "mode": "run", "settings": {"device": "cpu"}}, lambda e: None)


def test_digits_new_template_and_old_saved_model_expansion_are_compatible(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        project = client.post("/api/projects", json={"name": "新模板与旧模型", "template": "digits"}).json()
        pid = project["id"]
        assert len([n for n in project["graph"]["nodes"] if n["type"] == "output"]) == 10
        assert len({n["position"]["y"] for n in project["graph"]["nodes"] if n["type"] == "output"}) == 5
        old = default_graph("classification", {d["split"]: d["id"] for d in project["datasets"]})
        client.put(f"/api/projects/{pid}", json={"graph": old, "expected_revision": project["revision"]}).raise_for_status()
        saved = client.get(f"/api/projects/{pid}").json()
        reply = client.post(f"/api/projects/{pid}/classification-outputs/preview", json={"output_node_id": "output"})
        assert reply.status_code == 200, reply.text
        expanded = reply.json()["graph"]
        assert all(n in expanded["nodes"] for n in old["nodes"] if n["id"] != "output")
        assert all(e in expanded["edges"] for e in old["edges"])
        assert next(n for n in expanded["nodes"] if n["id"] == "output")["parameters"]["classification_summary"] is True
        assert client.get(f"/api/projects/{pid}").json() == saved
        assert execution_signature(expanded) == execution_signature(old)
        assert classification_outputs_graph(expanded, "output") == expanded
        settings = {"device": "cpu", "epochs": 1, "batch_size": 128, "record_trace": False, "save_model": True, "training_replay": False}
        started = client.post(f"/api/projects/{pid}/runs", json={"mode": "train", "settings": settings})
        assert started.status_code == 201, started.text
        training = wait(client, pid, started.json()["run_id"])
        # Existing model is actually loaded after adding routes, not trained anew.
        run = client.post(f"/api/projects/{pid}/runs", json={"mode": "run", "graph": expanded, "settings": {"device": "cpu"}})
        assert run.status_code == 201, run.text
        rid = run.json()["run_id"]
        result = wait(client, pid, rid)["result"]
        def rows(records):
            return [json.loads(line) for r in records for line in (tmp_path / "projects" / pid / r["path"]).read_text().splitlines()]
        reference = rows([r for r in result["outputs"] if r["node_id"] == "output"])
        separated = rows([r for r in result["outputs"] if r["node_id"] != "output"])
        assert {r["sample_id"]: r["prediction"] for r in reference} == {r["sample_id"]: r["prediction"] for r in separated}
        assert len(reference) == len(separated) == 200
        endpoint = f"/api/projects/{pid}/runs/{rid}/classification"
        response = client.get(endpoint, params={"node_id": "output", "incorrect_only": True, "limit": 7}).json()
        assert response["summary"]["phase"] == "run" and response["summary"]["count"] == 200
        assert response["matched_count"] == sum(r["correct"] is False for r in reference)
        samples, offset = list(response["samples"]), response["next_offset"]
        while offset is not None:
            page = client.get(endpoint, params={"node_id": "output", "incorrect_only": True, "limit": 7, "offset": offset}).json()
            samples.extend(page["samples"]); offset = page["next_offset"]
        assert len(samples) == response["matched_count"] == len({r["sample_id"] for r in samples})
        assert all(r["correct"] is False and r["preview"]["kind"] == "image" for r in samples)
        history = client.get(f"/api/projects/{pid}/runs/{training['run_id']}/classification").json()
        assert history["summary"]["phase"] == "test" and history["summary"]["epoch"] == 1
        assert history["summary"]["count"] == 200  # usable despite disabled training replay
