"""Real HTTP/API-to-worker acceptance for user algorithms and nn.Module code."""
from copy import deepcopy
import io
import json
import time

import numpy as np
from fastapi.testclient import TestClient

from neural_studio.api import create_app
from test_custom_modules import ALGORITHM, MULTI_ALGORITHM, CUSTOM_MODEL, edge


def successful(response, code=200):
    assert response.status_code == code, response.text
    return response.json()


def finish(client, pid, response):
    run = successful(response, 201)
    for _ in range(1500):
        state = successful(client.get(f"/api/projects/{pid}/runs/{run['run_id']}"))
        if state["status"] in {"completed", "failed", "cancelled", "interrupted"}:
            assert state["status"] == "completed", state
            rows = []
            for item in state["result"]["outputs"]:
                payload = client.get(f"/api/projects/{pid}/file", params={"path": item["path"]})
                assert payload.status_code == 200, payload.text
                rows.extend({**json.loads(line), "_node_id": item["node_id"]} for line in payload.text.splitlines())
            return state, rows
        time.sleep(.04)
    raise AssertionError("User-code worker timed out")


def upload(client, pid, name, values, ids):
    stream = io.BytesIO()
    np.savez_compressed(stream, X=np.asarray(values, np.float32), ids=np.asarray(ids))
    return successful(client.post(f"/api/projects/{pid}/datasets/upload", data={"kind": "npz", "options": "{}"},
                                  files={"files": (name + ".npz", stream.getvalue(), "application/octet-stream")}), 201)


def assert_public_trace_edges(client, pid, state, graph):
    after, events = 0, []
    while True:
        page = successful(client.get(f"/api/projects/{pid}/runs/{state['run_id']}/events", params={"after": after, "limit": 2000}))
        events.extend(page["events"])
        if not page["events"] or page["events"][-1]["seq"] >= page["last_seq"]:
            break
        after = page["events"][-1]["seq"]
    emitted = {event["packet_id"]: event for event in events if event["type"] == "sample_emitted"}
    expected = {(edge["source"], edge["source_port"], edge["target"], edge["target_port"]) for edge in graph["edges"]}
    seen = set()
    for event in events:
        if event["type"] != "sample_entered":
            continue
        parent = emitted[event["packet_id"]]
        source = parent.get("display_node_id", parent["node_id"])
        target = event.get("display_node_id", event["node_id"])
        if source == target:
            continue
        actual = (source, parent.get("display_output_port", parent["output_port"]), target, event.get("display_input_port", event["input_port"]))
        assert actual in expected, (actual, expected)
        assert parent["sample_id"] == event["sample_id"]
        seen.add(actual)
    assert seen == expected


def test_registered_multiport_code_runs_and_project_capsule_keeps_output_adapter(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        module = successful(client.post("/api/modules/code", json={"name": "用户实现和差", "description": "两个独立数组计算和与差", "kind": "algorithm", "source": MULTI_ALGORITHM,
                            "inputs": [{"name": "left"}, {"name": "right"}], "outputs": [{"name": "sum"}, {"name": "difference"}], "trusted": True}), 201)
        project = successful(client.post("/api/projects", json={"name": "算法封装源"}), 201)
        pid = project["id"]
        left = upload(client, pid, "left", [[1], [3]], ["a", "b"])
        right = upload(client, pid, "right", [[2], [5]], ["b", "a"])
        graph = {"format_version": "0.2", "nodes": [
            {"id": "source", "type": "input", "parameters": {"input_mode": "multiple", "sources": [{"port": "left", "run_dataset": left["id"]}, {"port": "right", "run_dataset": right["id"]}]}},
            {"id": "code", "type": "module", "parameters": module["defaults"]},
            {"id": "sum", "type": "output", "parameters": {"task": "values", "adapter": "threshold", "threshold": 5.5}},
            {"id": "difference", "type": "output", "parameters": {"task": "values"}},
        ], "edges": [edge("a", "source", "code", "left", "left"), edge("b", "source", "code", "right", "right"),
                     edge("c", "code", "sum", "sum"), edge("d", "code", "difference", "difference")]}
        successful(client.put(f"/api/projects/{pid}", json={"graph": graph}))
        original, rows = finish(client, pid, client.post(f"/api/projects/{pid}/runs", json={"mode": "run"}))
        assert [row["values"] for row in rows] == [[1.0], [0.0], [-4.0], [1.0]]
        capsule = successful(client.post(f"/api/projects/{pid}/modules", json={"name": "包含输出阈值的项目", "include_weights": False}), 201)
        assert {node["type"] for node in capsule["mini_graph"]["nodes"]} == {"custom_algorithm", "adapt"}
        assert [p["name"] for p in capsule["outputs"]] == ["out_1", "out_2"]
        raw = client.get(f"/api/modules/{capsule['id']}/download")
        imported = successful(client.post("/api/modules/import", files={"file": ("algorithm.nfmodule", raw.content, "application/zip")}), 201)
        assert imported["requires_code_trust"] and not imported["trusted"]
        details = successful(client.get(f"/api/modules/{imported['id']}/code"))
        assert details["implementations"][0]["source"] == MULTI_ALGORITHM
        second = successful(client.post("/api/projects", json={"name": "封装调用方"}), 201)
        sid = second["id"]
        a = upload(client, sid, "left", [[1], [3]], ["a", "b"])
        b = upload(client, sid, "right", [[2], [5]], ["b", "a"])
        inputs = deepcopy(graph["nodes"][0])
        inputs["parameters"]["sources"][0]["run_dataset"] = a["id"]
        inputs["parameters"]["sources"][1]["run_dataset"] = b["id"]
        called = {"format_version": "0.2", "nodes": [inputs, {"id": "call", "type": "module", "parameters": imported["defaults"]},
                 {"id": "sum", "type": "output", "parameters": {"task": "values"}}, {"id": "difference", "type": "output", "parameters": {"task": "values"}}],
                  "edges": [edge("a", "source", "call", "left", "in_1"), edge("b", "source", "call", "right", "in_2"),
                            edge("c", "call", "sum", "out_1"), edge("d", "call", "difference", "out_2")]}
        successful(client.put(f"/api/projects/{sid}", json={"graph": called}))
        assert client.post(f"/api/projects/{sid}/runs", json={"mode": "run"}).status_code == 422
        successful(client.post(f"/api/modules/{imported['id']}/trust", json={"trusted": True}))
        reused, reused_rows = finish(client, sid, client.post(f"/api/projects/{sid}/runs", json={"mode": "run"}))
        def values_by_output(items):
            return {(row["_node_id"], row["sample_id"].split(":", 1)[1]): row["values"] for row in items}
        assert values_by_output(reused_rows) == values_by_output(rows)
        assert_public_trace_edges(client, pid, original, graph)
        assert_public_trace_edges(client, sid, reused, called)
        for output in reused["result"]["outputs"]:
            assert (tmp_path / "projects" / sid / output["path"]).exists()
            assert not (tmp_path / "projects" / pid / output["path"]).exists()
        # Capsule-to-capsule edges retain both public port mappings when the
        # registry expands the two calls in sequence.
        chained = deepcopy(graph)
        chained["nodes"].insert(2, {"id": "again", "type": "module", "parameters": module["defaults"]})
        for item in chained["edges"]:
            if item["source"] == "code":
                item["source"] = "again"
        chained["edges"] += [edge("join-sum", "code", "again", "sum", "left"),
                             edge("join-difference", "code", "again", "difference", "right")]
        successful(client.put(f"/api/projects/{pid}", json={"graph": chained}))
        chained_state, chained_rows = finish(client, pid, client.post(f"/api/projects/{pid}/runs", json={"mode": "run"}))
        assert_public_trace_edges(client, pid, chained_state, chained)
        assert [row["values"] for row in chained_rows if row["_node_id"] == "difference"] == [[10.0], [4.0]]
        nested = successful(client.post(f"/api/projects/{pid}/modules", json={"name": "包含两次模块调用的封装", "include_weights": False}), 201)
        assert len(nested["mini_graph"]["nodes"]) == 3  # two calls plus preserved threshold adapter
        nested_call = deepcopy(called)
        next(node for node in nested_call["nodes"] if node["id"] == "call")["parameters"] = nested["defaults"]
        successful(client.put(f"/api/projects/{sid}", json={"graph": nested_call}))
        nested_state, nested_rows = finish(client, sid, client.post(f"/api/projects/{sid}/runs", json={"mode": "run"}))
        assert values_by_output(nested_rows) == values_by_output(chained_rows)
        assert_public_trace_edges(client, sid, nested_state, nested_call)


def test_custom_model_worker_train_reload_and_portable_project(tmp_path):
    with TestClient(create_app(tmp_path / "original")) as client:
        module = successful(client.post("/api/modules/code", json={"name": "用户残差回归网络", "kind": "model", "source": CUSTOM_MODEL, "task": "regression", "trusted": True}), 201)
        project = successful(client.post("/api/projects", json={"name": "自定义模型真实训练", "template": "regression"}), 201)
        pid = project["id"]
        graph = deepcopy(project["graph"])
        for node in graph["nodes"]:
            if node["type"] == "network":
                node.update(type="module", name=module["name"], parameters=module["defaults"])
        successful(client.put(f"/api/projects/{pid}", json={"graph": graph}))
        trained, rows = finish(client, pid, client.post(f"/api/projects/{pid}/runs", json={"mode": "train", "settings": {"epochs": 12, "batch_size": 64, "learning_rate": .02, "save_model": True, "record_trace": True}}))
        assert trained["result"]["metrics"]["test"]["rmse"] < .3
        expected = [row["prediction"] for row in rows if row["phase"] == "test"]
        rerun, rerun_rows = finish(client, pid, client.post(f"/api/projects/{pid}/runs", json={"mode": "run"}))
        np.testing.assert_allclose([row["prediction"] for row in rerun_rows], expected, rtol=1e-6, atol=1e-6)
        capsule = successful(client.post(f"/api/projects/{pid}/modules", json={"name": "保存的残差模型", "include_weights": True}), 201)
        assert capsule["ready_for_run"] and capsule["requires_code_trust"]
        capsule_archive = client.get(f"/api/modules/{capsule['id']}/download")
        assert capsule_archive.status_code == 200
        archive = client.get(f"/api/projects/{pid}/export")
        assert archive.status_code == 200
        with TestClient(create_app(tmp_path / "fresh")) as fresh:
            portable = successful(fresh.post("/api/modules/import", files={"file": ("trained-custom.nfmodule", capsule_archive.content, "application/zip")}), 201)
            assert portable["ready_for_run"] and not portable["trusted"]
            successful(fresh.post(f"/api/modules/{portable['id']}/trust", json={"trusted": True}))
            reuse_project = successful(fresh.post("/api/projects", json={"name": "导入模型模块独立调用", "template": "regression"}), 201)
            inp = next(node for node in reuse_project["graph"]["nodes"] if node["type"] == "input")
            out = next(node for node in reuse_project["graph"]["nodes"] if node["type"] == "output")
            called = {"format_version": "0.2", "nodes": [inp, {"id": "call", "type": "module", "parameters": portable["defaults"]}, out],
                      "edges": [edge("a", inp["id"], "call"), edge("b", "call", out["id"])]}
            successful(fresh.put(f"/api/projects/{reuse_project['id']}", json={"graph": called}))
            module_state, module_rows = finish(fresh, reuse_project["id"], fresh.post(f"/api/projects/{reuse_project['id']}/runs", json={"mode": "run"}))
            np.testing.assert_allclose([row["prediction"] for row in module_rows], expected, rtol=1e-6, atol=1e-6)
            assert_public_trace_edges(fresh, reuse_project["id"], module_state, called)
            restored = successful(fresh.post("/api/projects/import", files={"file": ("custom.nfproject", archive.content, "application/zip")}), 201)
            assert restored["id"] != pid
            assert fresh.post(f"/api/projects/{restored['id']}/runs", json={"mode": "run"}).status_code == 422
            for module_id in restored["imported_module_ids"].values():
                successful(fresh.post(f"/api/modules/{module_id}/trust", json={"trusted": True}))
            _, restored_rows = finish(fresh, restored["id"], fresh.post(f"/api/projects/{restored['id']}/runs", json={"mode": "run"}))
            np.testing.assert_allclose([row["prediction"] for row in restored_rows], expected, rtol=1e-6, atol=1e-6)


def test_instance_config_changes_real_outputs_without_mutating_shared_resource(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        module = successful(client.post("/api/modules/code", json={"name": "带实例偏移的自定义算法", "kind": "algorithm", "source": ALGORITHM,
                            "config": {"offset": 1}, "trusted": True}), 201)
        assert module["defaults"]["config"] == {"offset": 1}
        for offset, expected in [(5, [[3], [8]]), (-2, [[-4], [1]])]:
            project = successful(client.post("/api/projects", json={"name": f"独立实例配置 {offset}"}), 201)
            pid = project["id"]
            dataset = upload(client, pid, "numbers", [[-4], [9]], ["a", "b"])
            graph = {"format_version": "0.2", "nodes": [
                {"id": "input", "type": "input", "parameters": {"run_dataset": dataset["id"]}},
                {"id": "code", "type": "module", "parameters": {**module["defaults"], "config": {"offset": offset}}},
                {"id": "output", "type": "output", "parameters": {"task": "values"}},
            ], "edges": [edge("a", "input", "code"), edge("b", "code", "output")]}
            successful(client.put(f"/api/projects/{pid}", json={"graph": graph}))
            _, rows = finish(client, pid, client.post(f"/api/projects/{pid}/runs", json={"mode": "run"}))
            np.testing.assert_array_equal([row["values"] for row in rows], expected)
        details = successful(client.get(f"/api/modules/{module['id']}/code"))
        assert details["config"] == {"offset": 1}
