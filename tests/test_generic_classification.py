"""Independent regression for generic category discovery and graph synchronization.

All project data/models/history are created beneath pytest's isolated tmp_path.
This suite uses the public preview/run API and does not edit product code.
"""
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import time
import uuid

import numpy as np
import pytest
from fastapi.testclient import TestClient

from neural_studio.api import create_app
from neural_studio.catalog import node_parameters, node_ports
from neural_studio.graph import execution_signature, validate_graph
from neural_studio.projects import atomic_json, default_graph


@pytest.fixture
def studio(tmp_path):
    home = tmp_path / "independent generic classification"
    with TestClient(create_app(home)) as client:
        project = client.post("/api/projects", json={"name": "通用类别独立回归"}).json()
        yield client, client.app.state.store, project["id"]


def dataset(store, pid, labels=None, *, features=None, name="source", ids=None):
    count = len(labels) if labels is not None else len(features)
    values = np.asarray(features if features is not None else np.arange(count).reshape(-1, 1), dtype=np.float32)
    buffer = io.BytesIO()
    np.savez(buffer, X=values, ids=np.asarray(ids if ids is not None else [f"sample-{i}" for i in range(count)]),
             **({"y": np.asarray(labels)} if labels is not None else {}))
    return store.add_dataset_bytes(pid, [(name + ".npz", buffer.getvalue())], "npz", name=name)


def bind(store, pid, labels, *, run_labels=None):
    train = dataset(store, pid, labels, name="train")
    run = dataset(store, pid, run_labels, features=np.linspace(0, 1, 6).reshape(-1, 1), name="unlabelled-run")
    graph = default_graph()
    graph["nodes"][0]["parameters"].update(train_dataset=train["id"], run_dataset=run["id"])
    return store.update(pid, graph=graph)["graph"]


def preview(client, pid, graph, mode="train", **extra):
    response = client.post(f"/api/projects/{pid}/classification-outputs/preview", json={
        "graph": graph, "mode": mode, "synchronize": True, **extra})
    assert response.status_code == 200, response.text
    return response.json()


def route_for(graph, output_id="output"):
    return next(node for node in graph["nodes"] if node["type"] == "route"
                and node.get("parameters", {}).get("expanded_from_output") == output_id)


def targets_by_class(graph, route):
    params = route["parameters"]
    return {json.dumps(label, ensure_ascii=False): sorted(edge["target"] for edge in graph["edges"]
            if edge["source"] == route["id"] and edge["source_port"] == f"class_{index}")
            for index, label in enumerate(params["classes"])}


def run(client, pid, graph, mode):
    response = client.post(f"/api/projects/{pid}/runs", json={"graph": graph, "mode": mode,
        "settings": {"device": "cpu", "epochs": 2, "batch_size": 32, "learning_rate": .02,
                     "save_model": True, "training_replay": False, "record_trace": True}})
    assert response.status_code == 201, response.text
    rid = response.json()["run_id"]
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline:
        meta = client.get(f"/api/projects/{pid}/runs/{rid}").json()
        if meta["status"] in {"completed", "cancelled", "failed"}:
            assert meta["status"] == "completed", meta
            state = client.app.state.manager.active_state(pid, rid)
            if state.thread:
                state.thread.join(timeout=3)
                assert not state.thread.is_alive()
            return client.get(f"/api/projects/{pid}/runs/{rid}").json()
        time.sleep(.025)
    raise AssertionError(f"Isolated worker did not complete: {rid}")


def rows(store, pid, meta):
    return {record["node_id"]: [json.loads(line) for line in (store.directory(pid) / record["path"]).read_text().splitlines()]
            for record in meta["result"]["outputs"]}


def predictions(records):
    return {row["sample_id"]: row["prediction"] for row in records}


def snapshot(directory):
    return {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in directory.rglob("*") if path.is_file()}


@pytest.mark.parametrize("labels", [[10, 20, 99], ["cat", "dog"], ["01", "1", "1.0"], [-7, 3, 42]])
def test_auto_uses_full_training_domain_and_preserves_label_types(studio, labels):
    client, store, pid = studio
    graph = bind(store, pid, labels * 4)
    validation = dataset(store, pid, [labels[-1]] * 2, name="validation-subset")
    graph["nodes"][0]["parameters"]["validation_dataset"] = validation["id"]
    before = deepcopy(graph)
    resolved = preview(client, pid, graph)
    expected = np.unique(np.asarray(labels)).tolist()
    assert route_for(resolved["graph"])["parameters"]["classes"] == expected
    assert any(item.get("classes") == expected for item in resolved["resolutions"])
    assert graph == before
    assert execution_signature(resolved["graph"]) == execution_signature(before)
    assert validate_graph(resolved["graph"], "train")["valid"]


def test_each_classifier_branch_uses_its_own_training_domain(studio):
    client, store, pid = studio
    graphs = []
    for suffix, labels in [("a", [10, 30]), ("b", ["fox", "wolf"])]:
        source = dataset(store, pid, labels * 3, name=suffix)
        graph = default_graph()
        graph["nodes"][0]["parameters"]["train_dataset"] = source["id"]
        for node in graph["nodes"]:
            node["id"] += "_" + suffix
        for edge in graph["edges"]:
            for key in ("id", "source", "target"):
                edge[key] += "_" + suffix
        graphs.append(graph)
    combined = {"format_version": "0.2", "nodes": sum([g["nodes"] for g in graphs], []), "edges": sum([g["edges"] for g in graphs], [])}
    result = preview(client, pid, combined)
    assert route_for(result["graph"], "output_a")["parameters"]["classes"] == [10, 30]
    assert route_for(result["graph"], "output_b")["parameters"]["classes"] == ["fox", "wolf"]


@pytest.mark.parametrize("labels", [[10, 20, 99], ["01", "1", "cat"]])
def test_saved_model_domain_survives_unlabelled_run_and_history_is_immutable(studio, labels):
    client, store, pid = studio
    graph = bind(store, pid, labels * 6)
    trained = run(client, pid, graph, "train")
    history_dir = store.directory(pid) / "runs" / trained["run_id"]
    history_before = snapshot(history_dir)
    project_before = (store.directory(pid) / "project.json").read_bytes()
    reference = run(client, pid, graph, "run")
    resolved = preview(client, pid, graph, "run")
    expected = np.unique(np.asarray(labels)).tolist()
    assert route_for(resolved["graph"])["parameters"]["classes"] == expected
    assert execution_signature(resolved["graph"]) == execution_signature(graph)
    again = preview(client, pid, resolved["graph"], "run")
    assert again["graph"] == resolved["graph"] and again["changed"] is False
    assert (store.directory(pid) / "project.json").read_bytes() == project_before
    actual = run(client, pid, resolved["graph"], "run")
    output = rows(store, pid, actual)
    assert predictions(output["output"]) == predictions(rows(store, pid, reference)["output"])
    branch_rows = [row for node_id, items in output.items() if node_id != "output" for row in items]
    assert len(branch_rows) == len(output["output"]) == 6
    assert predictions(branch_rows) == predictions(output["output"])
    assert all(row["truth"] is None and row["correct"] is None for row in branch_rows)
    assert sum(item["unlabelled_count"] for item in actual["result"]["outputs"] if item["node_id"] != "output") == 6
    assert snapshot(history_dir) == history_before


@pytest.mark.parametrize("adapter", ["argmax", "softmax"])
def test_output_adapter_is_moved_once_and_retains_real_model_predictions(studio, adapter):
    client, store, pid = studio
    graph = bind(store, pid, [10, 20] * 8)
    run(client, pid, graph, "train")
    # Compare with an identity output, not a second auto-converted adapter path:
    # this catches accidentally applying Softmax twice in both converted graphs.
    reference = run(client, pid, graph, "run")
    graph["nodes"][-1]["parameters"]["adapter"] = adapter
    resolved = preview(client, pid, graph, "run")
    assert len([node for node in resolved["graph"]["nodes"] if node["type"] == "adapt" and node["parameters"]["adapter"] == adapter]) == 1
    assert all(node.get("parameters", {}).get("adapter", "identity") == "identity" for node in resolved["graph"]["nodes"] if node["type"] == "output")
    actual = run(client, pid, resolved["graph"], "run")
    output = rows(store, pid, actual)
    expected = predictions(rows(store, pid, reference)["output"])
    assert predictions(output["output"]) == expected
    assert predictions([row for node_id, items in output.items() if node_id != "output" for row in items]) == expected
    assert set(expected.values()) <= {10, 20}
    if adapter == "softmax":
        def probabilities(meta):
            page = client.get(f"/api/projects/{pid}/runs/{meta['run_id']}/events", params={"limit": 2000}).json()
            return {event["sample_id"]: event["details"]["probabilities"] for event in page["events"]
                    if event["type"] == "sample_decided" and event.get("node_id") == "output"}
        assert probabilities(actual) == probabilities(reference)


def test_manual_reorder_delete_add_preserves_connections_by_label_identity(studio):
    client, store, pid = studio
    graph = bind(store, pid, ["cat", "dog"] * 4)
    first = preview(client, pid, graph)["graph"]
    route = route_for(first)
    old_targets = targets_by_class(first, route)
    second = preview(client, pid, first, route_updates=[{"node_id": route["id"], "class_source": "manual", "classes": ["dog", "cat", "fox"]}])["graph"]
    route2 = route_for(second)
    targets = targets_by_class(second, route2)
    assert route2["parameters"]["classes"] == ["dog", "cat", "fox"]
    for label in ('"cat"', '"dog"'):
        assert targets[label] == old_targets[label]
    assert set(targets['"fox"']).isdisjoint(old_targets['"cat"'] + old_targets['"dog"'])
    third = preview(client, pid, second, route_updates=[{"node_id": route["id"], "class_source": "manual", "classes": ["cat", "fox"]}])["graph"]
    final = targets_by_class(third, route_for(third))
    assert final['"cat"'] == old_targets['"cat"']
    assert set(target for group in final.values() for target in group).isdisjoint(old_targets['"dog"'])
    assert preview(client, pid, third)["graph"] == third


def test_manual_numeric_and_numeric_looking_strings_remain_distinct(studio):
    client, store, pid = studio
    graph = bind(store, pid, ["01", "1", "1.0"] * 4)
    first = preview(client, pid, graph)["graph"]
    route = route_for(first)
    old_targets = targets_by_class(first, route)
    changed = preview(client, pid, first, route_updates=[{"node_id": route["id"], "class_source": "manual", "classes": [1, "1", "01", "1.0"]}])["graph"]
    values = route_for(changed)["parameters"]["classes"]
    assert values == [1, "1", "01", "1.0"] and [type(x) for x in values] == [int, str, str, str]
    targets = targets_by_class(changed, route_for(changed))
    for label in ['"1"', '"01"', '"1.0"']:
        assert targets[label] == old_targets[label]
    assert set(targets["1"]).isdisjoint(sum(old_targets.values(), []))


def test_untrained_run_does_not_guess_classes_from_run_labels(studio):
    client, store, pid = studio
    graph = bind(store, pid, [10, 20] * 4)
    unrelated = dataset(store, pid, [300, 400] * 3, name="run-labels-not-model")
    graph["nodes"][0]["parameters"]["run_dataset"] = unrelated["id"]
    result = preview(client, pid, graph, "run")
    assert any(item["status"] == "unresolved" and item.get("reason") for item in result["resolutions"])
    assert not any(node["type"] == "route" for node in result["graph"]["nodes"])


def test_more_than_route_limit_is_reported_without_truncation_or_disk_mutation(studio):
    client, store, pid = studio
    graph = bind(store, pid, list(range(65)) * 2)
    before = (store.directory(pid) / "project.json").read_bytes()
    result = preview(client, pid, graph)
    assert any(item["status"] == "unresolved" and "64" in item.get("reason", "") for item in result["resolutions"])
    assert not any(node["type"] == "route" for node in result["graph"]["nodes"])
    assert (store.directory(pid) / "project.json").read_bytes() == before


def test_weighted_capsule_exposes_its_class_domain_in_an_unlabelled_new_project(studio):
    client, store, pid = studio
    graph = bind(store, pid, ["ant", "zebra"] * 6)
    run(client, pid, graph, "train")
    published = client.post(f"/api/projects/{pid}/modules", json={"name": "分类域可移植", "include_weights": True})
    assert published.status_code in {200, 201}, published.text
    module = published.json()
    second = client.post("/api/projects", json={"name": "只含无标签运行数据"}).json()
    sid = second["id"]
    data = dataset(store, sid, features=np.linspace(0, 1, 4).reshape(-1, 1), name="run-only")
    reused = {"format_version": "0.2", "nodes": [
        {"id": "input", "type": "input", "parameters": {"run_dataset": data["id"]}},
        {"id": "capsule", "type": "module", "parameters": {"module_id": module["module_id"], "trainable": False}},
        {"id": "output", "type": "output", "parameters": {"task": "classification"}}], "edges": [
        {"id": "a", "source": "input", "source_port": "out", "target": "capsule", "target_port": module["inputs"][0]["name"]},
        {"id": "b", "source": "capsule", "source_port": module["outputs"][0]["name"], "target": "output", "target_port": "in"}]}
    resolved = preview(client, sid, reused, "run")
    assert route_for(resolved["graph"])["parameters"]["classes"] == ["ant", "zebra"]
    assert any(item.get("source") == "model" and item.get("predictor_node_id") == "capsule" for item in resolved["resolutions"])
    actual = run(client, sid, resolved["graph"], "run")
    output = rows(store, sid, actual)
    assert len(output["output"]) == 4
    assert set(predictions(output["output"]).values()) <= {"ant", "zebra"}
    assert sum(len(items) for nid, items in output.items() if nid != "output") == 4


def test_custom_algorithm_boundary_does_not_guess_or_execute_code_for_preview(studio):
    client, store, pid = studio
    graph = bind(store, pid, [10, 20] * 3)
    marker = store.directory(pid) / "preview-must-not-execute-code.txt"
    source = f"with open({str(marker)!r}, 'w') as evidence:\n    evidence.write('executed')\ndef transform(inputs, config):\n    return {{'out': inputs['in']}}\n"
    response = client.post("/api/modules/code", json={"name": "预览只读边界", "kind": "algorithm", "source": source, "trusted": True})
    assert response.status_code == 201, response.text
    module = response.json()
    graph["nodes"].insert(-1, {"id": "code", "type": "module", "parameters": {"module_id": module["module_id"]}})
    next(edge for edge in graph["edges"] if edge["target"] == "output")["source"] = "code"
    graph["edges"].append({"id": "network-to-code", "source": "network", "source_port": "out", "target": "code", "target_port": "in"})
    result = preview(client, pid, graph)
    assert not marker.exists()
    assert any(item["status"] == "unresolved" and item.get("reason") for item in result["resolutions"])
    assert not any(node["type"] == "route" for node in result["graph"]["nodes"])


@pytest.mark.parametrize("threshold_form", ["inline", "standalone"])
def test_threshold_cannot_silently_reuse_original_model_classes(studio, threshold_form):
    client, store, pid = studio
    graph = bind(store, pid, [10, 20] * 3)
    if threshold_form == "inline":
        graph["nodes"][-1]["parameters"]["adapter"] = "threshold"
    else:
        graph["nodes"].insert(-1, {"id": "threshold", "type": "adapt", "parameters": {"adapter": "threshold", "task": "classification"}})
        next(edge for edge in graph["edges"] if edge["target"] == "output")["source"] = "threshold"
        graph["edges"].append({"id": "n-to-threshold", "source": "network", "source_port": "out", "target": "threshold", "target_port": "in"})
    before = deepcopy(graph)
    result = preview(client, pid, graph)
    assert any(item["status"] == "unresolved" and "阈值" in item.get("reason", "") for item in result["resolutions"])
    assert result["graph"] == before


def test_route_mode_switch_removes_ports_that_do_not_exist_in_the_new_mode(studio):
    client, store, pid = studio
    graph = bind(store, pid, ["cat", "dog"] * 3)
    original = preview(client, pid, graph)["graph"]
    for node in original["nodes"]:
        if node["type"] == "output":
            node["parameters"]["task"] = "values"
    route = route_for(original)
    route["parameters"]["mode"] = "binary"
    changed = preview(client, pid, original, route_updates=[{"node_id": route["id"], "class_source": "manual", "classes": ["cat"]}])["graph"]
    assert all(edge["source_port"] in {"match", "other"} for edge in changed["edges"] if edge["source"] == route["id"])
    # User-authored match/other edges must not become random per-class bindings.
    changed["nodes"].append({"id": "manual-other-output", "type": "output", "parameters": {"task": "values"}})
    targets = [node for node in changed["nodes"] if node["type"] == "output"][:2]
    changed["edges"] = [edge for edge in changed["edges"] if edge["target"] not in {n["id"] for n in targets}]
    changed["edges"] += [{"id": f"binary-{i}", "source": route["id"], "source_port": port, "target": node["id"], "target_port": "in"}
                         for i, (port, node) in enumerate(zip(["match", "other"], targets))]
    route_for(changed)["parameters"]["mode"] = "per_class"
    again = preview(client, pid, changed, route_updates=[{"node_id": route["id"], "class_source": "manual", "classes": ["cat", "dog"]}])["graph"]
    assert all(edge["source_port"].startswith("class_") for edge in again["edges"] if edge["source"] == route["id"])
    assert not any(edge["id"].startswith("binary-") for edge in again["edges"])


def test_synchronization_does_not_recreate_a_deliberately_removed_class_connection(studio):
    client, store, pid = studio
    graph = preview(client, pid, bind(store, pid, ["cat", "dog"] * 3))["graph"]
    route = route_for(graph)
    removed = next(edge for edge in graph["edges"] if edge["source"] == route["id"] and edge["source_port"] == "class_0")
    graph["edges"].remove(removed)
    graph["nodes"] = [node for node in graph["nodes"] if node["id"] != removed["target"]]
    result = preview(client, pid, graph)
    assert result["graph"] == graph and result["changed"] is False
    assert not any(edge["source"] == route["id"] and edge["source_port"] == "class_0" for edge in result["graph"]["edges"])
    new_data = dataset(store, pid, ["cat", "dog", "fox"] * 3, name="new-class-domain")
    graph["nodes"][0]["parameters"]["train_dataset"] = new_data["id"]
    updated = preview(client, pid, graph)["graph"]
    assert route_for(updated)["parameters"]["classes"] == ["cat", "dog", "fox"]
    assert not any(edge["source"] == route["id"] and edge["source_port"] == "class_0" for edge in updated["edges"])
    assert any(edge["source"] == route["id"] and edge["source_port"] == "class_2" for edge in updated["edges"])


def test_whole_generated_route_deletion_is_respected_until_explicit_restore(studio):
    client, store, pid = studio
    graph = preview(client, pid, bind(store, pid, [10, 20] * 3))["graph"]
    route = route_for(graph)
    removed = {route["id"]} | {node["id"] for node in graph["nodes"] if node.get("parameters", {}).get("class_output_of") == route["id"]}
    graph["nodes"] = [node for node in graph["nodes"] if node["id"] not in removed]
    graph["edges"] = [edge for edge in graph["edges"] if edge["source"] not in removed and edge["target"] not in removed]
    result = preview(client, pid, graph)
    assert result["graph"] == graph and result["changed"] is False
    restored = preview(client, pid, graph, output_node_id="output")
    assert route_for(restored["graph"])["parameters"]["classes"] == [10, 20]
    assert restored["changed"] is True
    assert preview(client, pid, restored["graph"])["graph"] == restored["graph"]


def test_combined_input_domain_matches_actual_aligned_training_target(studio):
    client, store, pid = studio
    first = dataset(store, pid, features=np.asarray([[1], [2], [3], [4]]), name="unlabelled-features", ids=["a", "b", "c", "d"])
    target = dataset(store, pid, [20, 10, 20, 10], features=np.asarray([[8], [7], [6], [5]]), name="reordered-target", ids=["d", "c", "b", "a"])
    graph = default_graph()
    graph["nodes"][0]["parameters"] = {"input_mode": "combined", "alignment": "sample_id", "sources": [
        {"port": "feature", "train_dataset": first["id"], "sample_mode": "vector"},
        {"port": "target", "train_dataset": target["id"], "sample_mode": "vector"}]}
    store.update(pid, graph=graph)
    result = preview(client, pid, graph)
    assert route_for(result["graph"])["parameters"]["classes"] == [10, 20]
    actual = run(client, pid, graph, "train")
    model_dir = store.directory(pid) / actual["result"]["model_dir"]
    index = json.loads((model_dir / "index.json").read_text())
    metadata = json.loads((model_dir / index["states"]["network"]["metadata"]).read_text())
    assert metadata["classes"] == [10, 20]
    assert actual["result"]["sample_count"] == 4


def test_new_route_catalog_is_automatic_while_missing_legacy_fields_keep_their_meaning(studio):
    client, _, _ = studio
    modules = client.get("/api/catalog").json()["modules"]
    route = next(item for item in modules if item["type"] == "route")
    assert route["defaults"]["mode"] == "per_class"
    assert route["defaults"]["class_source"] == "auto"
    assert route["defaults"]["classes"] == []
    legacy = {"id": "old-route", "type": "route", "parameters": {}}
    assert node_parameters(legacy)["mode"] == "binary"
    assert node_parameters(legacy)["classes"] == [0]
    assert [port["name"] for port in node_ports(legacy, "outputs")] == ["match", "other"]
    # Reading the external catalog must not mutate defaults subsequently used to
    # reconstruct old serialized graphs or calculate their model signatures.
    client.get("/api/catalog").raise_for_status()
    assert node_parameters(legacy)["classes"] == [0]


def test_editor_class_source_preserves_upstream_model_signature_but_class_values_do_not():
    graph = default_graph()
    second = deepcopy(next(node for node in graph["nodes"] if node["type"] == "network"))
    second["id"] = "second-network"
    route = {"id": "before-model", "type": "route", "parameters": {"classes": [10], "mode": "binary", "label_matching": "exact"}}
    graph["nodes"] += [route, second, {"id": "other-output", "type": "output", "parameters": {"task": "classification"}}]
    next(edge for edge in graph["edges"] if edge["target"] == "output")["source"] = "second-network"
    graph["edges"] += [
        {"id": "to-route", "source": "network", "source_port": "out", "target": "before-model", "target_port": "in"},
        {"id": "to-second", "source": "before-model", "source_port": "match", "target": "second-network", "target_port": "in"},
        {"id": "to-other", "source": "before-model", "source_port": "other", "target": "other-output", "target_port": "in"}]
    assert validate_graph(graph)["valid"]
    signature = execution_signature(graph)
    for policy in ["manual", "auto"]:
        route["parameters"]["class_source"] = policy
        assert execution_signature(graph) == signature
    route["parameters"]["classes"] = [20]
    assert execution_signature(graph) != signature


@pytest.mark.parametrize("case,expected", [("same-flow", 2), ("route-rewired", 3), ("leaf-rewired", 3), ("leaf-adapted", 3), ("summary-adapted", 3)])
def test_persisted_summary_dedup_requires_current_flow_and_adapter_semantics(studio, case, expected):
    """Persisted historical-row fixture, not a claim of new model execution."""
    client, store, pid = studio
    rid = uuid.uuid4().hex
    directory = store.directory(pid) / "runs" / rid
    directory.mkdir(parents=True)
    graph = {"format_version": "0.2", "nodes": [
        {"id": "model-a", "type": "network", "parameters": {}},
        {"id": "model-b", "type": "network", "parameters": {}},
        {"id": "summary", "type": "output", "parameters": {"task": "classification", "classification_summary": True, "adapter": "identity"}},
        {"id": "route", "type": "route", "parameters": {"mode": "per_class", "classes": [10, 20], "expanded_from_output": "summary"}},
        {"id": "leaf", "type": "output", "parameters": {"task": "classification", "class_output_of": "route", "class_label": 10, "adapter": "identity"}}], "edges": [
        {"id": "to-summary", "source": "model-a", "source_port": "out", "target": "summary", "target_port": "in"},
        {"id": "to-route", "source": "model-a", "source_port": "out", "target": "route", "target_port": "in"},
        {"id": "to-leaf", "source": "route", "source_port": "class_0", "target": "leaf", "target_port": "in"}]}
    if case == "route-rewired":
        graph["edges"][1]["source"] = "model-b"
    if case == "leaf-rewired":
        graph["edges"][2].update(source="model-b", source_port="out")
    if case == "leaf-adapted":
        graph["nodes"][-1]["parameters"]["adapter"] = "threshold"
    if case == "summary-adapted":
        graph["nodes"][2]["parameters"]["adapter"] = "threshold"
    records = []
    for node, ids in [("summary", ["a", "b"]), ("leaf", ["a"])]:
        relative = f"runs/{rid}/{node}.jsonl"
        (store.directory(pid) / relative).write_text("".join(json.dumps({"sample_id": sid, "prediction": 10, "truth": None, "correct": None}) + "\n" for sid in ids))
        records.append({"node_id": node, "task": "classification", "phase": "run", "epoch": 0, "path": relative, "count": len(ids)})
    atomic_json(directory / "run.json", {"run_id": rid, "status": "completed", "mode": "run", "graph": graph, "result": {"outputs": records}})
    before = snapshot(directory)
    result = client.get(f"/api/projects/{pid}/runs/{rid}/classification").json()
    assert result["summary"]["count"] == result["matched_count"] == expected
    # Explicit leaf query never disappears merely because the default view de-duplicates it.
    leaf = client.get(f"/api/projects/{pid}/runs/{rid}/classification", params={"node_id": "leaf"}).json()
    assert leaf["summary"]["count"] == 1
    assert snapshot(directory) == before
