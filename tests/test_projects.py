"""Project isolation, portable capsules, safe archives, and trace persistence contracts."""
from copy import deepcopy
import io
import json
from pathlib import Path
import stat
import uuid
import zipfile

import numpy as np
from PIL import Image
import pytest

from neural_studio.data import load_dataset
from neural_studio.graph import execution_signature, validate_graph
from neural_studio.projects import (
    ConflictError, ProjectError, ProjectStore, atomic_json, checked_archive,
    contained_path, read_json, relative_path, sanitize_settings,
)
from neural_studio.registry import ModuleRegistry
from neural_studio.runs import RunManager, RunState, event_page


@pytest.fixture
def stack(tmp_path):
    store = ProjectStore(tmp_path / "studio")
    registry = ModuleRegistry(store.home)
    manager = RunManager(store, registry)
    yield store, registry, manager
    manager.close()


def tiny_project(store, name="测试项目"):
    project = store.create(name)
    train = store.add_dataset_bytes(project["id"], [("train.csv", b"id,x,label\na,0,0\nb,1,1\nc,2,1\nd,-1,0\n")], "csv")
    validation = store.add_dataset_bytes(project["id"], [("validation.csv", b"id,x,label\ne,.1,0\nf,.9,1\n")], "csv")
    graph = deepcopy(project["graph"])
    graph["nodes"][0]["parameters"].update(train_dataset=train["id"], validation_dataset=validation["id"], run_dataset=validation["id"])
    return store.update(project["id"], graph=graph)


def capsule_graph(project, module_id, trainable=False):
    graph = deepcopy(project["graph"])
    graph["nodes"] = [graph["nodes"][0], {
        "id": "capsule", "type": "module", "name": "我的识别模块",
        "parameters": {"module_id": module_id, "trainable": trainable}, "position": {"x": 300, "y": 100},
    }, graph["nodes"][-1]]
    graph["edges"] = [
        {"id": "in", "source": "input", "source_port": "out", "target": "capsule", "target_port": "in"},
        {"id": "out", "source": "capsule", "source_port": "out", "target": "output", "target_port": "in"},
    ]
    return graph


def state_fixture(store, project, graph, value=1):
    """A numeric state-format fixture for resolver tests; real training lives in integration tests."""
    run_id = uuid.uuid4().hex
    model_dir = store.directory(project["id"]) / "runs" / run_id / "model"
    model_dir.mkdir(parents=True)
    states = {}
    for index, node in enumerate(graph["nodes"]):
        if node["type"] != "network":
            continue
        np.savez(model_dir / f"{index}.npz", fixture=np.array([value], dtype=np.float32))
        atomic_json(model_dir / f"{index}.json", {"type": "network", "task": "classification"})
        states[node["id"]] = {"weights": f"{index}.npz", "metadata": f"{index}.json"}
    atomic_json(model_dir / "index.json", {"format_version": "0.2", "graph_signature": execution_signature(graph), "states": states})
    store.set_active_model(project["id"], run_id)
    return model_dir


def test_project_copies_input_and_never_reuses_another_project_binding(stack, tmp_path):
    store, _, _ = stack
    first, second = store.create("项目甲"), store.create("项目乙")
    source = tmp_path / "outside.csv"
    source.write_text("x,label\n1,0\n2,1\n")
    a = store.import_path(first["id"], str(source), "csv")
    b = store.import_path(second["id"], str(source), "csv")
    source.write_text("x,label\n999,1\n")
    assert load_dataset(store.directory(first["id"]), a).X[:, 0].tolist() == [1, 2]
    assert a["id"] != b["id"]
    assert contained_path(store.directory(first["id"]), a["path"]) != contained_path(store.directory(second["id"]), b["path"])
    with pytest.raises(ProjectError, match="不属于"):
        store.dataset(second["id"], a["id"])
    for project, value in [(first, "甲"), (second, "乙")]:
        output = contained_path(store.directory(project["id"]), "outputs/result.json")
        output.parent.mkdir()
        output.write_text(value)
    assert (store.directory(first["id"]) / "outputs/result.json").read_text() == "甲"


@pytest.mark.parametrize("path", ["../escape", "/tmp/escape", "C:/escape", "a/../../b", "a\\b", "", "."])
def test_paths_reject_external_or_ambiguous_writes(path):
    with pytest.raises(ProjectError):
        relative_path(path)


def test_symlink_escaping_project_is_rejected(stack, tmp_path):
    store, _, _ = stack
    project = store.create("隔离")
    outside = tmp_path / "outside"
    outside.mkdir()
    (store.directory(project["id"]) / "outputs").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ProjectError, match="外部"):
        contained_path(store.directory(project["id"]), "outputs/should-not-exist.txt")
    assert not (outside / "should-not-exist.txt").exists()


def test_missing_addresses_and_malformed_advanced_bindings_return_node_errors(stack):
    store, _, manager = stack
    project = store.create("尚未配置")
    result, *_ = manager.prepare(project, project["graph"], "train", project["settings"])
    assert not result["valid"]
    assert {(e["node_id"], e["field"]) for e in result["errors"]} == {("input", "train_dataset")}
    graph = deepcopy(project["graph"])
    graph["nodes"][0]["parameters"]["train_dataset"] = ["invalid"]
    result, *_ = manager.prepare(project, graph, "train", project["settings"])
    assert not result["valid"] and any(e["node_id"] == "input" for e in result["errors"])
    graph["nodes"][1]["id"] = ["invalid"]
    result, *_ = manager.prepare(project, graph, "train", project["settings"])
    assert not result["valid"]


def test_optimistic_revision_does_not_lose_concurrent_edits(stack):
    store, _, _ = stack
    project = store.create("原名称")
    changed = store.update(project["id"], name="修改后", expected_revision=project["revision"])
    with pytest.raises(ConflictError):
        store.update(project["id"], name="过期修改", expected_revision=project["revision"])
    assert store.get(project["id"])["name"] == changed["name"]


def test_flat_image_folder_keeps_truth_unknown_and_class_folders_keep_labels(stack):
    store, _, _ = stack
    project = store.create("图片")
    buffer = io.BytesIO()
    Image.new("L", (8, 8), color=128).save(buffer, format="PNG")
    image = buffer.getvalue()
    flat = store.add_dataset_bytes(project["id"], [("selected/a.png", image), ("selected/b.png", image)], "image_folder", {"size": [8, 8]})
    data = load_dataset(store.directory(project["id"]), flat, require_labels=False)
    assert data.y is None
    assert (store.directory(project["id"]) / flat["path"] / "a.png").is_file()
    labelled = store.add_dataset_bytes(project["id"], [("selected/cat/a.png", image), ("selected/dog/b.png", image)], "image_folder", {"size": [8, 8]})
    assert load_dataset(store.directory(project["id"]), labelled).y.tolist() == ["cat", "dog"]
    unlabeled = store.add_dataset_bytes(project["id"], [("selected/cat/a.png", image)], "image_folder", {"size": [8, 8], "labels_mode": "none"})
    assert load_dataset(store.directory(project["id"]), unlabeled, require_labels=False).y is None


def archive_with(entries):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name, data in entries:
            archive.writestr(name, data)
    return stream.getvalue()


def test_archive_rejects_traversal_symlink_and_file_directory_collisions(stack):
    store, _, _ = stack
    for entries in [[("../escape.txt", b"x")], [("a", b"x"), ("a/b", b"y")], [("a/b", b"x"), ("a", b"y")]]:
        with pytest.raises(ProjectError):
            store.import_archive(archive_with(entries))
    link = zipfile.ZipInfo("link")
    link.create_system = 3
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    with pytest.raises(ProjectError, match="符号链接"):
        checked_archive(archive_with([(link, b"../../outside")]))
    assert store.list() == []


def test_backup_import_assigns_new_identity_and_project_relative_data(stack):
    store, _, _ = stack
    original = tiny_project(store)
    imported = store.import_archive(store.export(original["id"]))
    assert imported["id"] != original["id"]
    descriptor = imported["datasets"][0]
    assert load_dataset(store.directory(imported["id"]), descriptor).X.shape == (4, 1)
    own = contained_path(store.directory(imported["id"]), descriptor["path"])
    own.write_bytes(b"changed in copied project")
    assert load_dataset(store.directory(original["id"]), original["datasets"][0]).X.shape == (4, 1)


def test_capsule_strips_project_paths_and_expands_under_unique_display_identity(stack):
    store, registry, _ = stack
    project = tiny_project(store)
    graph = deepcopy(project["graph"])
    graph["nodes"][1]["parameters"]["workdir"] = "intermediates/private"
    graph["nodes"][-1]["parameters"]["output_dir"] = "outputs/private"
    project = store.update(project["id"], graph=graph)
    capsule = registry.publish(store, project["id"], "我命名的算法", include_weights=False)
    manifest = registry.get(capsule["module_id"])
    assert not capsule["ready_for_run"]
    assert capsule["defaults"]["trainable"] is True
    assert "private" not in json.dumps(manifest)
    assert all(n["type"] not in {"input", "output"} for n in manifest["body"]["nodes"])
    calling_graph = capsule_graph(project, capsule["module_id"])
    calling_graph["nodes"][1]["parameters"]["workdir"] = "intermediates/calling-project"
    expanded, states, display = registry.expand(calling_graph)
    assert not states
    assert display == {"capsule::node-0": "capsule"}
    assert next(node for node in expanded["nodes"] if node["id"] == "capsule::node-0")["parameters"]["workdir"] == "intermediates/calling-project"
    assert "calling-project" not in json.dumps(registry.get(capsule["module_id"]))
    assert validate_graph(expanded, datasets=project["datasets"])["valid"]


def test_capsule_backup_restores_dependencies_in_empty_studio_without_changing_signature(stack, tmp_path):
    store, registry, manager = stack
    source = tiny_project(store, "模块来源")
    state_fixture(store, source, source["graph"])
    capsule = registry.publish(store, source["id"], "已保存的算法")
    target = tiny_project(store, "调用项目")
    target = store.update(target["id"], graph=capsule_graph(target, capsule["module_id"], trainable=True))
    expanded, _, _ = registry.expand(target["graph"])
    state_fixture(store, target, expanded, value=2)
    target = store.get(target["id"])
    result, _, initial, _, model_dir = manager.prepare(target, target["graph"], "run", target["settings"])
    assert result["valid"] and model_dir is not None
    assert Path(initial["capsule::node-0"]["weights"]).is_relative_to(registry.root)
    backup = registry.export_project(store, target["id"])
    new_store = ProjectStore(tmp_path / "clean-studio")
    new_registry = ModuleRegistry(new_store.home)
    imported = new_registry.import_project(new_store, backup)
    new_module_id = imported["graph"]["nodes"][1]["parameters"]["module_id"]
    assert new_module_id != capsule["module_id"]
    assert new_registry.get(new_module_id)["ready_for_run"]
    new_expanded, _, _ = new_registry.expand(imported["graph"])
    assert execution_signature(new_expanded) == execution_signature(expanded)
    new_manager = RunManager(new_store, new_registry)
    result, _, _, _, new_model = new_manager.prepare(imported, imported["graph"], "run", imported["settings"])
    assert result["valid"] and new_model is not None
    assert new_model.is_relative_to(new_store.directory(imported["id"]))
    assert not (new_store.directory(imported["id"]) / "dependencies").exists()


def test_raw_freeze_requires_and_reuses_compatible_state(stack):
    store, _, manager = stack
    project = tiny_project(store)
    graph = deepcopy(project["graph"])
    graph["nodes"][1]["parameters"]["frozen"] = True
    result, *_ = manager.prepare(project, graph, "train", project["settings"])
    assert not result["valid"] and any(e["node_id"] == "network" and e["field"] == "frozen" for e in result["errors"])
    model_dir = state_fixture(store, project, graph)
    project = store.get(project["id"])
    result, _, initial, _, model = manager.prepare(project, graph, "train", project["settings"])
    assert result["valid"] and model is None
    assert Path(initial["network"]["weights"]).is_relative_to(model_dir)
    graph["nodes"][1]["parameters"]["architecture"][1]["out_features"] = 16
    result, *_ = manager.prepare(project, graph, "run", project["settings"])
    assert not result["valid"] and any(e["field"] == "model" for e in result["errors"])


def transport_fixture(stack, record=False):
    store, _, manager = stack
    project = store.create("传输单元测试")
    state = RunState(manager, project, project["graph"], project["graph"], "train", sanitize_settings({"record_trace": record, "training_replay": True}), None, {}, {})
    manager.states[(project["id"], state.run_id)] = state
    return project, state


def transport_event(state, number, sample="sample-a"):
    return {"run_id": state.run_id, "seq": number, "type": "run_started" if number == 1 else "sample_emitted", "sample_id": sample}


def test_record_toggle_only_records_future_events_and_survives_restart(stack):
    store, registry, manager = stack
    project, state = transport_fixture(stack)
    for seq in [1, 2]:
        state.receive(transport_event(state, seq))
    assert not (state.directory / "trace.jsonl").exists()
    assert state.recording(True)["effective_after_seq"] == 2
    for seq in [3, 4]:
        state.receive(transport_event(state, seq))
    assert state.recording(False)["effective_after_seq"] == 4
    for seq in [5, 6]:
        state.receive(transport_event(state, seq))
    state.recording(True)
    state.receive(transport_event(state, 7))
    state._flush()
    state.trace_handle.close()
    state.trace_handle = None
    state.meta["status"] = "completed"
    state._save()
    persisted = [json.loads(line) for line in (state.directory / "trace.jsonl").read_text().splitlines()]
    assert [event["seq"] for event in persisted] == [3, 4, 7]
    restarted = RunManager(store, registry)
    first = restarted.events(project["id"], state.run_id, limit=2)
    assert [e["seq"] for e in first["events"]] == [3, 4]
    assert first["next_after"] == 4 and first["has_more"] and first["partial"]
    next_page = restarted.events(project["id"], state.run_id, after=4)
    assert [e["seq"] for e in next_page["events"]] == [7]
    assert next_page["next_after"] == 7 and not next_page["has_more"]
    absent = restarted.events(project["id"], state.run_id, after=0, sample_id="absent")
    assert absent["events"] == [] and absent["next_after"] == 7


def test_live_buffer_is_bounded_but_session_observations_are_complete(stack, monkeypatch):
    import neural_studio.runs as runs
    monkeypatch.setattr(runs, "MAX_EVENTS", 3)
    store, registry, _ = stack
    project, state = transport_fixture(stack)
    for seq in range(1, 7):
        state.receive(transport_event(state, seq))
    live = state.batch(0, 20, None)
    assert not live["gap"] and [e["seq"] for e in live["events"]] == [1, 2, 3, 4, 5, 6]
    assert len(state.events) == 3
    assert not (state.directory / "trace.jsonl").exists()
    state.meta["status"] = "completed"
    state._save()
    restarted = RunManager(store, registry)
    history = restarted.events(project["id"], state.run_id)
    assert history["events"] == [] and history["gap"] and history["partial"]
    assert history["next_after"] == 6


def test_control_waits_for_worker_acknowledgement(stack):
    _, _, _ = stack
    _, state = transport_fixture(stack)
    state.receive(transport_event(state, 1))
    requested = state.control("pause")
    assert requested["status"] == "running"
    assert read_json(state.directory / "control.json")["state"] == "paused"
    with pytest.raises(ConflictError):
        state.control("step")
    state.receive({"run_id": state.run_id, "seq": 2, "type": "run_paused"})
    assert state.control("step")["status"] == "paused"
    assert read_json(state.directory / "control.json")["step_token"] == 1
    state.meta["status"] = "completed"
    state._save()


def test_filtered_event_cursor_advances_over_nonmatching_events_without_skipping_matches():
    events = [{"seq": n, "sample_id": "wanted" if n % 2 == 0 else "other"} for n in range(1, 7)]
    selected, after, more = event_page(iter(events), 0, 2, "wanted", 6)
    assert [event["seq"] for event in selected] == [2, 4] and after == 4 and more
    selected, after, more = event_page(iter(events), after, 2, "wanted", 6)
    assert [event["seq"] for event in selected] == [6] and after == 6 and not more


def test_api_accepts_local_custom_ports_and_rejects_foreign_origins(tmp_path):
    from fastapi.testclient import TestClient
    from neural_studio.api import create_app
    with TestClient(create_app(tmp_path / "origin-check")) as client:
        for origin in ["http://localhost:5174", "http://127.0.0.1:9017", "http://[::1]:8765"]:
            response = client.post("/api/projects", json={"name": "本机"}, headers={"Origin": origin})
            assert response.status_code == 201
        response = client.post("/api/projects", json={"name": "非本机"}, headers={"Origin": "https://example.com"})
        assert response.status_code == 403
        assert len(client.get("/api/projects").json()["projects"]) == 3


def test_observation_spool_pagination_crosses_index_blocks_without_loss(stack, monkeypatch):
    import neural_studio.runs as runs
    monkeypatch.setattr(runs, "MAX_EVENTS", 3)
    project, state = transport_fixture(stack)
    for seq in range(1, 1306):
        state.receive(transport_event(state, seq, "wanted" if seq % 3 == 0 else "other"))
    for after in (998, 1000, 1001):
        page = state.batch(after, 5, None)
        assert [event["seq"] for event in page["events"]] == list(range(after + 1, after + 6))
        assert not page["gap"]
    filtered = state.batch(1000, 3, "wanted")
    assert [event["seq"] for event in filtered["events"]] == [1002, 1005, 1008]
    assert filtered["next_after"] == 1008
    assert not (state.directory / "trace.jsonl").exists()
