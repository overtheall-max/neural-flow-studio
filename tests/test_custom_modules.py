"""Non-template user code, trained custom models, portable module boundaries."""
from copy import deepcopy
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest
import torch

from neural_studio.custom_modules import build_algorithm, validate_source
from neural_studio.networks import build_custom_network, load_network, save_network
from neural_studio.projects import ProjectError, ProjectStore
from neural_studio.registry import ModuleRegistry


ALGORITHM = '''def transform(inputs, config):
    x = inputs["in"]
    return {"out": np.sign(x) * np.sqrt(np.abs(x)) + config.get("offset", 0)}
'''

MULTI_ALGORITHM = '''def transform(inputs, config):
    left, right = inputs["left"], inputs["right"]
    return {"sum": left + right, "difference": left - right}
'''

CUSTOM_MODEL = '''import torch
from torch import nn

class ResidualRegressor(nn.Module):
    def __init__(self, width, outputs):
        super().__init__()
        self.register_buffer("feature_mask", torch.ones(width, dtype=torch.bool))
        self.linear = nn.Linear(width, outputs)
        self.residual = nn.Sequential(nn.Linear(width, 8), nn.Tanh(), nn.Linear(8, outputs))
    def forward(self, x):
        x = x.flatten(1) * self.feature_mask
        return self.linear(x) + 0.1 * self.residual(x)

def build_model(input_shape, output_size, config):
    return ResidualRegressor(math.prod(input_shape), output_size)
'''


def edge(name, source, target, source_port="out", target_port="in"):
    return {"id": name, "source": source, "source_port": source_port, "target": target, "target_port": target_port}


def test_actual_user_algorithm_values_and_input_branch_isolation():
    source = '''def transform(inputs, config):
    inputs["in"] *= config["factor"]
    return {"out": np.sin(inputs["in"])}
'''
    original = np.array([[0.0], [0.5], [1.0]], dtype=np.float32)
    algorithm = build_algorithm(source, {"factor": 2})
    result = algorithm.invoke({"in": original})
    np.testing.assert_allclose(result["out"], np.sin(original * 2))
    np.testing.assert_array_equal(original, [[0], [.5], [1]])
    multi = build_algorithm(MULTI_ALGORITHM, {}, ["left", "right"], ["sum", "difference"])
    out = multi.invoke({"left": original, "right": original + 1})
    np.testing.assert_allclose(out["sum"], original * 2 + 1)
    np.testing.assert_allclose(out["difference"], -1)


@pytest.mark.parametrize("source,match", [
    ('def transform(inputs, config):\n    return {"out": inputs["in"][:1]}', "样本数"),
    ('def transform(inputs, config):\n    return {"other": inputs["in"]}', "输出字典"),
    ('def transform(inputs, config):\n    return {"out": inputs["in"] * float("inf")}', "有限"),
    ('def transform(inputs, config):\n    raise RuntimeError("用户的算法错误")', "用户的算法错误"),
])
def test_algorithm_contract_failures_are_explicit(source, match):
    with pytest.raises(ValueError, match=match):
        build_algorithm(source).invoke({"in": np.ones((3, 1), np.float32)})


def test_registration_only_checks_source_and_import_requires_local_trust(tmp_path):
    marker = tmp_path / "must-not-exist"
    source = f'open({str(marker)!r}, "w").write("executed")\n' + ALGORITHM
    registry = ModuleRegistry(tmp_path)
    with pytest.raises(ProjectError, match="信任"):
        registry.create_code(name="代码需确认", kind="algorithm", source=source)
    created = registry.create_code(name="注册不执行代码", kind="algorithm", source=source, trusted=True)
    assert not marker.exists()
    assert created["type"] == "module" and created["ready_for_run"] and created["trusted"]
    blob = registry.export(created["id"])
    imported = registry.import_archive(blob)
    assert not marker.exists() and imported["requires_code_trust"] and not imported["trusted"]
    graph = {"nodes": [{"id": "a", "type": "input"}, {"id": "code", "type": "module", "parameters": {"module_id": imported["id"]}}, {"id": "b", "type": "output"}],
             "edges": [edge("i", "a", "code"), edge("o", "code", "b")]}
    with pytest.raises(ProjectError, match="信任"):
        registry.expand(graph)
    details = registry.code_details(imported["id"])
    assert details["source"] == source and details["implementations"][0]["kind"] == "algorithm"
    registry.trust_code(imported["id"], True)
    expanded, _, _ = registry.expand(graph)
    assert expanded["nodes"][-1]["type"] == "custom_algorithm"
    assert not marker.exists()


def test_custom_pytorch_class_learns_and_numeric_weights_reload(tmp_path):
    torch.manual_seed(31)
    model = build_custom_network([2], CUSTOM_MODEL, 1, {})
    assert type(model).__name__ == "ResidualRegressor"  # not the preset Sequential builder
    inputs = torch.linspace(-1, 1, 128).reshape(64, 2)
    targets = inputs[:, :1] * 2 - inputs[:, 1:] * .5 + .4
    optimizer = torch.optim.Adam(model.parameters(), lr=.04)
    before = torch.nn.functional.mse_loss(model(inputs), targets).item()
    model.train()
    for _ in range(80):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(inputs), targets)
        loss.backward()
        optimizer.step()
    model.eval()
    expected = model(inputs).detach()
    assert torch.nn.functional.mse_loss(expected, targets).item() < before * .02
    path = tmp_path / "custom-model.npz"
    save_network(model, path)
    reloaded = build_custom_network([2], CUSTOM_MODEL, 1, {})
    load_network(reloaded, path)
    torch.testing.assert_close(reloaded(inputs), expected, rtol=0, atol=0)
    bad = 'def build_model(input_shape, output_size, config):\n    return nn.Linear(input_shape[0], output_size + 1)'
    with pytest.raises(ValueError, match="必须返回"):
        build_custom_network([2], bad, 1)


def test_multiboundary_publish_preserves_real_structure_and_strips_project_paths(tmp_path):
    store, registry = ProjectStore(tmp_path), ModuleRegistry(tmp_path)
    project = store.create("多路算法封装")
    graph = {"format_version": "0.2", "nodes": [
        {"id": "source", "type": "input", "name": "两路独立来源", "parameters": {"input_mode": "multiple", "sources": [{"port": "left"}, {"port": "right"}]}},
        {"id": "difference", "type": "custom_algorithm", "name": "和与差", "parameters": {"source": MULTI_ALGORITHM, "input_ports": ["left", "right"], "output_ports": ["sum", "difference"], "workdir": "private-A"}},
        {"id": "scale", "type": "normalize", "name": "和的缩放", "parameters": {"divisor": 2, "workdir": "private-A"}},
        {"id": "sum", "type": "output", "parameters": {"task": "values", "output_dir": "A-outputs"}},
        {"id": "delta", "type": "output", "parameters": {"task": "values", "output_dir": "A-differences"}},
    ], "edges": [edge("a", "source", "difference", "left", "left"), edge("b", "source", "difference", "right", "right"),
                 edge("c", "difference", "scale", "sum"), edge("d", "scale", "sum"), edge("e", "difference", "delta", "difference")]}
    store.update(project["id"], graph=graph)
    module = registry.publish(store, project["id"], "两输入两输出算法", include_weights=False)
    assert [p["name"] for p in module["inputs"]] == ["in_1", "in_2"]
    assert [p["name"] for p in module["outputs"]] == ["out_1", "out_2"]
    assert [n["name"] for n in module["mini_graph"]["nodes"]] == ["和与差", "和的缩放"]
    assert len(module["mini_graph"]["edges"]) == 1
    manifest = registry.get(module["id"])
    text = json.dumps(manifest, ensure_ascii=False)
    assert "private-A" not in text and "A-outputs" not in text and "train_dataset" not in text
    imported = registry.import_archive(registry.export(module["id"]))
    registry.trust_code(imported["id"], True)
    call_graph = {"format_version": "0.2", "nodes": [
        {"id": "left", "type": "input"}, {"id": "right", "type": "input"},
        {"id": "call", "type": "module", "parameters": {**imported["defaults"], "workdir": "private-B"}},
        {"id": "out-a", "type": "output"}, {"id": "out-b", "type": "output"}],
        "edges": [edge("a", "left", "call", target_port="in_1"), edge("b", "right", "call", target_port="in_2"),
                  edge("c", "call", "out-a", "out_1"), edge("d", "call", "out-b", "out_2")]}
    expanded, _, display = registry.expand(call_graph)
    assert len(display) == 2 and all(value == "call" for value in display.values())
    assert all(node["parameters"]["workdir"] == "private-B" for node in expanded["nodes"] if node["id"] in display)
    assert {(e["source"], e["target_port"]) for e in expanded["edges"] if e["source"] in {"left", "right"}} == {("left", "left"), ("right", "right")}


def test_import_rejects_bad_code_without_execution(tmp_path):
    registry = ModuleRegistry(tmp_path)
    item = registry.create_code(name="算子", kind="algorithm", source=ALGORITHM, trusted=True)
    original = registry.export(item["id"])
    with zipfile.ZipFile(io.BytesIO(original)) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    manifest["body"]["nodes"][0]["parameters"]["source"] = "def transform(:"
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
    with pytest.raises(ProjectError, match="语法"):
        registry.import_archive(data.getvalue())

