"""Uniform portable callable modules: a body graph plus optional numeric state."""
from __future__ import annotations

from copy import deepcopy
import io
import json
from pathlib import Path
import shutil
import uuid
import zipfile

from .projects import (MAX_IMPORT_BYTES, ProjectError, ProjectStore, atomic_json, checked_archive, contained_path,
                       extract_checked, identifier, read_json, relative_path, utc_now, zip_directory)
from .custom_modules import port_names, validate_config, validate_source


PROJECT_BINDINGS = {"workdir", "output_dir", "train_dataset", "validation_dataset", "test_dataset", "run_dataset",
                    "directories", "directory_bindings", "path_bindings", "project_paths", "sources"}


def _code_nodes(manifest):
    return [node for node in manifest["body"]["nodes"] if node["type"] == "custom_algorithm"
            or (node["type"] == "network" and node.get("parameters", {}).get("implementation") == "python")]


def _boundaries(body):
    entries = [dict(item, external_port=item.get("external_port", "in")) for item in body.get("entries", [])]
    exits = body.get("exits")
    if exits is None:
        exits = [dict(body["exit"], external_port="out")] if isinstance(body.get("exit"), dict) else []
    return entries, [dict(item, external_port=item.get("external_port", "out")) for item in exits]


def _node_ports(node, direction):
    from . import catalog
    if hasattr(catalog, "node_ports"):
        return catalog.node_ports(node, direction)
    params = node.get("parameters", {})
    if node["type"] == "custom_algorithm":
        return [{"name": name, "kind": "batch"} for name in params.get("input_ports" if direction == "inputs" else "output_ports", ["in" if direction == "inputs" else "out"])]
    if node["type"] == "combine":
        return [{"name": name, "kind": "batch"} for name in (params.get("ports", ["left", "right"]) if direction == "inputs" else ["out"])]
    spec = catalog.node_spec(node["type"])
    return spec[direction] if spec else []


class ModuleRegistry:
    def __init__(self, home: Path | str):
        self.root = Path(home).resolve() / "modules"
        self.root.mkdir(parents=True, exist_ok=True)

    def directory(self, module_id: str) -> Path:
        path = contained_path(self.root, identifier(module_id))
        if not (path / "manifest.json").is_file():
            raise ProjectError("可调用模块不存在，请先导入或封装保存。")
        return path

    def get(self, module_id: str) -> dict:
        manifest = read_json(self.directory(module_id) / "manifest.json")
        self._validate_manifest(manifest, self.directory(module_id))
        return manifest

    @staticmethod
    def public(manifest: dict) -> dict:
        body = manifest["body"]
        entries, exits = _boundaries(body)
        inputs = list(dict.fromkeys(item["external_port"] for item in entries))
        outputs = list(dict.fromkeys(item["external_port"] for item in exits))
        has_code = bool(_code_nodes(manifest))
        instance_config = ({"config": deepcopy(body["nodes"][0].get("parameters", {}).get("config", {}))}
                           if manifest.get("code_kind") in {"algorithm", "model"} and len(body["nodes"]) == 1 else {})
        return {"id": manifest["id"], "module_id": manifest["id"], "type": "module",
                "name": manifest["name"], "description": manifest.get("description", "可复用的调用模块"),
                "created_at": manifest.get("created_at"), "ready_for_run": manifest.get("ready_for_run", False),
                "inputs": [{"name": name, "kind": "batch", "label": next(item.get("label", name) for item in entries if item["external_port"] == name)} for name in inputs],
                "outputs": [{"name": name, "kind": "batch", "label": next(item.get("label", name) for item in exits if item["external_port"] == name)} for name in outputs],
                "code_kind": manifest.get("code_kind", "project"), "requires_code_trust": has_code,
                "trusted": not has_code or manifest.get("code_trusted") is True,
                "defaults": {"module_id": manifest["id"], "trainable": not manifest.get("ready_for_run", False),
                             "input_ports": inputs, "output_ports": outputs, **instance_config},
                "icon": "algorithm" if manifest.get("code_kind") == "algorithm" else ("network" if manifest.get("code_kind") == "model" else "capsule"),
                "mini_graph": {"nodes": [{"id": node["id"], "name": node.get("name", node["type"]), "type": node["type"]} for node in body["nodes"]],
                               "edges": [{"source": edge["source"], "source_port": edge.get("source_port"), "target": edge["target"], "target_port": edge.get("target_port")} for edge in body["edges"]],
                               "inputs": entries, "outputs": exits}}

    def create_code(self, *, name, kind, source, inputs=None, outputs=None, config=None,
                    task="classification", description="", trusted=False):
        if trusted is not True:
            raise ProjectError("请先确认信任该代码；它将以当前用户权限在计算进程运行。")
        if not isinstance(name, str) or not name.strip() or len(name) > 100:
            raise ProjectError("请输入 1 至 100 个字符的模块名称。")
        if not isinstance(description, str) or len(description) > 2000:
            raise ProjectError("模块作用说明需要文字，最多 2000 字符。")
        try:
            info = validate_source(source, kind)
            input_names = port_names(inputs, default=["in"])
            output_names = port_names(outputs, default=["out"])
            configuration = validate_config({} if config is None else config)
        except ValueError as exc:
            raise ProjectError(str(exc)) from exc
        if kind == "model" and (input_names != ["in"] or output_names != ["out"]):
            raise ProjectError("PyTorch 模型目前使用 in/out 单张量接口；多路来源请先用组合或算法模块融合。")
        if kind == "model" and task not in {"classification", "regression"}:
            raise ProjectError("自定义模型任务必须选择 classification 或 regression。")
        parameters = {"source": source, "config": configuration}
        if kind == "model":
            parameters.update(implementation="python", task=task, architecture=[], frozen=False)
        else:
            parameters.update(input_ports=input_names, output_ports=output_names)
        node = {"id": "implementation", "type": "network" if kind == "model" else "custom_algorithm",
                "name": name.strip(), "parameters": parameters}
        module_id = uuid.uuid4().hex
        directory = self.root / module_id
        directory.mkdir()
        manifest = {"format_version": "0.2", "id": module_id, "name": name.strip(), "description": description,
                    "created_at": utc_now(), "code_kind": kind, "code_trusted": True, "source_validation": info,
                    "body": {"nodes": [node], "edges": [],
                             "entries": [{"external_port": name, "node_id": node["id"], "port": name} for name in input_names],
                             "exits": [{"external_port": name, "node_id": node["id"], "port": name} for name in output_names]},
                    "states": {}, "ready_for_run": kind == "algorithm"}
        try:
            self._validate_manifest(manifest, directory)
            atomic_json(directory / "manifest.json", manifest)
            return self.public(manifest)
        except Exception:
            shutil.rmtree(directory, ignore_errors=True)
            raise

    def code_details(self, module_id):
        manifest = self.get(module_id)
        implementations = []
        for node in _code_nodes(manifest):
            p = node["parameters"]
            kind = "model" if node["type"] == "network" else "algorithm"
            implementations.append({"node_id": node["id"], "name": node.get("name", node["id"]), "kind": kind,
                                    "source": p["source"], "config": deepcopy(p.get("config", {})),
                                    "inputs": _node_ports(node, "inputs"), "outputs": _node_ports(node, "outputs"),
                                    "task": p.get("task")})
        result = {"name": manifest["name"], "kind": manifest.get("code_kind", "project"),
                  "trusted": not implementations or manifest.get("code_trusted") is True, "implementations": implementations}
        if len(implementations) == 1:
            result.update({key: deepcopy(implementations[0][key]) for key in ("source", "inputs", "outputs", "config", "task")})
        return result

    def trust_code(self, module_id, trusted):
        if not isinstance(trusted, bool):
            raise ProjectError("信任状态必须是 true 或 false。")
        manifest = self.get(module_id)
        manifest["code_trusted"] = trusted
        atomic_json(self.directory(module_id) / "manifest.json", manifest)
        return self.public(manifest)

    def list(self) -> list[dict]:
        result = []
        for path in self.root.glob("*/manifest.json"):
            if path.parent.is_symlink():
                continue
            try:
                result.append(self.public(self.get(path.parent.name)))
            except (ProjectError, ValueError, KeyError, TypeError):
                continue
        return sorted(result, key=lambda item: item.get("created_at") or "", reverse=True)

    @staticmethod
    def _validate_manifest(manifest: dict, root: Path) -> None:
        if not isinstance(manifest, dict) or manifest.get("format_version") != "0.2":
            raise ProjectError("模块格式版本不受支持。")
        identifier(manifest.get("id"))
        if not isinstance(manifest.get("name"), str) or not manifest["name"].strip() or len(manifest["name"]) > 100:
            raise ProjectError("模块需要有效名称。")
        body = manifest.get("body")
        if not isinstance(body, dict) or not isinstance(body.get("nodes"), list) or not 1 <= len(body["nodes"]) <= 80 or not isinstance(body.get("edges"), list):
            raise ProjectError("模块缺少有效内部图。")
        ids = set()
        for node in body["nodes"]:
            if not isinstance(node, dict) or not isinstance(node.get("id"), str) or not node["id"] or len(node["id"]) > 128 or node["id"] in ids:
                raise ProjectError("模块内部节点 ID 无效或重复。")
            ids.add(node["id"])
            if node.get("type") not in {"normalize", "flatten", "network", "route", "combine", "custom_algorithm", "adapt"}:
                raise ProjectError("模块内部需要已支持的运算节点；项目输入输出仅作为调用边界。")
            params = node.get("parameters", {})
            if not isinstance(params, dict) or PROJECT_BINDINGS.intersection(params):
                raise ProjectError("共享模块不能携带项目文件夹或数据集绑定。")
            if node["type"] == "custom_algorithm" or (node["type"] == "network" and params.get("implementation") == "python"):
                try:
                    validate_source(params.get("source"), "algorithm" if node["type"] == "custom_algorithm" else "model")
                    validate_config(params.get("config", {}))
                    if node["type"] == "custom_algorithm":
                        port_names(params.get("input_ports"), default=["in"])
                        port_names(params.get("output_ports"), default=["out"])
                except ValueError as exc:
                    raise ProjectError(str(exc)) from exc
        if not isinstance(body.get("entries"), list) or any(not isinstance(item, dict) for item in body["entries"]):
            raise ProjectError("模块缺少有效输入边界。")
        if "exits" in body and (not isinstance(body["exits"], list) or any(not isinstance(item, dict) for item in body["exits"])):
            raise ProjectError("模块输出边界必须是数组。")
        entries, exits = _boundaries(body)
        if not entries or not exits:
            raise ProjectError("模块缺少调用边界。")
        by_id = {node["id"]: node for node in body["nodes"]}
        try:
            port_names(list(dict.fromkeys(item.get("external_port") for item in entries)))
            port_names([item.get("external_port") for item in exits])
        except ValueError as exc:
            raise ProjectError("模块外部端口无效：" + str(exc)) from exc
        except TypeError as exc:
            raise ProjectError("模块外部端口名称必须是字符串。") from exc
        occupied = set()
        for port in [*entries, *exits]:
            if not isinstance(port, dict) or port.get("node_id") not in ids or not isinstance(port.get("port"), str):
                raise ProjectError("模块调用边界引用了未知节点或端口。")
        for boundary in entries:
            node_id, port = boundary["node_id"], boundary["port"]
            if port not in {item["name"] for item in _node_ports(by_id[node_id], "inputs")} or (node_id, port) in occupied:
                raise ProjectError("模块输入边界引用了未知或重复连接的端口。")
            occupied.add((node_id, port))
        for boundary in exits:
            if boundary["port"] not in {item["name"] for item in _node_ports(by_id[boundary["node_id"]], "outputs")}:
                raise ProjectError("模块输出边界引用了未知端口。")
        indegree = dict.fromkeys(ids, 0)
        outgoing = {node_id: [] for node_id in ids}
        for edge in body["edges"]:
            if not isinstance(edge, dict) or edge.get("source") not in ids or edge.get("target") not in ids:
                raise ProjectError("模块内部连线引用了未知节点。")
            source, target = edge["source"], edge["target"]
            source_port, target_port = edge.get("source_port"), edge.get("target_port")
            if source_port not in {item["name"] for item in _node_ports(by_id[source], "outputs")} or target_port not in {item["name"] for item in _node_ports(by_id[target], "inputs")}:
                raise ProjectError("模块内部连线引用了未知端口。")
            if (target, target_port) in occupied:
                raise ProjectError("模块内部输入端口只能连接一个来源。")
            occupied.add((target, target_port))
            indegree[target] += 1
            outgoing[source].append(target)
        if any((node_id, port["name"]) not in occupied for node_id, node in by_id.items() for port in _node_ports(node, "inputs")):
            raise ProjectError("模块内部存在未绑定的输入端口。")
        ready = [node_id for node_id, degree in indegree.items() if degree == 0]
        visited = 0
        while ready:
            node_id = ready.pop()
            visited += 1
            for target in outgoing[node_id]:
                indegree[target] -= 1
                if indegree[target] == 0:
                    ready.append(target)
        if visited != len(ids):
            raise ProjectError("模块内部存在环路。")
        states = manifest.get("states", {})
        if not isinstance(states, dict) or set(states) - ids:
            raise ProjectError("模块状态引用了未知节点。")
        for state in states.values():
            if not isinstance(state, dict) or set(state) != {"weights", "metadata"}:
                raise ProjectError("模块状态只允许数值权重和 JSON 元数据。")
            for key, suffix in [("weights", ".npz"), ("metadata", ".json")]:
                path = contained_path(root, state[key])
                if path.suffix != suffix or not path.is_file():
                    raise ProjectError("模块状态文件不存在或类型不匹配。")
        required = {node["id"] for node in body["nodes"] if node["type"] == "network" or (node["type"] == "normalize" and node.get("parameters", {}).get("method") == "standard")}
        # Imported catalog flags cannot declare missing weights ready for inference.
        manifest["ready_for_run"] = required <= set(states)

    def expand(self, graph: dict) -> tuple[dict, dict, dict]:
        """Resolve capsules to owned, namespaced children without modifying the catalog."""
        result = deepcopy(graph)
        states: dict = {}
        display: dict = {}
        if not isinstance(result, dict) or not isinstance(result.get("nodes"), list) or not isinstance(result.get("edges"), list):
            raise ProjectError("工作流格式无效。")
        for module_node in list(result["nodes"]):
            if module_node.get("type") != "module":
                continue
            node_id = module_node.get("id")
            if not isinstance(node_id, str) or not node_id or len(node_id) > 80:
                raise ProjectError("封装模块的画布 ID 必须是 1 至 80 个字符。")
            params = module_node.get("parameters", {})
            if not isinstance(params, dict):
                raise ProjectError("模块参数无效。")
            manifest = self.get(params.get("module_id"))
            if _code_nodes(manifest) and manifest.get("code_trusted") is not True:
                raise ProjectError(f"模块 {manifest['name']} 含用户源代码；请先查看代码并明确确认信任后再运行。")
            directory = self.directory(manifest["id"])
            body = manifest["body"]
            config_override = None
            if "config" in params:
                if manifest.get("code_kind") not in {"algorithm", "model"} or len(body["nodes"]) != 1:
                    raise ProjectError("封装项目包含多个内部配置，请在原项目中编辑后重新封装；不能用单个 config 隐式改写全部节点。")
                try:
                    config_override = validate_config(params["config"])
                except ValueError as exc:
                    raise ProjectError(str(exc)) from exc
            entries, exits = _boundaries(body)
            input_names = set(item["external_port"] for item in entries)
            output_names = set(item["external_port"] for item in exits)
            mapping = {node["id"]: f"{node_id}::{node['id']}" for node in body["nodes"]}
            existing = {node.get("id") for node in result["nodes"]}
            if set(mapping.values()) & existing:
                raise ProjectError("封装模块展开后节点名称冲突，请更换画布模块 ID。")
            incoming = [edge for edge in result["edges"] if edge.get("target") == node_id]
            outgoing = [edge for edge in result["edges"] if edge.get("source") == node_id]
            incoming_by_port = {edge.get("target_port"): edge for edge in incoming}
            if len(incoming_by_port) != len(incoming) or set(incoming_by_port) != input_names or any(edge.get("source_port") not in output_names for edge in outgoing):
                raise ProjectError(f"模块 {module_node.get('name', node_id)} 需要输入 {sorted(input_names)}，输出端口为 {sorted(output_names)}。")
            children = []
            for child in body["nodes"]:
                cloned = deepcopy(child)
                cloned["id"] = mapping[child["id"]]
                cloned["name"] = child.get("name", child["type"])
                if config_override is not None:
                    cloned.setdefault("parameters", {})["config"] = deepcopy(config_override)
                if params.get("workdir"):
                    # This is a binding owned by the calling project, never the registry.
                    # The engine adds run/node identities beneath this common parent.
                    cloned.setdefault("parameters", {})["workdir"] = deepcopy(params["workdir"])
                if child["type"] in {"network", "normalize"}:
                    cloned.setdefault("parameters", {})["frozen"] = not bool(params.get("trainable", False))
                if child["id"] in manifest.get("states", {}):
                    state = manifest["states"][child["id"]]
                    states[cloned["id"]] = {key: str(contained_path(directory, value)) for key, value in state.items()}
                display[cloned["id"]] = node_id
                children.append(cloned)
            remaining_edges = [edge for edge in result["edges"] if edge.get("source") != node_id and edge.get("target") != node_id]
            for index, edge in enumerate(body["edges"]):
                cloned = deepcopy(edge)
                cloned.update({"id": f"{node_id}::internal-{index}", "source": mapping[edge["source"]], "target": mapping[edge["target"]]})
                remaining_edges.append(cloned)
            for index, entry in enumerate(entries):
                original = incoming_by_port[entry["external_port"]]
                remaining_edges.append({**deepcopy(original), "id": f"{node_id}::entry-{index}", "source": original["source"], "source_port": original["source_port"],
                                        "target": mapping[entry["node_id"]], "target_port": entry["port"],
                                        "display_target_port": entry["external_port"]})
            exits_by_port = {item["external_port"]: item for item in exits}
            for index, original in enumerate(outgoing):
                exit_ = exits_by_port[original["source_port"]]
                remaining_edges.append({**deepcopy(original), "id": f"{node_id}::exit-{index}", "source": mapping[exit_["node_id"]], "source_port": exit_["port"],
                                        "target": original["target"], "target_port": original["target_port"],
                                        "display_source_port": exit_["external_port"]})
            result["nodes"] = [node for node in result["nodes"] if node.get("id") != node_id] + children
            result["edges"] = remaining_edges
        if len(result["nodes"]) > 150:
            raise ProjectError("封装展开后超过本机版本的 150 节点限制。")
        return result, states, display

    def publish(self, store: ProjectStore, project_id: str, name: str, include_weights: bool = True) -> dict:
        if not isinstance(name, str) or not name.strip() or len(name) > 100:
            raise ProjectError("请输入 1 至 100 个字符的模块名称。")
        project = store.get(project_id)
        expanded, initial_states, _ = self.expand(project["graph"])
        from .graph import execution_signature, validate_graph
        validation = validate_graph(expanded, mode="run", datasets=None, model_available=True)
        # Data addresses belong to a project, and are not required for exporting an untrained callable.
        structural_errors = [error for error in validation.get("errors", []) if error.get("field") not in {"train_dataset", "validation_dataset", "test_dataset", "run_dataset", "dataset", "datasets"}]
        if structural_errors:
            raise ProjectError("工作流尚不能封装：" + "; ".join(error["message"] for error in structural_errors[:5]))
        inputs = [node for node in expanded["nodes"] if node["type"] == "input"]
        outputs = [node for node in expanded["nodes"] if node["type"] == "output"]
        if not inputs or not outputs:
            raise ProjectError("封装项目至少需要一个输入和一个输出边界。")
        # Output adapters are computation, while output directories/formats are
        # caller-owned persistence. Preserve only the former inside a capsule.
        for output in outputs:
            parameters = output.get("parameters", {})
            if parameters.get("adapter", "identity") == "identity":
                continue
            adapter_id = output["id"] + "::adapter"
            if any(node["id"] == adapter_id for node in expanded["nodes"]):
                raise ProjectError("输出适配节点 ID 与已有节点冲突，请更换输出节点 ID。")
            adapter = {"id": adapter_id, "type": "adapt", "name": output.get("name", output["id"]) + "适配",
                       "parameters": {key: deepcopy(parameters[key]) for key in ("task", "adapter", "threshold") if key in parameters}}
            expanded["nodes"].append(adapter)
            for edge in expanded["edges"]:
                if edge["target"] == output["id"]:
                    edge["target"] = adapter_id
            expanded["edges"].append({"id": adapter_id + "::output", "source": adapter_id, "source_port": "out", "target": output["id"], "target_port": "in"})
        internal = [node for node in expanded["nodes"] if node["type"] not in {"input", "output"}]
        if not internal:
            raise ProjectError("请至少放入一个运算模块再封装。")
        mapping = {node["id"]: f"node-{index}" for index, node in enumerate(internal)}
        input_boundaries = [(node, port) for node in inputs for port in _node_ports(node, "outputs")
                            if any(edge["source"] == node["id"] and edge["source_port"] == port["name"] for edge in expanded["edges"])]
        entries, exits = [], []
        for index, (node, port) in enumerate(input_boundaries):
            external = "in" if len(input_boundaries) == 1 else f"in_{index+1}"
            for edge in expanded["edges"]:
                if edge["source"] == node["id"] and edge["source_port"] == port["name"]:
                    if edge["target"] not in mapping:
                        raise ProjectError("封装输入必须先经过内部算法，再连接项目输出。")
                    entries.append({"external_port": external, "label": f"{node.get('name', node['id'])} / {port['name']}",
                                    "node_id": mapping[edge["target"]], "port": edge["target_port"]})
        for index, node in enumerate(outputs):
            exiting = [edge for edge in expanded["edges"] if edge["target"] == node["id"]]
            if len(exiting) != 1 or exiting[0]["source"] not in mapping:
                raise ProjectError("封装输出边界必须由一个内部算法输出端口连接。")
            exits.append({"external_port": "out" if len(outputs) == 1 else f"out_{index+1}",
                          "label": node.get("name", node["id"]), "node_id": mapping[exiting[0]["source"]], "port": exiting[0]["source_port"]})
        if not entries:
            raise ProjectError("封装项目没有实际连接的输入边界。")
        body_nodes = []
        for original in internal:
            node = deepcopy(original)
            node["id"] = mapping[original["id"]]
            for key in PROJECT_BINDINGS | {"frozen"}:
                node.setdefault("parameters", {}).pop(key, None)
            body_nodes.append(node)
        body_edges = []
        for edge in expanded["edges"]:
            if edge["source"] in mapping and edge["target"] in mapping:
                semantic_edge = {key: deepcopy(value) for key, value in edge.items() if not key.startswith("display_")}
                body_edges.append({**semantic_edge, "id": f"edge-{len(body_edges)}", "source": mapping[edge["source"]], "target": mapping[edge["target"]]})
        module_id = uuid.uuid4().hex
        directory = self.root / module_id
        directory.mkdir()
        states = {}
        try:
            available_states = dict(initial_states)
            if include_weights and project.get("active_model_run_id"):
                model_dir = contained_path(store.directory(project_id), f"runs/{identifier(project['active_model_run_id'])}/model")
                index = read_json(model_dir / "index.json")
                if index.get("graph_signature") != execution_signature(expanded):
                    raise ProjectError("工作流已改变，当前保存的权重不匹配；请重新训练或选择不包含权重。")
                available_states.update({node_id: {key: str(contained_path(model_dir, value)) for key, value in state.items()} for node_id, state in index.get("states", {}).items()})
            if include_weights:
                for old_id, new_id in mapping.items():
                    state = available_states.get(old_id)
                    if state is None:
                        continue
                    states[new_id] = {}
                    for key, suffix in [("weights", ".npz"), ("metadata", ".json")]:
                        destination = contained_path(directory, f"state/{new_id}{suffix}")
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(Path(state[key]), destination)
                        states[new_id][key] = destination.relative_to(directory).as_posix()
            required = {node["id"] for node in body_nodes if node["type"] == "network" or (node["type"] == "normalize" and node.get("parameters", {}).get("method") == "standard")}
            ready = required <= set(states)
            if include_weights and required and not ready:
                raise ProjectError("部分节点没有已保存状态。请先训练并保存，或取消“包含权重”导出结构模块。")
            manifest = {"format_version": "0.2", "id": module_id, "name": name.strip(), "created_at": utc_now(),
                        "description": "由项目显式封装的可调用模块；不携带项目数据路径。",
                        "body": {"nodes": body_nodes, "edges": body_edges, "entries": entries, "exits": exits},
                        "states": states, "ready_for_run": ready, "code_kind": "project", "code_trusted": True}
            self._validate_manifest(manifest, directory)
            atomic_json(directory / "manifest.json", manifest)
            return self.public(manifest)
        except Exception:
            shutil.rmtree(directory, ignore_errors=True)
            raise

    def export(self, module_id: str) -> bytes:
        self.get(module_id)
        return zip_directory(self.directory(module_id))

    @staticmethod
    def _project_graphs(project: dict, directory: Path) -> list[tuple[Path | None, dict]]:
        result = [(None, project["graph"])]
        for path in sorted(directory.glob("runs/*/run.json")):
            if path.is_symlink() or not path.resolve().is_relative_to(directory.resolve()):
                raise ProjectError("项目运行快照不允许指向项目外部。")
            run = read_json(path)
            if isinstance(run, dict) and isinstance(run.get("graph"), dict):
                result.append((path, run["graph"]))
        return result

    @staticmethod
    def _module_references(graphs: list[tuple[Path | None, dict]]) -> set[str]:
        references = set()
        for _, graph in graphs:
            if not isinstance(graph.get("nodes"), list):
                raise ProjectError("项目运行快照的工作流无效。")
            for node in graph["nodes"]:
                if not isinstance(node, dict):
                    raise ProjectError("工作流节点必须是对象。")
                if node.get("type") == "module":
                    params = node.get("parameters", {})
                    references.add(identifier(params.get("module_id") if isinstance(params, dict) else None))
        return references

    def export_project(self, store: ProjectStore, project_id: str) -> bytes:
        """A project backup carries every capsule referenced by its graph or history."""
        with store.lock:
            project = store.get(project_id)
            directory = store.directory(project_id)
            references = self._module_references(self._project_graphs(project, directory))
            payload = store.export(project_id, exclude_parts={"dependencies"})
            stream = io.BytesIO(payload)
            with zipfile.ZipFile(stream, "a", compression=zipfile.ZIP_DEFLATED) as archive:
                total = sum(item.file_size for item in archive.infolist())
                index = {"format_version": "0.2", "modules": {}}
                for module_id in sorted(references):
                    capsule = self.export(module_id)
                    total += len(capsule)
                    if total > MAX_IMPORT_BYTES:
                        raise ProjectError("项目及模块依赖超过 512 MiB，无法导出为一个备份。")
                    relative = f"dependencies/{module_id}.nfmodule"
                    archive.writestr(relative, capsule)
                    index["modules"][module_id] = relative
                archive.writestr("dependencies/index.json", json.dumps(index, ensure_ascii=False))
            return stream.getvalue()

    def import_project(self, store: ProjectStore, data: bytes) -> dict:
        """Restore dependencies under new IDs without changing expanded node identities."""
        project = store.import_archive(data)
        directory = store.directory(project["id"])
        created = []
        try:
            graphs = self._project_graphs(project, directory)
            references = self._module_references(graphs)
            index_path = directory / "dependencies" / "index.json"
            mapping = {}
            if index_path.is_file():
                index = read_json(index_path)
                if not isinstance(index, dict) or index.get("format_version") != "0.2" or not isinstance(index.get("modules"), dict):
                    raise ProjectError("项目模块依赖索引无效。")
                if set(index["modules"]) != references:
                    raise ProjectError("项目备份缺少引用的模块依赖，或依赖索引与工作流不一致。")
                expanded_bytes = 0
                for old_id in sorted(references):
                    relative = relative_path(index["modules"][old_id])
                    if not relative.startswith("dependencies/") or not relative.endswith(".nfmodule"):
                        raise ProjectError("模块依赖必须位于备份的 dependencies 目录。")
                    package = contained_path(directory, relative).read_bytes()
                    with checked_archive(package) as archive:
                        expanded_bytes += sum(item.file_size for item in archive.infolist())
                        if expanded_bytes > MAX_IMPORT_BYTES:
                            raise ProjectError("模块依赖解压总大小超过 512 MiB。")
                        try:
                            manifest = json.loads(archive.read("manifest.json"))
                        except (KeyError, ValueError) as exc:
                            raise ProjectError("依赖模块缺少有效清单。") from exc
                        if not isinstance(manifest, dict) or manifest.get("id") != old_id:
                            raise ProjectError("依赖模块身份与项目索引不一致。")
                    imported = self.import_archive(package)
                    created.append(imported["module_id"])
                    mapping[old_id] = imported["module_id"]
            else:
                # Earlier backups did not bundle a registry. They can only reuse dependencies
                # already explicitly installed in this local app, never invent missing modules.
                for module_id in references:
                    self.get(module_id)
                    mapping[module_id] = module_id
            for path, graph in graphs:
                for node in graph["nodes"]:
                    if node.get("type") == "module":
                        params = node["parameters"]
                        params["module_id"] = mapping[params["module_id"]]
                if path is None:
                    project["graph"] = graph
                else:
                    run = read_json(path)
                    run["graph"] = graph
                    atomic_json(path, run)
            # module_id is a catalog reference; expanded IDs derive from canvas/body IDs and
            # are unchanged. Existing model graph signatures therefore remain compatible.
            project["imported_module_ids"] = mapping
            atomic_json(directory / "project.json", project)
            shutil.rmtree(directory / "dependencies", ignore_errors=True)
            return project
        except Exception:
            shutil.rmtree(directory, ignore_errors=True)
            for module_id in created:
                shutil.rmtree(self.root / module_id, ignore_errors=True)
            raise

    def import_archive(self, data: bytes) -> dict:
        archive = checked_archive(data)
        directory = self.root / uuid.uuid4().hex
        directory.mkdir()
        try:
            if "manifest.json" not in archive.namelist():
                raise ProjectError("压缩包缺少 manifest.json；请选择 .nfmodule 模块。")
            if any(not entry.is_dir() and Path(entry.filename).suffix not in {".json", ".npz"} for entry in archive.infolist()):
                raise ProjectError("模块包只接受 JSON 和数值 NPZ 文件。")
            extract_checked(archive, directory)
            manifest = read_json(directory / "manifest.json")
            self._validate_manifest(manifest, directory)
            # Archive data cannot grant executable-code trust on this machine.
            if _code_nodes(manifest):
                manifest["code_trusted"] = False
            import numpy as np
            from .data import validate_npz_file
            for state in manifest.get("states", {}).values():
                metadata = read_json(contained_path(directory, state["metadata"]))
                if not isinstance(metadata, dict):
                    raise ProjectError("模块状态元数据必须是对象。")
                weights = contained_path(directory, state["weights"])
                validate_npz_file(weights)
                with np.load(weights, allow_pickle=False) as arrays:
                    for key in arrays.files:
                        value = arrays[key]
                        if value.dtype.hasobject or value.dtype.kind not in "biufc" or not np.isfinite(value).all():
                            raise ProjectError("模块权重必须是有限数值数组。")
            manifest.update({"id": directory.name, "created_at": utc_now()})
            atomic_json(directory / "manifest.json", manifest)
            return self.public(manifest)
        except Exception:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        finally:
            archive.close()
