"""Explicit class-output graph conversion and paged, persisted classification results."""
from copy import deepcopy
import csv
import json
import math
from pathlib import Path

from .catalog import node_parameters
from .projects import ProjectError


def route_label_key(value, matching="exact"):
    """Only the explicit digit policy aliases ASCII '0'..'9' to numeric digits."""
    if matching == "digit_string" and isinstance(value, str) and len(value) == 1 and value in "0123456789":
        return int(value)
    return value


def _class_identity(value):
    """A port belongs to the JSON label, not its position in an array."""
    # JSON/JavaScript have one number type; numeric 10 and 10.0 also compare
    # equally in the executor. Strings such as "10" and "01" stay distinct.
    return ("number", value) if isinstance(value, (int, float)) else ("string", value)


def _validate_classes(classes):
    if (not isinstance(classes, list) or not 1 <= len(classes) <= 64
            or any(isinstance(c, bool) or not isinstance(c, (str, int, float)) or isinstance(c, float) and not math.isfinite(c) for c in classes)
            or len(set(classes)) != len(classes)):
        raise ProjectError("请选择 1 至 64 个唯一、有限的数字或字符串类别；自动识别不会截断类别。")
    return deepcopy(classes)


def _unique_id(graph, base):
    occupied = {item.get("id") for item in [*graph["nodes"], *graph["edges"]]}
    name, suffix = base, 1
    while name in occupied:
        name = f"{base}_{suffix}"
        suffix += 1
    return name


def _check_graph_size(graph):
    if len(graph["nodes"]) > 100 or len(graph["edges"]) > 300:
        raise ProjectError("增加分类出口后超过当前画布节点或连线数量限制。")


def _sync_route(graph, route, classes, *, source=None):
    classes = _validate_classes(classes)
    params = route.setdefault("parameters", {})
    old = params.get("classes", [])
    if not isinstance(old, list):
        old = []
    old_identities = {_class_identity(label) for label in old}
    switching_to_per_class = params.get("mode") == "per_class" and any(
        edge.get("source") == route["id"] and edge.get("source_port") in {"match", "other"} for edge in graph["edges"])
    new_indices = {_class_identity(label): index for index, label in enumerate(classes)}
    removed_targets, retained = set(), []
    for edge in graph["edges"]:
        if edge.get("source") == route["id"] and (
            params.get("mode") == "per_class" and edge.get("source_port") in {"match", "other"}
            or params.get("mode") != "per_class" and str(edge.get("source_port", "")).startswith("class_")
        ):
            removed_targets.add(edge.get("target"))
            continue
        if edge.get("source") == route["id"] and str(edge.get("source_port", "")).startswith("class_"):
            try:
                old_label = old[int(edge["source_port"][6:])]
                index = new_indices.get(_class_identity(old_label))
            except (IndexError, TypeError, ValueError):
                index = None
            if index is None:
                removed_targets.add(edge.get("target"))
                continue
            edge["source_port"] = f"class_{index}"
        retained.append(edge)
    graph["edges"] = retained
    # Only generated, now disconnected leaves are removed. User-authored nodes
    # remain visible for the user to reconnect after deliberately deleting a class.
    graph["nodes"] = [node for node in graph["nodes"] if not (
        node.get("id") in removed_targets and node.get("type") == "output"
        and (node.get("parameters", {}).get("class_output_of") == route["id"]
             or params.get("expanded_from_output") and "class_label" in node.get("parameters", {}))
        and not any(edge.get("source") == node["id"] or edge.get("target") == node["id"] for edge in retained))]
    params["classes"] = classes
    if source is not None:
        params["class_source"] = source
    if params.get("mode") != "per_class":
        return
    original = next((n for n in graph["nodes"] if n.get("id") == params.get("expanded_from_output")), None)
    defaults = deepcopy(original.get("parameters", {})) if original else {"task": "classification"}
    defaults.pop("classification_summary", None)
    defaults.pop("class_label", None)
    defaults["adapter"] = "identity"
    position = route.get("position", {})
    x, y = float(position.get("x", 780)), float(position.get("y", 350))
    for index, label in enumerate(classes):
        if any(e.get("source") == route["id"] and e.get("source_port") == f"class_{index}" for e in graph["edges"]):
            continue
        if _class_identity(label) in old_identities and not switching_to_per_class:
            # A user can disconnect/reconnect a known class. Automatic preparation
            # must not silently replace their missing edge with another output.
            continue
        base = params.get("expanded_from_output") or f"{route['id']}_output"
        node_id = _unique_id(graph, f"{base}_{index}")
        graph["nodes"].append({"id": node_id, "type": "output", "name": f"类别 {label}",
            "parameters": {**deepcopy(defaults), "class_label": label, "class_output_of": route["id"]},
            "position": {"x": x + 270 + (index // 5) * 250, "y": max(40, y - 440) + (index % 5) * 220}})
        graph["edges"].append({"id": _unique_id(graph, f"edge_{node_id}"), "source": route["id"],
                               "source_port": f"class_{index}", "target": node_id, "target_port": "in"})


def classification_outputs_graph(graph, output_node_id=None, classes=None, *, preserve_output=True, class_source=None):
    """Pure conversion with explicit classes; adapters execute once before the split."""
    result = deepcopy(graph)
    existing = next((node for node in result.get("nodes", []) if node.get("type") == "route"
        and node.get("parameters", {}).get("expanded_from_output") == output_node_id), None) if output_node_id else None
    if existing is not None:
        # An already resolved graph is idempotent even when its original summary
        # output was omitted by a template. No implicit digit domain is invented.
        _sync_route(result, existing, classes if classes is not None else existing["parameters"].get("classes"), source=class_source)
        _check_graph_size(result)
        return result
    classes = _validate_classes(classes)
    candidates = [node for node in result.get("nodes", []) if node.get("type") == "output"
                  and node_parameters(node).get("task") == "classification"
                  and (output_node_id is None or node.get("id") == output_node_id)]
    if len(candidates) != 1:
        raise ProjectError("请选择一个明确的分类结果出口，再添加逐类别出口。")
    original = candidates[0]
    output_node_id = original["id"]
    incoming = [edge for edge in result.get("edges", []) if edge.get("target") == output_node_id and edge.get("target_port") == "in"]
    if len(incoming) != 1:
        raise ProjectError("分类结果出口需要恰好一条输入连线。")
    position = original.get("position", {})
    x, y = float(position.get("x", 780)), float(position.get("y", 350))
    if preserve_output:
        x = max(float(node.get("position", {}).get("x", 0)) for node in result["nodes"]) + 260
    upstream = {"source": incoming[0]["source"], "source_port": incoming[0]["source_port"]}
    params = node_parameters(original)
    if params.get("adapter", "identity") != "identity":
        adapter_id = _unique_id(result, f"adapt_{output_node_id}")
        result["nodes"].append({"id": adapter_id, "type": "adapt", "name": "结果适配",
            "parameters": {key: deepcopy(params[key]) for key in ("task", "adapter", "threshold")},
            "position": {"x": x, "y": y}})
        result["edges"].append({"id": _unique_id(result, f"edge_{adapter_id}"), **upstream, "target": adapter_id, "target_port": "in"})
        upstream = {"source": adapter_id, "source_port": "out"}
        incoming[0].update(upstream)
        original.setdefault("parameters", {})["adapter"] = "identity"
        x += 260
    route_id = _unique_id(result, f"classify_{output_node_id}")
    route = {"id": route_id, "type": "route", "name": "逐类别分发", "parameters": {
        "mode": "per_class", "classes": [], "expanded_from_output": output_node_id,
        "class_source": class_source or "manual", "label_matching": "exact"}, "position": {"x": x, "y": y}}
    result["nodes"].append(route)
    result["edges"].append({"id": _unique_id(result, f"edge_{route_id}"), **upstream, "target": route_id, "target_port": "in"})
    _sync_route(result, route, classes)
    if preserve_output:
        original.setdefault("parameters", {})["classification_summary"] = True
        if not original.get("name", "").endswith("（汇总）"):
            original["name"] = original.get("name") or "分类结果"
            original["name"] += "（汇总）"
    else:
        result["nodes"] = [node for node in result["nodes"] if node["id"] != output_node_id]
        result["edges"] = [edge for edge in result["edges"] if edge.get("target") != output_node_id]
    _check_graph_size(result)
    return result


class ClassDomainResolver:
    """Read the executor's selected metadata/training labels without running code.

    Truth from validation/test/run inputs is never consulted. Module expansion is
    structural only; custom algorithms are never invoked by this preview.
    """
    def __init__(self, manager, project, graph, mode):
        from .projects import contained_path, identifier, read_json
        from .graph import execution_signature
        self.manager, self.project, self.mode = manager, project, mode
        self.graph, self.states, self.display = manager.registry.expand(graph)
        self.nodes = {n["id"]: n for n in self.graph["nodes"]}
        self.datasets = {item["id"]: item for item in project["datasets"]}
        self.dataset_cache = {}
        required = {n["id"] for n in self.graph["nodes"] if n["type"] == "network" or n["type"] == "normalize" and node_parameters(n).get("method") == "standard"}
        frozen = {nid for nid in required if node_parameters(self.nodes[nid]).get("frozen")}
        self.model_reason = None
        if project.get("active_model_run_id") and (mode == "run" or frozen):
            try:
                directory = contained_path(manager.store.directory(project["id"]), f"runs/{identifier(project['active_model_run_id'])}/model")
                index = read_json(directory / "index.json")
                if index.get("graph_signature") != execution_signature(self.graph):
                    raise ProjectError("保存模型与当前流程不匹配，请恢复模型对应流程或重新训练。")
                states = {}
                for nid, state in index["states"].items():
                    if not isinstance(state, dict) or set(state) != {"weights", "metadata"}:
                        raise ProjectError("保存模型的状态索引无效。")
                    states[nid] = {key: str(contained_path(directory, value)) for key, value in state.items()}
                    if any(not Path(value).is_file() for value in states[nid].values()):
                        raise ProjectError("保存模型的状态文件缺失。")
                if mode == "run":
                    if not required <= (set(states) | set(self.states)):
                        raise ProjectError("保存模型缺少当前流程所需的状态。")
                    self.states.update(states)
                else:
                    self.states.update({nid: states[nid] for nid in frozen if nid in states})
            except (ProjectError, OSError, KeyError, TypeError, ValueError) as exc:
                self.model_reason = str(exc)

    def incoming(self, nid):
        return [edge for edge in self.graph["edges"] if edge.get("target") == nid]

    def target_labels(self, nid, port, seen=None):
        from .catalog import input_sources
        from .data import load_dataset
        seen = set() if seen is None else seen
        if nid in seen or nid not in self.nodes:
            raise ProjectError("训练标签来源存在环路或缺少模块。")
        seen = seen | {nid}
        node, target = self.nodes[nid], None
        if node["type"] == "input":
            p = node_parameters(node)
            bindings = input_sources(node)
            if p.get("input_mode") != "combined":
                bindings = [item for item in bindings if item.get("port") == port]
            for binding in bindings:
                key = binding.get("train_dataset")
                if not key or key not in self.datasets:
                    raise ProjectError("请绑定此网络实际使用的训练数据后再解析类别。")
                if key not in self.dataset_cache:
                    self.dataset_cache[key] = load_dataset(self.manager.store.directory(self.project["id"]), self.datasets[key], require_labels=False)
                target = self.dataset_cache[key].y
                if target is not None:
                    return target
            return None
        # The engine's setup propagates the first labelled incoming branch in
        # graph order. Preserve that exact target contract for multi-input graphs.
        for edge in self.incoming(nid):
            target = self.target_labels(edge["source"], edge["source_port"], seen)
            if target is not None:
                return target
        return None

    def domain(self, nid, port="out", seen=None):
        from .projects import read_json
        from .data import scalar
        import numpy as np
        seen = set() if seen is None else seen
        if nid in seen or nid not in self.nodes:
            raise ProjectError("类别来源存在环路或缺少模块。")
        seen = seen | {nid}
        node, p = self.nodes[nid], node_parameters(self.nodes[nid])
        if node["type"] == "network":
            if p.get("task") != "classification":
                raise ProjectError("上游网络输出为回归数值，不能自动当作分类标签。")
            if nid in self.states:
                metadata = read_json(Path(self.states[nid]["metadata"]))
                if metadata.get("task") != "classification" or metadata.get("architecture") != p.get("architecture"):
                    raise ProjectError("保存模型的类别元数据与当前网络不匹配。")
                if any(metadata.get(key) != p.get(key) for key in ("implementation", "source", "config")):
                    raise ProjectError("保存模型的自定义实现与当前网络不匹配。")
                classes, source = metadata.get("classes"), "model"
            elif self.mode == "run" or p.get("frozen"):
                raise ProjectError(self.model_reason or "此网络没有可用的已保存模型类别；运行数据标签不会用于推测模型类别。")
            else:
                target = self.target_labels(nid, "out")
                if target is None or target.ndim != 1:
                    raise ProjectError("分类训练需要来自实际训练入口的一维标签，当前无法解析类别。")
                classes, source = [scalar(value) for value in np.unique(target)], "training_data"
            return {"classes": _validate_classes(classes), "source": source, "predictor_node_id": self.display.get(nid, nid), "score_kind": "probabilities"}
        if node["type"] in {"combine", "custom_algorithm", "input"}:
            raise ProjectError("此来源没有可确认的模型类别映射；请在类别分流模块中手动配置类别。")
        if node["type"] == "adapt" and p.get("adapter") == "threshold":
            raise ProjectError("阈值适配产生数值或多标签向量，不能沿用模型类别；请明确配置单值分类逻辑。")
        edges = self.incoming(nid)
        if len(edges) != 1 or node["type"] not in {"route", "adapt", "normalize", "flatten", "output"}:
            raise ProjectError("无法确定此输出唯一的分类来源。")
        domain = self.domain(edges[0]["source"], edges[0]["source_port"], seen)
        if node["type"] == "adapt":
            if p.get("adapter") == "softmax" and domain.get("score_kind") == "class_indices":
                raise ProjectError("类别编号已经由 argmax 得到，不能再次转换为 softmax 概率。")
            if p.get("adapter") == "argmax":
                domain["score_kind"] = "class_indices"
        if node["type"] == "route":
            classes = p.get("classes", [])
            if p.get("mode") == "per_class":
                try:
                    domain["classes"] = [classes[int(port.removeprefix("class_"))]]
                except (ValueError, IndexError):
                    raise ProjectError("分类分流端口与类别配置不一致。")
            else:
                keys = [route_label_key(value, p.get("label_matching", "exact")) for value in classes]
                domain["classes"] = [value for value in domain["classes"] if (route_label_key(value, p.get("label_matching", "exact")) in keys) == (port == "match")]
                _validate_classes(domain["classes"])
        return domain

    def before(self, nid):
        edges = self.incoming(nid)
        if len(edges) != 1:
            raise ProjectError("分类模块需要恰好一条输入连线，才能确定类别来源。")
        return self.domain(edges[0]["source"], edges[0]["source_port"])

    def is_class_branch(self, nid):
        """Do not expand again after an existing per-class (even capsule) port."""
        visited = set()
        while nid in self.nodes and nid not in visited:
            visited.add(nid)
            node = self.nodes[nid]
            if node["type"] == "route" and node_parameters(node).get("mode") == "per_class":
                return True
            if node["type"] not in {"output", "adapt", "flatten", "normalize"}:
                return False
            edges = self.incoming(nid)
            if len(edges) != 1:
                return False
            nid = edges[0]["source"]
        return False


def prepare_classification_outputs(manager, project, graph, mode="train", *, synchronize=True,
                                   output_node_id=None, classes=None, route_updates=None):
    """Prepare an editable graph only. Never persist project or historical files."""
    result = deepcopy(graph)
    resolutions, warnings = [], []
    updates = {item["node_id"]: item for item in (route_updates or [])}
    if output_node_id is not None and classes is not None:
        existing = next((n for n in result.get("nodes", []) if n.get("type") == "route"
            and n.get("parameters", {}).get("expanded_from_output") == output_node_id), None)
        if existing:
            updates[existing["id"]] = {"node_id": existing["id"], "class_source": "manual", "classes": classes}
    for nid, update in updates.items():
        route = next((n for n in result.get("nodes", []) if n.get("id") == nid and n.get("type") == "route"), None)
        if route is None:
            raise ProjectError("要修改的类别分流模块不存在。")
        source = update.get("class_source", "manual")
        if source not in {"auto", "manual"}:
            raise ProjectError("类别来源需要 auto 或 manual。")
        if source == "manual":
            chosen = _validate_classes(update.get("classes", route.get("parameters", {}).get("classes")))
            if node_parameters(route).get("mode") == "per_class":
                _sync_route(result, route, chosen, source="manual")
            else:
                route.setdefault("parameters", {}).update(classes=chosen, class_source="manual")
        else:
            route.setdefault("parameters", {})["class_source"] = "auto"
    try:
        resolver = ClassDomainResolver(manager, project, result, mode)
        context_error = None
    except (ProjectError, OSError, KeyError, TypeError, ValueError) as exc:
        resolver, context_error = None, str(exc)
    # Existing routes are synchronized first, then a fresh structural view is used
    # to decide whether each output already belongs to a single class branch.
    route_ids = [n["id"] for n in result.get("nodes", []) if n.get("type") == "route" and (synchronize or n.get("id") in updates)]
    for route_id in route_ids:
        route = next(n for n in result["nodes"] if n["id"] == route_id)
        p = node_parameters(route)
        source = p.get("class_source", "auto" if p.get("expanded_from_output") else "manual")
        try:
            if source == "manual":
                domain = {"classes": _validate_classes(p.get("classes")), "source": "manual"}
            else:
                if resolver is None:
                    raise ProjectError(context_error)
                domain = resolver.before(route["id"])
            old_result = deepcopy(result)
            _sync_route(result, route, domain["classes"], source=source)
            try:
                _check_graph_size(result)
            except ProjectError:
                result = old_result
                raise
            resolutions.append({"node_id": route["id"], "status": "resolved", **domain})
        except (ProjectError, OSError, KeyError, TypeError, ValueError) as exc:
            resolutions.append({"node_id": route["id"], "status": "unresolved", "source": None, "classes": [], "reason": str(exc)})
            warnings.append(f"{route.get('name', route['id'])}：{exc}")
    try:
        resolver = ClassDomainResolver(manager, project, result, mode)
    except (ProjectError, OSError, KeyError, TypeError, ValueError) as exc:
        resolver, context_error = None, str(exc)
    outputs = [n for n in result.get("nodes", []) if n.get("type") == "output"
               and node_parameters(n).get("task") == "classification"
               and (synchronize or output_node_id is None or n.get("id") == output_node_id)]
    for output in outputs:
        nid = output["id"]
        if any(n.get("type") == "route" and n.get("parameters", {}).get("expanded_from_output") == nid for n in result["nodes"]):
            continue
        if node_parameters(output).get("classification_summary") and output_node_id != nid:
            # This summary was previously split, and its route has been deleted.
            # Preserve that edit; only an explicit output configuration restores it.
            continue
        if resolver is not None and resolver.is_class_branch(nid):
            continue
        try:
            if node_parameters(output).get("adapter") == "threshold":
                raise ProjectError("阈值适配可能产生多标签向量，不能自动按模型类别分流；请使用明确的单值分类逻辑。")
            if classes is not None and (output_node_id is None or output_node_id == nid):
                domain = {"classes": _validate_classes(classes), "source": "manual"}
            else:
                if resolver is None:
                    raise ProjectError(context_error)
                domain = resolver.before(nid)
            if node_parameters(output).get("adapter") == "softmax" and domain.get("score_kind") == "class_indices":
                raise ProjectError("类别编号已经由 argmax 得到，不能再次转换为 softmax 概率。")
            converted = classification_outputs_graph(result, nid, domain["classes"], class_source="manual" if domain["source"] == "manual" else "auto")
            result = converted
            resolutions.append({"node_id": nid, "status": "resolved", **domain})
        except (ProjectError, OSError, KeyError, TypeError, ValueError) as exc:
            resolutions.append({"node_id": nid, "status": "unresolved", "source": None, "classes": [], "reason": str(exc)})
            warnings.append(f"{output.get('name', nid)}：{exc}")
    return {"graph": result, "changed": result != graph, "preserved_output": True,
            "resolutions": resolutions, "warnings": warnings}


def empty_summary(phase, epoch):
    return {"phase": phase, "epoch": epoch, "count": 0, "labelled_count": 0,
            "correct_count": 0, "incorrect_count": 0, "unlabelled_count": 0, "unscored_count": 0, "accuracy": None}


def count_result(summary, correct, *, truth_available=False):
    summary["count"] += 1
    if correct is None:
        key = "unscored_count" if truth_available else "unlabelled_count"
        summary[key] = summary.get(key, 0) + 1
        if truth_available:
            summary["labelled_count"] += 1
    else:
        summary["labelled_count"] += 1
        summary["correct_count" if correct else "incorrect_count"] += 1
    n = summary["correct_count"] + summary["incorrect_count"]
    summary["accuracy"] = summary["correct_count"] / n if n else None


def classification_page(manager, project_id, run_id, *, node_id=None, phase=None, epoch=None,
                        incorrect_only=False, offset=0, limit=50):
    """Read actual output rows; no dependency on optional replay/trace recording."""
    meta = manager.get(project_id, run_id)
    records = [item for item in (meta.get("result") or {}).get("outputs", [])
               if item.get("task", "classification") == "classification" and (node_id is None or item["node_id"] == node_id)]
    unavailable = [item for item in (meta.get("result") or {}).get("unavailable_outputs", [])
                   if item.get("task", "classification") == "classification" and (node_id is None or item["node_id"] == node_id)]
    phases = [p for p in ("train", "validation", "test", "run") if any(r["phase"] == p for r in [*records, *unavailable])]
    phase = phase or (phases[-1] if phases else ("run" if meta.get("mode") == "run" else "train"))
    epochs = sorted({r["epoch"] for r in [*records, *unavailable] if r["phase"] == phase})
    epoch = epoch if epoch is not None else (epochs[-1] if epochs else 0)
    chosen = [r for r in records if r["phase"] == phase and r["epoch"] == epoch]
    if node_id is None:
        # A retained summary and its generated class leaves contain the same
        # samples. The default all-output view counts that flow once.
        graph_nodes = {node["id"]: node for node in meta.get("graph", {}).get("nodes", [])}
        summaries = {r["node_id"] for r in chosen if graph_nodes.get(r["node_id"], {}).get("parameters", {}).get("classification_summary")}
        def source_of(target):
            edges = [edge for edge in meta.get("graph", {}).get("edges", []) if edge.get("target") == target]
            return (edges[0]["source"], edges[0]["source_port"]) if len(edges) == 1 else None
        def redundant_leaf(record):
            route_id = graph_nodes.get(record["node_id"], {}).get("parameters", {}).get("class_output_of")
            summary_id = graph_nodes.get(route_id, {}).get("parameters", {}).get("expanded_from_output")
            leaf_source = source_of(record["node_id"])
            # Metadata survives later user rewiring. Only a still-shared input
            # proves these are duplicate observations of the same logical flow.
            return (summary_id in summaries and leaf_source is not None and leaf_source[0] == route_id
                    and leaf_source[1].startswith("class_")
                    and node_parameters(graph_nodes[record["node_id"]]).get("adapter") == "identity"
                    and node_parameters(graph_nodes[summary_id]).get("adapter") == "identity"
                    and source_of(route_id) is not None and source_of(route_id) == source_of(summary_id))
        chosen = [record for record in chosen if not redundant_leaf(record)]
    summary = empty_summary(phase, epoch)
    samples, matched = [], 0
    for record in chosen:
        path = manager.resolve_file(project_id, record["path"])
        with path.open(encoding="utf-8", newline="") as handle:
            csv_mode = path.suffix == ".csv"
            rows = csv.DictReader(handle) if csv_mode else (json.loads(line) for line in handle if line.strip())
            for raw in rows:
                row = dict(raw)
                if csv_mode:
                    for key in ("prediction", "truth", "preview", "origins", "values"):
                        value = row.get(key)
                        if value:
                            try: row[key] = json.loads(value)
                            except (ValueError, TypeError): pass
                        else: row[key] = None
                    row["correct"] = None if not row.get("correct") else row["correct"].lower() == "true"
                correct = row.get("correct")
                count_result(summary, correct, truth_available=row.get("truth") is not None)
                if incorrect_only and correct is not False:
                    continue
                if offset <= matched < offset + limit:
                    samples.append({**row, "node_id": record["node_id"], "phase": phase, "epoch": epoch})
                matched += 1
    unavailable = [r for r in unavailable if r["phase"] == phase and r["epoch"] == epoch]
    return {"summary": {**summary, "node_id": node_id}, "samples": samples,
            "matched_count": matched, "next_offset": offset + len(samples) if offset + len(samples) < matched else None,
            "available_phases": phases, "available_epochs": epochs, "status": meta["status"],
            "unavailable_outputs": unavailable,
            "availability_message": "此历史备份未包含部分外部输出，请从原项目重新导出包含结果的新备份。" if unavailable else None}
