"""Validate graph contracts and compile actual node-by-node batch execution."""
from __future__ import annotations

from collections import deque
from copy import deepcopy
import hashlib
import json
import math
from pathlib import PurePosixPath, PureWindowsPath
from pprint import pformat

from .catalog import node_parameters, node_spec, node_ports, input_sources


def _path_ok(value):
    return isinstance(value, str) and bool(value) and not PurePosixPath(value).is_absolute() and not PureWindowsPath(value).drive and ".." not in PurePosixPath(value.replace("\\", "/")).parts


def validate_graph(graph, mode="train", datasets=None, model_available=False):
    errors, warnings, order = [], [], []
    def fail(node_id, field, message):
        errors.append({"node_id": node_id, "field": field, "message": message})
    if not isinstance(graph, dict):
        return {"valid": False, "errors": [{"node_id": None, "field": "graph", "message": "工作流必须是对象。"}], "warnings": [], "order": []}
    if graph.get("format_version") != "0.2":
        fail(None, "format_version", "本版本需要 format_version=0.2 的工作流。")
    nodes, edges = graph.get("nodes"), graph.get("edges")
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= 100:
        fail(None, "nodes", "画布需要 1 到 100 个模块。")
        nodes = []
    if not isinstance(edges, list) or len(edges) > 300:
        fail(None, "edges", "连线必须是数组，最多 300 条。")
        edges = []
    by_id = {}
    for node in nodes:
        if not isinstance(node, dict):
            fail(None, "nodes", "模块定义必须是对象。")
            continue
        nid, typ = node.get("id"), node.get("type")
        if not isinstance(nid, str) or not nid or len(nid) > 256 or nid in by_id:
            fail(None, "id", "模块编号必须唯一，长度 1 到 256 字符。")
            continue
        if not isinstance(typ, str) or node_spec(typ) is None:
            fail(nid, "type", f"未知模块类型：{typ}")
            continue
        by_id[nid] = node
        raw = node.get("parameters", {})
        if not isinstance(raw, dict):
            fail(nid, "parameters", "模块参数必须是对象。")
            continue
        p = node_parameters(node)
        if typ == "input" and p.get("sample_mode") not in ("auto", "scalar", "vector", "image"):
            fail(nid, "sample_mode", "输入模式需要选择自动、单值、多特征向量或图片张量。")
        if "workdir" in p and p["workdir"] and not (_path_ok(p["workdir"]) or isinstance(p["workdir"], str) and PurePosixPath(p["workdir"]).is_absolute()):
            fail(nid, "workdir", "请选择有效的项目相对目录或完整目录。")
        if typ == "input":
            if p.get("input_mode") not in ("single", "multiple", "combined"):
                fail(nid, "input_mode", "输入模式需要 single、multiple 或 combined。")
            if p.get("alignment") not in ("sample_id", "position"):
                fail(nid, "alignment", "组合规则需要 sample_id 或 position。")
            bindings = input_sources(node)
            names = [item.get("port") for item in bindings]
            if p.get("input_mode") != "single" and (not 2 <= len(names) <= 16 or any(not isinstance(name, str) or not name.isidentifier() for name in names) or len(set(names)) != len(names)):
                fail(nid, "sources", "多路/组合输入需要 2 至 16 个名称唯一的来源端口。")
            for source in bindings:
                if source.get("sample_mode") not in ("auto", "scalar", "vector", "image"):
                    fail(nid, "sample_mode", "每路来源需要有效的样本布局。")
        if typ == "combine":
            ports = p.get("ports")
            if not isinstance(ports, list) or not 2 <= len(ports) <= 16 or any(not isinstance(x, str) or not x.isidentifier() for x in ports) or len(set(ports)) != len(ports):
                fail(nid, "ports", "组合模块需要 2 至 16 个唯一输入端口。")
            if p.get("operation") not in ("concat", "add", "multiply"):
                fail(nid, "operation", "组合方式需要 concat、add 或 multiply。")
        if typ == "custom_algorithm":
            from .custom_modules import validate_source
            try:
                validate_source(p.get("source", ""), "algorithm")
            except (ValueError, TypeError) as exc:
                fail(nid, "source", str(exc))
        if typ in ("network", "normalize") and "frozen" in p and not isinstance(p["frozen"], bool):
            fail(nid, "frozen", "冻结选项必须是 true 或 false。")
        if typ == "module" and not isinstance(p.get("trainable"), bool):
            fail(nid, "trainable", "可训练选项必须是 true 或 false。")
        if typ == "normalize":
            if p.get("method") not in ("divide", "standard"):
                fail(nid, "method", "归一化方式只能是 divide 或 standard。")
            d = p.get("divisor")
            if p.get("method") == "divide" and (isinstance(d, bool) or not isinstance(d, (int, float)) or not math.isfinite(d) or d == 0):
                fail(nid, "divisor", "归一化除数必须是非零有限数值。")
        if typ == "network":
            if p.get("task") not in ("classification", "regression"):
                fail(nid, "task", "网络任务只能选择 classification 或 regression。")
            architecture = p.get("architecture")
            if p.get("implementation") == "python":
                architecture = None
            elif not isinstance(architecture, list) or not 1 <= len(architecture) <= 32:
                fail(nid, "architecture", "网络需要 1 到 32 层。")
            elif architecture is not None and any(not isinstance(layer, dict) or layer.get("type") not in ("flatten", "linear", "relu", "tanh", "sigmoid", "dropout", "conv2d", "maxpool2d", "adaptive_avg_pool2d") for layer in architecture):
                fail(nid, "architecture", "网络层类型不受支持，请检查层结构。")
        if typ == "route":
            from .classification import route_label_key
            if "class_source" in p and p["class_source"] not in ("auto", "manual"):
                fail(nid, "class_source", "类别来源需要选择自动解析或手动配置。")
            if p.get("mode") not in ("binary", "per_class"):
                fail(nid, "mode", "类别分流方式需要 binary 或 per_class。")
            if p.get("label_matching") not in ("exact", "digit_string"):
                fail(nid, "label_matching", "请选择精确类别匹配，或单个数字字符兼容匹配。")
            classes = p.get("classes")
            if (not isinstance(classes, list) or not 1 <= len(classes) <= 64
                    or any(isinstance(x, bool) or not isinstance(x, (str, int, float)) or isinstance(x, float) and not math.isfinite(x) for x in classes)):
                fail(nid, "classes", "分流需要 1 至 64 个有限数字或字符串类别。")
            elif len(set(classes)) != len(classes):
                fail(nid, "classes", "每个分流类别必须唯一。")
            elif len({route_label_key(value, p.get("label_matching")) for value in classes}) != len(classes):
                fail(nid, "classes", "数字字符兼容会使这些类别指向同一个数字，请移除重复含义的端口或使用精确匹配。")
        if typ == "output":
            if p.get("task") not in ("classification", "regression", "values"):
                fail(nid, "task", "输出任务需要分类、回归或原始数值。")
            if p.get("format") not in ("jsonl", "csv"):
                fail(nid, "format", "输出格式只能选择 jsonl 或 csv。")
            if not (_path_ok(p.get("output_dir")) or isinstance(p.get("output_dir"), str) and PurePosixPath(p["output_dir"]).is_absolute()):
                fail(nid, "output_dir", "请选择有效项目相对路径或完整外部目录；外部目录使用项目专属子目录。")
            if p.get("adapter") not in ("identity", "argmax", "softmax", "threshold"):
                fail(nid, "adapter", "输出适配需要 identity、argmax、softmax 或 threshold。")
            if not isinstance(p.get("threshold"), (int, float)) or not math.isfinite(p["threshold"]):
                fail(nid, "threshold", "阈值必须是有限数值。")
        if typ == "adapt":
            if p.get("adapter") not in ("identity", "argmax", "softmax", "threshold"):
                fail(nid, "adapter", "请选择有效输出适配方式。")
            if p.get("task") not in ("values", "classification", "regression"):
                fail(nid, "task", "请选择有效输出任务。")
        if typ == "module" and (not isinstance(p.get("module_id"), str) or not p["module_id"]):
            fail(nid, "module_id", "请选择一个已经导入或封装的模块。")
    sources = [n for n in by_id.values() if n["type"] == "input"]
    if not sources:
        fail(None, "input", "画布需要至少一个数据入口。")
    if not any(n["type"] == "output" for n in by_id.values()):
        fail(None, "output", "请添加至少一个结果出口。")
    if mode not in ("train", "run"):
        fail(None, "mode", "请选择训练或运行模式。")
    occupied, edge_ids = set(), set()
    incoming = {x: [] for x in by_id}
    outgoing = {x: [] for x in by_id}
    indegree = dict.fromkeys(by_id, 0)
    for edge in edges:
        if not isinstance(edge, dict):
            fail(None, "edges", "连线必须是对象。")
            continue
        sid, tid = edge.get("source"), edge.get("target")
        if not isinstance(sid, str) or not isinstance(tid, str) or sid not in by_id or tid not in by_id:
            fail(tid if isinstance(tid, str) else None, "edges", "连线引用了不存在的模块。")
            continue
        eid = edge.get("id")
        if not isinstance(eid, str) or not eid or eid in edge_ids:
            fail(tid, "edges", "连线编号需要唯一的非空字符串。")
        edge_ids.add(str(eid))
        sp, tp = edge.get("source_port"), edge.get("target_port")
        if sp not in [p["name"] for p in node_ports(by_id[sid], "outputs")] or tp not in [p["name"] for p in node_ports(by_id[tid], "inputs")]:
            fail(tid, "ports", "连线端口不存在，请重新连接。")
            continue
        if (tid, tp) in occupied:
            fail(tid, "ports", "一个输入端口只能连接一条入边。")
        occupied.add((tid, tp))
        incoming[tid].append(sid)
        outgoing[sid].append(tid)
        indegree[tid] += 1
    for nid, node in by_id.items():
        for port in node_ports(node, "inputs"):
            if (nid, port["name"]) not in occupied:
                fail(nid, "ports", f"请连接输入端口 {port['name']}。")
        if node["type"] == "route" and isinstance(node.get("parameters", {}), dict) and node_parameters(node).get("mode") == "per_class":
            for port in node_ports(node, "outputs"):
                if not any(isinstance(edge, dict) and edge.get("source") == nid and edge.get("source_port") == port["name"] for edge in edges):
                    fail(nid, "ports", f"请连接分类输出端口 {port['name']}，避免该类别样本没有去向。")
    ready = deque(x for x in by_id if indegree[x] == 0)
    while ready:
        nid = ready.popleft()
        order.append(nid)
        for target in outgoing[nid]:
            indegree[target] -= 1
            if indegree[target] == 0:
                ready.append(target)
    if len(order) != len(by_id):
        fail(None, "edges", "画布存在环路；训练循环由训练器内部执行。")
    ancestry = {}
    prediction_tasks = {}
    for nid in order:
        ancestry[nid] = set(incoming[nid])
        for parent in incoming[nid]:
            ancestry[nid].update(ancestry.get(parent, set()))
        node = by_id[nid]
        has_network = any(by_id[x]["type"] in {"network", "module", "adapt"} for x in ancestry[nid])
        raw = node.get("parameters", {})
        params = node_parameters(node) if isinstance(raw, dict) else {}
        prediction_tasks[nid] = params.get("task") if node["type"] in {"network", "adapt"} else ("module" if node["type"] == "module" else next((prediction_tasks.get(x) for x in incoming[nid]), None))
        if node["type"] == "route" and not has_network:
            fail(nid, "ports", "类别分流必须接在产生预测的模块之后。")
        if node["type"] == "route" and prediction_tasks[nid] == "regression":
            fail(nid, "ports", "类别分流需要分类预测，不能直接连接回归输出。")
        if node["type"] == "output" and params.get("task") in ("classification", "regression") and prediction_tasks[nid] not in (params["task"], "module") and params.get("adapter", "identity") == "identity":
            fail(nid, "task", "结果出口的任务与上游预测不一致；没有预测时请选择原始数值。")
        if node["type"] == "normalize" and isinstance(node.get("parameters", {}), dict) and node_parameters(node).get("method") == "standard" and has_network:
            fail(nid, "method", "当前版本的拟合标准化需放在网络之前，以保证只拟合训练特征。")
    if datasets is not None and sources:
        available = {x["id"]: x for x in datasets} if isinstance(datasets, list) else datasets
        for source in sources:
            if not isinstance(source.get("parameters", {}), dict):
                continue
            for p in input_sources(source):
                required = ["train_dataset"] if mode == "train" else ["run_dataset"]
                optional = ["validation_dataset", "test_dataset"] if mode == "train" else []
                for field in required + optional:
                    binding = p.get(field)
                    if not binding and field in required:
                        fail(source["id"], field, f"{p['port']}：" + {"train_dataset": "训练数据地址未选择。", "run_dataset": "运行数据地址未选择。"}[field])
                    elif binding and (not isinstance(binding, str) or binding not in available):
                        fail(source["id"], field, "所选数据不存在于当前项目，请重新导入或选择。")
                if mode == "train" and p.get("train_dataset") and p.get("train_dataset") in (p.get("validation_dataset"), p.get("test_dataset")):
                    fail(source["id"], "validation_dataset", "训练数据和验证/测试数据不能绑定同一个数据集。")
        if mode == "run" and any(n["type"] == "network" for n in by_id.values()) and not model_available:
            fail(None, "model", "没有可用的已保存模型。请先训练并保存，或使用已导入的可运行模块。")
    if mode == "train" and not any(n["type"] in {"network", "module"} for n in by_id.values()):
        fail(None, "network", "训练模式需要至少一个可训练网络模块。")
    if len([n for n in by_id.values() if n["type"] == "network"]) > 1:
        warnings.append("多个网络节点各自优化自己的损失；节点之间不会组成跨网络的联合反向传播。")
    try:
        json.dumps(graph, allow_nan=False)
    except (ValueError, TypeError, OverflowError):
        fail(None, "graph", "工作流只能包含有限、可序列化的 JSON 数据。")
    return {"valid": not errors, "errors": errors, "warnings": warnings, "order": order}


def compile_graph(graph):
    check = validate_graph(graph, mode="run", datasets=None, model_available=True)
    if not check["valid"]:
        raise ValueError("；".join(e["message"] for e in check["errors"]))
    snapshot = json.loads(json.dumps(graph, allow_nan=False))
    by_id = {n["id"]: n for n in snapshot["nodes"]}
    if any(n["type"] == "module" for n in by_id.values()):
        raise ValueError("封装模块需要由注册库展开后再编译。")
    variables = {nid: f"node_{i}" for i, nid in enumerate(check["order"])}
    lines = ['"""Generated node-specific batch plan for Neural Flow Studio 0.2."""', "GRAPH = " + pformat(snapshot, width=100, sort_dicts=False), "", "def execute_batch(ctx, batch):"]
    for nid in check["order"]:
        node = by_id[nid]
        edges = [e for e in snapshot["edges"] if e["target"] == nid]
        ports = ", ".join(f"{e['target_port']!r}: {variables[e['source']]}[{e['source_port']!r}]" for e in edges)
        lines.append(f"    {variables[nid]} = ctx.invoke({nid!r}, {node['type']!r}, {node_parameters(node)!r}, {{{ports}}}, batch)")
    lines += ["    return ctx.batch_outputs", ""]
    return "\n".join(lines)


def execution_signature(graph):
    """Only model-affecting nodes/topology; bindings, names, layout and result folders do not affect reuse."""
    nodes = {n["id"]: n for n in graph["nodes"]}
    needed = {nid for nid, n in nodes.items() if n["type"] in {"network", "normalize"}}
    changed = True
    while changed:
        changed = False
        for e in graph["edges"]:
            if e["target"] in needed and e["source"] not in needed:
                needed.add(e["source"])
                changed = True
    semantic = []
    for nid in sorted(needed):
        node = nodes[nid]
        if node["type"] == "input":
            p = node_parameters(node)
            sample_mode = p["sample_mode"]
            # Keep existing auto-mode model signatures compatible. Explicit
            # non-auto shape rules still change the computational signature.
            params = {} if sample_mode == "auto" else {"sample_mode": sample_mode}
            if p.get("input_mode", "single") != "single":
                params.update(input_mode=p["input_mode"], alignment=p.get("alignment", "sample_id"), sources=[{"port": x["port"], "sample_mode": x["sample_mode"]} for x in input_sources(node)])
        else:
            params = node_parameters(node)
        # Category discovery is editor preparation. The resolved classes retain
        # execution meaning; adding its UI policy must not invalidate old models.
        params = {k: v for k, v in params.items() if k not in {"workdir", "frozen", "output_dir", "class_source"}}
        semantic.append({"id": nid, "type": node["type"], "parameters": params})
    edges = sorted((e["source"], e["source_port"], e["target"], e["target_port"]) for e in graph["edges"] if e["source"] in needed and e["target"] in needed)
    payload = json.dumps({"nodes": semantic, "edges": edges}, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()

