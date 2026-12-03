"""Uniform callable module declarations (no ML imports needed for the UI catalog)."""
from copy import deepcopy

MLP = [{"type": "flatten"}, {"type": "linear", "out_features": 64}, {"type": "relu"}, {"type": "linear", "out_features": "auto"}]
CNN = [{"type": "conv2d", "out_channels": 8, "kernel_size": 3, "padding": 1}, {"type": "relu"}, {"type": "maxpool2d", "kernel_size": 2}, {"type": "flatten"}, {"type": "linear", "out_features": 32}, {"type": "relu"}, {"type": "linear", "out_features": "auto"}]

_CATALOG = [
    {"type": "input", "name": "数据入口", "description": "选择本项目的数据，并将每个样本作为单值、多特征向量或图片张量输入。", "inputs": [], "outputs": [{"name": "out", "kind": "batch"}], "defaults": {"train_dataset": None, "validation_dataset": None, "test_dataset": None, "run_dataset": None, "sample_mode": "auto", "input_mode": "single", "alignment": "sample_id", "sources": []}, "icon": "input"},
    {"type": "combine", "name": "组合输入", "description": "按样本身份组合独立来源，保留每路字段及来源；拼接或逐元素计算。", "inputs": [{"name": "left", "kind": "batch"}, {"name": "right", "kind": "batch"}], "outputs": [{"name": "out", "kind": "batch"}], "defaults": {"ports": ["left", "right"], "operation": "concat"}, "icon": "combine"},
    {"type": "custom_algorithm", "name": "自定义算法", "description": "执行用户明确信任的自定义数值算法。", "inputs": [{"name": "in", "kind": "batch"}], "outputs": [{"name": "out", "kind": "batch"}], "defaults": {"input_ports": ["in"], "output_ports": ["out"], "config": {}}, "icon": "code"},
    {"type": "normalize", "name": "数值归一化", "description": "除以常数，或只用训练集拟合标准化状态。", "inputs": [{"name": "in", "kind": "batch"}], "outputs": [{"name": "out", "kind": "batch"}], "defaults": {"method": "divide", "divisor": 16}, "icon": "normalize"},
    {"type": "flatten", "name": "展平样本", "description": "把单个样本的多维数组变为向量，样本数量不变。", "inputs": [{"name": "in", "kind": "batch"}], "outputs": [{"name": "out", "kind": "batch"}], "defaults": {}, "icon": "flatten"},
    {"type": "network", "name": "神经网络", "description": "可编辑层结构的真实 PyTorch 网络，支持分类与回归。", "inputs": [{"name": "in", "kind": "batch"}], "outputs": [{"name": "out", "kind": "batch"}], "defaults": {"architecture": MLP, "task": "classification", "frozen": False}, "icon": "network", "presets": [{"name": "全连接网络", "parameters": {"architecture": MLP, "task": "classification"}}, {"name": "卷积网络", "parameters": {"architecture": CNN, "task": "classification"}}]},
    {"type": "route", "name": "类别分流", "description": "按真实预测类别分流，可选择二分或每类一个独立出口。", "inputs": [{"name": "in", "kind": "batch"}], "outputs": [{"name": "match", "kind": "batch"}, {"name": "other", "kind": "batch"}], "defaults": {"classes": [0], "mode": "binary", "label_matching": "exact"}, "icon": "route"},
    {"type": "adapt", "name": "输出适配", "description": "显式转换数值、概率、类别或阈值结果，保留样本关联。", "inputs": [{"name": "in", "kind": "batch"}], "outputs": [{"name": "out", "kind": "batch"}], "defaults": {"task": "values", "adapter": "identity", "threshold": 0.5}, "icon": "adapt"},
    {"type": "output", "name": "结果出口", "description": "显示类别或数值，并写到本项目的输出目录。", "inputs": [{"name": "in", "kind": "batch"}], "outputs": [], "defaults": {"task": "classification", "output_dir": "outputs", "format": "jsonl", "adapter": "identity", "threshold": 0.5}, "icon": "output"},
    {"type": "module", "name": "已封装模块", "description": "按名称使用已导入或封装的可调用模块。", "inputs": [{"name": "in", "kind": "batch"}], "outputs": [{"name": "out", "kind": "batch"}], "defaults": {"module_id": "", "trainable": False}, "icon": "capsule"},
]


def builtin_catalog():
    catalog = deepcopy(_CATALOG)
    for module in catalog:
        if module["type"] == "route":
            # New canvas nodes start unresolved and discover their real domain.
            # Runtime defaults above remain binary for legacy nodes whose saved
            # parameters predate mode/class_source (and their model signatures).
            module["defaults"].update(mode="per_class", class_source="auto", classes=[])
    return catalog


def node_spec(node_type):
    return next((deepcopy(x) for x in _CATALOG if x["type"] == node_type), None)


def node_parameters(node):
    spec = node_spec(node["type"])
    result = spec["defaults"] if spec else {}
    result.update(deepcopy(node.get("parameters", {})))
    # Earlier generated digit templates predate an explicit matching policy.
    # Keep that narrow template compatible, without coercing arbitrary labels.
    if (node["type"] == "route" and "label_matching" not in node.get("parameters", {})
            and result.get("mode") == "per_class" and result.get("expanded_from_output")
            and result.get("classes") == list(range(10))
            and all(type(value) is int for value in result["classes"])):
        result["label_matching"] = "digit_string"
    return result



def input_sources(node):
    """Separate source/port bindings from per-sample tensor layout."""
    p = node_parameters(node)
    if p.get("input_mode", "single") == "single":
        return [{**p, "port": "out"}]
    return [{"sample_mode": p.get("sample_mode", "auto"), **source} for source in (p.get("sources") if isinstance(p.get("sources"), list) else []) if isinstance(source, dict)]


def node_ports(node, direction):
    p = node_parameters(node)
    if node["type"] == "input" and direction == "outputs" and p.get("input_mode") == "multiple":
        names = [source.get("port") for source in input_sources(node)]
    elif node["type"] == "combine" and direction == "inputs":
        names = p.get("ports", [])
    elif node["type"] == "route" and direction == "outputs" and p.get("mode") == "per_class":
        classes = p.get("classes", [])
        return [{"name": f"class_{i}", "kind": "batch", "label": str(value)} for i, value in enumerate(classes)] if isinstance(classes, list) else []
    elif node["type"] in {"custom_algorithm", "module"}:
        names = p.get("input_ports" if direction == "inputs" else "output_ports")
        if names is None:
            return node_spec(node["type"])[direction]
    else:
        return node_spec(node["type"])[direction]
    return [{"name": name, "kind": "batch"} for name in names if isinstance(name, str)] if isinstance(names, list) else []
