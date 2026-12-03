"""Explicit trusted Python module contracts, executed only by run workers.

Static validation does not execute submitted code. This is a portability and
shape contract, not a security sandbox: trusted code runs with user privileges.
"""
from __future__ import annotations

import ast
import builtins
from copy import deepcopy
import hashlib
import inspect
import json
import math
import re


MAX_SOURCE_BYTES = 256 * 1024
MAX_MODULE_PORTS = 64
PORT_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,47}$")
SUPPORTED_IMPORTS = {"numpy", "torch", "math"}


def port_names(value, *, default=None):
    """Accept catalog-style port objects or names, returning unique names."""
    value = default if value is None else value
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_MODULE_PORTS:
        raise ValueError(f"模块需要 1 到 {MAX_MODULE_PORTS} 个输入/输出端口。")
    result = []
    for item in value:
        name = item.get("name") if isinstance(item, dict) else item
        if not isinstance(name, str) or not PORT_NAME.fullmatch(name) or name in result:
            raise ValueError("端口名需要唯一，以英文字母开头，限 48 个字母、数字或下划线。")
        result.append(name)
    return result


def validate_source(source, kind):
    if kind not in {"algorithm", "model"}:
        raise ValueError("代码模块种类只能是 algorithm 或 model。")
    if not isinstance(source, str) or not source.strip() or len(source.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise ValueError("代码不能为空，且不能超过 256 KiB。")
    try:
        tree = ast.parse(source, filename="<用户模块>")
        compile(tree, "<用户模块>", "exec")
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"代码语法错误：{exc}") from exc
    entry = "transform" if kind == "algorithm" else "build_model"
    if not any(isinstance(item, ast.FunctionDef) and item.name == entry for item in tree.body):
        raise ValueError(f"请在代码顶层定义 {entry} 函数。")
    # Direct imports are limited to the dependencies shipped by the App. This
    # catches accidental undeclared dependencies, not adversarial Python code.
    for item in ast.walk(tree):
        if isinstance(item, ast.Import):
            names = [alias.name.split(".")[0] for alias in item.names]
        elif isinstance(item, ast.ImportFrom):
            if item.level:
                raise ValueError("代码模块不支持相对导入；请将所需实现写在同一份源代码中。")
            names = [(item.module or "").split(".")[0]]
        else:
            continue
        if set(names) - SUPPORTED_IMPORTS:
            raise ValueError("自包含代码模块只提供 numpy、torch 和 math；请移除未声明的外部依赖。")
    return {"entrypoint": entry, "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest()}


def validate_config(config):
    if not isinstance(config, dict):
        raise ValueError("代码模块 config 必须是 JSON 对象。")
    try:
        encoded = json.dumps(config, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("代码模块 config 必须是有限、可序列化的 JSON 数据。") from exc
    if len(encoded.encode("utf-8")) > 64 * 1024:
        raise ValueError("代码模块配置不能超过 64 KiB。")
    return deepcopy(config)


def _namespace(source, kind):
    information = validate_source(source, kind)
    import numpy as np
    import torch
    from torch import nn

    original_import = builtins.__import__

    def declared_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name.split(".")[0] not in SUPPORTED_IMPORTS:
            raise ImportError("代码模块只提供 numpy、torch 和 math。")
        return original_import(name, globals, locals, fromlist, level)

    namespace = {"__name__": "neural_studio_user_" + information["source_sha256"][:16],
                 "__builtins__": {**vars(builtins), "__import__": declared_import},
                 "np": np, "numpy": np, "torch": torch, "nn": nn, "math": math}
    exec(compile(source, "<用户模块>", "exec"), namespace, namespace)
    return namespace, information


class PythonAlgorithm:
    def __init__(self, source, config=None, input_ports=None, output_ports=None):
        self.config = validate_config(config or {})
        self.input_ports = port_names(input_ports, default=["in"])
        self.output_ports = port_names(output_ports, default=["out"])
        namespace, self.information = _namespace(source, "algorithm")
        self.function = namespace["transform"]
        try:
            inspect.signature(self.function).bind({}, {})
        except (TypeError, ValueError) as exc:
            raise ValueError("算法入口必须接受 transform(inputs, config) 两个参数。") from exc

    def invoke(self, inputs):
        import numpy as np

        if not isinstance(inputs, dict) or set(inputs) != set(self.input_ports):
            raise ValueError(f"算法输入端口必须是 {self.input_ports}。")
        arrays = {}
        lengths = set()
        for name, value in inputs.items():
            value = np.asarray(value)
            if value.ndim < 1 or value.dtype.kind not in "biuf" or not np.isfinite(value).all():
                raise ValueError(f"算法输入 {name} 需要有批次维的有限实数数组。")
            lengths.add(len(value))
            # A user's in-place operation must not mutate another branch's input.
            arrays[name] = value.copy()
        if len(lengths) != 1:
            raise ValueError("算法各输入端口的样本数量必须相同；请先配对或组合输入。")
        count = next(iter(lengths))
        try:
            output = self.function(arrays, deepcopy(self.config))
        except Exception as exc:
            raise ValueError(f"自定义算法执行失败：{type(exc).__name__}: {exc}") from exc
        if not isinstance(output, dict) or set(output) != set(self.output_ports):
            raise ValueError(f"算法必须返回与声明一致的输出字典：{self.output_ports}。")
        result = {}
        for name, value in output.items():
            value = np.asarray(value)
            if value.ndim < 1 or len(value) != count:
                raise ValueError(f"算法输出 {name} 必须保持批次样本数 {count}，不能合并、复制或删除样本身份。")
            if value.dtype.kind not in "biuf" or not np.isfinite(value).all() or value.size > 16_000_000:
                raise ValueError(f"算法输出 {name} 必须是大小合理的有限实数数组。")
            value = np.asarray(value, dtype=np.float32)
            if not np.isfinite(value).all():
                raise ValueError(f"算法输出 {name} 超过 float32 的有限数值范围。")
            result[name] = value
        return result


def build_algorithm(source, config=None, input_ports=None, output_ports=None):
    return PythonAlgorithm(source, config, input_ports, output_ports)


def build_model_factory(source, config, input_shape, output_size):
    namespace, _ = _namespace(source, "model")
    function = namespace["build_model"]
    try:
        inspect.signature(function).bind(input_shape, output_size, config)
        return function(tuple(input_shape), output_size, validate_config(config or {}))
    except Exception as exc:
        raise ValueError(f"自定义模型 build_model(input_shape, output_size, config) 失败：{type(exc).__name__}: {exc}") from exc
