"""Editable, validated torch.nn.Sequential networks and safe numerical state files."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import validate_npz_file


def _integer(value, label, lower=1, upper=4096):
    if isinstance(value, bool) or not isinstance(value, int) or not lower <= value <= upper:
        raise ValueError(f"{label} 必须是 {lower} 到 {upper} 的整数。")
    return value


def build_network(input_shape, architecture, output_size):
    if not isinstance(architecture, list) or not 1 <= len(architecture) <= 32:
        raise ValueError("网络需要 1 到 32 层。")
    if not input_shape or np.prod(input_shape) > 262144:
        raise ValueError("样本尺寸过大或为空。")
    current = torch.zeros((2, *input_shape), dtype=torch.float32)
    layers = []
    for index, item in enumerate(architecture):
        if not isinstance(item, dict):
            raise ValueError(f"第 {index+1} 层配置需要是对象。")
        kind = item.get("type")
        prefix = f"第 {index+1} 层 {kind}"
        try:
            if kind == "flatten":
                layer = nn.Flatten(start_dim=1)
            elif kind == "linear":
                if current.ndim != 2:
                    raise ValueError("全连接层需要一维特征向量；请先添加 flatten 层。")
                units = output_size if item.get("out_features") == "auto" else item.get("out_features", 64)
                units = _integer(units, "输出宽度")
                if current.shape[1] * units > 10_000_000:
                    raise ValueError("单层参数超过本机版本的 1000 万限制，请先降低特征尺寸。")
                layer = nn.Linear(current.shape[1], units)
            elif kind == "relu":
                layer = nn.ReLU()
            elif kind == "tanh":
                layer = nn.Tanh()
            elif kind == "sigmoid":
                layer = nn.Sigmoid()
            elif kind == "dropout":
                probability = item.get("p", 0.2)
                if isinstance(probability, bool) or not isinstance(probability, (float, int)) or not 0 <= probability < 1:
                    raise ValueError("dropout 的 p 需要满足 0 <= p < 1。")
                layer = nn.Dropout(probability)
            elif kind == "conv2d":
                if current.ndim != 4:
                    raise ValueError("卷积层需要 [通道,高,宽] 的单个样本；请使用图片数据或相应形状的数组。")
                layer = nn.Conv2d(current.shape[1], _integer(item.get("out_channels", 8), "输出通道", 1, 512),
                                  _integer(item.get("kernel_size", 3), "卷积核", 1, 15),
                                  stride=_integer(item.get("stride", 1), "步长", 1, 8),
                                  padding=_integer(item.get("padding", 0), "补零", 0, 15))
            elif kind == "maxpool2d":
                if current.ndim != 4:
                    raise ValueError("池化层需要 [通道,高,宽] 的单个样本。")
                kernel = _integer(item.get("kernel_size", 2), "池化大小", 1, 16)
                layer = nn.MaxPool2d(kernel, stride=_integer(item.get("stride", kernel), "步长", 1, 16))
            elif kind == "adaptive_avg_pool2d":
                if current.ndim != 4:
                    raise ValueError("自适应池化需要图片张量。")
                size = item.get("output_size", [1, 1])
                if isinstance(size, int):
                    size = [size, size]
                if not isinstance(size, list) or len(size) != 2:
                    raise ValueError("output_size 需要 [高,宽]。")
                layer = nn.AdaptiveAvgPool2d(tuple(_integer(x, "输出尺寸", 1, 128) for x in size))
            else:
                raise ValueError(f"不支持的层类型 {kind!r}。")
            layer.eval()
            with torch.no_grad():
                current = layer(current)
            if current.numel() > 4_000_000:
                raise ValueError("中间激活过大，请减少层宽度或图片尺寸。")
        except Exception as exc:
            raise ValueError(f"{prefix}：{exc}") from exc
        layers.append(layer)
    model = nn.Sequential(*layers)
    if current.ndim != 2 or current.shape[1] != output_size:
        raise ValueError(f"网络输出形状 {list(current.shape[1:])} 与任务需要的 [{output_size}] 不一致；最后一层可将 out_features 设为 auto。")
    if sum(p.numel() for p in model.parameters()) > 10_000_000:
        raise ValueError("网络总参数超过本机版本的 1000 万限制。")
    if not any(p.requires_grad for p in model.parameters()):
        raise ValueError("网络没有可训练参数，请添加全连接层或卷积层。")
    return model


def save_network(model, path: Path):
    np.savez_compressed(path, **{key: value.detach().cpu().numpy() for key, value in model.state_dict().items()})


def build_custom_network(input_shape, source, output_size, config=None):
    """Construct a user-authored nn.Module, retaining the normal training contract."""
    from .custom_modules import build_model_factory

    if not input_shape or any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in input_shape) or np.prod(input_shape) > 262144:
        raise ValueError("自定义模型输入形状需要非空正整数，样本元素不能超过 262144。")
    _integer(output_size, "模型输出宽度", 1, 4096)
    model = build_model_factory(source, config or {}, input_shape, output_size)
    if not isinstance(model, nn.Module):
        raise ValueError("build_model 必须返回 torch.nn.Module 实例，不能返回字典或预测结果。")
    parameters = list(model.parameters())
    if not any(p.requires_grad for p in parameters):
        raise ValueError("自定义模型没有可训练参数；无参数数值变换请注册为算法模块。")
    if sum(p.numel() for p in parameters) > 10_000_000:
        raise ValueError("自定义模型总参数超过本机版本的 1000 万限制。")
    # Keep model construction device-independent; the engine selects CPU/MPS.
    model.cpu()
    model.eval()
    try:
        with torch.no_grad():
            result = model(torch.zeros((2, *input_shape), dtype=torch.float32))
    except Exception as exc:
        raise ValueError(f"自定义模型试运行失败：{type(exc).__name__}: {exc}") from exc
    if not isinstance(result, torch.Tensor) or list(result.shape) != [2, output_size]:
        shape = list(result.shape) if isinstance(result, torch.Tensor) else type(result).__name__
        raise ValueError(f"自定义模型必须返回 [批次, {output_size}] 的张量，当前返回 {shape}。")
    if not result.is_floating_point() or not torch.isfinite(result).all():
        raise ValueError("自定义模型输出必须是有限浮点张量。")
    for name, value in model.state_dict().items():
        if not isinstance(value, torch.Tensor) or value.is_sparse or value.is_quantized:
            raise ValueError(f"自定义模型状态 {name} 必须是可保存的稠密数值张量。")
        try:
            array = value.detach().cpu().numpy()
        except (TypeError, RuntimeError) as exc:
            raise ValueError(f"自定义模型状态 {name} 不能保存为数值 NPZ：{exc}") from exc
        if array.dtype.kind not in "biufc" or not np.isfinite(array).all():
            raise ValueError(f"自定义模型状态 {name} 不是有限数值。")
    return model


def load_network(model, path: Path):
    expected = model.state_dict()
    validate_npz_file(path)
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != set(expected):
            raise ValueError("已保存权重的参数名称与网络结构不匹配。")
        state = {}
        for name, target in expected.items():
            value = data[name]
            if value.shape != tuple(target.shape) or value.dtype.kind not in "biufc" or not np.isfinite(value).all():
                raise ValueError(f"参数 {name} 的形状、类型或数值不合法。")
            state[name] = torch.from_numpy(value.copy()).to(dtype=target.dtype)
    model.load_state_dict(state, strict=True)


def resolve_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA 不可用，请选择 CPU 或安装与显卡匹配的 PyTorch。")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("当前设备没有可用的 MPS，请选择 CPU。")
    if name not in {"cpu", "cuda", "mps"}:
        raise ValueError("设备只能选择 cpu、auto、mps 或 cuda。")
    return torch.device(name)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()

