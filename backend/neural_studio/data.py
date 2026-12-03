"""Project-scoped numerical and image datasets, without unsafe object unpickling."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
import math
from pathlib import Path, PureWindowsPath
from typing import Any
import zipfile

import numpy as np


@dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray | None
    sample_ids: list[str]
    class_names: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


def project_path(project_dir: Path | str, relative: str) -> Path:
    root = Path(project_dir).resolve()
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute() or PureWindowsPath(relative).drive or ".." in Path(relative.replace("\\", "/")).parts:
        raise ValueError("文件路径必须是本项目内的相对路径，不能包含 .. 或绝对路径。")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("文件或符号链接超出了当前项目目录。")
    return path


def scalar(value: Any):
    if isinstance(value, np.generic):
        return value.item()
    return value


def validate_npz_file(path: Path | str) -> None:
    """Bound archive allocation before numpy reads any array payload.

    NPZ itself is a ZIP file, so an upload-size limit alone cannot constrain its
    expanded arrays. Also verify the NPY header's declared shape against the
    actual entry length; a tiny entry must not request a giant allocation.
    """
    per_array_limit = 256 * 1024 * 1024
    total_limit = 512 * 1024 * 1024
    try:
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            if not entries or len(entries) > 256:
                raise ValueError("NPZ 需要 1 到 256 个数组。")
            if len({entry.filename for entry in entries}) != len(entries):
                raise ValueError("NPZ 包含重名数组。")
            if sum(entry.file_size for entry in entries) > total_limit:
                raise ValueError("NPZ 展开后的数组总量超过 512 MiB 限制。")
            for entry in entries:
                if not entry.filename.endswith(".npy") or entry.is_dir():
                    raise ValueError("NPZ 只能包含 NPY 数组。")
                if entry.file_size > per_array_limit:
                    raise ValueError("NPZ 中单个数组展开后超过 256 MiB 限制。")
                with archive.open(entry) as stream:
                    version = np.lib.format.read_magic(stream)
                    if version == (1, 0):
                        shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                    elif version == (2, 0):
                        shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                    else:
                        raise ValueError("请使用 NPY 1.0/2.0 数组格式保存 NPZ。")
                    if dtype.hasobject:
                        raise ValueError("NPZ 不接受需要对象反序列化的数组。")
                    if any(size < 0 for size in shape):
                        raise ValueError("NPZ 数组形状不能含负数。")
                    byte_count = math.prod(shape) * dtype.itemsize
                    if byte_count > per_array_limit or stream.tell() + byte_count != entry.file_size:
                        raise ValueError("NPZ 数组形状、字节数量或大小限制不一致。")
    except (OSError, zipfile.BadZipFile, EOFError) as exc:
        raise ValueError("NPZ 文件损坏或不是有效的数组压缩包。") from exc


def adapt_input_batch(values: np.ndarray, sample_mode: str = "auto") -> np.ndarray:
    """Apply the same per-sample shape rule during setup and actual input calls.

    The leading dimension is always the sample axis. Reshaping never combines
    rows, changes labels, or joins unrelated data sources.
    """
    if values.ndim < 2 or any(size == 0 for size in values.shape[1:]):
        raise ValueError("输入需要非空的样本数组；首个维度是样本数量。")
    if sample_mode == "auto":
        return values
    if sample_mode == "scalar":
        if int(np.prod(values.shape[1:])) != 1:
            raise ValueError(f"单值输入要求每个样本恰好一个数值，当前单样本形状是 {list(values.shape[1:])}。请选择多特征向量或图片模式。")
        return values.reshape(len(values), 1)
    if sample_mode == "vector":
        return values.reshape(len(values), int(np.prod(values.shape[1:])))
    if sample_mode == "image":
        if values.ndim == 3:
            return values[:, None, :, :]
        if values.ndim == 4:
            return values
        raise ValueError(f"图片输入要求每个样本是 [高,宽] 或 [通道,高,宽]，当前形状是 {list(values.shape[1:])}。请检查数组形状或选择其它输入模式。")
    raise ValueError("输入模式需要 auto、scalar、vector 或 image。")


def preview_sample(value) -> dict:
    a = np.asarray(value)
    if a.size == 0:
        return {"kind": "tensor", "shape": list(a.shape), "values": []}
    result = {"kind": "tensor", "shape": list(a.shape), "min": float(a.min()), "max": float(a.max())}
    if a.ndim in (2, 3):
        image = a.mean(axis=0) if a.ndim == 3 else a
        if image.ndim == 2:
            rows = np.linspace(0, image.shape[0] - 1, min(8, image.shape[0]), dtype=int)
            cols = np.linspace(0, image.shape[1] - 1, min(8, image.shape[1]), dtype=int)
            small = image[np.ix_(rows, cols)]
            lo, hi = float(small.min()), float(small.max())
            if hi > lo:
                small = (small - lo) * (255.0 / (hi - lo))
            else:
                small = np.zeros_like(small)
            result.update(kind="image", pixels=small.round().clip(0, 255).astype(int).tolist())
            return result
    result["values"] = [float(x) for x in a.reshape(-1)[:8]]
    return result


def _csv(path: Path, options: dict, require_labels: bool):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("CSV 需要包含列名。")
        fields = reader.fieldnames
        label = options.get("label_column", "label")
        id_column = options.get("id_column", "id")
        if label is not None and not isinstance(label, str):
            raise ValueError("CSV 标签列需要列名字符串，或 null 表示无标签。")
        if id_column is not None and not isinstance(id_column, str):
            raise ValueError("CSV 编号列需要列名字符串，或 null 表示自动编号。")
        if options.get("feature_columns") is not None and (not isinstance(options["feature_columns"], list) or any(not isinstance(x, str) for x in options["feature_columns"])):
            raise ValueError("CSV 特征列需要列名字符串数组。")
        features = options.get("feature_columns") or [x for x in fields if x not in {label, id_column}]
        if not features or any(x not in fields for x in features):
            raise ValueError("CSV 特征列不存在或为空。")
        has_label = bool(label) and label in fields
        if require_labels and not has_label:
            raise ValueError(f"CSV 缺少标签列 {label!r}，请在输入设置中选择正确的标签列。")
        rows = list(reader)
        if len(rows) > 100000:
            raise ValueError("当前本机版本一次最多加载 100000 个表格样本。")
        try:
            X = np.asarray([[float(row[x]) for x in features] for row in rows], dtype=np.float32)
        except (ValueError, TypeError) as exc:
            raise ValueError("CSV 特征必须是有限数值；请先清理空值和非数字内容。") from exc
        labels = [row[label] for row in rows] if has_label else None
        if labels is not None and any(x is None or not str(x).strip() for x in labels):
            raise ValueError("标签列包含空值；有标签的数据集必须为每个样本提供标签。")
        if labels is not None:
            try:
                labels = np.asarray(labels, dtype=np.float64)
            except (ValueError, TypeError):
                labels = np.asarray(labels, dtype=str)
        ids = [row.get(id_column) or str(i) for i, row in enumerate(rows)]
        return X, labels, ids, {"feature_columns": features, "label_column": label if has_label else None, "id_semantics": "explicit" if id_column in fields and all(row.get(id_column) for row in rows) else "generated_row_index_or_explicit"}


def _images(path: Path, options: dict, require_labels: bool):
    from PIL import Image, ImageOps
    size = options.get("size", [32, 32])
    channels = options.get("channels", 1)
    if not isinstance(size, list) or len(size) != 2 or any(type(x) is not int or not 4 <= x <= 512 for x in size):
        raise ValueError("图片尺寸需要 [高,宽]，每边 4 到 512 像素。")
    if channels not in (1, 3):
        raise ValueError("图片通道只能选择 1 或 3。")
    if not path.is_dir():
        raise ValueError("图片数据地址需要指向文件夹。")
    files = sorted(p for p in path.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"} and p.is_file())
    if not files or len(files) > 20000:
        raise ValueError("图片文件夹需要包含 1 到 20000 张 PNG/JPEG 图片。")
    if len(files) * size[0] * size[1] * channels > 40_000_000:
        raise ValueError("图片解码总量过大；请缩小尺寸或分批导入。")
    labels_mode = options.get("labels_mode", options.get("label_mode", "auto"))
    if labels_mode not in ("auto", "folders", "none"):
        raise ValueError("图片标签模式需要 auto、folders 或 none。")
    all_labelled = labels_mode != "none" and all(len(p.relative_to(path).parts) > 1 for p in files)
    if require_labels and not all_labelled:
        raise ValueError("训练/验证图片需要按类别放在子文件夹中，例如 cats/a.png、dogs/b.png。")
    values, ids, labels = [], [], []
    for file in files:
        if not file.resolve().is_relative_to(path.resolve()):
            raise ValueError("图片符号链接越过了数据集目录。")
        try:
            with Image.open(file) as image:
                image = ImageOps.exif_transpose(image).convert("L" if channels == 1 else "RGB").resize((size[1], size[0]))
                a = np.asarray(image, dtype=np.float32)
                values.append(a[None, ...] if channels == 1 else a.transpose(2, 0, 1))
        except Exception as exc:
            raise ValueError(f"无法解码图片 {file.name}：{exc}") from exc
        rel = file.relative_to(path)
        ids.append(rel.as_posix())
        if all_labelled:
            labels.append(rel.parts[0])
    return np.stack(values), np.asarray(labels, dtype=str) if all_labelled else None, ids, {"layout": "NCHW", "channels": channels, "size": size}


def load_dataset(project_dir: Path | str, descriptor: dict, require_labels: bool = True) -> Dataset:
    if not isinstance(descriptor, dict):
        raise ValueError("数据集配置需要是对象。")
    path = project_path(project_dir, descriptor.get("path", ""))
    if not path.exists():
        raise ValueError(f"数据地址不存在：{descriptor.get('path')}")
    options = descriptor.get("options", {})
    if not isinstance(options, dict):
        raise ValueError("数据集选项需要是对象。")
    kind = descriptor.get("kind")
    metadata = {}
    if kind == "npz":
        validate_npz_file(path)
        with np.load(path, allow_pickle=False) as saved:
            if "X" not in saved:
                raise ValueError("NPZ 必须包含 X 数组，可选 y 和 ids。")
            X = np.asarray(saved["X"], dtype=np.float32)
            y = np.asarray(saved["y"]) if "y" in saved else None
            metadata["id_semantics"] = "explicit" if "ids" in saved else "generated_row_index"
            if "ids" in saved:
                source_ids = saved["ids"]
                if source_ids.ndim != 1:
                    raise ValueError("样本编号需要一维数组。")
                ids = [str(x) for x in source_ids]
            else:
                ids = [str(i) for i in range(X.shape[0] if X.ndim else 0)]
    elif kind == "csv":
        X, y, ids, metadata = _csv(path, options, require_labels)
    elif kind == "image_folder":
        X, y, ids, metadata = _images(path, options, require_labels)
    else:
        raise ValueError(f"不支持的数据格式：{kind}")
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.ndim < 2 or len(X) < 1 or X.size == 0 or X.size > 40_000_000:
        raise ValueError("输入需要非空的样本数组；每个样本包含数值向量或张量。")
    if not np.isfinite(X).all():
        raise ValueError("输入包含 NaN 或无限值。")
    if require_labels and y is None:
        raise ValueError("训练与验证数据必须包含标签。")
    if y is not None:
        if y.ndim == 0 or y.ndim > 2 or len(y) != len(X):
            raise ValueError("标签形状或数量与样本不一致。")
        if np.issubdtype(y.dtype, np.number) and not np.isfinite(y).all():
            raise ValueError("标签包含 NaN 或无限值。")
        if y.dtype.hasobject:
            raise ValueError("不接受需要对象反序列化的标签。")
    if len(ids) != len(X) or len(set(ids)) != len(ids):
        raise ValueError("样本编号的数量不匹配或存在重复。")
    prefix = str(descriptor.get("id", "dataset"))
    sample_ids = [f"{prefix}:{str(x)}" for x in ids]
    if any(len(x) > 512 for x in sample_ids):
        raise ValueError("样本编号过长，最多 512 字符。")
    classes = [scalar(x) for x in np.unique(y)] if y is not None and y.ndim == 1 else []
    return Dataset(np.ascontiguousarray(X), y, sample_ids, classes, {**metadata, "count": len(X), "shape": list(X.shape[1:]), "kind": kind, "dataset_id": prefix, "alignment_ids": list(map(str, ids))})


def dataset_preview(data: Dataset, limit: int = 8) -> dict:
    return {"count": len(data.X), "shape": list(data.X.shape[1:]), "labels": data.class_names[:100], "metadata": {key: value for key, value in data.metadata.items() if key not in {"alignment_ids", "source_sample_ids"}},
            "samples": [{"sample_id": data.sample_ids[i], "label": scalar(data.y[i]) if data.y is not None and data.y.ndim == 1 else (data.y[i].tolist() if data.y is not None else None), "preview": preview_sample(data.X[i])} for i in range(min(limit, len(data.X)))]}



def artifact_directory(project_dir: Path | str, configured: str) -> Path:
    """External destinations receive a project-owned namespace, never a shared write root."""
    root = Path(project_dir).resolve()
    if not isinstance(configured, str) or not configured or "\x00" in configured:
        raise ValueError("请选择有效工作目录。")
    if not Path(configured).is_absolute():
        path = project_path(root, configured)
        if not path.relative_to(root).parts or path.relative_to(root).parts[0] in {"datasets", "runs", "models", "modules", "project.json"}:
            raise ValueError("工作目录不能覆盖项目管理文件。")
        return path
    chosen = Path(configured).expanduser().resolve()
    if chosen == root:
        raise ValueError("请选择项目内专属输出子目录，不能使用项目根目录。")
    if chosen.is_relative_to(root):
        return artifact_directory(root, chosen.relative_to(root).as_posix())
    if chosen.is_relative_to(root.parent) or root.is_relative_to(chosen):
        raise ValueError("不能把输出或中间目录指向其他项目或项目管理根目录。")
    private = chosen / ("neural-flow-" + root.name)
    if private.resolve() != private:
        raise ValueError("外部项目工作目录不能是符号链接。")
    return private


def align_datasets(sources: dict[str, Dataset], alignment="sample_id") -> dict[str, Dataset]:
    """Strict join: no samples are silently discarded or replicated."""
    first = next(iter(sources.values()))
    result = {}
    for key, data in sources.items():
        if alignment == "position":
            if len(data.X) != len(first.X):
                raise ValueError("按位置组合的各路数据必须有相同样本数。")
            order = np.arange(len(data.X))
        else:
            first_ids = first.metadata.get("alignment_ids", first.sample_ids)
            source_ids = data.metadata.get("alignment_ids", data.sample_ids)
            if set(source_ids) != set(first_ids):
                raise ValueError("多路输入 sample_id 集合不一致；请对齐数据或明确选择按位置组合。")
            lookup = {sid: i for i, sid in enumerate(source_ids)}
            order = np.asarray([lookup[sid] for sid in first_ids])
        result[key] = Dataset(data.X[order], data.y[order] if data.y is not None else None,
                              list(first.sample_ids), data.class_names,
                              {**data.metadata, "source_sample_ids": [data.sample_ids[i] for i in order]})
    return result
