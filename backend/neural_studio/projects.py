"""Project-owned files, datasets, portable backups, and deterministic examples."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import stat
import threading
from typing import Any
import uuid
import zipfile

MAX_IMPORT_BYTES = 512 * 1024 * 1024
MAX_FILE_BYTES = 256 * 1024 * 1024
MAX_ARCHIVE_ENTRIES = 20000
ID_RE = re.compile(r"^[a-f0-9]{32}$")
DEFAULT_SETTINGS = {"epochs": 8, "batch_size": 32, "learning_rate": 0.003, "seed": 42,
                    "device": "cpu", "training_replay": False, "record_trace": False, "save_model": True}


class ProjectError(ValueError):
    pass


class ConflictError(ProjectError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def identifier(value: str) -> str:
    if not isinstance(value, str) or not ID_RE.fullmatch(value):
        raise ProjectError("项目、数据集或运行 ID 无效。")
    return value


def relative_path(value: str, *, allow_dot: bool = False) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ProjectError("文件路径不能为空。")
    if "\\" in value or PureWindowsPath(value).drive or ":" in value:
        raise ProjectError("请使用项目内的相对路径，例如 outputs/results。")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or (str(path) == "." and not allow_dot):
        raise ProjectError("路径必须位于当前项目内，不能使用绝对路径或 ..。")
    return path.as_posix()


def contained_path(root: Path, value: str, *, allow_dot: bool = False) -> Path:
    rel = relative_path(value, allow_dot=allow_dot)
    base = root.resolve()
    path = (base / rel).resolve()
    if not path.is_relative_to(base):
        raise ProjectError("该路径经过符号链接指向项目外部，已拒绝。")
    return path


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProjectError(f"无法读取项目文件 {path.name}：{exc}") from exc


def sanitize_settings(settings: dict | None) -> dict:
    result = dict(DEFAULT_SETTINGS)
    if settings is not None:
        if not isinstance(settings, dict):
            raise ProjectError("训练设置必须是对象。")
        if set(settings) - set(DEFAULT_SETTINGS):
            raise ProjectError("未知训练设置：" + ", ".join(sorted(set(settings) - set(DEFAULT_SETTINGS))))
        result.update(settings)
    for key, lower, upper in [("epochs", 1, 500), ("batch_size", 1, 1024), ("seed", 0, 4294967295)]:
        if type(result[key]) is not int or not lower <= result[key] <= upper:
            raise ProjectError(f"{key} 必须是 {lower} 至 {upper} 的整数。")
    lr = result["learning_rate"]
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or not 0 < lr <= 1:
        raise ProjectError("learning_rate 必须大于 0 且不超过 1。")
    if result["device"] not in {"cpu", "auto", "mps", "cuda"}:
        raise ProjectError("device 必须为 cpu、auto、mps 或 cuda。")
    for key in ["training_replay", "record_trace", "save_model"]:
        if type(result[key]) is not bool:
            raise ProjectError(f"{key} 必须为布尔值。")
    return result


def checked_archive(data: bytes) -> zipfile.ZipFile:
    if len(data) > MAX_IMPORT_BYTES:
        raise ProjectError("压缩包过大；当前本机版本的导入上限为 512 MiB。")
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
        entries = archive.infolist()
        if not entries or len(entries) > MAX_ARCHIVE_ENTRIES:
            raise ProjectError("压缩包为空或文件数量超过限制。")
        total = 0
        seen = set()
        files = set()
        directories = set()
        for entry in entries:
            name = relative_path(entry.filename.rstrip("/"))
            if name.casefold() in seen:
                raise ProjectError("压缩包包含重复或大小写冲突的路径。")
            seen.add(name.casefold())
            parts = Path(name).parts
            ancestors = {Path(*parts[:i]).as_posix().casefold() for i in range(1, len(parts))}
            if ancestors & files or (not entry.is_dir() and name.casefold() in directories):
                raise ProjectError("压缩包中同一路径同时被用作文件和文件夹。")
            directories.update(ancestors)
            (directories if entry.is_dir() else files).add(name.casefold())
            mode = (entry.external_attr >> 16) & 0o170000
            if mode not in {0, stat.S_IFREG, stat.S_IFDIR}:
                raise ProjectError("压缩包不能包含符号链接或特殊文件。")
            if entry.flag_bits & 1:
                raise ProjectError("不支持加密压缩包。")
            total += entry.file_size
            if entry.file_size > MAX_FILE_BYTES or total > MAX_IMPORT_BYTES:
                raise ProjectError("压缩包解压大小超过限制。")
            if entry.compress_size and entry.file_size / entry.compress_size > 10000:
                raise ProjectError("压缩包压缩比例异常。")
        return archive
    except (zipfile.BadZipFile, OSError) as exc:
        raise ProjectError("不是有效的项目或模块压缩包。") from exc


def extract_checked(archive: zipfile.ZipFile, target: Path) -> None:
    for entry in archive.infolist():
        path = contained_path(target, entry.filename.rstrip("/"))
        if entry.is_dir():
            path.mkdir(parents=True, exist_ok=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(entry) as src, path.open("xb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)


def _rewrite_output_paths(value, mapping):
    if isinstance(value, dict):
        return {key: mapping[item] if key == "path" and isinstance(item, str) and item in mapping
                else _rewrite_output_paths(item, mapping) for key, item in value.items()}
    if isinstance(value, list):
        return [_rewrite_output_paths(item, mapping) for item in value]
    return value


def _mark_unavailable_outputs(result, missing):
    if not isinstance(result, dict):
        return result
    result = deepcopy(result)
    unavailable = list(result.get("unavailable_outputs", []))
    available = []
    for item in result.get("outputs", []):
        if item.get("path") in missing:
            unavailable.append({**{key: value for key, value in item.items() if key != "path"},
                                "original_path": item["path"], "reason": missing[item["path"]]})
        else:
            available.append(item)
    result["outputs"] = available
    if unavailable:
        result["unavailable_outputs"] = unavailable
        result["output_availability"] = "partial" if available else "unavailable"
    return result


def zip_directory(root: Path, *, exclude_parts: set[str] | None = None,
                  overrides: dict[str, bytes] | None = None, extra_files: dict[str, Path] | None = None,
                  trace_mappings: dict[str, dict] | None = None) -> bytes:
    buffer = io.BytesIO()
    excluded = exclude_parts or set()
    overrides, extra_files, trace_mappings = overrides or {}, extra_files or {}, trace_mappings or {}
    total = 0
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        written = set()
        def write(name, path):
            nonlocal total
            if name in written:
                raise ProjectError("备份中的结果路径重复。")
            written.add(name)
            content = overrides.get(name)
            size = len(content) if content is not None else path.stat().st_size
            if size > MAX_FILE_BYTES or total + size > MAX_IMPORT_BYTES:
                raise ProjectError("导出内容超过 512 MiB；请先移走不需要的项目文件。")
            if name in trace_mappings:
                size = 0
                with path.open("rb") as source, archive.open(name, "w") as target:
                    for line in source:
                        try:
                            line = (json.dumps(_rewrite_output_paths(json.loads(line), trace_mappings[name]),
                                               ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                        except (ValueError, UnicodeDecodeError):
                            pass  # Preserve an interrupted tail without executing or repairing it.
                        size += len(line)
                        if size > MAX_FILE_BYTES or total + size > MAX_IMPORT_BYTES:
                            raise ProjectError("导出结果或轨迹超过备份大小限制。")
                        target.write(line)
            elif content is not None:
                archive.writestr(name, content)
            else:
                archive.write(path, name)
            total += size
        for path in sorted(root.rglob("*")):
            if path.is_symlink():
                raise ProjectError("项目中存在符号链接，不能导出为可移植归档。")
            relative = path.relative_to(root)
            if not path.is_file() or any(part in excluded for part in relative.parts) or ".tmp-" in path.name:
                continue
            write(relative.as_posix(), path)
        for name, path in extra_files.items():
            relative_path(name)
            if path.is_symlink() or not path.is_file():
                raise ProjectError("已登记的外部输出已消失或变成符号链接，请重新导出。")
            write(name, path)
    return buffer.getvalue()


def default_graph(task: str = "classification", dataset_ids: dict | None = None, *, class_outputs: bool = False) -> dict:
    bindings = dataset_ids or {}
    nodes = [{"id": "input", "type": "input", "name": "数据入口", "parameters": {
        "train_dataset": bindings.get("train"), "validation_dataset": bindings.get("validation"),
        "test_dataset": bindings.get("test"), "run_dataset": bindings.get("test")},
        "position": {"x": 40, "y": 150}}]
    edges = []
    previous = "input"
    if bindings:
        nodes.append({"id": "normalize", "type": "normalize", "name": "数据归一化",
                      "parameters": {"method": "divide", "divisor": 16} if task == "classification" else {"method": "standard", "divisor": 1},
                      "position": {"x": 280, "y": 150}})
        edges.append({"id": "edge-1", "source": previous, "source_port": "out", "target": "normalize", "target_port": "in"})
        previous = "normalize"
    nodes.append({"id": "network", "type": "network", "name": "数字识别器" if task == "classification" else "数值预测器",
                  "parameters": {"task": task, "architecture": [{"type": "flatten"}, {"type": "linear", "out_features": 64 if task == "classification" else 32}, {"type": "relu"}, {"type": "linear", "out_features": "auto"}]},
                  "position": {"x": 520 if bindings else 340, "y": 150}})
    edges.append({"id": "edge-2", "source": previous, "source_port": "out", "target": "network", "target_port": "in"})
    nodes.append({"id": "output", "type": "output", "name": "分类结果" if task == "classification" else "预测结果",
                  "parameters": {"task": task, "output_dir": "outputs", "format": "jsonl"},
                  "position": {"x": 780 if bindings else 640, "y": 150}})
    edges.append({"id": "edge-3", "source": "network", "source_port": "out", "target": "output", "target_port": "in"})
    graph = {"format_version": "0.2", "nodes": nodes, "edges": edges}
    if class_outputs and task == "classification":
        from .classification import classification_outputs_graph
        for node in nodes:
            node["position"]["y"] = 360
        graph = classification_outputs_graph(graph, "output", list(range(10)), preserve_output=False, class_source="auto")
    return graph


class ProjectStore:
    def __init__(self, home: Path | str):
        self.home = Path(home).expanduser().resolve()
        self.projects_root = self.home / "projects"
        self.projects_root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()

    def directory(self, project_id: str) -> Path:
        result = contained_path(self.projects_root, identifier(project_id))
        if not result.is_dir() or not (result / "project.json").is_file():
            raise FileNotFoundError("项目不存在。")
        return result

    def get(self, project_id: str) -> dict:
        with self.lock:
            document = read_json(self.directory(project_id) / "project.json")
            if document.get("id") != project_id:
                raise ProjectError("项目标识与目录不一致。")
            if isinstance(document.get("settings"), dict):
                document["settings"].setdefault("training_replay", False)
            return document

    def list(self) -> list[dict]:
        with self.lock:
            result = []
            for path in self.projects_root.glob("*/project.json"):
                if path.parent.is_symlink() or not ID_RE.fullmatch(path.parent.name):
                    continue
                try:
                    project = self.get(path.parent.name)
                    result.append({key: project.get(key) for key in ["id", "name", "created_at", "updated_at", "revision", "active_model_run_id"]} | {"node_count": len(project.get("graph", {}).get("nodes", [])), "dataset_count": len(project.get("datasets", []))})
                except ProjectError:
                    continue
            return sorted(result, key=lambda item: item["updated_at"] or "", reverse=True)

    def create(self, name: str, template: str = "blank") -> dict:
        if not isinstance(name, str) or not name.strip() or len(name) > 100:
            raise ProjectError("请输入 1 至 100 字符的项目名称。")
        if template not in {"blank", "digits", "regression"}:
            raise ProjectError("未知项目模板。")
        project_id = uuid.uuid4().hex
        directory = self.projects_root / project_id
        directory.mkdir()
        created = utc_now()
        document = {"id": project_id, "name": name.strip(), "created_at": created, "updated_at": created,
                    "revision": 1, "graph": default_graph(), "settings": dict(DEFAULT_SETTINGS),
                    "datasets": [], "active_model_run_id": None, "template": template}
        try:
            if template != "blank":
                datasets = self._example_datasets(directory, template)
                document["datasets"] = datasets
                document["graph"] = default_graph("classification" if template == "digits" else "regression", {d["split"]: d["id"] for d in datasets}, class_outputs=template == "digits")
                if template == "regression":
                    document["settings"].update({"epochs": 12, "learning_rate": 0.01})
            atomic_json(directory / "project.json", document)
        except Exception:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        return document

    @staticmethod
    def _example_datasets(directory: Path, template: str) -> list[dict]:
        import numpy as np
        if template == "digits":
            from sklearn.datasets import load_digits
            from sklearn.model_selection import train_test_split
            digits = load_digits()
            X = digits.images[:, None, :, :].astype(np.float32)
            y = digits.target.astype(np.int64)
            selected, _ = train_test_split(np.arange(len(X)), train_size=1200, stratify=y, random_state=42)
            train, holdout = train_test_split(selected, train_size=800, stratify=y[selected], random_state=43)
            validation, test = train_test_split(holdout, train_size=200, stratify=y[holdout], random_state=44)
            splits = {"train": train, "validation": validation, "test": test}
            source = "scikit-learn load_digits，8×8 手写数字，非 MNIST；三组样本互不重叠。"
        else:
            rng = np.random.default_rng(42)
            X = rng.normal(0, 1, (700, 3)).astype(np.float32)
            y = (2 * X[:, 0] - .8 * X[:, 1] + .5 * X[:, 2] + .3 * np.sin(X[:, 0]) + rng.normal(0, .03, 700)).astype(np.float32)
            permutation = rng.permutation(700)
            splits = {"train": permutation[:450], "validation": permutation[450:575], "test": permutation[575:]}
            source = "本项目生成的合成回归数据；不代表现实数据或投资结果。"
        result = []
        for split, indices in splits.items():
            dataset_id = uuid.uuid4().hex
            relative = f"datasets/{dataset_id}/data.npz"
            path = contained_path(directory, relative)
            path.parent.mkdir(parents=True)
            np.savez_compressed(path, X=X[indices], y=y[indices], ids=np.array([f"{template}-{int(index):05d}" for index in indices]))
            result.append({"id": dataset_id, "name": {"train": "训练集", "validation": "验证集", "test": "测试集"}[split],
                           "kind": "npz", "path": relative, "options": {}, "split": split,
                           "count": len(indices), "shape": list(X.shape[1:]), "source": source, "created_at": utc_now()})
        return result

    def update(self, project_id: str, *, name=None, graph=None, settings=None, expected_revision=None) -> dict:
        with self.lock:
            project = self.get(project_id)
            if expected_revision is not None and expected_revision != project["revision"]:
                raise ConflictError("项目已被另一处修改，请重新打开后保存。")
            if name is not None:
                if not isinstance(name, str) or not name.strip() or len(name) > 100:
                    raise ProjectError("项目名称需要 1 至 100 个字符。")
                project["name"] = name.strip()
            if graph is not None:
                self.validate_graph_paths(graph, self.directory(project_id))
                project["graph"] = deepcopy(graph)
            if settings is not None:
                project["settings"] = sanitize_settings(settings)
            project["revision"] += 1
            project["updated_at"] = utc_now()
            atomic_json(self.directory(project_id) / "project.json", project)
            return project

    @staticmethod
    def validate_graph_paths(graph: dict, project_dir: Path | None = None) -> None:
        if not isinstance(graph, dict) or not isinstance(graph.get("nodes"), list) or not isinstance(graph.get("edges"), list):
            raise ProjectError("工作流需要 nodes 和 edges 数组。")
        if len(graph["nodes"]) > 100 or len(graph["edges"]) > 300:
            raise ProjectError("本机版本每张图最多 100 个节点、300 条边。")
        for node in graph["nodes"]:
            if not isinstance(node, dict) or not isinstance(node.get("parameters", {}), dict):
                raise ProjectError("节点和参数需要是对象。")
            params = node.get("parameters", {})
            for key in ["workdir", "output_dir"]:
                value = params.get(key)
                if value:
                    if isinstance(value, str) and Path(value).is_absolute():
                        if project_dir is not None:
                            from .data import artifact_directory
                            artifact_directory(project_dir, value)
                        continue
                    path = relative_path(value)
                    if PurePosixPath(path).parts[0] in {"datasets", "runs", "models", "modules", "project.json"}:
                        raise ProjectError(f"{key} 请使用 outputs/ 或 intermediates/ 等工作目录，不能覆盖项目管理文件。")

    def set_active_model(self, project_id: str, run_id: str) -> None:
        identifier(run_id)
        with self.lock:
            project = self.get(project_id)
            project["active_model_run_id"] = run_id
            project["updated_at"] = utc_now()
            # Model completion does not conflict with a user's graph revision.
            atomic_json(self.directory(project_id) / "project.json", project)

    def dataset(self, project_id: str, dataset_id: str) -> dict:
        identifier(dataset_id)
        result = next((d for d in self.get(project_id)["datasets"] if d["id"] == dataset_id), None)
        if result is None:
            raise ProjectError("这个数据集不属于当前项目。")
        contained_path(self.directory(project_id), result["path"])
        return result

    def add_dataset_bytes(self, project_id: str, files: list[tuple[str, bytes]], kind: str, options: dict | None = None, name: str | None = None) -> dict:
        if kind not in {"npz", "csv", "image_folder"}:
            raise ProjectError("支持 NPZ、CSV 或图片文件夹。")
        if not files or len(files) > MAX_ARCHIVE_ENTRIES:
            raise ProjectError("请选择数据文件，最多 20000 个。")
        if sum(len(data) for _, data in files) > MAX_IMPORT_BYTES:
            raise ProjectError("一次导入的数据不能超过 512 MiB。")
        if not isinstance(options or {}, dict):
            raise ProjectError("数据选项必须是对象。")
        if kind != "image_folder" and len(files) != 1:
            raise ProjectError("CSV/NPZ 数据集每次选择一个文件。")
        project_dir = self.directory(project_id)
        dataset_id = uuid.uuid4().hex
        base = contained_path(project_dir, f"datasets/{dataset_id}")
        base.mkdir(parents=True)
        try:
            normalized = [(relative_path(filename), data) for filename, data in files]
            if kind == "image_folder":
                parts = [PurePosixPath(filename).parts for filename, _ in normalized]
                # Browser/local folder import explicitly prefixes the selected root. Strip
                # it even for a flat inference folder, so its name does not become a label.
                if len({p[0] for p in parts}) == 1 and all(len(p) >= 2 for p in parts):
                    normalized = [(PurePosixPath(*PurePosixPath(filename).parts[1:]).as_posix(), data) for filename, data in normalized]
            seen = set()
            for filename, data in normalized:
                if len(data) > MAX_FILE_BYTES:
                    raise ProjectError("单个数据文件不能超过 256 MiB。")
                extension = Path(filename).suffix.lower()
                allowed = {".npz"} if kind == "npz" else {".csv"} if kind == "csv" else {".png", ".jpg", ".jpeg"}
                if extension not in allowed:
                    raise ProjectError(f"数据类型不匹配：{filename}")
                if filename.casefold() in seen:
                    raise ProjectError("导入文件包含重复路径。")
                seen.add(filename.casefold())
                destination = contained_path(base, filename if kind == "image_folder" else "data" + extension)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)
            path = f"datasets/{dataset_id}" if kind == "image_folder" else f"datasets/{dataset_id}/data{Path(normalized[0][0]).suffix.lower()}"
            descriptor = {"id": dataset_id, "name": (name or PurePosixPath(files[0][0]).parts[0])[:100], "kind": kind,
                          "path": path, "options": deepcopy(options or {}), "created_at": utc_now()}
            from .data import load_dataset
            loaded = load_dataset(project_dir, descriptor, require_labels=False)
            descriptor.update({"count": len(loaded.X), "shape": list(loaded.X.shape[1:])})
            with self.lock:
                project = self.get(project_id)
                project["datasets"].append(descriptor)
                project["updated_at"] = utc_now()
                project["revision"] += 1
                atomic_json(project_dir / "project.json", project)
            return descriptor
        except Exception:
            shutil.rmtree(base, ignore_errors=True)
            raise

    def import_path(self, project_id: str, source: str, kind: str, options: dict | None = None) -> dict:
        path = Path(source).expanduser()
        if not path.is_absolute():
            raise ProjectError("导入本机数据时，请选择完整的源文件或文件夹路径。")
        if path.is_symlink():
            raise ProjectError("请选择真实文件或目录，不导入符号链接。")
        if kind == "image_folder":
            if not path.is_dir():
                raise ProjectError("图片数据源必须是文件夹。")
            files = []
            total = 0
            for child in sorted(path.rglob("*")):
                if child.is_symlink():
                    raise ProjectError("图片目录中包含符号链接，请先整理为普通文件。")
                if not child.is_file() or child.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                    continue
                total += child.stat().st_size
                if total > MAX_IMPORT_BYTES or len(files) >= MAX_ARCHIVE_ENTRIES:
                    raise ProjectError("导入数据超过文件数量或 512 MiB 大小限制。")
                files.append(((Path(path.name) / child.relative_to(path)).as_posix(), child.read_bytes()))
        else:
            if not path.is_file():
                raise ProjectError("源数据文件不存在。")
            if path.stat().st_size > MAX_FILE_BYTES:
                raise ProjectError("单个文件不能超过 256 MiB。")
            files = [(path.name, path.read_bytes())]
        return self.add_dataset_bytes(project_id, files, kind, options, path.name)

    def preview_dataset(self, project_id: str, dataset_id: str) -> dict:
        from .data import load_dataset
        import numpy as np
        descriptor = self.dataset(project_id, dataset_id)
        data = load_dataset(self.directory(project_id), descriptor, require_labels=False)
        samples = []
        for index in range(min(8, len(data.X))):
            value = np.asarray(data.X[index])
            if value.ndim in {2, 3}:
                gray = value[0] if value.ndim == 3 and value.shape[0] in {1, 3, 4} else value.mean(axis=-1) if value.ndim == 3 else value
                step = max(1, math.ceil(max(gray.shape) / 16))
                preview = {"kind": "image", "shape": list(value.shape), "pixels": gray[::step, ::step].tolist()}
            else:
                preview = {"kind": "vector", "shape": list(value.shape), "values": value.reshape(-1)[:16].tolist()}
            label = data.y[index].item() if data.y is not None and np.asarray(data.y[index]).ndim == 0 else data.y[index].tolist() if data.y is not None else None
            samples.append({"sample_id": str(data.sample_ids[index]), "label": label, "preview": preview})
        labels = [] if data.y is None else np.unique(data.y).tolist()[:100]
        return {"count": len(data.X), "shape": list(data.X.shape[1:]), "labels": labels, "samples": samples, "metadata": {key: value for key, value in data.metadata.items() if key not in {"alignment_ids", "source_sample_ids"}}}

    def export(self, project_id: str, *, exclude_parts: set[str] | None = None) -> bytes:
        """Copy registered external outputs into the archive, never edit originals."""
        with self.lock:
            root = self.directory(project_id)
            overrides, extra_files, trace_mappings = {}, {}, {}
            portable_root = "outputs/backup-" + uuid.uuid4().hex
            for meta_path in sorted(root.glob("runs/*/run.json")):
                run = read_json(meta_path)
                run_id = identifier(meta_path.parent.name)
                if not isinstance(run, dict) or run.get("run_id") != run_id:
                    raise ProjectError("项目中的运行记录编号无效。")
                result_path = meta_path.parent / "result.json"
                result = read_json(result_path) if result_path.is_file() else None
                if run.get("status") == "cancelled" and run.get("result") is None and isinstance(result, dict) and result.get("cancelled"):
                    run["result"] = deepcopy(result)
                records = [item for document in (run.get("result"), result) if isinstance(document, dict)
                           for item in document.get("outputs", [])]
                mapping, missing = {}, {}
                for item in records:
                    value = item.get("path")
                    if not isinstance(value, str) or value in mapping or value in missing:
                        continue
                    source = Path(value)
                    if source.is_absolute():
                        from .data import artifact_directory
                        resolved = source.resolve()
                        owned = any(isinstance(node.get("parameters", {}).get("output_dir"), str)
                                    and resolved.is_relative_to(artifact_directory(root, node["parameters"]["output_dir"]))
                                    for node in run.get("graph", {}).get("nodes", []))
                        if not owned or source.absolute() != resolved:
                            raise ProjectError("备份中的外部结果不属于当前项目的登记输出目录，或经过符号链接。")
                        source = resolved
                    else:
                        source = contained_path(root, value)
                    if not source.is_file():
                        missing[value] = "原项目已登记的输出文件不存在，未能包含在此次备份中。"
                        continue
                    if Path(value).is_absolute():
                        portable = f"{portable_root}/{run_id}/{len(mapping)}-{source.name}"
                        mapping[value] = portable
                        extra_files[portable] = source
                if missing:
                    run["result"] = _mark_unavailable_outputs(run.get("result"), missing)
                    result = _mark_unavailable_outputs(result, missing)
                    run["warnings"] = list(dict.fromkeys([*run.get("warnings", []), "此历史的部分输出文件未包含在备份中，结果页会显示缺失说明。"] ))
                mapping.update({value: None for value in missing})
                if mapping:
                    run = _rewrite_output_paths(run, mapping)
                    result = _rewrite_output_paths(result, mapping)
                    trace = meta_path.parent / "trace.jsonl"
                    if trace.is_file():
                        trace_mappings[trace.relative_to(root).as_posix()] = mapping
                overrides[meta_path.relative_to(root).as_posix()] = json.dumps(run, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")
                if result_path.is_file():
                    overrides[result_path.relative_to(root).as_posix()] = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")
            return zip_directory(root, exclude_parts={"worker.log", "request.json", "control.json"} | (exclude_parts or set()),
                                 overrides=overrides, extra_files=extra_files, trace_mappings=trace_mappings)

    def import_archive(self, data: bytes) -> dict:
        archive = checked_archive(data)
        project_id = uuid.uuid4().hex
        destination = self.projects_root / project_id
        destination.mkdir()
        try:
            if "project.json" not in archive.namelist():
                raise ProjectError("压缩包没有 project.json；请选择 .nfproject 项目备份。")
            extract_checked(archive, destination)
            project = read_json(destination / "project.json")
            if not isinstance(project, dict):
                raise ProjectError("project.json 必须是项目对象。")
            self.validate_graph_paths(project.get("graph"))
            # Portable imports never silently inherit the source machine's write destinations.
            for node in project["graph"]["nodes"]:
                params = node.get("parameters", {})
                if node.get("type") == "custom_algorithm" or node.get("type") == "network" and params.get("implementation") == "python":
                    raise ProjectError("项目包含直接嵌入的可执行代码；请先审阅并注册为明确受信任的代码模块后再使用。")
                for key in ("workdir", "output_dir"):
                    if isinstance(params.get(key), str) and Path(params[key]).is_absolute():
                        params[key] = "outputs" if key == "output_dir" else "intermediates"
            project["settings"] = sanitize_settings(project.get("settings"))
            if not isinstance(project.get("datasets"), list):
                raise ProjectError("项目缺少数据集目录。")
            dataset_ids = set()
            for descriptor in project["datasets"]:
                if not isinstance(descriptor, dict) or not {"id", "kind", "path"} <= set(descriptor):
                    raise ProjectError("项目的数据集条目无效。")
                identifier(descriptor["id"])
                if descriptor["id"] in dataset_ids:
                    raise ProjectError("项目中的数据集编号重复。")
                dataset_ids.add(descriptor["id"])
                if descriptor["kind"] not in {"csv", "npz", "image_folder"} or not isinstance(descriptor.get("options", {}), dict):
                    raise ProjectError("项目的数据集类型或选项无效。")
                contained_path(destination, descriptor["path"])
                own_root = f"datasets/{descriptor['id']}"
                if descriptor["path"] != own_root and not descriptor["path"].startswith(own_root + "/"):
                    raise ProjectError("数据集必须位于项目 datasets/<数据集编号> 目录。")
            active = project.get("active_model_run_id")
            if active is not None:
                identifier(active)
                if not contained_path(destination, f"runs/{active}/model/index.json").is_file():
                    project["active_model_run_id"] = None
            project.update({"id": project_id, "name": str(project.get("name", "导入项目"))[:90] + " · 导入",
                            "created_at": utc_now(), "updated_at": utc_now(), "revision": 1})
            atomic_json(destination / "project.json", project)
            for meta in destination.glob("runs/*/run.json"):
                run = read_json(meta)
                identifier(meta.parent.name)
                if not isinstance(run, dict) or run.get("run_id") != meta.parent.name:
                    raise ProjectError("项目中的运行记录编号无效。")
                run["project_id"] = project_id
                result_path = meta.parent / "result.json"
                result = read_json(result_path) if result_path.is_file() else None
                if run.get("status") == "cancelled" and run.get("result") is None and isinstance(result, dict) and result.get("cancelled"):
                    run["result"] = deepcopy(result)
                missing = {}
                for document in (run.get("result"), result):
                    if not isinstance(document, dict):
                        continue
                    for item in document.get("outputs", []):
                        value = item.get("path")
                        if isinstance(value, str) and (Path(value).is_absolute() or not contained_path(destination, value).is_file()):
                            missing[value] = "此旧备份未包含该历史输出文件；请从原项目重新导出包含结果的新备份。"
                if missing:
                    run["result"] = _mark_unavailable_outputs(run.get("result"), missing)
                    result = _mark_unavailable_outputs(result, missing)
                    run["warnings"] = list(dict.fromkeys([*run.get("warnings", []), "此历史备份缺少部分输出，不能将缺失结果当作零样本或零错误。请从原项目重新导出。"] ))
                    run = _rewrite_output_paths(run, {value: None for value in missing})
                    if result_path.is_file():
                        atomic_json(result_path, _rewrite_output_paths(result, {value: None for value in missing}))
                for node in run.get("graph", {}).get("nodes", []):
                    params = node.get("parameters", {})
                    for key in ("workdir", "output_dir"):
                        if isinstance(params.get(key), str) and Path(params[key]).is_absolute():
                            params[key] = "outputs" if key == "output_dir" else "intermediates"
                if run.get("status") in {"queued", "running", "paused"}:
                    run.update({"status": "interrupted", "error": "导入的是运行快照，原进程不会继续运行。"})
                atomic_json(meta, run)
            return project
        except Exception:
            shutil.rmtree(destination, ignore_errors=True)
            raise
        finally:
            archive.close()
