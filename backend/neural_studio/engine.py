"""Real mini-batch graph execution, PyTorch learning, and sample-level observation."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass, replace, field
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import time
from typing import Callable

import numpy as np
import torch
from torch import nn

from .catalog import node_parameters, input_sources, node_ports
from .classification import empty_summary, count_result, route_label_key
from .data import Dataset, adapt_input_batch, load_dataset, preview_sample, project_path, scalar, validate_npz_file, align_datasets, artifact_directory
from .graph import compile_graph, execution_signature, validate_graph
from .networks import build_network, load_network, resolve_device, save_network, synchronize


class Cancelled(Exception):
    pass


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _safe_id(value):
    return hashlib.sha256(value.encode()).hexdigest()[:16]


def _read_json(path):
    path = Path(path)
    if path.stat().st_size > 4 * 1024 * 1024:
        raise ValueError("状态元数据过大。")
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(_json(value), encoding="utf-8")
    temporary.replace(path)


def _initial_stats(timing_scope="batch"):
    return {"queue_depth": 0, "active_samples": 0, "peak_queue_depth": 0, "peak_active_samples": 0, "processed_samples": 0,
            "mean_service_ms": 0., "p95_service_ms": 0., "last_service_ms": 0.,
            "timing_scope": timing_scope, "queue_semantics": "arrived_input_samples_not_consumed", "execution_model": "synchronous_topological_batches", "last_batch_size": 0,
            "amortized_ms_per_sample": 0., "p95_window_batches": 0}


@dataclass
class Batch:
    X: np.ndarray
    y: np.ndarray | None
    ids: list[str]
    packets: list[str]
    created: list[float]
    previews: list[dict]
    predictions: list | None = None
    probabilities: list | None = None
    fields: dict = field(default_factory=dict)
    origins: list = field(default_factory=list)
    parents: list = field(default_factory=list)
    class_labels: list | None = None
    score_kind: str | None = None
    classification_comparable: bool = True

    def __len__(self):
        return len(self.ids)

    def select(self, indices):
        indices = list(indices)
        return Batch(self.X[indices], self.y[indices] if self.y is not None else None,
                     [self.ids[i] for i in indices], [self.packets[i] for i in indices],
                     [self.created[i] for i in indices], [self.previews[i] for i in indices],
                     [self.predictions[i] for i in indices] if self.predictions is not None else None,
                     [self.probabilities[i] for i in indices] if self.probabilities is not None else None,
                     {key: value[indices] for key, value in self.fields.items()},
                     [self.origins[i] for i in indices] if self.origins else [],
                     [self.parents[i] for i in indices] if self.parents else [],
                     deepcopy(self.class_labels), self.score_kind, self.classification_comparable)


def combine_batches(streams, operation="concat"):
    """Join on identity, keeping every source packet and named field."""
    first = next(iter(streams.values()))
    aligned = {}
    for port, value in streams.items():
        if set(value.ids) != set(first.ids):
            raise ValueError("组合模块的各端口样本身份不一致，不能静默丢弃样本。")
        positions = {sid: i for i, sid in enumerate(value.ids)}
        aligned[port] = value.select([positions[sid] for sid in first.ids])
    arrays = [value.X for value in aligned.values()]
    if operation == "concat":
        values = np.concatenate([x.reshape(len(first), int(np.prod(x.shape[1:]))) for x in arrays], axis=1)
    else:
        if any(x.shape != arrays[0].shape for x in arrays):
            raise ValueError("逐元素组合要求各端口有相同的样本形状。")
        values = arrays[0].copy()
        for array in arrays[1:]:
            values = values + array if operation == "add" else values * array
    labels = next((x.y for x in aligned.values() if x.y is not None), None)
    if labels is not None and any(x.y is not None and not np.array_equal(x.y, labels) for x in aligned.values()):
        raise ValueError("同一样本的多路监督目标不一致；请只在目标来源提供标签。")
    return replace(first, X=values, y=labels, predictions=None, probabilities=None, class_labels=None, score_kind=None, classification_comparable=True,
                   fields={port: value.X for port, value in aligned.items()},
                   created=[min(value.created[i] for value in aligned.values()) for i in range(len(first))],
                   origins=[{port: (value.origins[i] if value.origins else {"sample_id": value.ids[i]}) for port, value in aligned.items()} for i in range(len(first))],
                   parents=[[value.packets[i] for value in aligned.values() if value.packets[i]] for i in range(len(first))])


class ExecutionContext:
    def __init__(self, request: dict, emit: Callable[[dict], None]):
        self.request = request
        self.project_dir = Path(request["project_dir"]).resolve()
        self.run_dir = Path(request["run_dir"]).resolve()
        if not self.run_dir.is_relative_to(self.project_dir):
            raise ValueError("运行目录必须位于当前项目内。")
        self.graph = deepcopy(request["graph"])
        self.nodes = {n["id"]: n for n in self.graph["nodes"]}
        self.settings = {"epochs": 8, "batch_size": 32, "learning_rate": 0.003, "seed": 42, "device": "cpu", "save_model": True, "training_replay": False, **request.get("settings", {})}
        self.mode = request["mode"]
        if not isinstance(self.settings["training_replay"], bool):
            raise ValueError("training_replay 必须是布尔值。")
        self.run_id = request["run_id"]
        self.display_nodes = request.get("display_nodes", {})
        self.callback = emit
        self.seq = 0
        self.packet_seq = 0
        self.phase = "train" if self.mode == "train" else "run"
        self.epoch = 0
        self.step = 0
        self.current_node = None
        self.stats = {nid: _initial_stats() for nid in self.nodes}
        self.capsule_nodes = defaultdict(set)
        for internal, outer in self.display_nodes.items():
            if internal in self.nodes:
                self.capsule_nodes[outer].add(internal)
        for outer in self.capsule_nodes:
            self.stats[outer] = {**_initial_stats("sum_internal_batch_service"),
                                 "queue_semantics": "boundary_unique_packets", "processed_semantics": "boundary_outputs"}
        self.capsule_batches = {}
        self.timings = {nid: deque(maxlen=1024) for nid in self.stats}
        self.service_total = defaultdict(float)
        self.service_calls = Counter()
        self.outgoing = defaultdict(list)
        self.display_input_ports = defaultdict(set)
        self.display_output_ports = defaultdict(set)
        for edge in self.graph["edges"]:
            self.outgoing[(edge["source"], edge["source_port"])].append(edge["target"])
            if edge.get("display_target_port"):
                self.display_input_ports[(edge["target"], edge["target_port"])].add(edge["display_target_port"])
            if edge.get("display_source_port"):
                self.display_output_ports[(edge["source"], edge["source_port"])].add(edge["display_source_port"])
        self.states = {}
        self.loaded = self._state_sources()
        self.handles = {}
        self.output_records = {}
        self.metrics_history = []
        self.phase_metrics = {}
        self.accumulators = {}
        self.batch_outputs = {}
        self.control_path = Path(request.get("control_path", self.run_dir / "control.json"))
        self.last_step_token = 0
        self.paused = False
        self.device = torch.device("cpu")
        self.algorithms = {}
        self.preparation_calls = []

    def _state_sources(self):
        result = deepcopy(self.request.get("initial_states", {}))
        saved_dir = self.request.get("model_dir")
        if saved_dir:
            directory = Path(saved_dir).resolve()
            if not directory.is_relative_to(self.project_dir):
                raise ValueError("当前项目的模型目录不能指向其他项目。")
            index = _read_json(directory / "index.json")
            if index.get("graph_signature") != execution_signature(self.graph):
                raise ValueError("当前网络或预处理结构已改变，和已保存模型不匹配。请重新训练并保存。")
            for nid, entry in index.get("states", {}).items():
                result[nid] = {"weights": str(project_path(directory, entry["weights"])), "metadata": str(project_path(directory, entry["metadata"]))}
        return result

    @property
    def sample_tracing(self) -> bool:
        return self.mode != "train" or self.settings["training_replay"] or self.phase in {"validation", "test"}

    def emit(self, kind, **fields):
        # Omitted sample observations never consume sequence IDs or reach the
        # worker pipe, live cache, temporary spool, or optional recording file.
        if not self.sample_tracing and kind.startswith("sample_"):
            return
        self.seq += 1
        nid = fields.get("node_id")
        event = {"schema_version": "0.2", "run_id": self.run_id, "seq": self.seq,
                 "timestamp": datetime.now(timezone.utc).isoformat(), "type": kind,
                 "mode": self.mode, "phase": self.phase, "epoch": self.epoch, "step": self.step, **fields}
        if nid in self.display_nodes:
            event["display_node_id"] = self.display_nodes[nid]
        for direction, ports in (("input", self.display_input_ports), ("output", self.display_output_ports)):
            key = (nid, event.get(direction + "_port"))
            if key in ports:
                names = sorted(ports[key])
                event["display_" + direction + "_ports"] = names
                if len(names) == 1:
                    event["display_" + direction + "_port"] = names[0]
        self.callback(event)

    def emit_stats(self, nid):
        self.emit("node_stats", node_id=nid, details=deepcopy(self.stats[nid]))

    def enqueue(self, nid, count):
        stat = self.stats[nid]
        stat["queue_depth"] += count
        stat["peak_queue_depth"] = max(stat["peak_queue_depth"], stat["queue_depth"])
        self.emit_stats(nid)

    def _capsule_batch(self, outer):
        if outer not in self.capsule_batches:
            self.capsule_batches[outer] = {"arrived": set(), "consumed": set(),
                                           "pending": set(self.capsule_nodes[outer]), "service_ms": 0.}
        return self.capsule_batches[outer]

    def _capsule_arrive(self, outer, packets):
        state = self._capsule_batch(outer)
        arrived = set(packets) - state["arrived"]
        state["arrived"].update(arrived)
        # A capsule may broadcast its one external input to multiple internal
        # entries. Those copies are one boundary arrival, not multiple samples.
        if arrived:
            stat = self.stats[outer]
            stat["queue_depth"] += len(arrived)
            stat["peak_queue_depth"] = max(stat["peak_queue_depth"], stat["queue_depth"])
            self.emit_stats(outer)

    def _capsule_begin(self, nid, packets):
        outer = self.display_nodes.get(nid)
        if outer is None:
            return
        state = self._capsule_batch(outer)
        consumed = (set(packets) & state["arrived"]) - state["consumed"]
        if consumed:
            state["consumed"].update(consumed)
            stat = self.stats[outer]
            stat["queue_depth"] -= len(consumed)
            stat["active_samples"] += len(consumed)
            stat["peak_active_samples"] = max(stat["peak_active_samples"], stat["active_samples"])
            self.emit_stats(outer)

    def _record_service(self, nid, duration, batch_size):
        self.timings[nid].append(duration)
        self.service_total[nid] += duration
        self.service_calls[nid] += 1
        self.stats[nid].update(last_service_ms=duration,
                               mean_service_ms=self.service_total[nid] / self.service_calls[nid],
                               p95_service_ms=float(np.percentile(self.timings[nid], 95)),
                               p95_window_batches=len(self.timings[nid]), last_batch_size=batch_size,
                               amortized_ms_per_sample=duration / batch_size if batch_size else 0.)

    def _capsule_finish(self, nid, duration):
        outer = self.display_nodes.get(nid)
        if outer is None:
            return
        state = self._capsule_batch(outer)
        state["service_ms"] += duration
        state["pending"].discard(nid)
        if not state["pending"]:
            self.stats[outer]["active_samples"] = 0
            self._record_service(outer, state["service_ms"], len(state["arrived"]))
            self.emit_stats(outer)

    def checkpoint(self, consume_step=True):
        while True:
            if self.control_path.exists():
                control = _read_json(self.control_path)
            else:
                control = {"state": "running", "step_token": 0}
            state = control.get("state", "running")
            if state == "cancelled":
                raise Cancelled("用户取消了运行。")
            if not consume_step:
                return  # No batch remains: finalization must not consume a fictitious step.
            if state == "paused":
                if not self.paused:
                    self.paused = True
                    self.emit("run_paused", details={"safe_point": "batch_boundary"})
                token = int(control.get("step_token", 0))
                if token > self.last_step_token:
                    self.last_step_token += 1
                    self.emit("run_resumed", details={"single_batch": True, "step_token": self.last_step_token})
                    self.paused = False
                    return
                time.sleep(0.04)
                continue
            # Resume supersedes queued single-step requests. They must not leak
            # into a later pause as unrequested batches.
            self.last_step_token = max(self.last_step_token, int(control.get("step_token", 0)))
            if self.paused:
                self.paused = False
                self.emit("run_resumed", details={"safe_point": "batch_boundary"})
            return

    def _load_metadata(self, nid):
        entry = self.loaded.get(nid)
        if not entry:
            return None
        metadata = _read_json(entry["metadata"])
        if metadata.get("type") != self.nodes[nid]["type"]:
            raise ValueError("保存状态类型与模块类型不匹配。")
        return metadata

    def prepare(self, training: Dataset | None, reference: Dataset):
        """Fit training-only transforms and construct networks using actual shapes.

        This pass is setup, not a fake training pass: networks only receive two
        zero-valued shape probes. No validation/test data fits parameters.
        """
        check = validate_graph(self.graph, self.mode, self.request["datasets"], model_available=bool(self.loaded))
        if not check["valid"]:
            raise ValueError("；".join(x["message"] for x in check["errors"]))
        batch_size = self.settings["batch_size"]
        epochs = self.settings["epochs"]
        seed = self.settings["seed"]
        learning_rate = self.settings["learning_rate"]
        if type(batch_size) is not int or not 1 <= batch_size <= 1024:
            raise ValueError("批次大小需要 1 到 1024 的整数。")
        if type(epochs) is not int or not 1 <= epochs <= 1000:
            raise ValueError("训练轮数需要 1 到 1000 的整数。")
        if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
            raise ValueError("随机种子需要 0 到 2^32-1 的整数。")
        if isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or not 0 < learning_rate <= 1:
            raise ValueError("学习率需要大于 0 且不超过 1。")
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.device = resolve_device(self.settings["device"])
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        flow, labels = {}, {}
        base = training if training is not None else reference
        for nid in check["order"]:
            self.current_node = nid
            node = self.nodes[nid]
            typ, p = node["type"], node_parameters(node)
            if typ == "input":
                source_values = {item["port"]: base[(nid, item["port"])] for item in input_sources(node)}
                values = {port: adapt_input_batch(data.X, next(x["sample_mode"] for x in input_sources(node) if x["port"] == port)) for port, data in source_values.items()}
                target = next((data.y for data in source_values.values() if data.y is not None), None)
                if p.get("input_mode") == "combined":
                    values = {"out": np.concatenate([x.reshape(len(x), -1) for x in values.values()], axis=1)}
                flow[nid] = values
                labels[nid] = {port: target if p.get("input_mode") == "combined" else source_values[port].y for port in values}
                continue
            incoming = [edge for edge in self.graph["edges"] if edge["target"] == nid]
            inputs = {edge["target_port"]: flow[edge["source"]][edge["source_port"]] for edge in incoming}
            target = next((labels[e["source"]][e["source_port"]] for e in incoming if labels[e["source"]][e["source_port"]] is not None), None)
            X = next(iter(inputs.values()))
            if typ == "combine":
                arrays = [inputs[port] for port in p["ports"]]
                if p["operation"] == "concat":
                    flow[nid] = {"out": np.concatenate([x.reshape(len(x), -1) for x in arrays], axis=1)}
                else:
                    if any(x.shape != arrays[0].shape for x in arrays):
                        raise ValueError("逐元素组合要求各端口样本形状相同。")
                    flow[nid] = {"out": np.add.reduce(arrays) if p["operation"] == "add" else np.multiply.reduce(arrays)}
            elif typ == "custom_algorithm":
                from .custom_modules import build_algorithm
                algorithm = build_algorithm(p["source"], p.get("config", {}), p.get("input_ports", ["in"]), p.get("output_ports", ["out"]))
                self.algorithms[nid] = algorithm
                prepared_at = time.perf_counter()
                flow[nid] = algorithm.invoke(inputs)
                preparation = {"purpose": "shape_validation_and_training_transform_fit", "data_phase": "train" if training is not None else "run", "samples": len(X), "counts_as_training": False, "elapsed_ms": (time.perf_counter() - prepared_at) * 1000}
                self.preparation_calls.append({"node_id": nid, **preparation})
                self.emit("preparation_step", node_id=nid, details=preparation)
            elif typ == "normalize":
                metadata = self._load_metadata(nid)
                frozen = self.mode == "run" or bool(p.get("frozen"))
                if p["method"] == "standard":
                    if p.get("frozen") and metadata is None:
                        raise ValueError("此标准化模块已选择冻结，但没有已拟合状态。请先训练并保存，或取消冻结。")
                    if metadata and frozen:
                        if metadata.get("method") != "standard" or metadata.get("input_shape") != list(X.shape[1:]):
                            raise ValueError("标准化状态的形状或方法不匹配。")
                        validate_npz_file(self.loaded[nid]["weights"])
                        with np.load(self.loaded[nid]["weights"], allow_pickle=False) as state:
                            mean, scale = state["mean"].copy(), state["scale"].copy()
                        if mean.shape != X.shape[1:] or scale.shape != X.shape[1:] or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
                            raise ValueError("标准化状态不合法。")
                    else:
                        if training is None:
                            raise ValueError("没有已拟合的标准化状态，请先训练并保存。")
                        mean = X.mean(axis=0, dtype=np.float64).astype(np.float32)
                        scale = X.std(axis=0, dtype=np.float64).astype(np.float32)
                        scale[scale < 1e-8] = 1.
                    self.states[nid] = {"type": typ, "method": "standard", "mean": mean, "scale": scale, "input_shape": list(X.shape[1:])}
                    values = (X - mean) / scale
                else:
                    if metadata and metadata.get("divisor") != p["divisor"]:
                        raise ValueError("已保存归一化除数与当前设置不同。")
                    self.states[nid] = {"type": typ, "method": "divide", "divisor": p["divisor"], "input_shape": list(X.shape[1:])}
                    values = X / p["divisor"]
                flow[nid] = {"out": np.asarray(values, dtype=np.float32)}
            elif typ == "flatten":
                flow[nid] = {"out": X.reshape(len(X), -1)}
            elif typ == "network":
                metadata = self._load_metadata(nid)
                if p.get("frozen") and metadata is None:
                    raise ValueError("此网络已选择冻结，但没有已保存权重。请先训练并保存，或取消冻结。")
                task = p["task"]
                if metadata:
                    if metadata.get("task") != task or metadata.get("architecture") != p["architecture"] or metadata.get("input_shape") != list(X.shape[1:]):
                        raise ValueError("所选模块权重的任务、结构或输入形状与当前画布不匹配。")
                    classes = metadata.get("classes", [])
                    output_size = metadata["output_size"]
                elif task == "classification":
                    if training is None or target is None or target.ndim != 1:
                        raise ValueError("分类训练需要一维类别标签。")
                    classes = [scalar(v) for v in np.unique(target)]
                    if not 2 <= len(classes) <= 1000:
                        raise ValueError("分类训练需要 2 到 1000 个类别。")
                    output_size = len(classes)
                else:
                    classes = []
                    if training is None or target is None or not np.issubdtype(target.dtype, np.number):
                        raise ValueError("回归训练需要数值标签。")
                    output_size = 1 if target.ndim == 1 else target.shape[1]
                if self.mode == "run" and not metadata:
                    raise ValueError("网络缺少已保存权重，请先训练并保存。")
                if p.get("implementation") == "python":
                    from .networks import build_custom_network
                    model = build_custom_network(list(X.shape[1:]), p["source"], output_size, p.get("config", {}))
                else:
                    model = build_network(list(X.shape[1:]), p["architecture"], output_size)
                if metadata:
                    load_network(model, Path(self.loaded[nid]["weights"]))
                model.to(self.device)
                frozen = bool(p.get("frozen"))
                state = {"type": typ, "model": model, "task": task, "classes": classes, "output_size": output_size, "input_shape": list(X.shape[1:]), "architecture": deepcopy(p["architecture"]), "frozen": frozen}
                state.update({key: deepcopy(p[key]) for key in ("implementation", "source", "config") if key in p})
                if metadata and any(metadata.get(key) != state.get(key) for key in ("implementation", "source", "config")):
                    raise ValueError("自定义模型实现与保存的权重不一致。")
                if self.mode == "train" and not frozen:
                    state["optimizer"] = torch.optim.Adam(model.parameters(), lr=learning_rate)
                self.states[nid] = state
                # Downstream shape and deterministic transforms can be validated
                # without a whole-dataset network forward during setup.
                flow[nid] = {"out": np.zeros((len(X), output_size), dtype=np.float32)}
            elif typ == "adapt":
                flow[nid] = {"out": np.zeros((len(X), 1), dtype=np.float32) if p.get("adapter") == "argmax" else X}
            elif typ == "route":
                flow[nid] = {port["name"]: X for port in node_ports(node, "outputs")}
            elif typ == "output":
                flow[nid] = {}
            else:
                raise ValueError(f"未展开或不支持的模块类型：{typ}")
            labels[nid] = {port: target for port in flow[nid]}
        self.current_node = None

    def _new_packet(self):
        self.packet_seq += 1
        return f"{self.run_id}:p{self.packet_seq}"

    def _emit_output(self, nid, port, batch, old_packets):
        packets = []
        boundary = nid in self.display_nodes and any(self.display_nodes.get(target, target) != self.display_nodes[nid] for target in self.outgoing[(nid, port)])
        for i, sid in enumerate(batch.ids):
            packet = self._new_packet()
            packets.append(packet)
            if not self.sample_tracing:
                continue
            detail = {"module_boundary_output": True} if boundary else {}
            if batch.origins:
                detail["origins"] = batch.origins[i]
            if batch.fields:
                detail["fields"] = {key: preview_sample(value[i]) for key, value in batch.fields.items()}
            if batch.predictions is not None:
                detail["prediction"] = batch.predictions[i]
            self.emit("sample_emitted", node_id=nid, sample_id=sid, packet_id=packet,
                      parent_packet_ids=batch.parents[i] if batch.parents else ([old_packets[i]] if old_packets[i] else []), output_port=port,
                      preview=preview_sample(batch.X[i]), details=detail)
        result = replace(batch, packets=packets, parents=[])
        if boundary:
            outer = self.display_nodes[nid]
            self.stats[outer]["processed_samples"] += len(result)
        for target in self.outgoing[(nid, port)]:
            self.enqueue(target, len(result))
            outer = self.display_nodes.get(target)
            if outer is not None and outer != self.display_nodes.get(nid):
                self._capsule_arrive(outer, packets)
        return result

    def _prediction_details(self, batch, i):
        prediction = batch.predictions[i] if batch.predictions is not None else None
        truth = scalar(batch.y[i]) if batch.y is not None and batch.y.ndim == 1 else (batch.y[i].tolist() if batch.y is not None else None)
        detail = {"prediction": prediction, "truth": truth, "correct": None}
        if truth is not None and prediction is not None and not isinstance(prediction, list) and batch.classification_comparable:
            detail["correct"] = bool(prediction == truth)
        if not batch.classification_comparable:
            detail["correctness_reason"] = "adapted_numeric_result_not_class_label"
        if batch.probabilities is not None:
            detail["probabilities"] = batch.probabilities[i][:20]
        return detail

    def _network(self, nid, p, batch):
        state = self.states[nid]
        if not len(batch):
            return replace(batch, X=np.empty((0, state["output_size"]), dtype=np.float32), predictions=[], probabilities=[] if state["task"] == "classification" else None,
                           class_labels=deepcopy(state["classes"]) if state["task"] == "classification" else None,
                           score_kind="probabilities" if state["task"] == "classification" else None, classification_comparable=True)
        train = self.phase == "train" and not state["frozen"]
        model = state["model"]
        model.train(train)
        tensor = torch.from_numpy(np.ascontiguousarray(batch.X)).to(self.device)
        if list(tensor.shape[1:]) != state["input_shape"]:
            raise ValueError(f"输入形状 {list(tensor.shape[1:])} 与网络需要的 {state['input_shape']} 不一致。")
        loss = None
        with torch.set_grad_enabled(train):
            logits = model(tensor)
            if not torch.isfinite(logits).all():
                raise ValueError("网络输出出现非有限值，请检查输入、学习率或网络结构。")
            if state["task"] == "classification":
                probabilities = torch.softmax(logits.detach(), dim=1).cpu().numpy()
                indices = probabilities.argmax(axis=1)
                predictions = [state["classes"][int(x)] for x in indices]
                if batch.y is not None:
                    mapping = {v: i for i, v in enumerate(state["classes"])}
                    try:
                        encoded = [mapping[scalar(y)] for y in batch.y]
                    except (KeyError, TypeError) as exc:
                        raise ValueError("数据中含训练时未见过或形状不正确的类别标签。") from exc
                    target = torch.tensor(encoded, dtype=torch.long, device=self.device)
                    loss = nn.functional.cross_entropy(logits, target)
                result = replace(batch, X=probabilities.astype(np.float32), predictions=predictions, probabilities=probabilities.tolist(),
                                 class_labels=deepcopy(state["classes"]), score_kind="probabilities", classification_comparable=True)
            else:
                numerical = logits.detach().cpu().numpy()
                predictions = [float(x[0]) if len(x) == 1 else x.tolist() for x in numerical]
                if batch.y is not None:
                    try:
                        labels = np.asarray(batch.y, dtype=np.float32).reshape(len(batch), -1)
                    except ValueError as exc:
                        raise ValueError("回归标签必须是数值。") from exc
                    if labels.shape != numerical.shape:
                        raise ValueError("回归标签的维度与网络输出不一致。")
                    target = torch.from_numpy(labels).to(self.device)
                    loss = nn.functional.mse_loss(logits, target)
                result = replace(batch, X=numerical.astype(np.float32), predictions=predictions, probabilities=None, class_labels=None, score_kind=None, classification_comparable=True)
            if train:
                if loss is None:
                    raise ValueError("训练批次没有标签。")
                if not torch.isfinite(loss):
                    raise ValueError("训练损失不是有限值。")
                state["optimizer"].zero_grad(set_to_none=True)
                loss.backward()
                state["optimizer"].step()
        acc = self.accumulators.setdefault(nid, {"task": state["task"], "n": 0, "labelled": 0, "loss_sum": 0., "correct": 0, "absolute_sum": 0., "squared_sum": 0., "target_elements": 0})
        acc["n"] += len(batch)
        if loss is not None:
            acc["loss_sum"] += float(loss.detach().cpu()) * len(batch)
            acc["labelled"] += len(batch)
            if state["task"] == "classification":
                acc["correct"] += sum(pred == scalar(truth) for pred, truth in zip(result.predictions, batch.y))
            else:
                delta = result.X - np.asarray(batch.y, dtype=np.float32).reshape(len(batch), -1)
                acc["absolute_sum"] += float(np.abs(delta).sum())
                acc["squared_sum"] += float(np.square(delta).sum())
                acc["target_elements"] += delta.size
        return result

    def invoke(self, nid, typ, p, streams, external):
        self.current_node = nid
        if typ == "input":
            streams = {item["port"]: external[(nid, item["port"])] for item in input_sources(self.nodes[nid])}
        batch = next(iter(streams.values()))
        n = len(batch)
        input_count = sum(len(value) for value in streams.values())
        stat = self.stats[nid]
        stat["queue_depth"] = max(0, stat["queue_depth"] - input_count)
        stat["active_samples"] = n
        stat["peak_active_samples"] = max(stat["peak_active_samples"], n)
        self._capsule_begin(nid, [packet for value in streams.values() for packet in value.packets])
        self.emit_stats(nid)
        self.emit("node_started", node_id=nid, details={"batch_size": n, "input_samples": input_count})
        if typ != "input" and self.sample_tracing:
            for input_port, value in streams.items():
                for i, sid in enumerate(value.ids):
                    self.emit("sample_entered", node_id=nid, sample_id=sid, packet_id=value.packets[i], input_port=input_port, preview=preview_sample(value.X[i]), details={"prediction": value.predictions[i]} if value.predictions is not None else {})
        synchronize(self.device)
        started = time.perf_counter()
        if typ == "input":
            layouts = {item["port"]: item["sample_mode"] for item in input_sources(self.nodes[nid])}
            outputs = {port: replace(value, X=adapt_input_batch(value.X, layouts[port])) for port, value in streams.items()}
            if p.get("input_mode") == "combined":
                outputs = {"out": combine_batches(outputs)}
        elif typ == "combine":
            outputs = {"out": combine_batches({port: streams[port] for port in p["ports"]}, p["operation"])}
        elif typ == "custom_algorithm":
            reference = combine_batches(streams) if len(streams) > 1 else batch
            arrays = self.algorithms[nid].invoke({port: value.X for port, value in streams.items()})
            outputs = {port: replace(reference, X=value, predictions=None, probabilities=None, class_labels=None, score_kind=None, classification_comparable=True) for port, value in arrays.items()}
        elif typ == "normalize":
            state = self.states[nid]
            values = batch.X / state["divisor"] if state["method"] == "divide" else (batch.X - state["mean"]) / state["scale"]
            if not np.isfinite(values).all():
                raise ValueError("归一化后出现非有限值。")
            outputs = {"out": replace(batch, X=np.asarray(values, dtype=np.float32), probabilities=None,
                                      score_kind="scores" if batch.score_kind in {"probabilities", "scores"} else batch.score_kind)}
        elif typ == "flatten":
            width = int(np.prod(batch.X.shape[1:]))
            outputs = {"out": replace(batch, X=batch.X.reshape(n, width))}
        elif typ == "network":
            outputs = {"out": self._network(nid, p, batch)}
        elif typ == "adapt":
            outputs = {"out": self._adapt_output(p, batch)}
        elif typ == "route":
            if batch.predictions is None:
                raise ValueError("类别分流输入中没有预测结果。")
            classes = p["classes"]
            matching = p.get("label_matching", "exact")
            class_keys = [route_label_key(label, matching) for label in classes]
            prediction_keys = [route_label_key(prediction, matching) for prediction in batch.predictions]
            if p.get("mode") == "per_class":
                if any(pred not in class_keys for pred in prediction_keys):
                    raise ValueError("预测类别未列入分发配置；请检查类别值和标签类型，数字字符串可明确选择数字字符兼容。未匹配样本不会被静默丢弃。")
                outputs = {f"class_{index}": batch.select(i for i, pred in enumerate(prediction_keys) if pred == label) for index, label in enumerate(class_keys)}
            else:
                matched = [i for i, pred in enumerate(prediction_keys) if pred in class_keys]
                others = [i for i, pred in enumerate(prediction_keys) if pred not in class_keys]
                outputs = {"match": batch.select(matched), "other": batch.select(others)}
        elif typ == "output":
            batch = self._adapt_output(p, batch)
            self._write_output(nid, p, batch)
            self.batch_outputs[nid] = batch
            outputs = {}
        else:
            raise ValueError(f"不支持的模块：{typ}")
        synchronize(self.device)
        duration = (time.perf_counter() - started) * 1000
        if self.sample_tracing and typ in {"network", "route", "adapt"}:
            decision_batch = batch if typ == "route" else outputs["out"]
            for i, sid in enumerate(decision_batch.ids):
                detail = self._prediction_details(decision_batch, i)
                if typ == "network":
                    if self.states[nid]["task"] == "regression":
                        detail["correct"] = None
                    detail["model_state"] = "before_update" if self.phase == "train" and not self.states[nid]["frozen"] else "frozen_forward"
                    detail["batch_service_ms"] = duration
                    port = "out"
                elif typ == "route":
                    key = route_label_key(decision_batch.predictions[i], p.get("label_matching", "exact"))
                    port = f"class_{class_keys.index(key)}" if p.get("mode") == "per_class" else ("match" if key in class_keys else "other")
                    detail.update(rule="prediction equals class" if p.get("mode") == "per_class" else "prediction in classes", classes=p["classes"], selected_port=port, label_matching=p.get("label_matching", "exact"))
                else:
                    port = "out"
                    detail.update(adapter=p.get("adapter"), batch_service_ms=duration)
                self.emit("sample_decided", node_id=nid, sample_id=sid, packet_id=decision_batch.packets[i], output_port=port, preview=preview_sample(decision_batch.X[i]), details=detail)
        emitted = {}
        for port, value in outputs.items():
            emitted[port] = self._emit_output(nid, port, value, value.packets)
            if p.get("workdir") and len(value):
                folder = artifact_directory(self.project_dir, p["workdir"]) / self.run_id / _safe_id(nid)
                folder.mkdir(parents=True, exist_ok=True)
                arrays = {"X": value.X, "ids": np.asarray(value.ids, dtype=str)}
                if value.y is not None:
                    arrays["y"] = value.y
                np.savez_compressed(folder / f"{self.phase}-e{self.epoch}-s{self.step}-{port}.npz", **arrays)
        stat = self.stats[nid]
        stat.update(active_samples=0, processed_samples=stat["processed_samples"] + n)
        self._record_service(nid, duration, n)
        self.emit("node_finished", node_id=nid, details={"batch_size": n, "service_ms": duration, "timing_scope": "batch", "output_counts": {k: len(v) for k, v in emitted.items()}})
        self.emit_stats(nid)
        self._capsule_finish(nid, duration)
        return emitted

    def _adapt_output(self, p, batch):
        adapter = p.get("adapter", "identity")
        if adapter == "identity":
            return batch
        values = batch.X.reshape(len(batch), int(np.prod(batch.X.shape[1:])))
        if not len(batch):
            return batch
        if batch.score_kind == "class_indices":
            if adapter == "argmax":
                return batch
            if adapter == "softmax":
                raise ValueError("当前数据已经是类别索引，不能再当作类别分数执行 Softmax；请连接适配前的分数输出。")
        def labelled_predictions(indices):
            if batch.class_labels is None:
                return indices.tolist()
            if len(batch.class_labels) != values.shape[1]:
                raise ValueError("类别映射与分数列数不一致，无法可靠判断类别。")
            return [batch.class_labels[int(index)] for index in indices]
        if adapter == "softmax":
            if batch.score_kind != "probabilities":
                shifted = values - values.max(axis=1, keepdims=True)
                values = np.exp(shifted); values /= values.sum(axis=1, keepdims=True)
            return replace(batch, X=values, probabilities=values.tolist(), predictions=labelled_predictions(values.argmax(axis=1)), score_kind="probabilities")
        if adapter == "argmax":
            indices = values.argmax(axis=1)
            predictions = labelled_predictions(indices)
            values = indices.astype(np.float32).reshape(-1, 1)
            return replace(batch, X=values, predictions=predictions, probabilities=None, score_kind="class_indices")
        else:
            converted = (values >= p.get("threshold", .5)).astype(np.float32)
            predictions = [float(x[0]) if len(x) == 1 else x.tolist() for x in converted]
            values = converted
        return replace(batch, X=values, predictions=predictions, probabilities=None, class_labels=None, score_kind=None,
                       classification_comparable=batch.classification_comparable and batch.class_labels is None)

    def _write_output(self, nid, p, batch):
        if len(batch) and p["task"] in {"classification", "regression"} and batch.predictions is None:
            raise ValueError("此输出配置需要预测结果；请连接网络，或把输出选择为原始数值。")
        key = (nid, self.phase, self.epoch)
        if key not in self.handles:
            folder = artifact_directory(self.project_dir, p["output_dir"]) / self.run_id / _safe_id(nid)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{self.phase}-epoch-{self.epoch}.{p['format']}"
            handle = path.open("x", encoding="utf-8", newline="")
            writer = None
            if p["format"] == "csv":
                writer = csv.DictWriter(handle, fieldnames=["sample_id", "phase", "epoch", "step", "prediction", "truth", "correct", "correctness_reason", "latency_ms", "values", "origins", "preview"])
                writer.writeheader()
            self.handles[key] = (handle, writer)
            self.output_records[key] = {"node_id": nid, "task": p["task"], "class_label": p.get("class_label"), "path": str(path.relative_to(self.project_dir)) if path.is_relative_to(self.project_dir) else str(path), **empty_summary(self.phase, self.epoch)}
        handle, writer = self.handles[key]
        for i, sid in enumerate(batch.ids):
            detail = self._prediction_details(batch, i)
            if p["task"] != "classification":
                detail["correct"] = None
            latency = (time.perf_counter() - batch.created[i]) * 1000
            row = {"sample_id": sid, "phase": self.phase, "epoch": self.epoch, "step": self.step,
                   "prediction": detail["prediction"], "truth": detail["truth"], "correct": detail["correct"], "correctness_reason": detail.get("correctness_reason"),
                   "latency_ms": latency, "values": batch.X[i].tolist() if p["task"] == "values" else None, "origins": batch.origins[i] if batch.origins else {}, "preview": batch.previews[i] if p["task"] == "classification" else None}
            if writer:
                writer.writerow({k: _json(v) if isinstance(v, (dict, list)) else v for k, v in row.items()})
            else:
                handle.write(_json(row) + "\n")
            count_result(self.output_records[key], detail["correct"], truth_available=detail["truth"] is not None)
            if self.sample_tracing:
                self.emit("sample_decided", node_id=nid, sample_id=sid, packet_id=batch.packets[i], input_port="in",
                          preview=batch.previews[i], details={**detail, "output": p["task"], "latency_ms": latency, "end_to_end_ms": latency,
                          "latency_scope": "batch_pipeline_including_wait", "latency_definition": "sample admission to output including batch compute, wait and observation overhead", "origins": batch.origins[i] if batch.origins else {}, "path": self.output_records[key]["path"]})
        handle.flush()
        self.stats[nid]["output_summary"] = deepcopy(self.output_records[key])

    def run_phase(self, data, phase, epoch, execute_batch):
        self.phase, self.epoch = phase, epoch
        self.accumulators = {}
        indices = np.arange(len(next(iter(data.values())).X))
        if phase == "train":
            np.random.default_rng(self.settings["seed"] + epoch).shuffle(indices)
        size = self.settings["batch_size"]
        for step, start in enumerate(range(0, len(indices), size), 1):
            self.checkpoint()
            self.step = step
            chosen = indices[start:start + size]
            created = time.perf_counter()
            batches = {}
            for key, source_data in data.items():
                batches[key] = Batch(source_data.X[chosen], source_data.y[chosen] if source_data.y is not None else None,
                          [source_data.sample_ids[int(i)] for i in chosen], [""] * len(chosen), [created] * len(chosen),
                          [preview_sample(source_data.X[int(i)]) for i in chosen],
                          origins=[{"input_node_id": key[0], "source_port": key[1], "sample_id": source_data.metadata.get("source_sample_ids", source_data.sample_ids)[int(i)], "identity_semantics": source_data.metadata.get("id_semantics", "explicit") } for i in chosen])
            self.batch_outputs = {}
            self.capsule_batches = {}
            for (source, _), batch in batches.items():
                self.enqueue(source, len(batch))
            execute_batch(self, batches)
        emitted_metrics = []
        for nid, acc in self.accumulators.items():
            count = acc["labelled"]
            metric = {"phase": phase, "epoch": epoch, "node_id": nid, "samples": acc["n"], "labelled_samples": count,
                      "loss": acc["loss_sum"] / count if count else None}
            if acc["task"] == "classification":
                metric["accuracy"] = acc["correct"] / count if count else None
            else:
                elements = acc["target_elements"]
                metric["mae"] = acc["absolute_sum"] / elements if elements else None
                metric["rmse"] = (acc["squared_sum"] / elements) ** .5 if elements else None
            self.metrics_history.append(metric)
            emitted_metrics.append(metric)
            self.emit("epoch_metrics", node_id=nid, details=metric)
        if emitted_metrics:
            self.phase_metrics[phase] = emitted_metrics[-1]
        return emitted_metrics

    def save_states(self):
        directory = self.run_dir / "model"
        directory.mkdir(parents=True, exist_ok=True)
        index = {"format_version": "0.2", "graph_signature": execution_signature(self.graph), "states": {}, "run_id": self.run_id, "epoch": self.settings["epochs"]}
        for nid, state in self.states.items():
            stem = _safe_id(nid)
            weight_file, meta_file = f"{stem}.npz", f"{stem}.json"
            if state["type"] == "network":
                save_network(state["model"], directory / weight_file)
                meta = {key: deepcopy(state[key]) for key in ("type", "task", "classes", "output_size", "input_shape", "architecture", "implementation", "source", "config") if key in state}
            elif state["method"] == "standard":
                np.savez_compressed(directory / weight_file, mean=state["mean"], scale=state["scale"])
                meta = {key: deepcopy(state[key]) for key in ("type", "method", "input_shape")}
            else:
                np.savez_compressed(directory / weight_file, divisor=np.asarray(state["divisor"]))
                meta = {key: deepcopy(state[key]) for key in ("type", "method", "input_shape", "divisor")}
            _atomic_json(directory / meta_file, meta)
            index["states"][nid] = {"weights": weight_file, "metadata": meta_file}
        _atomic_json(directory / "index.json", index)
        self.emit("model_saved", details={"path": str(directory.relative_to(self.project_dir)), "epoch": self.settings["epochs"], "selection": "final_epoch"})
        return str(directory.relative_to(self.project_dir))

    def close(self):
        for handle, _ in self.handles.values():
            handle.close()


def execute(request: dict, emit: Callable[[dict], None]):
    started = time.perf_counter()
    ctx = None
    try:
        ctx = ExecutionContext(request, emit)
        ctx.run_dir.mkdir(parents=True, exist_ok=True)
        ctx.emit("run_started", details={"node_count": len(ctx.nodes), "mode": ctx.mode, "queue_semantics": "arrived_not_consumed", "timing_scope": "batch"})
        check = validate_graph(ctx.graph, ctx.mode, request["datasets"], model_available=bool(ctx.loaded))
        if not check["valid"]:
            problem = check["errors"][0]
            ctx.current_node = problem.get("node_id")
            raise ValueError("；".join(x["message"] for x in check["errors"]))
        by_dataset = {x["id"]: x for x in request["datasets"]}
        sources = [(node, item) for node in ctx.graph["nodes"] if node["type"] == "input" for item in input_sources(node)]
        alignment_modes = {node_parameters(node).get("alignment", "sample_id") for node, _ in sources}
        if len(alignment_modes) > 1:
            raise ValueError("同一画布的输入必须采用一致的样本对齐规则。")
        def load_phase(phase):
            field_name = phase + "_dataset"
            configured = [bool(item.get(field_name)) for _, item in sources]
            if not any(configured):
                return None
            if not all(configured):
                raise ValueError(f"{phase} 阶段需要为每个独立来源配置地址，或全部不启用该阶段。")
            loaded = {}
            for node, item in sources:
                ctx.current_node = node["id"]
                loaded[(node["id"], item["port"])] = load_dataset(ctx.project_dir, by_dataset[item[field_name]], False)
            return align_datasets(loaded, next(iter(alignment_modes)))
        train = load_phase("train") if ctx.mode == "train" else None
        validation = load_phase("validation") if ctx.mode == "train" else None
        test = load_phase("test") if ctx.mode == "train" else None
        reference = train if train is not None else load_phase("run")
        if reference is None:
            raise ValueError("本次运行缺少输入数据。")
        for phase_data in (validation, test):
            if phase_data is not None:
                for node, item in sources:
                    key = (node["id"], item["port"])
                    if adapt_input_batch(reference[key].X, item["sample_mode"]).shape[1:] != adapt_input_batch(phase_data[key].X, item["sample_mode"]).shape[1:]:
                        raise ValueError("同一路来源在训练、验证和测试阶段的样本形状必须一致。")
        ctx.prepare(train, reference)
        source_code = compile_graph(ctx.graph)
        (ctx.run_dir / "generated_plan.py").write_text(source_code, encoding="utf-8")
        namespace = {"__name__": "neural_studio_generated"}
        exec(compile(source_code, "<neural-workflow>", "exec"), namespace)
        execute_batch = namespace["execute_batch"]
        if ctx.mode == "train":
            for epoch in range(1, ctx.settings["epochs"] + 1):
                ctx.run_phase(train, "train", epoch, execute_batch)
                if validation is not None:
                    ctx.run_phase(validation, "validation", epoch, execute_batch)
            if test is not None:
                ctx.run_phase(test, "test", ctx.settings["epochs"], execute_batch)
        else:
            ctx.run_phase(reference, "run", 0, execute_batch)
        ctx.checkpoint(consume_step=False)
        model_dir = ctx.save_states() if ctx.mode == "train" and ctx.settings.get("save_model", True) else None
        result = {"mode": ctx.mode, "metrics": {**ctx.phase_metrics, "history": ctx.metrics_history},
                  "model_saved": model_dir is not None, "model_dir": model_dir,
                  "outputs": list(ctx.output_records.values()), "sample_count": len(next(iter(reference.values())).X),
                  "node_stats": deepcopy(ctx.stats), "elapsed_ms": (time.perf_counter() - started) * 1000,
                  "device": str(ctx.device), "preparation_calls": ctx.preparation_calls, "graph_signature": execution_signature(ctx.graph)}
        _atomic_json(ctx.run_dir / "result.json", result)
        ctx.emit("run_finished", details={"elapsed_ms": result["elapsed_ms"], "model_saved": result["model_saved"], "sample_count": result["sample_count"]})
        result["event_count"] = ctx.seq
        _atomic_json(ctx.run_dir / "result.json", result)
        return result
    except Cancelled as exc:
        if ctx:
            ctx.emit("run_cancelled", details={"message": str(exc), "safe_point": "batch_boundary"})
            result = {"mode": ctx.mode, "cancelled": True, "model_saved": False, "model_dir": None,
                      "metrics": {**ctx.phase_metrics, "history": ctx.metrics_history}, "outputs": list(ctx.output_records.values()),
                      "node_stats": ctx.stats, "event_count": ctx.seq}
            _atomic_json(ctx.run_dir / "result.json", result)
            return result
        raise
    except Exception as exc:
        if ctx:
            ctx.emit("run_failed", node_id=ctx.current_node, details={"error": str(exc)[:2000], "error_type": type(exc).__name__})
        raise
    finally:
        if ctx:
            ctx.close()

