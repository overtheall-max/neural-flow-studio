"""Subprocess execution, truthful event transport, control, and optional recording."""
from __future__ import annotations

from collections import OrderedDict, deque
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import tempfile
import time
from typing import Any
import uuid

from .projects import (ConflictError, ProjectError, ProjectStore, atomic_json, contained_path,
                       identifier, read_json, sanitize_settings, utc_now)
from .registry import ModuleRegistry

ACTIVE_STATUSES = {"queued", "running", "paused"}
MAX_EVENTS = 12000
MAX_MEMORY_RUNS = 24


def worker_command(request: Path) -> list[str]:
    """A frozen executable is a dispatcher, not a Python interpreter."""
    mode = ["--worker"] if getattr(sys, "frozen", False) else ["-m", "neural_studio.worker"]
    return [sys.executable, *mode, "--request", str(request)]


def terminate_and_reap(process: subprocess.Popen, timeout: float = 2.0) -> None:
    """Only terminate the owned child, and always reap after escalation."""
    if process.poll() is None:
        try:
            process.terminate()
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
        except ProcessLookupError:
            pass
        process.wait(timeout=timeout)


def event_page(events, after: int, limit: int, sample_id: str | None, last_seq: int) -> tuple[list, int, bool]:
    selected, scanned = [], after
    exhausted = True
    for event in events:
        if event["seq"] <= after:
            continue
        scanned = event["seq"]
        if sample_id is None or event.get("sample_id") == sample_id:
            selected.append(event)
            if len(selected) >= limit:
                exhausted = False
                break
    if exhausted:
        scanned = max(scanned, last_seq)
    return selected, scanned, scanned < last_seq


def recorded_events(path: Path, run_id: str):
    """Read complete, ordered events; a crash tail cannot invent a history cursor."""
    previous = 0
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if (not isinstance(event, dict) or event.get("run_id") != run_id
                    or type(event.get("seq")) is not int or event["seq"] <= previous):
                continue
            previous = event["seq"]
            yield event


class RunState:
    def __init__(self, manager: "RunManager", project: dict, graph: dict, expanded: dict, mode: str, settings: dict,
                 model_dir: Path | None, initial_states: dict, display_nodes: dict):
        self.manager = manager
        self.project_id = project["id"]
        self.run_id = uuid.uuid4().hex
        self.directory = contained_path(manager.store.directory(self.project_id), f"runs/{self.run_id}")
        self.directory.mkdir(parents=True)
        self.lock = threading.RLock()
        self.events = deque(maxlen=MAX_EVENTS)
        # Unlinked temporary spool preserves every observation during this service
        # session. The recording switch alone controls durable trace.jsonl.
        self.observation_spool = tempfile.TemporaryFile(mode="w+t", encoding="utf-8")
        self.observation_offsets = [0]
        self.process: subprocess.Popen | None = None
        self.thread: threading.Thread | None = None
        self.trace_handle = None
        self.interruption_reason: str | None = None
        self.cancel_acknowledged = False
        self.last_save = 0.0
        self.meta = {"run_id": self.run_id, "project_id": self.project_id, "created_at": utc_now(), "updated_at": utc_now(),
                     "status": "queued", "mode": mode, "recording": settings["record_trace"],
                     "settings": settings, "graph": graph, "last_seq": 0, "recorded_count": 0,
                     "recording_boundaries": [{"effective_after_seq": 0, "enabled": settings["record_trace"], "changed_at": utc_now()}],
                     "result": None, "error": None, "metrics": {"history": []}, "node_stats": {}, "control_requested": None}
        self.request = {"project_dir": str(manager.store.directory(self.project_id)), "run_dir": str(self.directory),
                        "graph": expanded, "datasets": project["datasets"], "mode": mode, "run_id": self.run_id,
                        "settings": settings, "model_dir": str(model_dir) if model_dir else None,
                        "initial_states": initial_states, "control_path": str(self.directory / "control.json"),
                        "display_nodes": display_nodes}
        atomic_json(self.directory / "request.json", self.request)
        atomic_json(self.directory / "control.json", {"state": "running", "step_token": 0})
        self._save()

    def _save(self):
        self.meta["updated_at"] = utc_now()
        atomic_json(self.directory / "run.json", self.meta)
        self.last_save = time.monotonic()

    def _flush(self):
        if self.trace_handle:
            self.trace_handle.flush()

    def receive(self, event: dict):
        with self.lock:
            if not isinstance(event, dict) or event.get("run_id") != self.run_id or event.get("seq") != self.meta["last_seq"] + 1:
                raise ProjectError("工作进程返回的事件编号不连续或运行身份错误。")
            if (self.meta["mode"] == "train" and not self.meta["settings"].get("training_replay", False)
                    and event.get("phase", "train") == "train"
                    and str(event.get("type", "")).startswith("sample_")):
                raise ProjectError("训练过程回放已关闭，工作进程不得发送训练阶段逐样本轨迹。")
            event = deepcopy(event)
            event["recorded"] = self.meta["recording"]
            if self.meta["recording"]:
                if self.trace_handle is None:
                    self.trace_handle = (self.directory / "trace.jsonl").open("a", encoding="utf-8")
                self.trace_handle.write(json.dumps(event, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
                self.meta["recorded_count"] += 1
            self.observation_spool.seek(0, 2)
            if event["seq"] > 1 and (event["seq"] - 1) % 1000 == 0:
                self.observation_offsets.append(self.observation_spool.tell())
            self.observation_spool.write(json.dumps(event, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
            self.meta["last_seq"] = event["seq"]
            self.events.append(event)
            kind = event.get("type")
            if kind == "run_started":
                self.meta["status"] = "running"
            elif kind == "run_paused":
                self.meta.update({"status": "paused", "control_requested": None})
            elif kind == "run_resumed":
                self.meta.update({"status": "running", "control_requested": None})
            elif kind == "run_cancelled":
                # The worker still has to flush outputs and write result.json.
                # Keep the run active until those partial results are indexed.
                self.cancel_acknowledged = True
                self.meta["control_requested"] = "cancel"
            elif kind == "run_failed":
                self.meta["status"] = "failed"
                self.meta["error"] = event.get("details", {}).get("error", "执行失败。")
            elif kind == "epoch_metrics":
                details = deepcopy(event.get("details", {}))
                phase = details.get("phase", event.get("phase", "train"))
                self.meta["metrics"][phase] = details
                self.meta["metrics"].setdefault("history", []).append(details)
            elif kind == "node_stats" and event.get("node_id"):
                details = deepcopy(event.get("details", {}))
                if "stats" in details and isinstance(details["stats"], dict):
                    details = details["stats"]
                details["display_node_id"] = event.get("display_node_id", event["node_id"])
                self.meta["node_stats"][event["node_id"]] = details
            if time.monotonic() - self.last_save >= .3 or kind in {"run_paused", "run_resumed", "run_failed", "run_cancelled", "model_saved"}:
                self._flush()
                self._save()

    def summary(self) -> dict:
        with self.lock:
            return deepcopy(self.meta)

    def batch(self, after: int, limit: int, sample_id: str | None) -> dict:
        with self.lock:
            first = self.events[0]["seq"] if self.events else self.meta["last_seq"] + 1
            if after < first - 1:
                self.observation_spool.flush()
                self.observation_spool.seek(self.observation_offsets[min(after // 1000, len(self.observation_offsets) - 1)])
                selected, scanned, more = event_page((json.loads(line) for line in self.observation_spool), after, limit, sample_id, self.meta["last_seq"])
                first = 1 if self.meta["last_seq"] else 0
            else:
                selected, scanned, more = event_page(self.events, after, limit, sample_id, self.meta["last_seq"])
            return {"events": deepcopy(selected), "first_seq": first, "last_seq": self.meta["last_seq"],
                    "next_after": scanned, "has_more": more, "gap": False, "observation_scope": "complete_current_service_session",
                    "status": self.meta["status"], "recording": self.meta["recording"],
                    "partial": self.meta["recorded_count"] < self.meta["last_seq"]}

    def recording(self, enabled: bool) -> dict:
        with self.lock:
            if self.meta["status"] not in ACTIVE_STATUSES:
                raise ConflictError("本次运行已结束；可以为下一次运行选择是否记录，不能补录过去事件。")
            if self.meta["recording"] != enabled:
                self._flush()
                self.meta["recording"] = enabled
                self.meta["recording_boundaries"].append({"effective_after_seq": self.meta["last_seq"], "enabled": enabled, "changed_at": utc_now()})
                self._save()
            return {"recording": self.meta["recording"], "effective_after_seq": self.meta["last_seq"]}

    def control(self, action: str) -> dict:
        with self.lock:
            if self.meta["status"] not in ACTIVE_STATUSES:
                raise ConflictError("运行已经结束。")
            if self.cancel_acknowledged:
                raise ConflictError("正在保存已取消运行的部分结果，请等待结束。")
            current = read_json(self.directory / "control.json")
            if action == "pause":
                current["state"] = "paused"
            elif action == "resume":
                current["state"] = "running"
            elif action == "cancel":
                current["state"] = "cancelled"
            elif action == "step":
                if self.meta["status"] != "paused":
                    raise ConflictError("请等待执行器确认暂停，再单步执行一个批次。")
                current["state"] = "paused"
                current["step_token"] += 1
            else:
                raise ProjectError("未知运行控制指令。")
            atomic_json(self.directory / "control.json", current)
            self.meta["control_requested"] = action
            self._save()
            return {"run_id": self.run_id, "status": self.meta["status"], "requested": action,
                    "message": "指令已提交；执行状态以批次安全点事件为准。"}

    def _supervisor_failure(self, message: str):
        event = {"schema_version": "0.2", "run_id": self.run_id, "seq": self.meta["last_seq"] + 1,
                 "timestamp": utc_now(), "mode": self.meta["mode"], "phase": self.meta["mode"],
                 "epoch": 0, "step": 0, "type": "run_failed", "details": {"error": message, "source": "process_supervisor"}}
        try:
            self.receive(event)
        except Exception:
            self.meta.update({"status": "failed", "error": message})

    def start(self):
        self.thread = threading.Thread(target=self._work, name=f"studio-{self.run_id[:8]}", daemon=True)
        self.thread.start()

    def _work(self):
        error = None
        try:
            with (self.directory / "worker.log").open("w", encoding="utf-8") as diagnostics:
                environment = os.environ.copy()
                if not getattr(sys, "frozen", False):
                    backend = str(Path(__file__).resolve().parents[1])
                    environment["PYTHONPATH"] = backend + os.pathsep + environment.get("PYTHONPATH", "")
                # Close cannot miss a child created concurrently with shutdown.
                with self.manager.lock:
                    if self.manager.closing:
                        with self.lock:
                            self.meta.update({"status": "cancelled", "control_requested": None})
                        return
                    process = subprocess.Popen(worker_command(self.directory / "request.json"), stdin=subprocess.DEVNULL,
                                               stdout=subprocess.PIPE, stderr=diagnostics, text=True, encoding="utf-8",
                                               bufsize=1, env=environment)
                    self.process = process
                assert process.stdout is not None
                for line in process.stdout:
                    if len(line) > 2 * 1024 * 1024:
                        raise ProjectError("工作进程事件过大，已停止本次运行。")
                    if not line.strip():
                        continue
                    try:
                        event = json.loads(line)
                    except ValueError as exc:
                        raise ProjectError("工作进程向事件流写入了非 JSON 内容。") from exc
                    self.receive(event)
                returncode = process.wait()
            with self.lock:
                if self.interruption_reason and self.meta["status"] not in {"failed", "cancelled"}:
                    self.meta.update({"status": "interrupted", "error": self.interruption_reason, "control_requested": None})
                elif self.meta["status"] not in {"failed", "cancelled"}:
                    result_path = self.directory / "result.json"
                    if returncode == 0 and result_path.is_file():
                        result = read_json(result_path)
                        self.meta.update({"result": result, "status": "cancelled" if result.get("cancelled") else "completed", "error": None, "control_requested": None})
                        if result.get("metrics"):
                            self.meta["metrics"] = result["metrics"]
                        if result.get("node_stats"):
                            self.meta["node_stats"] = {
                                node_id: {**stats, "display_node_id": self.request["display_nodes"].get(node_id, node_id)}
                                for node_id, stats in result["node_stats"].items()
                            }
                        if result.get("model_saved") and not result.get("cancelled"):
                            model_dir = self.directory / "model"
                            if not (model_dir / "index.json").is_file():
                                raise ProjectError("工作进程报告模型已保存，但缺少模型索引。")
                            self.manager.store.set_active_model(self.project_id, self.run_id)
                    else:
                        diagnostics = (self.directory / "worker.log").read_text(encoding="utf-8", errors="replace")[-2500:]
                        error = f"工作进程结束异常（{returncode}）：{diagnostics or '没有生成结果文件。'}"
                        self._supervisor_failure(error)
        except Exception as exc:
            error = str(exc)
            if self.process and self.process.poll() is None:
                terminate_and_reap(self.process)
            with self.lock:
                if self.interruption_reason:
                    self.meta.update({"status": "interrupted", "error": self.interruption_reason, "control_requested": None})
                else:
                    self._supervisor_failure(error)
        finally:
            if self.process and self.process.stdout:
                self.process.stdout.close()
            with self.lock:
                if self.trace_handle:
                    try:
                        self.trace_handle.flush()
                        self.trace_handle.close()
                    except Exception as exc:
                        self.meta.update({"status": "failed", "error": f"追踪记录保存失败：{exc}"})
                    self.trace_handle = None
                try:
                    self._save()
                except Exception as exc:
                    self.meta.update({"status": "failed", "error": f"运行元数据保存失败：{exc}"})


class RunManager:
    def __init__(self, store: ProjectStore, registry: ModuleRegistry):
        self.store = store
        self.registry = registry
        self.states: OrderedDict[tuple[str, str], RunState] = OrderedDict()
        self.observation_spools = {}
        self.lock = threading.RLock()
        self.closing = False
        self._close_lock = threading.Lock()
        for path in self.store.projects_root.glob("*/runs/*/run.json"):
            try:
                meta = read_json(path)
                original = deepcopy(meta)
                if meta.get("status") in ACTIVE_STATUSES:
                    meta.update({"status": "interrupted", "error": "服务上次关闭时此任务未完成；请重新启动运行。", "updated_at": utc_now()})
                trace = path.parent / "trace.jsonl"
                if trace.is_file() and meta.get("status") == "interrupted":
                    count, last = 0, 0
                    for event in recorded_events(trace, meta["run_id"]):
                        count += 1
                        last = event["seq"]
                    meta["last_seq"] = max(meta.get("last_seq", 0), last)
                    meta["recorded_count"] = count
                result_path = path.parent / "result.json"
                if meta.get("status") == "cancelled" and meta.get("result") is None and result_path.is_file():
                    result = read_json(result_path)
                    if isinstance(result, dict) and result.get("cancelled"):
                        meta["result"] = result
                        meta["metrics"] = result.get("metrics", meta.get("metrics", {}))
                if meta != original:
                    atomic_json(path, meta)
            except (ProjectError, OSError, KeyError, TypeError):
                continue

    def prepare(self, project: dict, graph: dict, mode: str, settings: dict) -> tuple[dict, dict, dict, dict, Path | None]:
        from .graph import execution_signature, validate_graph
        from .classification import prepare_classification_outputs
        try:
            graph = deepcopy(graph)
            for node in graph.get("nodes", []):
                params = node.get("parameters", {})
                if node.get("type") == "custom_algorithm" or node.get("type") == "network" and params.get("implementation") == "python":
                    raise ProjectError("请通过代码模块入口审阅、注册并明确信任代码后再运行。")
                if node.get("type") == "module":
                    public = self.registry.public(self.registry.get(params.get("module_id", "")))
                    node.setdefault("parameters", {}).update(input_ports=[port["name"] for port in public["inputs"]], output_ports=[port["name"] for port in public["outputs"]])
            self.store.validate_graph_paths(graph, self.store.directory(project["id"]))
            classification = prepare_classification_outputs(self, project, graph, mode)
            graph = classification["graph"]
            preflight = validate_graph(graph, mode=mode, datasets=project["datasets"], model_available=True)
            preflight["graph"] = deepcopy(graph)
            preflight["classification_resolutions"] = classification["resolutions"]
            preflight["warnings"].extend(classification["warnings"])
            for resolution in classification["resolutions"]:
                if resolution["status"] == "unresolved" and any(n["id"] == resolution["node_id"] and n["type"] == "route" for n in graph["nodes"]):
                    preflight["errors"].append({"node_id": resolution["node_id"], "field": "classes", "message": "自动类别尚未解析：" + resolution["reason"] + " 请修正来源或明确选择手动类别。"})
            preflight["valid"] = not preflight["errors"]
            if not preflight["valid"]:
                return preflight, graph, {}, {}, None
            expanded, initial_states, display_nodes = self.registry.expand(graph)
        except (ProjectError, KeyError, TypeError) as exc:
            result = {"valid": False, "errors": [{"node_id": None, "field": "graph", "message": str(exc)}], "warnings": [], "order": []}
            return result, graph, {}, {}, None
        network_ids = {node["id"] for node in expanded["nodes"] if node.get("type") == "network"}
        required_states = network_ids | {node["id"] for node in expanded["nodes"] if node.get("type") == "normalize" and node.get("parameters", {}).get("method") == "standard"}
        available = required_states <= set(initial_states)
        model_dir = None
        model_error = None
        model_warning = None
        frozen_ids = {node["id"] for node in expanded["nodes"] if node["id"] in required_states and node.get("parameters", {}).get("frozen")}
        if project.get("active_model_run_id") and (mode == "run" or frozen_ids):
            try:
                candidate = contained_path(self.store.directory(project["id"]), f"runs/{identifier(project['active_model_run_id'])}/model")
                index = read_json(candidate / "index.json")
                if index.get("graph_signature") != execution_signature(expanded):
                    model_error = "当前图的算法或参数已经改变，与保存的模型不匹配；请重新训练并保存。"
                else:
                    saved_states = {}
                    if not isinstance(index.get("states"), dict):
                        raise ProjectError("保存模型的状态索引无效。")
                    for node_id, state in index["states"].items():
                        if not isinstance(state, dict) or set(state) != {"weights", "metadata"}:
                            raise ProjectError("保存模型需要数值权重与 JSON 元数据。")
                        saved_states[node_id] = {}
                        for key, suffix in [("weights", ".npz"), ("metadata", ".json")]:
                            path = contained_path(candidate, state[key])
                            if not path.is_file() or path.suffix != suffix:
                                raise ProjectError("保存模型的状态文件缺失或类型不匹配。")
                            saved_states[node_id][key] = str(path)
                    if mode == "run":
                        if required_states <= (set(saved_states) | set(initial_states)):
                            # The engine deliberately lets project states override shared initial states.
                            model_dir, available = candidate, True
                        else:
                            model_error = "保存的模型缺少当前工作流所需的部分节点状态。"
                    else:
                        # A new training run initializes ordinary networks afresh. Only explicitly
                        # frozen nodes inherit this project's private state, never a random network.
                        initial_states.update({nid: saved_states[nid] for nid in frozen_ids if nid in saved_states})
                        available = required_states <= set(initial_states)
            except (ProjectError, OSError, KeyError) as exc:
                model_error = str(exc)
            if model_error and mode == "run" and available:
                model_warning = "本项目保存的模型不能用于当前图；本次将使用封装模块自带的完整状态。原因：" + model_error
                model_error = None
            elif mode == "train":
                # An unrelated old model does not block fresh training; missing frozen states below do.
                model_error = None
        result = validate_graph(expanded, mode=mode, datasets=project["datasets"], model_available=available)
        result["graph"] = deepcopy(graph)
        result["classification_resolutions"] = classification["resolutions"]
        result["warnings"].extend(classification["warnings"])
        if model_warning:
            result["warnings"].append(model_warning)
        if model_error:
            result["errors"] = [error for error in result["errors"] if error.get("field") != "model"]
            result["errors"].append({"node_id": next(iter(network_ids), None), "field": "model", "message": model_error})
        if mode == "train":
            for node_id in frozen_ids - set(initial_states):
                result["errors"].append({"node_id": node_id, "field": "frozen", "message": "此节点已勾选冻结，但没有匹配的已保存状态；请先训练保存、导入带权重模块，或取消冻结。"})
        directory = self.store.directory(project["id"])
        datasets = {item["id"]: item for item in project["datasets"]}
        for node in expanded["nodes"]:
            params = node.get("parameters", {})
            for key in ["workdir", "output_dir"]:
                if params.get(key):
                    try:
                        from .data import artifact_directory
                        artifact_directory(directory, params[key])
                    except ValueError as exc:
                        result["errors"].append({"node_id": node["id"], "field": key, "message": str(exc)})
            if node["type"] == "input":
                from .catalog import input_sources
                for field, binding in [(field, source.get(field)) for source in input_sources(node) for field in (["train_dataset", "validation_dataset", "test_dataset"] if mode == "train" else ["run_dataset"])]:
                    if isinstance(binding, str) and binding in datasets:
                        try:
                            path = contained_path(directory, datasets[binding]["path"])
                            if not path.exists():
                                raise ProjectError("数据地址已不存在，请重新导入。")
                        except ProjectError as exc:
                            result["errors"].append({"node_id": node["id"], "field": field, "message": str(exc)})
        for error in result["errors"]:
            if error.get("node_id") in display_nodes:
                error["internal_node_id"] = error["node_id"]
                error["node_id"] = display_nodes[error["node_id"]]
        result["valid"] = not result["errors"]
        return result, expanded, initial_states, display_nodes, model_dir

    def start(self, project: dict, graph: dict, mode: str, settings: dict) -> tuple[RunState | None, dict]:
        with self.lock:
            if self.closing:
                raise ConflictError("应用正在退出，不能启动新任务。")
        settings = sanitize_settings(settings)
        validation, expanded, initial_states, display_nodes, model_dir = self.prepare(project, graph, mode, settings)
        if not validation["valid"]:
            return None, validation
        graph = validation.get("graph", graph)
        with self.lock:
            if self.closing:
                raise ConflictError("应用正在退出，不能启动新任务。")
            active = [state for state in self.states.values() if state.meta["status"] in ACTIVE_STATUSES]
            if any(state.project_id == project["id"] for state in active):
                raise ConflictError("当前项目已有运行任务，请先完成或取消后再启动。")
            if len(active) >= 2:
                raise ConflictError("本机版本最多同时运行两个项目。")
            while len(self.states) >= MAX_MEMORY_RUNS:
                key = next((key for key, state in self.states.items() if state.meta["status"] not in ACTIVE_STATUSES), None)
                if key is None:
                    break
                del self.states[key]
            state = RunState(self, project, deepcopy(graph), expanded, mode, settings, model_dir, initial_states, display_nodes)
            state.meta["warnings"] = deepcopy(validation.get("warnings", []))
            state._save()
            self.states[(project["id"], state.run_id)] = state
            self.observation_spools[(project["id"], state.run_id)] = (state.observation_spool, state.lock, state.observation_offsets)
            state.start()
            return state, validation

    def directory(self, project_id: str, run_id: str) -> Path:
        path = contained_path(self.store.directory(project_id), f"runs/{identifier(run_id)}")
        if not (path / "run.json").is_file():
            raise FileNotFoundError("此运行不属于当前项目或不存在。")
        return path

    def get(self, project_id: str, run_id: str) -> dict:
        directory = self.directory(project_id, run_id)
        with self.lock:
            state = self.states.get((project_id, run_id))
        return state.summary() if state else read_json(directory / "run.json")

    def list(self, project_id: str) -> list[dict]:
        result = []
        for path in self.store.directory(project_id).glob("runs/*/run.json"):
            if path.parent.is_symlink():
                continue
            meta = self.get(project_id, path.parent.name)
            result.append({key: meta.get(key) for key in ["run_id", "created_at", "updated_at", "status", "mode", "recording", "recorded_count", "last_seq", "error", "metrics"]})
        return sorted(result, key=lambda item: item["created_at"], reverse=True)[:200]

    def active_state(self, project_id: str, run_id: str) -> RunState:
        self.directory(project_id, run_id)
        with self.lock:
            state = self.states.get((project_id, run_id))
        if state is None:
            raise ConflictError("该运行已不在当前服务中执行，只能查看保存的历史。")
        return state

    def events(self, project_id: str, run_id: str, after: int = 0, limit: int = 500, sample_id: str | None = None) -> dict:
        directory = self.directory(project_id, run_id)
        with self.lock:
            state = self.states.get((project_id, run_id))
        meta = state.summary() if state else read_json(directory / "run.json")
        trace = directory / "trace.jsonl"
        if state:
            with state.lock:
                state._flush()
                first = state.events[0]["seq"] if state.events else meta["last_seq"] + 1
            return state.batch(after, limit, sample_id)
        transient = self.observation_spools.get((project_id, run_id))
        if transient:
            spool, spool_lock, offsets = transient
            with spool_lock:
                spool.flush(); spool.seek(offsets[min(after // 1000, len(offsets) - 1)])
                selected, scanned, more = event_page((json.loads(line) for line in spool), after, limit, sample_id, meta["last_seq"])
            return {"events": selected, "first_seq": 1, "last_seq": meta["last_seq"], "next_after": scanned, "has_more": more,
                    "gap": False, "observation_scope": "complete_current_service_session", "partial": meta["recorded_count"] < meta["last_seq"],
                    "status": meta["status"], "recording": meta["recording"]}
        if not trace.exists():
            return {"events": [], "first_seq": 0, "last_seq": meta["last_seq"], "next_after": meta["last_seq"], "has_more": False,
                    "gap": meta["last_seq"] > after, "partial": True, "status": meta["status"], "recording": meta["recording"]}
        first = 0
        def stream():
            nonlocal first
            for event in recorded_events(trace, run_id):
                if not first:
                    first = event["seq"]
                yield event
        selected, scanned, more = event_page(stream(), after, limit, sample_id, meta["last_seq"])
        partial = meta.get("recorded_count", 0) < meta["last_seq"] or meta["status"] == "interrupted"
        return {"events": selected, "first_seq": first, "last_seq": meta["last_seq"], "next_after": scanned, "has_more": more,
                "gap": False, "partial": partial, "status": meta["status"], "recording": meta["recording"],
                "recording_boundaries": meta.get("recording_boundaries", [])}

    def files(self, project_id: str, run_id: str) -> list[dict]:
        meta = self.get(project_id, run_id)
        root = self.store.directory(project_id)
        directory = self.directory(project_id, run_id)
        candidates = [directory / "run.json"]
        for relative in ["trace.jsonl", "result.json", "generated_plan.py"]:
            if (directory / relative).is_file():
                candidates.append(directory / relative)
        candidates.extend(path for path in (directory / "model").rglob("*") if path.is_file())
        for item in (meta.get("result") or {}).get("outputs", []):
            if item.get("path"):
                path = self.resolve_file(project_id, item["path"])
                if path.is_file():
                    candidates.append(path)
        result = []
        for path in dict.fromkeys(candidates):
            if path.is_symlink():
                raise ProjectError("结果文件不能是符号链接。")
            result.append({"path": path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path), "name": path.name, "size": path.stat().st_size})
        return result

    def resolve_file(self, project_id: str, value: str) -> Path:
        root = self.store.directory(project_id)
        if not Path(value).is_absolute():
            return contained_path(root, value)
        from .data import artifact_directory
        path = Path(value).resolve()
        for meta_path in root.glob("runs/*/run.json"):
            meta = read_json(meta_path)
            if not any(item.get("path") == str(path) for item in (meta.get("result") or {}).get("outputs", [])):
                continue
            for node in meta.get("graph", {}).get("nodes", []):
                configured = node.get("parameters", {}).get("output_dir")
                if configured and path.is_relative_to(artifact_directory(root, configured)):
                    return path
        raise ProjectError("此文件不是当前项目已登记的输出。")

    def desktop_status(self) -> dict:
        with self.lock:
            return {"active_runs": sum(state.meta["status"] in ACTIVE_STATUSES for state in self.states.values()),
                    "shutting_down": self.closing}

    def begin_shutdown(self):
        with self.lock:
            self.closing = True

    def close(self, grace_seconds: float = 5.0, terminate_seconds: float = 2.0):
        self.begin_shutdown()
        with self._close_lock:
            with self.lock:
                states = list(self.states.values())
            for state in states:
                try:
                    if state.meta["status"] in ACTIVE_STATUSES:
                        state.control("cancel")
                except (ConflictError, OSError):
                    pass
            deadline = time.monotonic() + grace_seconds
            for state in states:
                if state.thread:
                    state.thread.join(timeout=max(0, deadline - time.monotonic()))
                if state.process and state.process.poll() is None:
                    with state.lock:
                        state.interruption_reason = "应用退出时任务未在安全点结束，已终止工作进程；本次运行中断。"
                    terminate_and_reap(state.process, timeout=terminate_seconds)
                if state.thread:
                    state.thread.join(timeout=2)
                with state.lock:
                    if state.meta["status"] in ACTIVE_STATUSES:
                        state.meta.update({"status": "interrupted", "error": state.interruption_reason or "应用关闭时本次运行未完成。",
                                           "control_requested": None})
                    state._flush()
                    state._save()
            for spool, _, _ in self.observation_spools.values():
                spool.close()
            self.observation_spools.clear()

