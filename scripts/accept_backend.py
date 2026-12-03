#!/usr/bin/env python3
"""Exercise a real desktop sidecar, or a running App's local API.

Only the Python standard library is needed. Example:
  python3 scripts/accept_backend.py --executable /path/backend-runtime/neural-backend \
      --frontend frontend/dist --output build/acceptance-cpu.json --device cpu
  python3 scripts/accept_backend.py --base-url http://127.0.0.1:12345 \
      --output build/app-api-acceptance.json

The executable mode uses temporary homes and owns only its spawned process
groups. The base-url mode never stops the server, changes existing projects,
or deletes anything. It reports all newly created acceptance project IDs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import queue
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile


TERMINAL = {"completed", "failed", "cancelled", "interrupted"}


def ensure(condition, message):
    if not condition:
        raise AssertionError(message)


def wait_for(predicate, message, timeout=60, interval=0.05):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    raise AssertionError(message)


class API:
    def __init__(self, base_url):
        parsed = urllib.parse.urlsplit(base_url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("Only a local HTTP backend is accepted")
        if parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in {"", "/"}:
            raise ValueError("Pass only the backend's local HTTP origin")
        self.base_url = base_url.rstrip("/")
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(self, method, path, body=None, *, data=None, content_type=None, expected=(200,), query=None):
        if query:
            path += "?" + urllib.parse.urlencode(query)
        headers = {"Origin": self.base_url}
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            content_type = "application/json"
        if content_type:
            headers["Content-Type"] = content_type
        request = urllib.request.Request(self.base_url + path, data=data, headers=headers, method=method)
        try:
            with self.opener.open(request, timeout=120) as response:
                status, raw = response.status, response.read()
        except urllib.error.HTTPError as exc:
            status, raw = exc.code, exc.read()
        ensure(status in expected, f"{method} {path}: HTTP {status}; {raw[:1500].decode('utf-8', errors='replace')}")
        return status, raw

    def json(self, method, path, body=None, **kwargs):
        _, raw = self.request(method, path, body, **kwargs)
        return json.loads(raw)

    def upload(self, path, name, blob):
        boundary = "nfs-accept-" + uuid.uuid4().hex
        data = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
                'Content-Type: application/zip\r\n\r\n').encode() + blob + f"\r\n--{boundary}--\r\n".encode()
        return self.json("POST", path, data=data, content_type="multipart/form-data; boundary=" + boundary, expected=(201,))


class Sidecar:
    def __init__(self, executable, frontend, home):
        self.home = Path(home)
        self.instance_id = str(uuid.uuid4())
        self.command = [str(executable), "--serve", "--home", str(self.home),
                        "--frontend", str(frontend), "--instance", self.instance_id]
        environment = os.environ.copy()
        for key in list(environment):
            if key in {"PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"} or key.startswith("CONDA_"):
                environment.pop(key, None)
        environment.update(PATH="/usr/bin:/bin:/usr/sbin:/sbin", PYTHONDONTWRITEBYTECODE="1",
                           HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2")
        self.process = subprocess.Popen(self.command, cwd=tempfile.gettempdir(), env=environment,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        text=True, encoding="utf-8", errors="replace", bufsize=1,
                                        start_new_session=True)
        self.stdout, self.stderr = [], []
        self.messages = queue.Queue()
        self.ready = None
        self.forced_cleanup = False

        def drain(stream, target, notifications=False):
            for line in stream:
                target.append(line.rstrip())
                if notifications:
                    self.messages.put(line)
            if notifications:
                self.messages.put(None)

        self.threads = [threading.Thread(target=drain, args=(self.process.stdout, self.stdout, True), daemon=True),
                        threading.Thread(target=drain, args=(self.process.stderr, self.stderr), daemon=True)]
        for thread in self.threads:
            thread.start()

    def start(self, timeout=90):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                line = self.messages.get(timeout=min(0.5, max(0.01, deadline - time.monotonic())))
            except queue.Empty:
                if self.process.poll() is not None:
                    break
                continue
            if line is None:
                break
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if item.get("type") == "ready":
                ensure(item.get("instance_id") == self.instance_id, "Ready handshake does not belong to the launched instance")
                ensure(item.get("host") == "127.0.0.1" and isinstance(item.get("port"), int), "Invalid ready host/port")
                self.ready = item
                self.api = API(f"http://127.0.0.1:{item['port']}")
                ensure(self.api.json("GET", "/api/health")["status"] == "ok", "Ready server is unhealthy")
                return self.api
        raise AssertionError(f"Sidecar never became ready; exit={self.process.poll()}; stderr={' | '.join(self.stderr[-12:])}")

    def stop(self, *, eof=False, timeout=18):
        if self.process.poll() is None:
            try:
                if eof:
                    self.process.stdin.close()
                else:
                    self.process.stdin.write("shutdown\n")
                    self.process.stdin.flush()
                self.process.wait(timeout=timeout)
            except (BrokenPipeError, ValueError):
                self.process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self.forced_cleanup = True
                self._kill_owned_group()
        for thread in self.threads:
            thread.join(timeout=2)
        return self.process.returncode

    def _kill_owned_group(self):
        # This process was launched with start_new_session=True; its group is
        # owned by this harness. Never select processes by name.
        try:
            os.killpg(self.process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.process.wait(timeout=5)

    def evidence(self):
        return {"command": self.command, "pid": self.process.pid, "ready": self.ready,
                "returncode": self.process.poll(), "forced_cleanup": self.forced_cleanup,
                "stdout": self.stdout[-10:], "stderr_tail": self.stderr[-20:]}


def descendants(pid):
    result = subprocess.run(["/bin/ps", "-axo", "pid=,ppid="], capture_output=True, text=True, check=True)
    children = {}
    for line in result.stdout.splitlines():
        child, parent = map(int, line.split())
        children.setdefault(parent, []).append(child)
    found, pending = [], [pid]
    while pending:
        next_pid = pending.pop()
        for child in children.get(next_pid, []):
            found.append(child)
            pending.append(child)
    return found


def process_exists(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def port_closed(port):
    with socket.socket() as probe:
        probe.settimeout(0.4)
        return probe.connect_ex(("127.0.0.1", port)) != 0


class Acceptance:
    def __init__(self, api, report, device):
        self.api, self.report, self.device = api, report, device
        self.tag = "桌面验收 " + device + " " + uuid.uuid4().hex[:8]
        self.created = []
        self.modules = []
        self.active_runs = []
        self.report.setdefault("created_projects", self.created)
        self.report.setdefault("created_modules", self.modules)

    def create(self, name, template):
        project = self.api.json("POST", "/api/projects", {"name": self.tag + " " + name, "template": template}, expected=(201,))
        self.created.append({"id": project["id"], "name": project["name"], "template": template})
        return project

    def run(self, pid, mode="train", settings=None, graph=None):
        body = {"mode": mode, "settings": {"device": self.device, **(settings or {})}}
        if graph is not None:
            body["graph"] = graph
        run = self.api.json("POST", f"/api/projects/{pid}/runs", body, expected=(201,))
        self.active_runs.append((pid, run["run_id"]))
        return run["run_id"]

    def state(self, pid, rid):
        return self.api.json("GET", f"/api/projects/{pid}/runs/{rid}")

    def wait(self, pid, rid, *, timeout=180):
        def terminal():
            state = self.state(pid, rid)
            return state if state["status"] in TERMINAL else None
        return wait_for(terminal, f"Run {rid} did not finish", timeout=timeout)

    def completed(self, pid, rid):
        state = self.wait(pid, rid)
        ensure(state["status"] == "completed", f"Run failed: {json.dumps(state, ensure_ascii=False)[-2500:]}")
        ensure(state["result"]["device"] == self.device, "Actual worker device differs from the requested device")
        return state

    def events(self, pid, rid):
        after, events = 0, []
        for _ in range(2000):
            page = self.api.json("GET", f"/api/projects/{pid}/runs/{rid}/events", query={"after": after, "limit": 2000})
            events.extend(page["events"])
            next_after = page.get("next_after", page["last_seq"])
            if next_after <= after or next_after >= page["last_seq"]:
                return events
            after = next_after
        raise AssertionError("Event pagination did not terminate")

    def records(self, pid, state, *, phase):
        rows = []
        for item in state["result"]["outputs"]:
            if item["phase"] != phase or not item["path"].endswith(".jsonl"):
                continue
            _, blob = self.api.request("GET", f"/api/projects/{pid}/file", query={"path": item["path"]})
            rows.extend(json.loads(line) for line in blob.decode().splitlines() if line.strip())
        return rows

    @staticmethod
    def probabilities(events, phase):
        return {event["sample_id"]: event["details"]["probabilities"] for event in events
                if event["type"] == "sample_decided" and event.get("phase") == phase
                and event.get("node_id") == "output" and "probabilities" in event.get("details", {})}

    @staticmethod
    def compare_probabilities(reference, actual):
        ensure(reference and reference.keys() == actual.keys(), "Saved/reloaded probability sample IDs differ")
        largest = 0.0
        for sid, values in reference.items():
            ensure(len(values) == len(actual[sid]), "Probability dimensions differ")
            for a, b in zip(values, actual[sid]):
                ensure(math.isfinite(a) and math.isfinite(b), "Non-finite prediction")
                largest = max(largest, abs(a - b))
                ensure(math.isclose(a, b, rel_tol=1e-4, abs_tol=1e-6), f"Saved/reloaded probability mismatch for {sid}: {a} vs {b}")
        return largest

    @staticmethod
    def example_identity(values):
        # Separate template projects have distinct dataset IDs. The engine
        # intentionally prefixes each stable digits-NNNNN source identity
        # with that dataset ID; compare data identity without conflating the
        # project-owned dataset namespaces.
        result = {}
        for sample_id, value in values.items():
            dataset_id, separator, source_id = sample_id.partition(":")
            ensure(separator and dataset_id and source_id.startswith("digits-"), "Unexpected digits example sample identity")
            ensure(source_id not in result, "Duplicate source identity in digits example")
            result[source_id] = value
        return result

    def missing_data(self):
        blank = self.create("未绑定数据", "blank")
        check = self.api.json("POST", f"/api/projects/{blank['id']}/validate", {"mode": "train"})
        ensure(not check["valid"] and any(e.get("node_id") == "input" for e in check["errors"]), "Missing data does not identify input node")
        status, raw = self.api.request("POST", f"/api/projects/{blank['id']}/runs", {"mode": "train"}, expected=(422,))
        return {"project_id": blank["id"], "status": status, "validation_errors": check["errors"], "rejection": json.loads(raw)}

    def digits(self):
        project = self.create("数字分类", "digits")
        pid = project["id"]
        rid = self.run(pid, settings={"epochs": 4, "batch_size": 64, "learning_rate": 0.01, "training_replay": True, "record_trace": True, "save_model": True})
        state = self.completed(pid, rid)
        ensure(state["result"]["model_saved"], "Training did not save a model")
        events = self.events(pid, rid)
        ensure(events and events[0]["type"] == "run_started", "Missing run_started event")
        ensure([e["seq"] for e in events] == list(range(1, events[-1]["seq"] + 1)), "Recorded event stream has gaps")
        ensure(events[-1]["type"] == "run_finished", "Missing run_finished event")
        rows = self.records(pid, state, phase="test")
        ensure(len(rows) == 200, f"Expected 200 held-out outputs, got {len(rows)}")
        accuracy = sum(bool(row["correct"]) for row in rows) / len(rows)
        ensure(accuracy > 0.75, f"Real held-out accuracy is only {accuracy}")
        ensure(all(row["latency_ms"] >= 0 for row in rows), "Invalid actual latency")
        project = self.api.json("GET", f"/api/projects/{pid}")
        ensure(project["active_model_run_id"] == rid, "Saved model is not the active model")
        self.digits_project, self.trained_state, self.training_events = project, state, events
        self.training_predictions = {row["sample_id"]: row["prediction"] for row in rows}
        self.training_probabilities = self.probabilities(events, "test")
        return {"project_id": pid, "run_id": rid, "actual_device": state["result"]["device"],
                "metrics": state["result"]["metrics"], "held_out_accuracy": accuracy,
                "held_out_rows": len(rows), "elapsed_ms": state["result"]["elapsed_ms"],
                "event_count": len(events), "event_types": dict(Counter(e["type"] for e in events)),
                "first_event": events[0], "last_event": events[-1], "saved_model_run_id": rid}

    def reload(self):
        pid = self.digits_project["id"]
        rid = self.run(pid, mode="run", settings={"batch_size": 64, "record_trace": True})
        state = self.completed(pid, rid)
        rows = self.records(pid, state, phase="run")
        predictions = {row["sample_id"]: row["prediction"] for row in rows}
        ensure(predictions == self.training_predictions, "Saved/reloaded predictions differ")
        events = self.events(pid, rid)
        difference = self.compare_probabilities(self.training_probabilities, self.probabilities(events, "run"))
        self.reference_state, self.reference_events = state, events
        return {"project_id": pid, "run_id": rid, "matched_predictions": len(predictions),
                "max_probability_difference": difference, "actual_device": state["result"]["device"]}

    def project_archive(self):
        pid = self.digits_project["id"]
        _, blob = self.api.request("GET", f"/api/projects/{pid}/export")
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            ensure(archive.testzip() is None, "Project archive CRC failure")
            entries = len(archive.namelist())
        imported = self.api.upload("/api/projects/import", "acceptance.nfproject", blob)
        sid = imported["id"]
        self.created.append({"id": sid, "name": imported["name"], "template": "imported", "source_project_id": pid})
        ensure(sid != pid, "Project import reused source identity")
        ensure(imported["active_model_run_id"] == self.digits_project["active_model_run_id"], "Import lost saved model")
        before = self.api.json("GET", f"/api/projects/{pid}")
        self.api.json("PUT", f"/api/projects/{sid}", {"name": self.tag + " 导入副本", "expected_revision": imported["revision"]})
        after = self.api.json("GET", f"/api/projects/{pid}")
        ensure(before == after, "Editing imported project changed original")
        rid = self.run(sid, mode="run", settings={"batch_size": 64, "record_trace": True})
        state = self.completed(sid, rid)
        rows = self.records(sid, state, phase="run")
        ensure({row["sample_id"]: row["prediction"] for row in rows} == self.training_predictions, "Imported model predictions differ")
        for item in state["result"]["outputs"]:
            self.api.request("GET", f"/api/projects/{pid}/file", query={"path": item["path"]}, expected=(404,))
        return {"source_project_id": pid, "imported_project_id": sid, "archive_bytes": len(blob),
                "archive_entries": entries, "imported_run_id": rid, "matched_predictions": len(rows), "source_unchanged": True}

    def module_archive(self):
        pid = self.digits_project["id"]
        module = self.api.json("POST", f"/api/projects/{pid}/modules", {"name": self.tag + " 数字模块", "include_weights": True}, expected=(201, 200))
        mid = module.get("module_id") or module.get("id")
        ensure(mid, "Published module has no identity")
        self.modules.append(mid)
        _, blob = self.api.request("GET", f"/api/modules/{mid}/download")
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            ensure(archive.testzip() is None, "Module archive CRC failure")
            contents = "\n".join(archive.read(name).decode() for name in archive.namelist() if name.endswith(".json"))
            ensure("train_dataset" not in contents, "Module archive leaked source dataset binding")
        imported = self.api.upload("/api/modules/import", "acceptance.nfmodule", blob)
        imported_id = imported.get("module_id") or imported.get("id")
        ensure(imported_id, "Imported module has no identity")
        if imported_id not in self.modules:
            self.modules.append(imported_id)
        second = self.create("模块复用", "digits")
        sid = second["id"]
        source = next(n for n in second["graph"]["nodes"] if n["type"] == "input")
        output = next(n for n in second["graph"]["nodes"] if n["type"] == "output")
        graph = {"format_version": "0.2", "nodes": [source,
                 {"id": "call", "type": "module", "name": "验收模块", "parameters": {"module_id": imported_id, "trainable": False}, "position": {"x": 360, "y": 100}}, output],
                 "edges": [{"id": "a", "source": source["id"], "source_port": "out", "target": "call", "target_port": "in"},
                           {"id": "b", "source": "call", "source_port": "out", "target": output["id"], "target_port": "in"}]}
        self.api.json("PUT", f"/api/projects/{sid}", {"graph": graph, "expected_revision": second["revision"]})
        rid = self.run(sid, mode="run", settings={"batch_size": 64, "record_trace": True})
        state = self.completed(sid, rid)
        rows = self.records(sid, state, phase="run")
        predictions = {row["sample_id"]: row["prediction"] for row in rows}
        ensure(set(predictions).isdisjoint(self.training_predictions), "Second template project reused the source dataset identity")
        ensure(self.example_identity(predictions) == self.example_identity(self.training_predictions), "Module reuse predictions differ")
        events = self.events(sid, rid)
        ensure(any(e.get("display_node_id") == "call" for e in events), "Module call has no trace display identity")
        difference = self.compare_probabilities(self.example_identity(self.training_probabilities), self.example_identity(self.probabilities(events, "run")))
        for item in state["result"]["outputs"]:
            self.api.request("GET", f"/api/projects/{pid}/file", query={"path": item["path"]}, expected=(404,))
        return {"module_id": mid, "imported_module_id": imported_id, "reuse_project_id": sid,
                "run_id": rid, "archive_bytes": len(blob), "matched_predictions": len(rows),
                "independent_dataset_identity": True, "max_probability_difference": difference}

    def regression(self):
        project = self.create("数值回归", "regression")
        pid = project["id"]
        rid = self.run(pid, settings={"epochs": 12, "batch_size": 64, "learning_rate": 0.01, "training_replay": True, "record_trace": True, "save_model": True})
        state = self.completed(pid, rid)
        metrics = state["result"]["metrics"]
        ensure(math.isfinite(metrics["test"]["rmse"]) and metrics["test"]["rmse"] < 0.5, "Regression failed to learn the known numeric relation")
        history = [item for item in metrics["history"] if item["phase"] == "train"]
        ensure(history[-1]["loss"] < history[0]["loss"], "Regression training loss did not improve")
        rows = self.records(pid, state, phase="test")
        ensure(len(rows) == 125 and all(row["correct"] is None for row in rows), "Regression outputs invented classification correctness")
        return {"project_id": pid, "run_id": rid, "actual_device": state["result"]["device"], "metrics": metrics,
                "test_rows": len(rows), "elapsed_ms": state["result"]["elapsed_ms"]}

    def control(self, pid, rid, action):
        return self.api.json("POST", f"/api/projects/{pid}/runs/{rid}/control", {"action": action})

    def paused_run(self, name="控制操作"):
        project = self.create(name, "digits")
        pid = project["id"]
        rid = self.run(pid, settings={"epochs": 500, "batch_size": 16, "training_replay": True, "record_trace": True, "save_model": False})
        self.control(pid, rid, "pause")
        state = wait_for(lambda: self._paused(pid, rid), "Worker did not acknowledge pause", timeout=90)
        return pid, rid, state

    def _paused(self, pid, rid, after=0):
        state = self.state(pid, rid)
        ensure(state["status"] not in TERMINAL, f"Run ended before reaching pause: {state['status']}; {state.get('error')}")
        return state if state["status"] == "paused" and state["last_seq"] > after and not state.get("control_requested") else None

    def step(self, pid, rid, after):
        self.control(pid, rid, "step")
        return wait_for(lambda: self._paused(pid, rid, after), "Worker did not acknowledge one batch and pause again", timeout=60)

    def controls(self):
        pid, rid, paused = self.paused_run()
        before = paused["last_seq"]
        stepped = self.step(pid, rid, before)
        events = self.events(pid, rid)
        decisions = [e for e in events if e["seq"] > before and e["type"] == "sample_decided" and e.get("node_id") == "output"]
        ensure(len(decisions) == 16, f"Single step produced {len(decisions)} outputs instead of one 16-sample batch")
        self.control(pid, rid, "resume")
        wait_for(lambda: self.state(pid, rid)["last_seq"] > stepped["last_seq"], "Resume made no computation progress")
        self.control(pid, rid, "pause")
        paused_again = wait_for(lambda: self._paused(pid, rid, stepped["last_seq"]), "Second pause was not acknowledged")
        off = self.api.json("PATCH", f"/api/projects/{pid}/runs/{rid}/recording", {"enabled": False})
        unrecorded = self.step(pid, rid, paused_again["last_seq"])
        on = self.api.json("PATCH", f"/api/projects/{pid}/runs/{rid}/recording", {"enabled": True})
        recorded = self.step(pid, rid, unrecorded["last_seq"])
        ensure(recorded["recorded_count"] < recorded["last_seq"], "Recording-off interval was backfilled")
        ensure(len(recorded["recording_boundaries"]) == 3, "Recording boundaries were not persisted")
        self.control(pid, rid, "cancel")
        ended = self.wait(pid, rid)
        ensure(ended["status"] == "cancelled", f"Cancelled run was reported as {ended['status']}")
        events = self.events(pid, rid)
        ensure(any(e["type"] == "run_resumed" and not e.get("details", {}).get("single_batch") for e in events), "Normal resume acknowledgment missing")
        ensure(events[-1]["type"] == "run_cancelled", "Cancelled event was not persisted")
        return {"project_id": pid, "run_id": rid, "single_batch_outputs": len(decisions),
                "pause_seq": before, "step_pause_seq": stepped["last_seq"], "recording_off": off, "recording_on": on,
                "recording_boundaries": ended["recording_boundaries"], "status": ended["status"],
                "recorded_count": ended["recorded_count"], "last_seq": ended["last_seq"],
                "control_event_types": [e["type"] for e in events if e["type"] in {"run_paused", "run_resumed", "run_cancelled"}]}

    def cancel_owned_runs(self):
        cleanup = []
        for pid, rid in self.active_runs:
            try:
                if self.state(pid, rid)["status"] not in TERMINAL:
                    self.control(pid, rid, "cancel")
                    ended = self.wait(pid, rid, timeout=30)
                    cleanup.append({"project_id": pid, "run_id": rid, "status": ended["status"]})
            except Exception as exc:
                cleanup.append({"project_id": pid, "run_id": rid, "error": str(exc)})
        return cleanup


@contextmanager
def check(report, name):
    item = {"name": name, "status": "running"}
    report["checks"].append(item)
    start = time.monotonic()
    try:
        yield item
    except Exception as exc:
        item.update(status="failed", error=str(exc), traceback=traceback.format_exc())
        raise
    else:
        item["status"] = "passed"
    finally:
        item["elapsed_seconds"] = round(time.monotonic() - start, 3)
        print(f"{item['status'].upper()} {name} ({item['elapsed_seconds']:.2f}s)", flush=True)


@contextmanager
def acceptance_home(report):
    """Keep failed-run data available for diagnosis; remove successful scratch data."""
    root = Path(tempfile.mkdtemp(prefix="Neural Flow 验收 "))
    try:
        yield root
    finally:
        if report.get("status") == "passed":
            shutil.rmtree(root)
        else:
            report["preserved_failure_directory"] = str(root)
            print(f"Failure data retained: {root}", flush=True)


def lifecycle(report, sidecar, suite, executable, frontend, temporary_root):
    with check(report, "same_home_second_server_rejected") as item:
        pid, rid, paused = suite.paused_run("退出时活动训练")
        owned_workers = wait_for(lambda: descendants(sidecar.process.pid), "Cannot identify the owned training process")
        second = Sidecar(executable, frontend, sidecar.home)
        try:
            second.process.wait(timeout=30)
            for thread in second.threads:
                thread.join(timeout=2)
            ensure(second.process.returncode != 0, "Second service claimed the same project home")
            ensure(not any('"type": "ready"' in line for line in second.stdout), "Second service emitted a ready handshake")
            ensure(suite.state(pid, rid)["status"] == "paused", "Second service changed the live run's status")
            ensure(suite.api.json("GET", "/api/health")["status"] == "ok", "Original service stopped responding")
            item["evidence"] = {"second_service": second.evidence(), "active_run_status": "paused", "owned_worker_pids": owned_workers}
        finally:
            if second.process.poll() is None:
                second.stop()

    with check(report, "shutdown_reaps_active_worker_and_releases_port") as item:
        port = sidecar.ready["port"]
        sidecar.stop()
        ensure(not sidecar.forced_cleanup and sidecar.process.returncode == 0, "Normal shutdown required forced cleanup or failed")
        wait_for(lambda: all(not process_exists(child) for child in owned_workers), "Training worker survived normal shutdown", timeout=10)
        wait_for(lambda: port_closed(port), "HTTP port remained open after shutdown", timeout=10)
        saved = json.loads((sidecar.home / "projects" / pid / "runs" / rid / "run.json").read_text())
        ensure(saved["status"] in {"cancelled", "interrupted"}, "Active run was incorrectly marked completed during shutdown")
        item["evidence"] = {"service": sidecar.evidence(), "worker_pids": owned_workers, "workers_gone": True,
                            "port_released": True, "persisted_run_status": saved["status"]}

    with check(report, "restart_preserves_saved_projects") as item:
        reopened = Sidecar(executable, frontend, sidecar.home)
        try:
            api = reopened.start()
            restored = api.json("GET", f"/api/projects/{suite.digits_project['id']}")
            ensure(restored["active_model_run_id"] == suite.digits_project["active_model_run_id"], "Restart lost saved model")
            saved = api.json("GET", f"/api/projects/{pid}/runs/{rid}")
            ensure(saved["status"] in {"cancelled", "interrupted"}, "Restart misrepresented the stopped run")
            item["evidence"] = {"project_id": restored["id"], "active_model_run_id": restored["active_model_run_id"], "stopped_run_status": saved["status"]}
        finally:
            reopened.stop()

    with check(report, "parent_pipe_eof_reaps_active_worker") as item:
        orphan = Sidecar(executable, frontend, temporary_root / "父管道 EOF 数据")
        try:
            api = orphan.start()
            orphan_report = {}
            orphan_suite = Acceptance(api, orphan_report, suite.device)
            pid, rid, _ = orphan_suite.paused_run("父管道关闭")
            worker_pids = wait_for(lambda: descendants(orphan.process.pid), "Cannot identify EOF-test training process")
            port = orphan.ready["port"]
            orphan.stop(eof=True)
            ensure(not orphan.forced_cleanup and orphan.process.returncode == 0, "Parent EOF did not gracefully stop sidecar")
            wait_for(lambda: all(not process_exists(child) for child in worker_pids), "Training worker survived parent EOF", timeout=10)
            wait_for(lambda: port_closed(port), "Port remained open after parent EOF", timeout=10)
            saved = json.loads((orphan.home / "projects" / pid / "runs" / rid / "run.json").read_text())
            ensure(saved["status"] in {"cancelled", "interrupted"}, "EOF interrupted training reported successful completion")
            item["evidence"] = {"service": orphan.evidence(), "worker_pids": worker_pids, "workers_gone": True,
                                "port_released": True, "persisted_run_status": saved["status"], **orphan_report}
        finally:
            orphan.stop()


def main(argv=None):
    parser = argparse.ArgumentParser(description="真实冻结后端/正式 App API 验收")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--executable", type=Path)
    mode.add_argument("--base-url")
    parser.add_argument("--frontend", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args(argv)
    if args.executable and not args.frontend:
        parser.error("--frontend is required with --executable")
    if args.executable and not args.executable.is_file():
        parser.error("Backend executable does not exist")
    if args.frontend and not (args.frontend / "index.html").is_file():
        parser.error("Frontend index.html does not exist")
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"started_at": datetime.now(timezone.utc).isoformat(), "mode": "existing_app_api" if args.base_url else "owned_sidecar",
              "requested_device": args.device, "checks": [], "status": "running", "network_downloads": False,
              "existing_app_service_will_be_stopped": False}
    scheduled = ["frontend_same_origin_available", "blank_project_blocks_unbound_training",
                 "real_digits_training_and_trace", "saved_model_reload_matches_predictions",
                 "nfproject_export_import_and_isolation", "nfmodule_export_import_and_reuse",
                 "real_numeric_regression", "pause_step_resume_cancel_and_recording"]
    if args.executable:
        scheduled = ["instance_handshake_and_clean_environment_start", *scheduled,
                     "same_home_second_server_rejected", "shutdown_reaps_active_worker_and_releases_port",
                     "restart_preserves_saved_projects", "parent_pipe_eof_reaps_active_worker"]
    sidecar, suite = None, None
    started = time.monotonic()
    with acceptance_home(report) as temporary_root:
        try:
            if args.base_url:
                api = API(args.base_url)
                report["base_url"] = api.base_url
                report["preexisting_project_ids"] = [p["id"] for p in api.json("GET", "/api/projects")["projects"]]
            else:
                args.executable, args.frontend = args.executable.resolve(), args.frontend.resolve()
                with check(report, "instance_handshake_and_clean_environment_start") as item:
                    sidecar = Sidecar(args.executable, args.frontend, temporary_root / "中文 空格项目数据")
                    api = sidecar.start()
                    item["evidence"] = sidecar.evidence()
                    report["temporary_home"] = str(sidecar.home)
            with check(report, "frontend_same_origin_available") as item:
                _, document = api.request("GET", "/")
                ensure(b"<html" in document.lower() and b"<script" in document.lower(), "Backend did not serve the built frontend")
                item["evidence"] = {"html_bytes": len(document), "health": api.json("GET", "/api/health")}
            suite = Acceptance(api, report, args.device)
            cases = [("blank_project_blocks_unbound_training", suite.missing_data),
                     ("real_digits_training_and_trace", suite.digits),
                     ("saved_model_reload_matches_predictions", suite.reload),
                     ("nfproject_export_import_and_isolation", suite.project_archive),
                     ("nfmodule_export_import_and_reuse", suite.module_archive),
                     ("real_numeric_regression", suite.regression),
                     ("pause_step_resume_cancel_and_recording", suite.controls)]
            for name, operation in cases:
                with check(report, name) as item:
                    item["evidence"] = operation()
            if sidecar:
                lifecycle(report, sidecar, suite, args.executable, args.frontend, temporary_root)
            else:
                report["checks"].append({"name": "service_lifecycle", "status": "not_run", "reason": "Existing App owns its service; acceptance does not shut it down"})
                report["postexisting_project_ids"] = [p["id"] for p in api.json("GET", "/api/projects")["projects"]]
                ensure(set(report["preexisting_project_ids"]) <= set(report["postexisting_project_ids"]), "An existing project disappeared")
            report["status"] = "passed"
        except Exception as exc:
            report.update(status="failed", error=str(exc), traceback=traceback.format_exc())
        except KeyboardInterrupt:
            report.update(status="interrupted", error="Acceptance interrupted by the operator")
        finally:
            try:
                if suite and (sidecar is None or sidecar.process.poll() is None):
                    report["owned_run_cleanup"] = suite.cancel_owned_runs()
                if sidecar:
                    sidecar.stop()
                    report["final_sidecar"] = sidecar.evidence()
                    if sidecar.forced_cleanup:
                        report["status"] = "failed"
            except Exception as exc:
                report.update(status="failed", cleanup_error=str(exc))
            attempted = {item["name"] for item in report["checks"]}
            report["checks"].extend({"name": name, "status": "not_run", "reason": "An earlier check failed or the operator interrupted acceptance"}
                                    for name in scheduled if name not in attempted)
            report["elapsed_seconds"] = round(time.monotonic() - started, 3)
            report["finished_at"] = datetime.now(timezone.utc).isoformat()
            if report["status"] != "passed":
                report["preserved_failure_directory"] = str(temporary_root)
            output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(f"{report['status'].upper()}: {sum(c['status'] == 'passed' for c in report['checks'])} checks passed; report: {output}", flush=True)
    if report["status"] != "passed":
        print(report.get("error", "Forced process cleanup was required"), file=sys.stderr)
    if args.base_url:
        print("App 中新增的验收项目：" + ", ".join(p["id"] for p in report.get("created_projects", [])), flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
