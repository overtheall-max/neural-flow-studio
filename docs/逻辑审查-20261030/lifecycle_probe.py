"""Read-only product review: exercise real workers in an isolated temporary home."""
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from fastapi.testclient import TestClient
from neural_studio.api import create_app


def until(fn, description, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = fn()
        if value:
            return value
        time.sleep(.015)
    raise RuntimeError("timeout: " + description)


def main():
    evidence = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "checks": {}, "scope": "source API and actual owned Python worker processes, temporary data only"}
    with tempfile.TemporaryDirectory(prefix="NFS 生命周期审查 ") as temporary:
        home = Path(temporary)
        app = create_app(home)
        with TestClient(app) as client:
            manager = app.state.manager
            project = client.post("/api/projects", json={"name": "取消与单步审查", "template": "digits"}).json()
            pid = project["id"]
            response = client.post(f"/api/projects/{pid}/runs", json={"mode": "train", "settings": {"epochs": 500, "batch_size": 16, "training_replay": True, "record_trace": False}})
            assert response.status_code == 201, response.text
            rid = response.json()["run_id"]
            path = f"/api/projects/{pid}/runs/{rid}"
            state = manager.states[(pid, rid)]
            control = lambda action: client.post(path + "/control", json={"action": action})
            assert control("pause").status_code == 200
            until(lambda: state.summary()["status"] == "paused", "initial pause")
            assert client.patch(path + "/recording", json={"enabled": True}).status_code == 200
            before = state.summary()["last_seq"]
            # Suspend ONLY this probe's owned worker to deterministically expose
            # two accepted controls before its next scheduler checkpoint.
            os.kill(state.process.pid, signal.SIGSTOP)
            try:
                first, second = control("step"), control("step")
                tokens = json.loads((state.directory / "control.json").read_text())
            finally:
                os.kill(state.process.pid, signal.SIGCONT)
            until(lambda: state.summary()["status"] == "paused" and state.summary()["last_seq"] > before, "stepped and paused")
            time.sleep(.15)
            step_events = [event for event in state.events if event["seq"] > before]
            resumes = [event for event in step_events if event["type"] == "run_resumed"]
            outputs = [event for event in step_events if event["type"] == "sample_decided" and event.get("input_port") == "in"]
            evidence["checks"]["two_accepted_steps"] = {
                "http_codes": [first.status_code, second.status_code], "responses": [first.json(), second.json()],
                "control_file": tokens, "resumed_events": resumes, "output_decision_count": len(outputs),
                "batch_size": 16, "expected_batches": 2, "actual_batches": len(resumes),
                "probe_note": "SIGSTOP/SIGCONT touched only the owned temporary worker; it amplifies the legitimate request-before-checkpoint interleaving."}

            # Verify start admission while two independent projects are paused.
            same = client.post(f"/api/projects/{pid}/runs", json={"mode": "train"})
            other = client.post("/api/projects", json={"name": "并发二", "template": "regression"}).json()
            second_start = client.post(f"/api/projects/{other['id']}/runs", json={"mode": "train", "settings": {"epochs": 500}})
            second_rid = second_start.json()["run_id"]
            second_state = manager.states[(other["id"], second_rid)]
            second_path = f"/api/projects/{other['id']}/runs/{second_rid}"
            client.post(second_path + "/control", json={"action": "pause"})
            until(lambda: second_state.summary()["status"] == "paused", "second independent pause")
            third = client.post("/api/projects", json={"name": "并发三", "template": "regression"}).json()
            third_start = client.post(f"/api/projects/{third['id']}/runs", json={"mode": "train"})
            evidence["checks"]["concurrency"] = {"same_project": same.status_code, "second_project": second_start.status_code,
                "third_project": third_start.status_code, "desktop_status": client.get("/api/desktop/status").json()}

            # Stop recording, do one real batch, then restore recording and cancel.
            off = client.patch(path + "/recording", json={"enabled": False}).json()
            before = state.summary()["last_seq"]
            assert control("step").status_code == 200
            until(lambda: state.summary()["status"] == "paused" and state.summary()["last_seq"] > before, "unrecorded step")
            on = client.patch(path + "/recording", json={"enabled": True}).json()
            assert control("cancel").status_code == 200
            state.thread.join(timeout=10)
            assert not state.thread.is_alive()
            meta = client.get(path).json()
            physical_result = json.loads((state.directory / "result.json").read_text())
            physical_outputs = physical_result["outputs"]
            actual_rows = sum(len((app.state.store.directory(pid) / item["path"]).read_text().splitlines()) for item in physical_outputs)
            files = client.get(path + "/files").json()["files"]
            classified = client.get(path + "/classification").json()
            evidence["checks"]["cancelled_partial_results"] = {
                "status": meta["status"], "worker_returncode": state.process.returncode,
                "api_result": meta["result"], "physical_result_cancelled": physical_result["cancelled"],
                "physical_output_records": physical_outputs, "physical_output_rows": actual_rows,
                "api_file_paths": [item["path"] for item in files], "classification_response": classified,
                "metrics_history_count": len(meta["metrics"]["history"])}
            trace = [json.loads(line) for line in (state.directory / "trace.jsonl").read_text().splitlines()]
            cached = list(state.events)
            evidence["checks"]["recording_boundaries"] = {"off": off, "on": on, "boundaries": meta["recording_boundaries"],
                "trace_count": len(trace), "recorded_count": meta["recorded_count"], "session_count": len(cached),
                "trace_exactly_recorded_session_events": trace == [event for event in cached if event["recorded"]],
                "has_unrecorded_batch_sample_events": any(event["type"].startswith("sample_") and not event["recorded"] for event in cached)}
            client.post(second_path + "/control", json={"action": "cancel"})
            second_state.thread.join(timeout=10)

            # Validation and start agree on admission, but execution has its own limit.
            payload = {"mode": "train", "settings": {"epochs": 1, "batch_size": 2048, "training_replay": False}}
            validation = client.post(f"/api/projects/{third['id']}/validate", json=payload)
            started = client.post(f"/api/projects/{third['id']}/runs", json=payload)
            rejected_state = manager.states[(third["id"], started.json()["run_id"])]
            rejected_state.thread.join(timeout=10)
            evidence["checks"]["batch_size_admission"] = {"validation_http": validation.status_code, "validation": validation.json(),
                "start_http": started.status_code, "run_status": rejected_state.meta["status"], "error": rejected_state.meta["error"]}
            evidence["checks"]["owned_workers_reaped"] = all(state.process.poll() is not None for state in manager.states.values())

        with TestClient(create_app(home)) as restarted:
            recovered = restarted.get(path).json()
            trace_page = restarted.get(path + "/events", params={"limit": 2000}).json()
            evidence["checks"]["restart_history"] = {"status": recovered["status"], "result": recovered["result"],
                "events_count": len(trace_page["events"]), "partial": trace_page["partial"],
                "classification": restarted.get(path + "/classification").json()}
    destination = ROOT / "docs" / "逻辑审查-20261030" / "lifecycle-evidence.json"
    destination.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"report": str(destination), "checks": evidence["checks"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
