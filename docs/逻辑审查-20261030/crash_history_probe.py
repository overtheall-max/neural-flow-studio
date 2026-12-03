"""Crash only an owned temporary sidecar to inspect durable trace recovery."""
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from accept_backend import Sidecar


def last_trace_event(path):
    try:
        with path.open("rb") as handle:
            handle.seek(max(0, path.stat().st_size - 65536))
            rows = handle.read().splitlines()
        for row in reversed(rows):
            try:
                return json.loads(row)
            except ValueError:
                continue
    except FileNotFoundError:
        pass
    return {"seq": 0}


def main():
    report = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "scope": "Abnormal termination of only an owned temporary source sidecar; no user app"}
    with tempfile.TemporaryDirectory(prefix="NFS 崩溃历史审查 ") as temporary:
        home = Path(temporary) / "home"
        wrapper = Path(temporary) / "source-wrapper"
        wrapper.write_text(f"#!{ROOT / '.build-venv/bin/python'}\nimport sys\nsys.path.insert(0, {str(ROOT / 'backend')!r})\nfrom neural_studio.desktop_entry import main\nraise SystemExit(main())\n")
        wrapper.chmod(0o700)
        service = Sidecar(wrapper, ROOT / "frontend/dist", home)
        try:
            api = service.start()
            project = api.json("POST", "/api/projects", {"name": "崩溃回放边界", "template": "digits"}, expected=(201,))
            pid = project["id"]
            run = api.json("POST", f"/api/projects/{pid}/runs", {"mode": "train", "settings": {
                "epochs": 500, "batch_size": 64, "training_replay": True, "record_trace": True}}, expected=(201,))
            rid = run["run_id"]
            run_path = f"/api/projects/{pid}/runs/{rid}"
            directory = home / "projects" / pid / "runs" / rid
            deadline = time.monotonic() + 20
            ahead = None
            while time.monotonic() < deadline:
                meta = json.loads((directory / "run.json").read_text())
                tail = last_trace_event(directory / "trace.jsonl")
                if tail["seq"] > meta["last_seq"] + 2200:
                    ahead = {"metadata_seq_before_kill": meta["last_seq"], "trace_seq_before_kill": tail["seq"]}
                    break
                time.sleep(.002)
            if ahead is None:
                raise AssertionError("Could not expose trace/metadata checkpoint interval")
            os.kill(service.process.pid, signal.SIGKILL)
            service.process.wait(timeout=5)
            service._kill_owned_group()
            service.stop()
            persisted_meta = json.loads((directory / "run.json").read_text())
            persisted = []
            for line in (directory / "trace.jsonl").read_text().splitlines():
                try:
                    persisted.append(json.loads(line))
                except ValueError:
                    pass
            service = Sidecar(wrapper, ROOT / "frontend/dist", home)
            api = service.start()
            recovered = api.json("GET", run_path)
            first = api.json("GET", run_path + "/events", query={"limit": 1000})
            second = api.json("GET", run_path + "/events", query={"limit": 1000, "after": first["next_after"]})
            report.update(ahead)
            report.update(metadata_seq_after_kill=persisted_meta["last_seq"], persisted_trace_count=len(persisted),
                persisted_trace_last_seq=persisted[-1]["seq"], recovered_status=recovered["status"], recovered_last_seq=recovered["last_seq"],
                page_one={key: value for key, value in first.items() if key != "events"},
                page_one_event_count=len(first["events"]), page_one_last_event=first["events"][-1]["seq"],
                page_two_event_count=len(second["events"]), page_two_last_event=second["events"][-1]["seq"] if second["events"] else None,
                frontend_would_stop=not first["has_more"] and first["next_after"] >= first["last_seq"],
                durable_events_hidden_after_first_page=len(persisted)-len(first["events"]))
        finally:
            service.stop()
            service._kill_owned_group()
    destination = ROOT / "docs/逻辑审查-20261030/crash-history-evidence.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
