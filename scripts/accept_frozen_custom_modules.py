#!/usr/bin/env python3
"""Real custom-code acceptance against a frozen executable; standard library only.

Uses isolated temporary project homes and never changes system networking. Failed
homes are retained. This complements accept_backend.py's baseline acceptance.
"""
from copy import deepcopy
from datetime import datetime, timezone
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
import traceback

from accept_backend import Acceptance, Sidecar, acceptance_home, check, ensure, port_closed, wait_for


MULTI_CODE = '''def transform(inputs, config):
    left, right = inputs["left"], inputs["right"]
    return {"sum": left + right + config.get("offset", 0), "difference": left - right}
'''

COMBINED_CODE = '''def transform(inputs, config):
    return {"out": np.sum(inputs["in"], axis=1, keepdims=True)}
'''

MODEL_CODE = '''import torch
from torch import nn
class UserResidual(nn.Module):
    def __init__(self, width, outputs):
        super().__init__()
        self.register_buffer("mask", torch.ones(width, dtype=torch.bool))
        self.direct = nn.Linear(width, outputs)
        self.residual = nn.Sequential(nn.Linear(width, 8), nn.Tanh(), nn.Linear(8, outputs))
    def forward(self, x):
        x = x.flatten(1) * self.mask
        return self.direct(x) + .1 * self.residual(x)
def build_model(input_shape, output_size, config):
    return UserResidual(math.prod(input_shape), output_size)
'''


def edge(name, source, target, source_port="out", target_port="in"):
    return {"id": name, "source": source, "source_port": source_port, "target": target, "target_port": target_port}


class CustomAcceptance(Acceptance):
    def register(self, name, kind, source, **options):
        module = self.api.json("POST", "/api/modules/code", {"name": self.tag + " " + name, "kind": kind,
                               "source": source, "trusted": True, **options}, expected=(201,))
        self.modules.append(module["id"])
        ensure(module["type"] == "module" and module["trusted"], "Code was not registered as a trusted uniform module")
        return module

    def update(self, pid, graph):
        return self.api.json("PUT", f"/api/projects/{pid}", {"graph": graph})

    def rows(self, pid, state, phase="run"):
        result = []
        for item in state["result"]["outputs"]:
            if item["phase"] != phase:
                continue
            _, content = self.api.request("GET", f"/api/projects/{pid}/file", query={"path": item["path"]})
            result.extend({**json.loads(line), "output_node": item["node_id"]} for line in content.decode().splitlines())
        return result

    def execute(self, pid, *, mode="run", settings=None):
        rid = self.run(pid, mode=mode, settings={"record_trace": True, **(settings or {})})
        return self.completed(pid, rid)

    def inputs(self, project, root):
        paths = [root / "左路 数据.csv", root / "右路 数据.csv"]
        paths[0].write_text("id,x\na,1\nb,3\n")
        paths[1].write_text("id,x\nb,2\na,5\n")
        values = [self.api.json("POST", f"/api/projects/{project['id']}/datasets/import-path",
                               {"path": str(path), "kind": "csv", "options": {"label_column": None}}, expected=(201,)) for path in paths]
        return {"id": "input", "type": "input", "parameters": {"input_mode": "multiple", "sources": [
            {"port": "left", "run_dataset": values[0]["id"]}, {"port": "right", "run_dataset": values[1]["id"]}]}}

    def trace_edges(self, pid, state, graph):
        events = self.events(pid, state["run_id"])
        emitted = {event["packet_id"]: event for event in events if event["type"] == "sample_emitted"}
        expected = {(e["source"], e["source_port"], e["target"], e["target_port"]) for e in graph["edges"]}
        observed = set()
        matched = 0
        for event in events:
            if event["type"] != "sample_entered":
                continue
            parent = emitted[event["packet_id"]]
            source = parent.get("display_node_id", parent["node_id"])
            target = event.get("display_node_id", event["node_id"])
            if source == target:
                continue
            key = (source, parent.get("display_output_port", parent["output_port"]), target, event.get("display_input_port", event["input_port"]))
            ensure(key in expected, f"Trace references an absent public graph edge: {key}")
            ensure(parent["sample_id"] == event["sample_id"], "Trace mixed sample identities")
            observed.add(key)
            matched += 1
        ensure(observed == expected, "Some public edges had no actual sample flow")
        return {"event_count": len(events), "matched_packet_transfers": matched,
                "public_edges": [list(item) for item in sorted(observed)], "sample_identity_preserved": True}


def numeric_map(rows):
    return {(row["output_node"], row["sample_id"].split(":", 1)[1]): row["values"] for row in rows}


def compare_predictions(expected, actual):
    ensure(len(expected) == len(actual) and len(expected) > 0, "Prediction row counts differ")
    maximum = 0.
    for first, second in zip(expected, actual):
        a, b = float(first["prediction"]), float(second["prediction"])
        ensure(math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-6), "Saved model predictions differ")
        maximum = max(maximum, abs(a-b))
    return maximum


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--frontend", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args(argv)
    args.executable, args.frontend, args.output = args.executable.resolve(), args.frontend.resolve(), args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"started_at": datetime.now(timezone.utc).isoformat(), "status": "running", "checks": [],
              "requested_device": args.device, "executable": str(args.executable), "frontend": str(args.frontend),
              "executable_sha256": hashlib.sha256(args.executable.read_bytes()).hexdigest(),
              "scope": "Frozen binary HTTP/API and actual worker execution; no GUI acceptance implied",
              "system_network_or_power_changes": False, "user_project_data_touched": False}
    sidecars = []
    started = time.monotonic()
    with acceptance_home(report) as root:
        report["temporary_root"] = str(root)
        try:
            with check(report, "frozen_handshake") as item:
                sidecar = Sidecar(args.executable, args.frontend, root / "主验收 临时项目")
                sidecars.append(sidecar)
                api = sidecar.start()
                suite = CustomAcceptance(api, report, args.device)
                item["evidence"] = sidecar.evidence()
            with check(report, "custom_algorithm_multi_input_and_public_trace") as item:
                module = suite.register("用户和差算法", "algorithm", MULTI_CODE,
                                        inputs=[{"name": "left"}, {"name": "right"}], outputs=[{"name": "sum"}, {"name": "difference"}])
                project = suite.create("多输入算法", "blank")
                pid = project["id"]
                inp = suite.inputs(project, root)
                graph = {"format_version": "0.2", "nodes": [inp, {"id": "call", "type": "module", "parameters": module["defaults"]},
                    {"id": "sum", "type": "output", "parameters": {"task": "values", "adapter": "threshold", "threshold": 5.5}},
                    {"id": "difference", "type": "output", "parameters": {"task": "values"}}],
                    "edges": [edge("a", "input", "call", "left", "left"), edge("b", "input", "call", "right", "right"),
                              edge("c", "call", "sum", "sum"), edge("d", "call", "difference", "difference")]}
                suite.update(pid, graph)
                state = suite.execute(pid)
                rows = suite.rows(pid, state)
                ensure(numeric_map(rows) == {("sum", "a"): [1.0], ("sum", "b"): [0.0], ("difference", "a"): [-4.0], ("difference", "b"): [1.0]}, "User algorithm values or ID pairing differ")
                item["evidence"] = {"project_id": pid, "module_id": module["id"], "run_id": state["run_id"], "rows": rows,
                                    "preparation_calls": state["result"].get("preparation_calls"), **suite.trace_edges(pid, state, graph)}
            with check(report, "combined_input_dynamic_code") as item:
                combined = suite.register("组合记录求和", "algorithm", COMBINED_CODE)
                source = deepcopy(inp)
                source["parameters"]["input_mode"] = "combined"
                composite = {"format_version": "0.2", "nodes": [source, {"id": "call", "type": "module", "parameters": combined["defaults"]},
                             {"id": "sum", "type": "output", "parameters": {"task": "values"}}],
                             "edges": [edge("a", "input", "call"), edge("b", "call", "sum")]}
                suite.update(pid, composite)
                state = suite.execute(pid)
                ensure([row["values"] for row in suite.rows(pid, state)] == [[6.0], [5.0]], "Combined input did not preserve named record fields")
                item["evidence"] = {"run_id": state["run_id"], "rows": suite.rows(pid, state), **suite.trace_edges(pid, state, composite)}
                suite.update(pid, graph)
            with check(report, "algorithm_capsule_import_trust_and_output_adapter") as item:
                capsule = api.json("POST", f"/api/projects/{pid}/modules", {"name": "算法与输出适配封装", "include_weights": False}, expected=(201,))
                ensure({node["type"] for node in capsule["mini_graph"]["nodes"]} == {"custom_algorithm", "adapt"}, "Capsule lost actual output computation")
                _, package = api.request("GET", f"/api/modules/{capsule['id']}/download")
                imported = api.upload("/api/modules/import", "算法.nfmodule", package)
                ensure(imported["requires_code_trust"] and not imported["trusted"], "Imported code gained trust without local review")
                second = suite.create("调用封装算法", "blank")
                sid = second["id"]
                new_input = suite.inputs(second, root)
                call = {"format_version": "0.2", "nodes": [new_input, {"id": "call", "type": "module", "parameters": imported["defaults"]},
                        {"id": "sum", "type": "output", "parameters": {"task": "values"}}, {"id": "difference", "type": "output", "parameters": {"task": "values"}}],
                        "edges": [edge("a", "input", "call", "left", "in_1"), edge("b", "input", "call", "right", "in_2"),
                                  edge("c", "call", "sum", "out_1"), edge("d", "call", "difference", "out_2")]}
                suite.update(sid, call)
                api.request("POST", f"/api/projects/{sid}/runs", {"mode": "run"}, expected=(422,))
                code = api.json("GET", f"/api/modules/{imported['id']}/code")
                ensure(code["implementations"][0]["source"] == MULTI_CODE, "Imported source differs")
                api.json("POST", f"/api/modules/{imported['id']}/trust", {"trusted": True})
                reused = suite.execute(sid)
                ensure(numeric_map(suite.rows(sid, reused)) == numeric_map(rows), "Capsule export changed numerical behavior")
                item["evidence"] = {"module_id": imported["id"], "project_id": sid, "run_id": reused["run_id"],
                                    "mini_graph": capsule["mini_graph"], "trust_gate_http_status": 422, **suite.trace_edges(sid, reused, call)}
            with check(report, "custom_pytorch_train_save_and_reload") as item:
                custom_model = suite.register("用户残差模型", "model", MODEL_CODE, task="regression")
                model_project = suite.create("自定义模型训练", "regression")
                mid = model_project["id"]
                model_graph = deepcopy(model_project["graph"])
                for node in model_graph["nodes"]:
                    if node["type"] == "network":
                        node.update(type="module", parameters=custom_model["defaults"])
                suite.update(mid, model_graph)
                trained = suite.execute(mid, mode="train", settings={"epochs": 12, "batch_size": 64, "learning_rate": .02, "save_model": True})
                ensure(trained["result"]["model_saved"] and trained["result"]["metrics"]["test"]["rmse"] < .3, "Custom nn.Module did not learn/save")
                expected = suite.rows(mid, trained, phase="test")
                reloaded = suite.execute(mid)
                difference = compare_predictions(expected, suite.rows(mid, reloaded))
                item["evidence"] = {"project_id": mid, "module_id": custom_model["id"], "train_run_id": trained["run_id"], "reload_run_id": reloaded["run_id"],
                                    "actual_device": trained["result"]["device"], "metrics": trained["result"]["metrics"], "model_saved": True,
                                    "test_rows": len(expected), "max_reload_prediction_difference": difference, **suite.trace_edges(mid, reloaded, model_graph)}
            with check(report, "custom_model_nfproject_fresh_home_restore") as item:
                _, backup = api.request("GET", f"/api/projects/{mid}/export")
                fresh_sidecar = Sidecar(args.executable, args.frontend, root / "全新应用 无资源库")
                sidecars.append(fresh_sidecar)
                fresh_api = fresh_sidecar.start()
                fresh_report = {}
                fresh_suite = CustomAcceptance(fresh_api, fresh_report, args.device)
                restored = fresh_api.upload("/api/projects/import", "用户模型.nfproject", backup)
                ensure(restored["id"] != mid, "Restored project identity was not isolated")
                fresh_api.request("POST", f"/api/projects/{restored['id']}/runs", {"mode": "run"}, expected=(422,))
                for module_id in restored["imported_module_ids"].values():
                    fresh_api.json("POST", f"/api/modules/{module_id}/trust", {"trusted": True})
                restored_state = fresh_suite.execute(restored["id"])
                difference = compare_predictions(expected, fresh_suite.rows(restored["id"], restored_state))
                item["evidence"] = {"new_project_id": restored["id"], "imported_module_ids": restored["imported_module_ids"],
                                    "run_id": restored_state["run_id"], "max_prediction_difference": difference, "backup_bytes": len(backup),
                                    **fresh_suite.trace_edges(restored["id"], restored_state, restored["graph"])}
            report["status"] = "passed"
        except Exception as exc:
            report.update(status="failed", error=str(exc), traceback=traceback.format_exc())
        finally:
            report["services"] = []
            for sidecar in reversed(sidecars):
                try:
                    sidecar.stop()
                    ensure(not sidecar.forced_cleanup and sidecar.process.returncode == 0, "Service cleanup required force or failed")
                    if sidecar.ready:
                        wait_for(lambda: port_closed(sidecar.ready["port"]), "Service port still open", timeout=8)
                except Exception as exc:
                    report.update(status="failed", cleanup_error=str(exc))
                report["services"].append(sidecar.evidence())
            if report["status"] != "passed":
                report["preserved_failure_directory"] = str(root)
            report["elapsed_seconds"] = round(time.monotonic()-started, 3)
            report["finished_at"] = datetime.now(timezone.utc).isoformat()
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    print(f"{report['status'].upper()}: {args.output}", flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
