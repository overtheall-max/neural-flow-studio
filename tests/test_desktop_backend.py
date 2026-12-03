"""Desktop process contracts, including real owned-process shutdown."""
from copy import deepcopy
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import time
import types
import urllib.request

import pytest
from fastapi.testclient import TestClient

from neural_studio.api import create_app
from neural_studio.desktop_entry import main
from neural_studio.projects import ConflictError, ProjectStore, read_json
from neural_studio.registry import ModuleRegistry
from neural_studio.runs import RunManager, worker_command

ROOT = Path(__file__).resolve().parents[1]


def child_environment():
    return {**os.environ, "PYTHONPATH": str(ROOT / "backend"), "PYTHONDONTWRITEBYTECODE": "1"}


def test_api_import_never_creates_a_store_or_changes_existing_runs(tmp_path):
    home = tmp_path / "原项目 数据"
    run = home / "projects" / ("a" * 32) / "runs" / ("b" * 32) / "run.json"
    run.parent.mkdir(parents=True)
    run.write_text('{"status":"running"}')
    result = subprocess.run([sys.executable, "-B", "-c", "import neural_studio.api"],
                            env={**child_environment(), "STUDIO_HOME": str(home)}, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert run.read_text() == '{"status":"running"}'
    assert sorted(p.name for p in home.iterdir()) == ["projects"]


def test_frontend_directory_and_desktop_status_are_explicit(tmp_path):
    frontend = tmp_path / "程序 资源"
    frontend.mkdir()
    (frontend / "index.html").write_text("<html>桌面专用资源</html>")
    with TestClient(create_app(tmp_path / "用户 数据", frontend_dir=frontend)) as client:
        assert "桌面专用资源" in client.get("/").text
        assert client.get("/api/desktop/status").json() == {"active_runs": 0, "shutting_down": False}
        client.app.state.manager.begin_shutdown()
        assert client.get("/api/desktop/status").json()["shutting_down"] is True
        project = client.post("/api/projects", json={"name": "关闭检查"}).json()
        response = client.post(f'/api/projects/{project["id"]}/runs', json={"mode": "train"})
        assert response.status_code == 409
        assert "退出" in response.json()["detail"]


def test_frozen_command_keeps_request_path_as_one_argument(monkeypatch, tmp_path):
    request = tmp_path / "含 空格" / "请求.json"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert worker_command(request) == [sys.executable, "--worker", "--request", str(request)]
    monkeypatch.delattr(sys, "frozen")
    assert worker_command(request) == [sys.executable, "-m", "neural_studio.worker", "--request", str(request)]


def test_dispatcher_strips_worker_flag_and_propagates_exit_code_without_api_import():
    script = """
import sys, types
from neural_studio.desktop_entry import main
worker = types.ModuleType('neural_studio.worker')
def run(args):
    assert args == ['--request', '含 空格/请求.json']
    assert 'neural_studio.api' not in sys.modules
    return 7
worker.main = run
sys.modules['neural_studio.worker'] = worker
raise SystemExit(main(['--worker', '--request', '含 空格/请求.json']))
"""
    result = subprocess.run([sys.executable, "-B", "-c", script], env=child_environment(), capture_output=True, text=True)
    assert result.returncode == 7, result.stderr
    assert not result.stdout


def test_worker_accepts_explicit_arguments_and_reports_bad_request_to_stderr(tmp_path, capsys):
    from neural_studio.worker import main as worker_main
    request = tmp_path / "坏 请求.json"
    request.write_text("broken json")
    assert worker_main(["--request", str(request)]) == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert "运行失败" in captured.err


@pytest.mark.skipif(os.name != "posix", reason="POSIX SIGTERM/SIGKILL cleanup contract")
def test_shutdown_kills_and_reaps_a_worker_that_ignores_terminate(tmp_path, monkeypatch):
    store = ProjectStore(tmp_path / "studio")
    manager = RunManager(store, ModuleRegistry(store.home))
    project = store.create("退出进程测试")
    datasets = []
    for name in ["train", "validation"]:
        datasets.append(store.add_dataset_bytes(project["id"], [(name + ".csv", b"x,label\n0,0\n1,1\n")], "csv"))
    graph = deepcopy(project["graph"])
    graph["nodes"][0]["parameters"].update(train_dataset=datasets[0]["id"], validation_dataset=datasets[1]["id"])
    project = store.update(project["id"], graph=graph)
    marker = tmp_path / "stubborn-worker-ready"
    script = "import signal,time,pathlib; signal.signal(signal.SIGTERM,signal.SIG_IGN); pathlib.Path(%r).touch(); time.sleep(60)" % str(marker)
    monkeypatch.setattr("neural_studio.runs.worker_command", lambda request: [sys.executable, "-B", "-c", script])
    state = None
    try:
        state, validation = manager.start(project, graph, "train", project["settings"])
        assert validation["valid"]
        deadline = time.monotonic() + 5
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        assert marker.exists()
        manager.close(grace_seconds=0, terminate_seconds=.15)
        assert state.process.returncode == -signal.SIGKILL
        assert state.process.poll() is not None
        assert not state.thread.is_alive()
        assert read_json(state.directory / "run.json")["status"] == "interrupted"
        with pytest.raises(ConflictError, match="退出"):
            manager.start(project, graph, "train", project["settings"])
    finally:
        if state and state.process and state.process.poll() is None:
            state.process.kill()
            state.process.wait()
        manager.close(grace_seconds=0, terminate_seconds=.15)


@pytest.mark.parametrize("shutdown", ["command", "eof"])
def test_ready_handshake_http_data_lock_and_parent_pipe_shutdown(tmp_path, shutdown):
    home = tmp_path / "用户 数据"
    command = [sys.executable, "-B", "-m", "neural_studio.desktop_entry", "--serve", "--home", str(home),
               "--frontend", str(ROOT / "frontend" / "dist"), "--instance", "instance-中文-123"]
    process = subprocess.Popen(command, env=child_environment(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, encoding="utf-8")
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            assert selector.select(20), "server did not provide a ready handshake"
        ready_line = process.stdout.readline()
        assert ready_line, process.stderr.read()
        ready = json.loads(ready_line)
        assert ready["type"] == "ready" and ready["instance_id"] == "instance-中文-123"
        assert ready["host"] == "127.0.0.1" and ready["port"] > 0
        url = f'http://127.0.0.1:{ready["port"]}'
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url + "/api/desktop/status", timeout=3) as response:
            assert json.load(response) == {"active_runs": 0, "shutting_down": False}
        with opener.open(url, timeout=3) as response:
            assert response.status == 200
        second = subprocess.run(command, env=child_environment(), input="", capture_output=True, text=True, timeout=15)
        assert second.returncode != 0 and "已有服务" in second.stderr
        if shutdown == "command":
            process.stdin.write("shutdown\n")
            process.stdin.flush()
        else:
            process.stdin.close()
        assert process.wait(timeout=15) == 0, process.stderr.read()
        assert not process.stdout.read().strip(), "server stdout must contain only one ready message"
        with pytest.raises(Exception):
            opener.open(url + "/api/health", timeout=1)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        for stream in [process.stdin, process.stdout, process.stderr]:
            if stream:
                stream.close()
