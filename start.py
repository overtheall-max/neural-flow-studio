#!/usr/bin/env python3
"""Bootstrap and launch the local app. Uses the bundled built UI, not Node at run time."""
from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time
import urllib.request
import venv
import webbrowser

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"


def environment_python() -> Path:
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def command(args: list[str]) -> None:
    subprocess.run(args, cwd=ROOT, check=True)


def setup() -> None:
    if sys.version_info < (3, 12):
        raise SystemExit("本包已验证的依赖需要 Python 3.12 或以上；建议使用 Python 3.12。")
    python = environment_python()
    if not python.exists():
        print("正在建立项目独立 Python 环境…", flush=True)
        venv.EnvBuilder(with_pip=True).create(VENV)
    command([str(python), "-m", "pip", "install", "--upgrade", "pip"])
    constraints = ROOT / "constraints-tested.txt"
    torch_requirement = "torch>=2.2,<3"
    if constraints.exists():
        torch_requirement = next((line.strip() for line in constraints.read_text(encoding="utf-8").splitlines() if line.startswith("torch==")), torch_requirement)
    probe = subprocess.run([str(python), "-c", "import torch; print(torch.__version__.split('+')[0])"], capture_output=True, text=True)
    expected_version = torch_requirement.split("==", 1)[1] if "==" in torch_requirement else None
    torch_ready = probe.returncode == 0 and (expected_version is None or probe.stdout.strip() == expected_version)
    if not torch_ready:
        args = [str(python), "-m", "pip", "install", torch_requirement]
        if platform.system() in {"Linux", "Windows"}:
            args += ["--index-url", "https://download.pytorch.org/whl/cpu"]
        print("正在安装 PyTorch（Linux/Windows 默认 CPU 版本）…", flush=True)
        command(args)
    args = [str(python), "-m", "pip", "install", "-e", ".[dev]"]
    if constraints.exists():
        args += ["-c", str(constraints)]
    command(args)
    print("依赖安装完成。", flush=True)


def open_when_ready(url: str) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(120):
        try:
            with opener.open(url + "/api/health", timeout=1) as response:
                if response.status == 200:
                    webbrowser.open(url)
                    return
        except Exception:
            time.sleep(0.25)


def main() -> None:
    parser = argparse.ArgumentParser(description="启动本机神经网络可视化工作台")
    parser.add_argument("--setup", action="store_true", help="首次安装或修复项目独立依赖环境")
    parser.add_argument("--install-only", action="store_true", help="只安装依赖")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", type=Path, help="应用数据根目录，默认项目下 .studio")
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("端口须在 1024–65535 之间")
    if args.setup or args.install_only:
        setup()
    if args.install_only:
        return
    if not (ROOT / "frontend" / "dist" / "index.html").is_file():
        raise SystemExit("缺少构建好的界面。请在 frontend 目录运行 npm ci 和 npm run build 后再启动。")
    python = environment_python()
    if not python.exists():
        # A managed deployment may deliberately use its own prepared environment.
        if not all(importlib.util.find_spec(name) for name in ("uvicorn", "torch", "fastapi")):
            raise SystemExit("首次使用请运行：python start.py --setup --open-browser")
        python = Path(sys.executable)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "backend") + os.pathsep + environment.get("PYTHONPATH", "")
    environment["STUDIO_HOME"] = str((args.data_dir or ROOT / ".studio").expanduser().resolve())
    url = f"http://127.0.0.1:{args.port}"
    print(f"工作台：{url}\n数据目录：{environment['STUDIO_HOME']}\n按 Ctrl+C 停止服务。", flush=True)
    if args.open_browser:
        threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()
    process = subprocess.Popen([str(python), "-m", "uvicorn", "neural_studio.api:create_app", "--factory", "--host", "127.0.0.1", "--port", str(args.port)], cwd=ROOT, env=environment)
    try:
        raise SystemExit(process.wait())
    except KeyboardInterrupt:
        process.terminate()
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


if __name__ == "__main__":
    main()

