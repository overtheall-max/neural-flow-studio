"""Sidecar dispatcher: serve and compute are deliberately separate import paths.

The desktop parent owns stdin. ``shutdown\n`` or EOF closes the server, while
stdout carries one ready message after the HTTP socket is accepting requests.
Worker stdout remains the existing JSONL event stream.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import multiprocessing
import os
from pathlib import Path
import platform
import socket
import sys
import threading


@contextmanager
def home_lock(home: Path):
    """Do not let another manager reinterpret this server's live run records."""
    home.mkdir(parents=True, exist_ok=True)
    with (home / ".server.lock").open("a+b") as handle:
        if os.name == "posix":
            import fcntl
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("此项目数据目录已有服务在使用，请关闭已有应用后重试。") from exc
        else:
            import msvcrt
            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("此项目数据目录已有服务在使用，请关闭已有应用后重试。") from exc
        try:
            yield
        finally:
            if os.name == "posix":
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            else:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def serve(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Neural Flow Studio 桌面后端")
    parser.add_argument("--home", required=True, type=Path)
    parser.add_argument("--frontend", required=True, type=Path)
    parser.add_argument("--instance", required=True)
    args = parser.parse_args(argv)
    home = args.home.expanduser().resolve()
    frontend = args.frontend.expanduser().resolve()
    if not (frontend / "index.html").is_file():
        parser.error("缺少前端资源 index.html，请重新构建或安装应用。")
    os.environ["STUDIO_HOME"] = str(home)
    os.environ["STUDIO_FRONTEND"] = str(frontend)

    # Neither import is reached in worker mode.
    import uvicorn
    from neural_studio import __version__
    from neural_studio.api import create_app

    with home_lock(home):
        app = create_app(home, frontend_dir=frontend)
        bound = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            bound.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            bound.bind(("127.0.0.1", 0))
            bound.listen(128)
            bound.setblocking(False)
            host, port = bound.getsockname()

            class DesktopServer(uvicorn.Server):
                async def startup(self, sockets=None):
                    await super().startup(sockets=sockets)
                    if self.started and not self.should_exit:
                        print(json.dumps({"type": "ready", "host": host, "port": port,
                                          "instance_id": args.instance, "version": __version__}), flush=True)

                def handle_exit(self, sig, frame):
                    app.state.manager.begin_shutdown()
                    super().handle_exit(sig, frame)

            log_config = {
                "version": 1, "disable_existing_loggers": False,
                "formatters": {"default": {"format": "%(levelname)s: %(message)s"}},
                "handlers": {"default": {"class": "logging.StreamHandler", "stream": "ext://sys.stderr", "formatter": "default"}},
                "loggers": {"uvicorn": {"handlers": ["default"], "level": "INFO", "propagate": False},
                            "uvicorn.error": {"level": "INFO"}, "uvicorn.access": {"handlers": ["default"], "propagate": False}},
            }
            server = DesktopServer(uvicorn.Config(app, host=host, port=port, loop="asyncio", http="h11",
                                                 ws="none", lifespan="on", access_log=False,
                                                 timeout_graceful_shutdown=8, log_config=log_config))

            def control():
                try:
                    while True:
                        line = sys.stdin.readline(4096) if sys.stdin is not None else ""
                        if not line or line.strip() == "shutdown":
                            break
                except (OSError, ValueError):
                    pass
                finally:
                    app.state.manager.begin_shutdown()
                    server.should_exit = True

            threading.Thread(target=control, name="desktop-parent-control", daemon=True).start()
            server.run(sockets=[bound])
            return 0 if server.started else 1
        finally:
            app.state.manager.close()
            bound.close()


def diagnostics() -> int:
    """Report actual loaded paths; this is not a training acceptance check."""
    import importlib
    import importlib.metadata
    from neural_studio import __version__
    result = {"version": __version__, "executable": sys.executable, "python": platform.python_version(),
              "architecture": platform.machine(), "frozen": bool(getattr(sys, "frozen", False)),
              "bundle_root": getattr(sys, "_MEIPASS", None), "modules": {}}
    for name, dist in [("torch", "torch"), ("numpy", "numpy"), ("PIL", "Pillow"), ("sklearn", "scikit-learn"),
                       ("fastapi", "fastapi"), ("uvicorn", "uvicorn"), ("python_multipart", "python-multipart")]:
        module = importlib.import_module(name)
        result["modules"][name] = {"version": importlib.metadata.version(dist), "path": module.__file__}
    import torch
    result["mps"] = {"is_built": torch.backends.mps.is_built(), "is_available": torch.backends.mps.is_available()}
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


def main(argv=None) -> int:
    multiprocessing.freeze_support()
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "--worker":
        from neural_studio.worker import main as worker_main
        return worker_main(args[1:])
    if args and args[0] == "--serve":
        return serve(args[1:])
    if args == ["--diagnostics"]:
        return diagnostics()
    parser = argparse.ArgumentParser(description="Neural Flow Studio 后端：--serve / --worker / --diagnostics")
    parser.error("请选择 --serve、--worker 或 --diagnostics 模式。")


if __name__ == "__main__":
    raise SystemExit(main())
