"""Local neural workbench HTTP API and single-port production frontend."""
from __future__ import annotations

from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, StrictBool, StrictInt

from . import __version__
from .projects import MAX_IMPORT_BYTES, ConflictError, ProjectError, ProjectStore, contained_path, sanitize_settings
from .registry import ModuleRegistry
from .runs import ACTIVE_STATUSES, RunManager

ROOT = Path(__file__).resolve().parents[2]
LOCAL_ORIGIN_PATTERN = r"https?://(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]{1,5})?"


def is_local_origin(origin: str) -> bool:
    """Allow the configured local port and Vite's local port, never remote pages."""
    try:
        parsed = urlsplit(origin)
        return (parsed.scheme in {"http", "https"} and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
                and parsed.username is None and parsed.password is None
                and not parsed.path and not parsed.query and not parsed.fragment
                and (parsed.port is None or 1 <= parsed.port <= 65535))
    except ValueError:
        return False


class StrictBody(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CreateProject(StrictBody):
    name: str
    template: Literal["blank", "digits", "regression"] = "blank"


class UpdateProject(StrictBody):
    name: str | None = None
    graph: dict[str, Any] | None = None
    settings: dict[str, Any] | None = None
    expected_revision: StrictInt | None = None


class RunRequest(StrictBody):
    graph: dict[str, Any] | None = None
    mode: Literal["train", "run"] = "train"
    settings: dict[str, Any] | None = None


class CompileRequest(StrictBody):
    graph: dict[str, Any] | None = None


class ClassificationRouteUpdate(StrictBody):
    node_id: str
    class_source: Literal["auto", "manual"]
    classes: list[Any] | None = None


class ClassificationOutputsPreview(StrictBody):
    graph: dict[str, Any] | None = None
    output_node_id: str | None = None
    classes: list[Any] | None = None
    mode: Literal["train", "run"] | None = None
    synchronize: bool = False
    route_updates: list[ClassificationRouteUpdate] = []


class PathImport(StrictBody):
    path: str
    kind: Literal["csv", "npz", "image_folder"]
    options: dict[str, Any] = {}


class CodeModuleCreate(StrictBody):
    name: str
    description: str = ""
    kind: Literal["algorithm", "model"]
    source: str
    inputs: list[dict] | None = None
    outputs: list[dict] | None = None
    config: dict = {}
    task: Literal["classification", "regression"] = "classification"
    trusted: StrictBool = False


class ModuleTrust(StrictBody):
    trusted: StrictBool


class ModulePublish(StrictBody):
    name: str
    include_weights: StrictBool = True


class ControlRequest(StrictBody):
    action: Literal["pause", "resume", "step", "cancel"]


class RecordRequest(StrictBody):
    enabled: StrictBool


async def upload_bytes(file: UploadFile, max_bytes: int = MAX_IMPORT_BYTES) -> bytes:
    data = bytearray()
    while chunk := await file.read(1024 * 1024):
        data.extend(chunk)
        if len(data) > max_bytes:
            raise HTTPException(413, "上传超过当前本机版本的文件大小限制。")
    await file.close()
    return bytes(data)


def create_app(home: Path | str | None = None, frontend_dir: Path | str | None = None) -> FastAPI:
    store = ProjectStore(home or os.environ.get("STUDIO_HOME", str(ROOT / ".studio")))
    registry = ModuleRegistry(store.home)
    manager = RunManager(store, registry)

    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            manager.close()

    app = FastAPI(title="Neural Flow Studio", version=__version__, lifespan=lifespan)
    app.state.store = store
    app.state.registry = registry
    app.state.manager = manager
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]", "testserver"])
    app.add_middleware(CORSMiddleware, allow_origin_regex=LOCAL_ORIGIN_PATTERN,
                       allow_methods=["GET", "POST", "PUT", "PATCH", "HEAD"], allow_headers=["Content-Type"])

    @app.middleware("http")
    async def local_requests(request: Request, call_next):
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = request.headers.get("origin")
            if origin and not is_local_origin(origin):
                return JSONResponse({"detail": "此本机服务只接受工作台页面或本机客户端的修改请求。"}, status_code=403)
            length = request.headers.get("content-length")
            if length:
                try:
                    limit = MAX_IMPORT_BYTES + 1024 * 1024 if "multipart/form-data" in request.headers.get("content-type", "") else 4 * 1024 * 1024
                    if int(length) > limit:
                        return JSONResponse({"detail": "请求内容超过大小限制。"}, status_code=413)
                except ValueError:
                    return JSONResponse({"detail": "Content-Length 无效。"}, status_code=400)
        return await call_next(request)

    @app.exception_handler(ConflictError)
    async def conflict_handler(_request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(ProjectError)
    async def project_error_handler(_request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.exception_handler(FileNotFoundError)
    async def missing_handler(_request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(ValueError)
    async def validation_error_handler(_request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": __version__, "capabilities": ["projects", "train", "run", "trace", "record", "capsule", "pause", "step", "cancel", "multi_input", "custom_algorithm", "custom_model", "full_session_observation"]}

    @app.get("/api/desktop/status")
    def desktop_status():
        return manager.desktop_status()

    @app.get("/api/projects")
    def projects():
        return {"projects": store.list()}

    @app.post("/api/projects", status_code=201)
    def create_project(body: CreateProject):
        return store.create(body.name, body.template)

    @app.post("/api/projects/import", status_code=201)
    async def import_project(file: UploadFile = File(...)):
        return registry.import_project(store, await upload_bytes(file))

    @app.get("/api/projects/{project_id}")
    def get_project(project_id: str):
        return store.get(project_id)

    @app.put("/api/projects/{project_id}")
    def update_project(project_id: str, body: UpdateProject):
        return store.update(project_id, **body.model_dump())

    @app.post("/api/projects/{project_id}/classification-outputs/preview")
    def classification_outputs_preview(project_id: str, body: ClassificationOutputsPreview):
        from .classification import prepare_classification_outputs
        project = store.get(project_id)
        source = body.graph if body.graph is not None else project["graph"]
        store.validate_graph_paths(source, store.directory(project_id))
        return prepare_classification_outputs(manager, project, source,
            body.mode or ("run" if project.get("active_model_run_id") else "train"),
            synchronize=body.synchronize, output_node_id=body.output_node_id, classes=body.classes,
            route_updates=[item.model_dump(exclude_none=True) for item in body.route_updates])

    @app.get("/api/catalog")
    def catalog():
        from .catalog import builtin_catalog
        return {"modules": builtin_catalog() + registry.list()}

    @app.get("/api/projects/{project_id}/datasets")
    def datasets(project_id: str):
        return {"datasets": store.get(project_id)["datasets"]}

    @app.post("/api/projects/{project_id}/datasets/upload", status_code=201)
    async def upload_dataset(project_id: str, files: list[UploadFile] = File(...), kind: str = Form(...), options: str = Form("{}")):
        store.get(project_id)
        try:
            parsed_options = json.loads(options)
        except ValueError as exc:
            raise ProjectError("数据选项不是有效 JSON。") from exc
        collected, total = [], 0
        for file in files:
            data = await upload_bytes(file, max_bytes=MAX_IMPORT_BYTES - total)
            total += len(data)
            collected.append((file.filename or "unnamed", data))
        return store.add_dataset_bytes(project_id, collected, kind, parsed_options)

    @app.post("/api/projects/{project_id}/datasets/import-path", status_code=201)
    def import_dataset_path(project_id: str, body: PathImport):
        return store.import_path(project_id, body.path, body.kind, body.options)

    @app.get("/api/projects/{project_id}/datasets/{dataset_id}/preview")
    def dataset_preview(project_id: str, dataset_id: str):
        return store.preview_dataset(project_id, dataset_id)

    @app.post("/api/projects/{project_id}/validate")
    def validate(project_id: str, body: RunRequest):
        project = store.get(project_id)
        settings = sanitize_settings({**project["settings"], **(body.settings or {})})
        result, *_ = manager.prepare(project, body.graph if body.graph is not None else project["graph"], body.mode, settings)
        return result

    @app.post("/api/projects/{project_id}/runs", status_code=201)
    def start_run(project_id: str, body: RunRequest):
        project = store.get(project_id)
        graph = body.graph if body.graph is not None else project["graph"]
        settings = sanitize_settings({**project["settings"], **(body.settings or {})})
        state, validation = manager.start(project, graph, body.mode, settings)
        if state is None:
            raise HTTPException(422, detail=validation)
        result = state.summary()
        return {**{key: result[key] for key in ["run_id", "status", "recording"]},
                "graph": validation.get("graph", graph), "warnings": validation.get("warnings", []),
                "classification_resolutions": validation.get("classification_resolutions", [])}

    @app.get("/api/projects/{project_id}/runs")
    def runs(project_id: str):
        return {"runs": manager.list(project_id)}

    @app.get("/api/projects/{project_id}/runs/{run_id}")
    def run_info(project_id: str, run_id: str):
        return manager.get(project_id, run_id)

    @app.get("/api/projects/{project_id}/runs/{run_id}/classification")
    def classification_results(project_id: str, run_id: str, node_id: str | None = Query(None, max_length=256),
                               phase: Literal["train", "validation", "test", "run"] | None = None,
                               epoch: int | None = Query(None, ge=0), incorrect_only: bool = False,
                               offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=200)):
        from .classification import classification_page
        return classification_page(manager, project_id, run_id, node_id=node_id, phase=phase, epoch=epoch,
                                   incorrect_only=incorrect_only, offset=offset, limit=limit)

    @app.get("/api/projects/{project_id}/runs/{run_id}/events")
    def events(project_id: str, run_id: str, after: int = Query(0, ge=0), limit: int = Query(500, ge=1, le=2000), sample_id: str | None = Query(None, max_length=512)):
        return manager.events(project_id, run_id, after, limit, sample_id)

    @app.post("/api/projects/{project_id}/runs/{run_id}/control")
    def control(project_id: str, run_id: str, body: ControlRequest):
        return manager.active_state(project_id, run_id).control(body.action)

    @app.patch("/api/projects/{project_id}/runs/{run_id}/recording")
    def recording(project_id: str, run_id: str, body: RecordRequest):
        return manager.active_state(project_id, run_id).recording(body.enabled)

    @app.get("/api/projects/{project_id}/runs/{run_id}/files")
    def run_files(project_id: str, run_id: str):
        return {"files": manager.files(project_id, run_id)}

    @app.get("/api/projects/{project_id}/file")
    def project_file(project_id: str, path: str = Query(..., max_length=1000)):
        file = manager.resolve_file(project_id, path)
        if not file.is_file():
            raise FileNotFoundError("项目文件不存在。")
        return FileResponse(file, filename=file.name)

    @app.post("/api/projects/{project_id}/modules", status_code=201)
    def publish_module(project_id: str, body: ModulePublish):
        return registry.publish(store, project_id, body.name, body.include_weights)

    @app.post("/api/modules/code", status_code=201)
    def create_code_module(body: CodeModuleCreate):
        return registry.create_code(**body.model_dump())

    @app.get("/api/modules/{module_id}/code")
    def module_code(module_id: str):
        return registry.code_details(module_id)

    @app.post("/api/modules/{module_id}/trust")
    def trust_module(module_id: str, body: ModuleTrust):
        return registry.trust_code(module_id, body.trusted)

    @app.get("/api/modules/{module_id}/download")
    def download_module(module_id: str):
        data = registry.export(module_id)
        return Response(data, media_type="application/zip", headers={"Content-Disposition": f'attachment; filename="module-{module_id[:8]}.nfmodule"'})

    @app.post("/api/modules/import", status_code=201)
    async def import_module(file: UploadFile = File(...)):
        return registry.import_archive(await upload_bytes(file))

    @app.get("/api/projects/{project_id}/export")
    def export_project(project_id: str):
        with manager.lock:
            if any(item["status"] in ACTIVE_STATUSES for item in manager.list(project_id)):
                raise ConflictError("请先等待本项目运行结束，再导出一致的项目备份。")
            data = registry.export_project(store, project_id)
        return Response(data, media_type="application/zip", headers={"Content-Disposition": f'attachment; filename="project-{project_id[:8]}.nfproject"'})

    @app.post("/api/projects/{project_id}/compile")
    def compile_(project_id: str, body: CompileRequest):
        from .graph import compile_graph
        project = store.get(project_id)
        graph = body.graph if body.graph is not None else project["graph"]
        store.validate_graph_paths(graph)
        expanded, _, _ = registry.expand(graph)
        return {"source": compile_graph(expanded)}

    dist = Path(frontend_dir or os.environ.get("STUDIO_FRONTEND", str(ROOT / "frontend" / "dist"))).expanduser().resolve()

    @app.api_route("/{asset_path:path}", methods=["GET", "HEAD"], include_in_schema=False)
    def frontend(asset_path: str):
        if asset_path == "api" or asset_path.startswith("api/"):
            raise HTTPException(404, "API 不存在。")
        if not dist.is_dir():
            return JSONResponse({"name": "Neural Flow Studio", "message": "后端已启动。开发界面使用 npm run dev；完整本机启动请使用 python start.py。", "docs": "/docs"})
        if asset_path:
            try:
                candidate = contained_path(dist, asset_path)
            except ProjectError:
                raise HTTPException(404, "页面不存在。")
            if candidate.is_file():
                return FileResponse(candidate)
            if Path(asset_path).suffix:
                raise HTTPException(404, "静态文件不存在。")
        index = dist / "index.html"
        if not index.is_file():
            raise HTTPException(503, "前端尚未构建完成。")
        return FileResponse(index, media_type="text/html")

    return app


