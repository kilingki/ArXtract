"""FastAPI application for the ArXtract local PWA reader and exporter."""

from __future__ import annotations

from contextlib import asynccontextmanager
import re
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict
from starlette.concurrency import run_in_threadpool

from arxtract.config import AppConfig
from arxtract.web.services.assets import (
    AssetFetcher,
    AssetNotFoundError,
    AssetService,
    InvalidAssetNameError,
    collect_image_urls,
)
from arxtract.web.services.jobs import (
    DuplicateJobError,
    InvalidJobRequestError,
    JobConflictError,
    JobNotFoundError,
    JobQueueService,
    PipelineRunner,
)
from arxtract.web.services.library import (
    InvalidIdentifierError,
    PaperLibrary,
    PaperNotFoundError,
    PaperNotReadyError,
    SourceLocNotFoundError,
)
from arxtract.web.services.pdf import (
    PdfExportService,
    PdfRenderer,
    PdfRendererUnavailableError,
    PdfRenderError,
)
from arxtract.web.services.render import render_offline_html, render_reader_html
from arxtract.web.services.search import (
    InvalidSearchQueryError,
    PaperSearchService,
    SearchUpstreamError,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_FRONTEND_DIR = ROOT_DIR / "frontend"
DEFAULT_DATA_DIR = ROOT_DIR / "data"
PRIVATE_HEADERS = {"Cache-Control": "no-store"}

_ERROR_MAP: dict[type[Exception], tuple[int, str]] = {
    InvalidIdentifierError: (400, "invalid_identifier"),
    InvalidAssetNameError: (400, "invalid_asset_name"),
    PaperNotFoundError: (404, "paper_not_found"),
    SourceLocNotFoundError: (404, "source_loc_not_found"),
    AssetNotFoundError: (404, "asset_not_found"),
    JobNotFoundError: (404, "job_not_found"),
    PaperNotReadyError: (409, "paper_not_ready"),
    PdfRendererUnavailableError: (503, "pdf_renderer_unavailable"),
    PdfRenderError: (500, "pdf_render_error"),
}


class CreateJobRequest(BaseModel):
    """Request payload for enqueueing a pipeline analysis job."""

    model_config = ConfigDict(extra="forbid")

    arxiv_url: str
    new_version: bool = False
    version_id: str | None = None
    label: str | None = None
    force: bool = False


class HtmlStatusRequest(BaseModel):
    """Request payload for checking arXiv HTML availability across search results."""

    model_config = ConfigDict(extra="forbid")

    arxiv_ids: list[str]


async def _handle_domain_error(_request: Request, exc: Exception) -> JSONResponse:
    status, code = _ERROR_MAP[type(exc)]
    return JSONResponse({"detail": code}, status_code=status, headers=PRIVATE_HEADERS)


async def _handle_invalid_job_error(_request: Request, exc: InvalidJobRequestError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=400, headers=PRIVATE_HEADERS)


async def _handle_duplicate_job_error(_request: Request, exc: DuplicateJobError) -> JSONResponse:
    return JSONResponse(
        {"detail": "duplicate_active_job", "active_job_id": exc.active_job_id},
        status_code=409,
        headers=PRIVATE_HEADERS,
    )


async def _handle_job_conflict_error(_request: Request, exc: JobConflictError) -> JSONResponse:
    return JSONResponse({"detail": exc.code}, status_code=409, headers=PRIVATE_HEADERS)


async def _handle_invalid_search_error(_request: Request, exc: InvalidSearchQueryError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=400, headers=PRIVATE_HEADERS)


async def _handle_search_upstream_error(_request: Request, exc: SearchUpstreamError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=502, headers=PRIVATE_HEADERS)


def _safe_title_stem(title: str, paper_id: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\r\n]+', "-", title).strip()
    return cleaned[:80] if cleaned else paper_id


def _download_headers(fallback_name: str, utf8_name: str) -> dict[str, str]:
    encoded = quote(utf8_name, safe="")
    return {
        **PRIVATE_HEADERS,
        "Content-Disposition": f"attachment; filename={fallback_name}; filename*=UTF-8''{encoded}",
        "X-Content-Type-Options": "nosniff",
    }


def create_app(
    data_dir: Path = DEFAULT_DATA_DIR,
    *,
    frontend_dir: Path = DEFAULT_FRONTEND_DIR,
    config: AppConfig | None = None,
    asset_fetcher: AssetFetcher | None = None,
    pdf_renderer: PdfRenderer | None = None,
    pipeline_runner: PipelineRunner | None = None,
    search_service: PaperSearchService | None = None,
) -> FastAPI:
    """Create configured FastAPI app serving the PWA UI, job queue, and paper exports."""
    resolved_data = Path(data_dir)
    resolved_frontend = Path(frontend_dir)

    library = PaperLibrary(resolved_data)
    asset_service = AssetService(resolved_data, fetcher=asset_fetcher)
    pdf_service = PdfExportService(resolved_frontend, asset_service, renderer=pdf_renderer)
    job_service = JobQueueService(resolved_data, config=config, runner=pipeline_runner)
    resolved_search = (
        search_service
        if search_service is not None
        else PaperSearchService(config=job_service.config, library=library, jobs=job_service)
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        job_service.start_if_pending()
        try:
            yield
        finally:
            job_service.shutdown()

    app = FastAPI(title="ArXtract", version="0.1.0", lifespan=lifespan)
    app.state.library = library
    app.state.assets = asset_service
    app.state.pdf = pdf_service
    app.state.jobs = job_service
    app.state.search = resolved_search
    app.state.frontend_dir = resolved_frontend

    for exc_type in _ERROR_MAP:
        app.add_exception_handler(exc_type, _handle_domain_error)
    app.add_exception_handler(InvalidJobRequestError, _handle_invalid_job_error)
    app.add_exception_handler(DuplicateJobError, _handle_duplicate_job_error)
    app.add_exception_handler(JobConflictError, _handle_job_conflict_error)
    app.add_exception_handler(InvalidSearchQueryError, _handle_invalid_search_error)
    app.add_exception_handler(SearchUpstreamError, _handle_search_upstream_error)

    @app.middleware("http")
    async def _static_revalidation_headers(request: Request, call_next):
        response = await call_next(request)
        path = request.url.path
        if path.startswith("/static/") and not path.startswith("/static/vendor/"):
            response.headers.setdefault("Cache-Control", "no-cache")
        return response

    app.mount("/static", StaticFiles(directory=resolved_frontend), name="static")

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/search")
    async def search_papers(
        q: str = "",
        sort: str = "relevance",
        limit: int = 8,
        use_llm: str = "auto",
    ) -> JSONResponse:
        payload = await run_in_threadpool(
            resolved_search.search,
            q,
            sort=sort,
            limit=limit,
            use_llm=use_llm,
        )
        return JSONResponse(payload.model_dump(mode="json"), headers=PRIVATE_HEADERS)

    @app.post("/api/search/html-status")
    async def check_search_html_status(req: HtmlStatusRequest) -> JSONResponse:
        statuses = await run_in_threadpool(resolved_search.check_html_statuses, req.arxiv_ids)
        return JSONResponse({"statuses": statuses}, headers=PRIVATE_HEADERS)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(resolved_frontend / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/manifest.webmanifest", include_in_schema=False)
    def manifest() -> FileResponse:
        return FileResponse(
            resolved_frontend / "manifest.webmanifest",
            media_type="application/manifest+json",
        )

    @app.get("/api/jobs")
    async def list_jobs() -> JSONResponse:
        payload = await run_in_threadpool(job_service.list_jobs)
        return JSONResponse(payload, headers=PRIVATE_HEADERS)

    @app.post("/api/jobs", status_code=202)
    async def create_job(req: CreateJobRequest) -> JSONResponse:
        job = await run_in_threadpool(
            job_service.submit_job,
            req.arxiv_url,
            new_version=req.new_version,
            version_id=req.version_id,
            label=req.label,
            force=req.force,
        )
        return JSONResponse({"job": job}, status_code=202, headers=PRIVATE_HEADERS)

    @app.post("/api/jobs/clear")
    async def clear_jobs() -> JSONResponse:
        cleared = await run_in_threadpool(job_service.clear_finished_jobs)
        return JSONResponse({"cleared": cleared}, headers=PRIVATE_HEADERS)

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str) -> JSONResponse:
        job = await run_in_threadpool(job_service.get_job, job_id)
        return JSONResponse({"job": job}, headers=PRIVATE_HEADERS)

    @app.post("/api/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str) -> JSONResponse:
        job = await run_in_threadpool(job_service.cancel_job, job_id)
        return JSONResponse({"job": job}, headers=PRIVATE_HEADERS)

    @app.post("/api/jobs/{job_id}/retry", status_code=202)
    async def retry_job(job_id: str) -> JSONResponse:
        job = await run_in_threadpool(job_service.retry_job, job_id)
        return JSONResponse({"job": job}, status_code=202, headers=PRIVATE_HEADERS)

    @app.delete("/api/jobs/{job_id}")
    async def delete_job(job_id: str) -> JSONResponse:
        await run_in_threadpool(job_service.delete_job, job_id)
        return JSONResponse({"deleted": job_id}, headers=PRIVATE_HEADERS)

    @app.get("/api/papers")
    async def list_papers() -> JSONResponse:
        papers = await run_in_threadpool(library.list_papers)
        return JSONResponse({"papers": papers}, headers=PRIVATE_HEADERS)

    @app.get("/api/papers/{paper_id}")
    async def get_paper(paper_id: str, version: str | None = None) -> JSONResponse:
        detail = await run_in_threadpool(library.get_paper_detail, paper_id, version)
        return JSONResponse(detail, headers=PRIVATE_HEADERS)

    @app.get("/api/papers/{paper_id}/source/{loc_id:path}")
    async def get_source_loc(paper_id: str, loc_id: str, version: str | None = None) -> JSONResponse:
        payload = await run_in_threadpool(library.get_source_loc, paper_id, loc_id, version)
        return JSONResponse(payload, headers=PRIVATE_HEADERS)

    @app.get("/api/papers/{paper_id}/assets/{filename}", response_class=FileResponse)
    async def get_asset(paper_id: str, filename: str) -> FileResponse:
        path, media_type = await run_in_threadpool(asset_service.resolve_asset_file, paper_id, filename)
        return FileResponse(path, media_type=media_type, headers=PRIVATE_HEADERS)

    @app.get("/papers/{paper_id}", response_class=HTMLResponse)
    async def read_paper(paper_id: str, version: str | None = None) -> HTMLResponse:
        bundle = await run_in_threadpool(library.load_bundle, paper_id, version)
        urls = collect_image_urls(bundle.paper, bundle.final_markdown)
        asset_map = await run_in_threadpool(asset_service.ensure_assets, bundle.paper.paper_id, urls)
        html_doc = await run_in_threadpool(
            render_reader_html,
            bundle,
            asset_map=asset_map,
            frontend_dir=resolved_frontend,
        )
        return HTMLResponse(html_doc, headers=PRIVATE_HEADERS)

    @app.get("/api/papers/{paper_id}/export/html")
    async def export_html(paper_id: str, version: str | None = None) -> Response:
        bundle = await run_in_threadpool(library.load_bundle, paper_id, version)
        urls = collect_image_urls(bundle.paper, bundle.final_markdown)
        asset_map = await run_in_threadpool(asset_service.ensure_assets, bundle.paper.paper_id, urls)
        offline_doc = await run_in_threadpool(
            render_offline_html,
            bundle,
            asset_map=asset_map,
            asset_service=asset_service,
            frontend_dir=resolved_frontend,
        )
        safe_title = _safe_title_stem(bundle.paper.title, bundle.paper.paper_id)
        ver_suffix = f"-{bundle.version_id}" if len(bundle.versions) > 1 else ""
        return Response(
            offline_doc,
            media_type="text/html; charset=utf-8",
            headers=_download_headers(
                f"arxtract-{bundle.paper.paper_id}{ver_suffix}.html",
                f"{bundle.paper.paper_id}{ver_suffix} - {safe_title}.html",
            ),
        )

    @app.get("/api/papers/{paper_id}/export/pdf")
    async def export_pdf(paper_id: str, version: str | None = None) -> Response:
        bundle = await run_in_threadpool(library.load_bundle, paper_id, version)
        pdf_bytes = await pdf_service.get_or_create_pdf(bundle)
        safe_title = _safe_title_stem(bundle.paper.title, bundle.paper.paper_id)
        ver_suffix = f"-{bundle.version_id}" if len(bundle.versions) > 1 else ""
        return Response(
            pdf_bytes,
            media_type="application/pdf",
            headers=_download_headers(
                f"arxtract-{bundle.paper.paper_id}{ver_suffix}.pdf",
                f"{bundle.paper.paper_id}{ver_suffix} - {safe_title}.pdf",
            ),
        )

    @app.get("/api/papers/{paper_id}/export/md")
    async def export_markdown(paper_id: str, version: str | None = None) -> Response:
        bundle = await run_in_threadpool(library.load_bundle, paper_id, version)
        safe_title = _safe_title_stem(bundle.paper.title, bundle.paper.paper_id)
        ver_suffix = f"-{bundle.version_id}" if len(bundle.versions) > 1 else ""
        return Response(
            bundle.final_markdown,
            media_type="text/markdown; charset=utf-8",
            headers=_download_headers(
                f"arxtract-{bundle.paper.paper_id}{ver_suffix}.md",
                f"{bundle.paper.paper_id}{ver_suffix} - {safe_title}.md",
            ),
        )

    return app


app = create_app()
