"""Server-side A4 PDF generation using Playwright Chromium with hash caching."""

from __future__ import annotations

import asyncio
import html
import tempfile
from pathlib import Path
from typing import Protocol

from arxtract.storage import compute_hash
from arxtract.web.services.assets import AssetService, collect_image_urls
from arxtract.web.services.library import PaperBundle
from arxtract.web.services.render import render_print_html

PDF_RENDERER_VERSION = "pdf-v1"


class PdfRendererUnavailableError(RuntimeError):
    """Raised when Playwright or Chromium is unavailable on the host."""


class PdfRenderError(RuntimeError):
    """Raised when HTML-to-PDF conversion fails unexpectedly."""


class PdfRenderer(Protocol):
    """Protocol for converting print HTML into PDF bytes."""

    async def render(self, print_html: str, *, title: str) -> bytes: ...


class PlaywrightPdfRenderer:
    """Renders print HTML to A4 PDF via headless Chromium."""

    def __init__(self) -> None:
        self._browser_lock = asyncio.Lock()

    async def render(self, print_html: str, *, title: str) -> bytes:
        try:
            from playwright.async_api import Error as PlaywrightError
            from playwright.async_api import async_playwright
        except ImportError as exc:
            raise PdfRendererUnavailableError(f"Playwright is not installed: {exc}") from exc

        async with self._browser_lock:
            try:
                async with async_playwright() as p:
                    try:
                        browser = await p.chromium.launch(
                            args=["--no-sandbox", "--font-render-hinting=none"]
                        )
                    except PlaywrightError as exc:
                        raise PdfRendererUnavailableError(
                            f"Chromium browser could not launch: {exc}"
                        ) from exc

                    try:
                        page = await browser.new_page(viewport={"width": 1024, "height": 1440})
                        with tempfile.TemporaryDirectory(prefix="arxtract-pdf-") as tmp_dir:
                            html_path = Path(tmp_dir) / "document.html"
                            html_path.write_text(print_html, encoding="utf-8")
                            await page.goto(html_path.resolve().as_uri(), wait_until="load", timeout=30000)
                            await page.wait_for_function("() => window.__arxtractMathReady === true", timeout=15000)
                            await page.evaluate("() => document.fonts.ready")
                            safe_title = html.escape(title[:80])
                            footer_html = (
                                '<div style="width:100%;font-size:8.5px;color:#5a6b82;'
                                'padding:0 14mm;display:flex;justify-content:space-between;'
                                'font-family:sans-serif;">'
                                f"<span>{safe_title}</span>"
                                '<span><span class="pageNumber"></span> / <span class="totalPages"></span></span>'
                                "</div>"
                            )
                            return await page.pdf(
                                format="A4",
                                print_background=True,
                                margin={
                                    "top": "16mm",
                                    "right": "14mm",
                                    "bottom": "18mm",
                                    "left": "14mm",
                                },
                                display_header_footer=True,
                                header_template="<div></div>",
                                footer_template=footer_html,
                            )
                    finally:
                        await browser.close()
            except PdfRendererUnavailableError:
                raise
            except Exception as exc:
                raise PdfRenderError(f"Failed generating PDF: {exc}") from exc


class PdfExportService:
    """Computes content hashes, caches `content/export.pdf`, and serializes generation."""

    def __init__(
        self,
        frontend_dir: Path,
        asset_service: AssetService,
        renderer: PdfRenderer | None = None,
    ) -> None:
        self.frontend_dir = Path(frontend_dir)
        self.asset_service = asset_service
        self.renderer: PdfRenderer = renderer if renderer is not None else PlaywrightPdfRenderer()
        self._render_lock = asyncio.Lock()

    def compute_pdf_hash(self, bundle: PaperBundle, asset_map: dict[str, str]) -> str:
        print_css = (self.frontend_dir / "print.css").read_text(encoding="utf-8")
        reader_css = (self.frontend_dir / "reader.css").read_text(encoding="utf-8")
        styles_css = (self.frontend_dir / "styles.css").read_text(encoding="utf-8")
        return compute_hash(
            PDF_RENDERER_VERSION,
            bundle.paper.title,
            bundle.paper.authors,
            bundle.review.status if bundle.review else None,
            bundle.review.remaining_error_count if bundle.review else None,
            bundle.final_markdown,
            sorted(asset_map.items()),
            styles_css,
            reader_css,
            print_css,
        )

    async def get_or_create_pdf(self, bundle: PaperBundle) -> bytes:
        urls = collect_image_urls(bundle.paper, bundle.final_markdown)
        asset_map = await asyncio.to_thread(
            self.asset_service.ensure_assets, bundle.paper.paper_id, urls
        )
        expected_hash = self.compute_pdf_hash(bundle, asset_map)
        cached = bundle.store.load_cached_export_pdf(expected_hash)
        if cached is not None:
            return cached

        async with self._render_lock:
            cached = bundle.store.load_cached_export_pdf(expected_hash)
            if cached is not None:
                return cached

            print_html = await asyncio.to_thread(
                render_print_html,
                bundle,
                asset_map=asset_map,
                frontend_dir=self.frontend_dir,
            )
            pdf_bytes = await self.renderer.render(print_html, title=bundle.paper.title)
            bundle.store.save_export_pdf(pdf_bytes, expected_hash)
            return pdf_bytes
