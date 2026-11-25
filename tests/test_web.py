"""Unit and integration tests for the ArXtract PWA web server and export pipeline."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from arxtract.cli import _build_parser
from arxtract.schemas import (
    ContentPlan,
    DeterministicCheckResult,
    Equation,
    Figure,
    GlossaryEntry,
    Paragraph,
    PlannedUnit,
    ReviewReport,
    Section,
    StructuredPaper,
    Table,
)
from arxtract.storage import PaperStore
from arxtract.web.app import DEFAULT_FRONTEND_DIR, create_app
from arxtract.web.services.assets import AssetFetchError
from arxtract.web.services.pdf import PdfRendererUnavailableError


class _FakeAssetFetcher:
    def __init__(self, payload: dict[str, tuple[bytes, str]] | None = None) -> None:
        self.payload = payload or {}
        self.calls: list[str] = []

    def fetch(self, url: str) -> tuple[bytes, str]:
        self.calls.append(url)
        if url not in self.payload:
            raise AssetFetchError(f"Simulated fetch failure for {url}")
        return self.payload[url]


class _FakePdfRenderer:
    def __init__(self, *, unavailable: bool = False) -> None:
        self.unavailable = unavailable
        self.calls: list[str] = []

    async def render(self, print_html: str, *, title: str) -> bytes:
        self.calls.append(title)
        if self.unavailable:
            raise PdfRendererUnavailableError("Simulated missing Chromium")
        if "math-display" not in print_html and "math-inline" not in print_html:
            raise AssertionError("Expected math markup in print HTML")
        return b"%PDF-1.4\n%fake-pdf\n"


def _seed_sample_paper(
    data_dir: Path,
    paper_id: str = "2401.00001",
    *,
    title: str = "한글 & Math Test Paper",
    with_final: bool = True,
) -> PaperStore:
    store = PaperStore(data_dir, paper_id)
    manifest = store.load_or_init_manifest(f"https://arxiv.org/html/{paper_id}")
    manifest.updated_at = "2026-11-25T00:00:00+00:00"
    manifest.stages["parse"].status = "completed"
    if with_final:
        manifest.stages["write"].status = "completed"
        manifest.stages["review"].status = "completed"
    store.save_manifest(manifest)

    paper = StructuredPaper(
        paper_id=paper_id,
        arxiv_id=paper_id,
        source_url=f"https://arxiv.org/html/{paper_id}",
        html_url=f"https://arxiv.org/html/{paper_id}",
        title=title,
        authors=["Alice Kim", "Bob Lee"],
        abstract_paragraphs=[
            Paragraph(loc_id="abstract1.1", section_id="abstract", text="Abstract sentence with $x < y$.")
        ],
        sections=[
            Section(
                section_id="S1",
                level=1,
                number="1",
                title="Introduction",
                path=["1 Introduction"],
                paragraphs=[
                    Paragraph(
                        loc_id="S1.p1",
                        section_id="S1",
                        text="First paragraph </script> safety check and equation $E=mc^2$.",
                        equation_ids=["S1.E1"],
                    )
                ],
            )
        ],
        equations=[
            Equation(eq_id="S1.E1", number="1", latex="E = mc^2", section_id="S1", context_loc_id="S1.p1")
        ],
        figures=[
            Figure(
                fig_id="S1.F1",
                label="Figure 1",
                caption="Architecture diagram",
                image_urls=[f"https://arxiv.org/html/{paper_id}/fig1.png"],
                section_id="S1",
            )
        ],
        tables=[
            Table(
                table_id="S1.T1",
                label="Table 1",
                caption="Scores",
                rows=[["Model", "Score"], ["Ours", "99.1"]],
                markdown_table="| Model | Score |\n| --- | --- |\n| Ours | 99.1 |",
                section_id="S1",
            )
        ],
    )
    store.save_structured_paper(paper)

    plan = ContentPlan(
        paper_id=paper_id,
        learning_goal="Understand core equation",
        target_audience="ML engineers",
        prerequisites=["Linear algebra"],
        glossary=[GlossaryEntry(term="Attention", definition_hint="Weighted sum", introduced_in_unit="LU-01")],
        units=[
            PlannedUnit(
                unit_id="LU-01",
                title="핵심 개념",
                objective="Learn E=mc^2",
                depth="overview",
                primary_uku_ids=["UKU-0001"],
                pedagogical_notes="Explain clearly",
                source_order_rationale="First unit",
            )
        ],
    )
    store.save_plan(plan)

    if with_final:
        store.save_final_markdown(
            f"# {title}\n\n"
            f"- **arXiv ID:** `{paper_id}`\n"
            f"- **Source HTML:** https://arxiv.org/html/{paper_id}\n"
            f"- **Authors:** Alice Kim, Bob Lee\n\n"
            "## 핵심 개념\n\n"
            "원문 주장입니다 [S1.p1]. 참고문헌 [38]은 인용 칩이 아닙니다. "
            "인라인 수식 $x < y$ 와 코드 `$not_math$` 및 raw <script>alert(1)</script> 테스트입니다.\n\n"
            "$$\nE = mc^2\n$$\n\n"
            "> **보충 해설:** 직관적인 설명 블록입니다.\n\n"
            f"![Figure 1](https://arxiv.org/html/{paper_id}/fig1.png)\n\n"
            "![Blocked](https://evil.example/bad.png)\n\n"
            "| Model | Score |\n| --- | --- |\n| Ours | 99.1 |\n"
        )
        store.save_review_report(
            ReviewReport(
                paper_id=paper_id,
                status="passed_with_warnings",
                deterministic_checks=DeterministicCheckResult(),
            )
        )
    return store


class TestWebPWA(unittest.TestCase):
    def test_pwa_shell_and_static_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(Path(tmp), frontend_dir=DEFAULT_FRONTEND_DIR)
            client = TestClient(app)

            r_health = client.get("/api/health")
            self.assertEqual(r_health.status_code, 200)
            self.assertEqual(r_health.json(), {"status": "ok"})

            r_index = client.get("/")
            self.assertEqual(r_index.status_code, 200)
            self.assertIn("/manifest.webmanifest", r_index.text)

            r_manifest = client.get("/manifest.webmanifest")
            self.assertEqual(r_manifest.status_code, 200)
            manifest = r_manifest.json()
            self.assertEqual(manifest["display"], "standalone")
            self.assertEqual(manifest["start_url"], "/")
            self.assertEqual(manifest["scope"], "/")

            self.assertEqual(client.get("/static/icon-192.png").status_code, 200)
            self.assertEqual(client.get("/static/icon-512.png").status_code, 200)
            self.assertEqual(client.get("/static/vendor/katex/katex.min.css").status_code, 200)
            self.assertEqual(client.get("/data/papers/1706.03762/manifest.json").status_code, 404)

    def test_library_list_detail_and_source_loc_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            _seed_sample_paper(data_dir, "2401.00001", with_final=True)
            _seed_sample_paper(data_dir, "2401.00002", title="Incomplete Paper", with_final=False)
            bad_dir = data_dir / "papers" / "2401.00003"
            bad_dir.mkdir(parents=True)
            (bad_dir / "manifest.json").write_text("{corrupt", encoding="utf-8")

            client = TestClient(create_app(data_dir, frontend_dir=DEFAULT_FRONTEND_DIR))

            r_list = client.get("/api/papers")
            self.assertEqual(r_list.status_code, 200)
            self.assertEqual(r_list.headers["cache-control"], "no-store")
            papers = {p["paper_id"]: p for p in r_list.json()["papers"]}
            self.assertTrue(papers["2401.00001"]["readable"])
            self.assertEqual(papers["2401.00001"]["review_status"], "passed_with_warnings")
            self.assertFalse(papers["2401.00002"]["readable"])
            self.assertTrue(papers["2401.00003"]["corrupted"])

            self.assertEqual(client.get("/papers/2401.00002").status_code, 409)
            self.assertEqual(client.get("/api/papers/unknown-id").status_code, 404)
            self.assertEqual(client.get("/api/papers/bad$id").status_code, 400)

            r_detail = client.get("/api/papers/2401.00001")
            self.assertEqual(r_detail.status_code, 200)
            self.assertEqual(len(r_detail.json()["plan"]["units"]), 1)

            self.assertEqual(client.get("/api/papers/2401.00001/source/abstract").json()["kind"], "section")
            self.assertEqual(client.get("/api/papers/2401.00001/source/S1.p1").json()["kind"], "paragraph")
            self.assertEqual(client.get("/api/papers/2401.00001/source/S1.E1").json()["kind"], "equation")
            self.assertEqual(client.get("/api/papers/2401.00001/source/S1.F1").json()["kind"], "figure")
            self.assertEqual(client.get("/api/papers/2401.00001/source/S1.T1").json()["kind"], "table")
            self.assertEqual(client.get("/api/papers/2401.00001/source/NOPE").status_code, 404)

    def test_reader_lazy_asset_caching_math_and_offline_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            _seed_sample_paper(data_dir, "2401.00001")
            png_bytes = b"\x89PNG\r\n\x1a\nfake-png-bytes"
            fetcher = _FakeAssetFetcher({"https://arxiv.org/html/2401.00001/fig1.png": (png_bytes, "image/png")})
            client = TestClient(create_app(data_dir, frontend_dir=DEFAULT_FRONTEND_DIR, asset_fetcher=fetcher))

            r_read = client.get("/papers/2401.00001")
            self.assertEqual(r_read.status_code, 200)
            self.assertEqual(r_read.headers["cache-control"], "no-store")
            html_body = r_read.text

            # Lazy caching fetched arxiv.org asset once and ignored evil.example.
            self.assertEqual(fetcher.calls, ["https://arxiv.org/html/2401.00001/fig1.png"])
            self.assertIn("/api/papers/2401.00001/assets/", html_body)

            # Second read hits disk cache without calling fetcher again.
            self.assertEqual(client.get("/papers/2401.00001").status_code, 200)
            self.assertEqual(len(fetcher.calls), 1)

            # Math protection, XSS escaping, callout, table wrap, and selective [loc_id] chips.
            self.assertIn('class="math-inline">$x &lt; y$</span>', html_body)
            self.assertIn('class="math-display">$$E = mc^2$$</div>', html_body)
            self.assertIn("<code>$not_math$</code>", html_body)
            self.assertNotIn("<script>alert(1)</script>", html_body)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html_body)
            self.assertIn('class="callout-note"', html_body)
            self.assertIn('class="table-wrap"', html_body)
            self.assertIn('data-loc="S1.p1"', html_body)
            self.assertIn("[38]", html_body)
            self.assertNotIn('data-loc="38"', html_body)

            # Cached asset file serves cleanly and blocks invalid names.
            assets_dir = data_dir / "papers" / "2401.00001" / "assets"
            cached_name = next(assets_dir.iterdir()).name
            r_asset = client.get(f"/api/papers/2401.00001/assets/{cached_name}")
            self.assertEqual(r_asset.status_code, 200)
            self.assertEqual(r_asset.content, png_bytes)
            self.assertEqual(client.get("/api/papers/2401.00001/assets/bad.js").status_code, 400)
            self.assertEqual(client.get("/api/papers/2401.00001/assets/missing.png").status_code, 404)

            # Offline HTML export embeds KaTeX fonts, asset data URI, and escaped source JSON.
            r_off = client.get("/api/papers/2401.00001/export/html")
            self.assertEqual(r_off.status_code, 200)
            self.assertEqual(r_off.headers["x-content-type-options"], "nosniff")
            self.assertIn("attachment;", r_off.headers["content-disposition"])
            self.assertIn("data:font/woff2;base64,", r_off.text)
            self.assertIn("data:image/png;base64,", r_off.text)
            self.assertIn('id="arxtract-offline-sources"', r_off.text)
            self.assertIn("<\\/script>", r_off.text)

    def test_pdf_export_caching_invalidation_and_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            store = _seed_sample_paper(data_dir, "2401.00001")
            fetcher = _FakeAssetFetcher()  # Graceful degradation even if figure fetch fails
            renderer = _FakePdfRenderer()
            client = TestClient(
                create_app(
                    data_dir,
                    frontend_dir=DEFAULT_FRONTEND_DIR,
                    asset_fetcher=fetcher,
                    pdf_renderer=renderer,
                )
            )

            r1 = client.get("/api/papers/2401.00001/export/pdf")
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r1.headers["content-type"], "application/pdf")
            self.assertEqual(r1.headers["x-content-type-options"], "nosniff")
            self.assertIn("filename*=UTF-8''", r1.headers["content-disposition"])
            self.assertTrue(r1.content.startswith(b"%PDF-"))
            self.assertEqual(len(renderer.calls), 1)
            self.assertTrue(store.export_pdf_path.is_file())

            # Second request uses cached PDF.
            r2 = client.get("/api/papers/2401.00001/export/pdf")
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(len(renderer.calls), 1)

            # Updating final.md invalidates cached PDF.
            store.save_final_markdown(store.load_final_markdown() + "\nUpdated line.\n")
            self.assertFalse(store.export_pdf_path.exists())
            r3 = client.get("/api/papers/2401.00001/export/pdf")
            self.assertEqual(r3.status_code, 200)
            self.assertEqual(len(renderer.calls), 2)

            # Missing Chromium surfaces explicit 503 error.
            data_dir_2 = Path(tmp) / "unavail"
            _seed_sample_paper(data_dir_2, "2401.00009")
            unavail_client = TestClient(
                create_app(
                    data_dir_2,
                    frontend_dir=DEFAULT_FRONTEND_DIR,
                    asset_fetcher=fetcher,
                    pdf_renderer=_FakePdfRenderer(unavailable=True),
                )
            )
            r_err = unavail_client.get("/api/papers/2401.00009/export/pdf")
            self.assertEqual(r_err.status_code, 503)
            self.assertEqual(r_err.json(), {"detail": "pdf_renderer_unavailable"})

    def test_cli_serve_parser_defaults(self) -> None:
        parser = _build_parser()
        args = parser.parse_args(["serve"])
        self.assertEqual(args.command, "serve")
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, 8110)
        self.assertIsNone(args.data_dir)

    def test_multi_version_listing_reader_export_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            v1 = _seed_sample_paper(data_dir, "2401.00001", with_final=True)
            m1 = v1.load_manifest()
            m1.label = "baseline"
            v1.manifest_path.write_text(m1.model_dump_json(indent=2), encoding="utf-8")

            v2 = PaperStore(data_dir, "2401.00001", version_id="v2")
            v2.fork_from(v1, label="P0 review-v3")
            v2.save_final_markdown(v1.load_final_markdown() + "\n## 추가 단원\n\nv2 전용 본문 [S1.p1].\n")
            v2.save_review_report(
                ReviewReport(
                    paper_id="2401.00001",
                    status="passed",
                    deterministic_checks=DeterministicCheckResult(),
                )
            )

            fetcher = _FakeAssetFetcher(
                {"https://arxiv.org/html/2401.00001/fig1.png": (b"\x89PNG\r\n\x1a\npng", "image/png")}
            )
            renderer = _FakePdfRenderer()
            client = TestClient(
                create_app(
                    data_dir,
                    frontend_dir=DEFAULT_FRONTEND_DIR,
                    asset_fetcher=fetcher,
                    pdf_renderer=renderer,
                )
            )

            r_list = client.get("/api/papers")
            self.assertEqual(r_list.status_code, 200)
            papers = r_list.json()["papers"]
            self.assertEqual(len(papers), 1)
            entry = papers[0]
            self.assertEqual(entry["version_id"], "v2")
            self.assertEqual(entry["version_count"], 2)
            self.assertEqual({v["version_id"] for v in entry["versions"]}, {"v1", "v2"})

            # Default reader resolves latest (v2); explicit ?version=v1 loads v1.
            r_v2 = client.get("/papers/2401.00001")
            self.assertEqual(r_v2.status_code, 200)
            self.assertIn("v2 전용 본문", r_v2.text)
            self.assertIn('id="version-switcher"', r_v2.text)

            r_v1 = client.get("/papers/2401.00001?version=v1")
            self.assertEqual(r_v1.status_code, 200)
            self.assertNotIn("v2 전용 본문", r_v1.text)

            # Detail & source endpoints support ?version and reject unsafe/missing versions.
            self.assertEqual(client.get("/api/papers/2401.00001?version=v1").json()["version_id"], "v1")
            self.assertEqual(
                client.get("/api/papers/2401.00001/source/S1.p1?version=v1").json()["kind"],
                "paragraph",
            )
            self.assertEqual(client.get("/api/papers/2401.00001?version=v99").status_code, 404)
            self.assertEqual(client.get("/api/papers/2401.00001?version=../bad").status_code, 400)

            # Separate PDF caches per version while sharing figure assets.
            r_pdf_v1 = client.get("/api/papers/2401.00001/export/pdf?version=v1")
            r_pdf_v2 = client.get("/api/papers/2401.00001/export/pdf?version=v2")
            self.assertEqual(r_pdf_v1.status_code, 200)
            self.assertEqual(r_pdf_v2.status_code, 200)
            self.assertEqual(len(renderer.calls), 2)
            self.assertIn("2401.00001-v1", r_pdf_v1.headers["content-disposition"])
            self.assertIn("2401.00001-v2", r_pdf_v2.headers["content-disposition"])
            self.assertEqual(len(fetcher.calls), 1)


if __name__ == "__main__":
    unittest.main()
