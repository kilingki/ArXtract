"""Unit and integration tests for the ArXtract PWA web server and export pipeline."""

from __future__ import annotations

import json
import tempfile
import threading
import time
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
from arxtract.web.services.search import PaperSearchService, SearchResponse, SearchResultItem, SearchUpstreamError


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

    def test_job_queue_submit_sequential_execution_and_stage_progress(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            started_1 = threading.Event()
            release_1 = threading.Event()
            lock = threading.Lock()
            active = 0
            max_active = 0
            order: list[str] = []

            def fake_runner(job, cfg):
                nonlocal active, max_active
                with lock:
                    active += 1
                    max_active = max(max_active, active)
                    order.append(job.paper_id)
                try:
                    if job.paper_id == "2401.00001":
                        store = _seed_sample_paper(cfg.data_dir, job.paper_id, with_final=False)
                        manifest = store.load_manifest()
                        manifest.stages["extract"].status = "running"
                        store.save_manifest(manifest)
                        started_1.set()
                        self.assertTrue(release_1.wait(timeout=5.0))
                        _seed_sample_paper(cfg.data_dir, job.paper_id, with_final=True)
                        return store.load_manifest()
                    store = _seed_sample_paper(cfg.data_dir, job.paper_id, title="Second Paper", with_final=True)
                    return store.load_manifest()
                finally:
                    with lock:
                        active -= 1

            app = create_app(data_dir, frontend_dir=DEFAULT_FRONTEND_DIR, pipeline_runner=fake_runner)
            with TestClient(app) as client:
                r_home = client.get("/")
                self.assertEqual(r_home.status_code, 200)
                self.assertIn('id="analyze-form"', r_home.text)
                self.assertIn('id="arxiv-url-input"', r_home.text)
                self.assertIn('id="jobs-list"', r_home.text)

                r_j1 = client.post("/api/jobs", json={"arxiv_url": "2401.00001", "label": "P1-B"})
                self.assertEqual(r_j1.status_code, 202)
                self.assertEqual(r_j1.headers["cache-control"], "no-store")
                j1 = r_j1.json()["job"]
                self.assertEqual(j1["paper_id"], "2401.00001")
                self.assertEqual(j1["version_id"], "v1")

                self.assertTrue(started_1.wait(timeout=5.0))
                r_j2 = client.post("/api/jobs", json={"arxiv_url": "https://arxiv.org/abs/2401.00002"})
                self.assertEqual(r_j2.status_code, 202)
                j2 = r_j2.json()["job"]

                # While j1 is blocked in extract, j2 stays queued and stage progress is visible.
                live_j1 = client.get(f"/api/jobs/{j1['job_id']}").json()["job"]
                live_j2 = client.get(f"/api/jobs/{j2['job_id']}").json()["job"]
                self.assertEqual(live_j1["status"], "running")
                self.assertEqual(live_j1["stages"]["parse"], "completed")
                self.assertEqual(live_j1["stages"]["extract"], "running")
                self.assertEqual(live_j1["current_stage"], "extract")
                self.assertEqual(live_j2["status"], "queued")

                release_1.set()
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    listing = client.get("/api/jobs").json()
                    statuses = {item["job_id"]: item for item in listing["jobs"]}
                    if (
                        statuses[j1["job_id"]]["status"] == "completed"
                        and statuses[j2["job_id"]]["status"] == "completed"
                    ):
                        break
                    time.sleep(0.05)

                final_j1 = client.get(f"/api/jobs/{j1['job_id']}").json()["job"]
                final_j2 = client.get(f"/api/jobs/{j2['job_id']}").json()["job"]
                self.assertEqual(final_j1["status"], "completed")
                self.assertTrue(final_j1["readable"])
                self.assertEqual(final_j2["status"], "completed")
                self.assertTrue(final_j2["readable"])
                self.assertEqual(max_active, 1)
                self.assertEqual(order, ["2401.00001", "2401.00002"])

                papers = {p["paper_id"]: p for p in client.get("/api/papers").json()["papers"]}
                self.assertEqual(set(papers), {"2401.00001", "2401.00002"})

    def test_job_queue_validation_duplicate_guard_and_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            started_1 = threading.Event()
            release_1 = threading.Event()
            executed: list[str] = []

            def fake_runner(job, cfg):
                executed.append(job.paper_id)
                if job.paper_id == "2401.00001":
                    started_1.set()
                    self.assertTrue(release_1.wait(timeout=5.0))
                store = _seed_sample_paper(cfg.data_dir, job.paper_id, with_final=True)
                return store.load_manifest()

            app = create_app(data_dir, frontend_dir=DEFAULT_FRONTEND_DIR, pipeline_runner=fake_runner)
            with TestClient(app) as client:
                bad = client.post("/api/jobs", json={"arxiv_url": "not-an-arxiv-url"})
                self.assertEqual(bad.status_code, 400)
                self.assertEqual(bad.headers["cache-control"], "no-store")

                j1 = client.post("/api/jobs", json={"arxiv_url": "2401.00001"}).json()["job"]
                self.assertTrue(started_1.wait(timeout=5.0))

                dup = client.post("/api/jobs", json={"arxiv_url": "https://arxiv.org/html/2401.00001"})
                self.assertEqual(dup.status_code, 409)
                self.assertEqual(dup.json()["detail"], "duplicate_active_job")
                self.assertEqual(dup.json()["active_job_id"], j1["job_id"])

                j2 = client.post("/api/jobs", json={"arxiv_url": "2401.00002"}).json()["job"]
                cancel_running = client.post(f"/api/jobs/{j1['job_id']}/cancel")
                self.assertEqual(cancel_running.status_code, 409)
                self.assertEqual(cancel_running.json()["detail"], "job_not_cancellable")

                cancel_queued = client.post(f"/api/jobs/{j2['job_id']}/cancel")
                self.assertEqual(cancel_queued.status_code, 200)
                self.assertEqual(cancel_queued.json()["job"]["status"], "cancelled")

                self.assertEqual(client.get("/api/jobs/missing-job").status_code, 404)
                self.assertEqual(client.get("/api/jobs/bad$id").status_code, 400)

                release_1.set()
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if client.get(f"/api/jobs/{j1['job_id']}").json()["job"]["status"] == "completed":
                        break
                    time.sleep(0.05)

                self.assertEqual(executed, ["2401.00001"])

    def test_job_queue_failure_restart_recovery_and_new_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)

            def runner_1(job, cfg):
                if job.paper_id == "2401.00001":
                    raise RuntimeError("simulated boom")
                store = _seed_sample_paper(cfg.data_dir, job.paper_id, with_final=True)
                return store.load_manifest()

            app1 = create_app(data_dir, frontend_dir=DEFAULT_FRONTEND_DIR, pipeline_runner=runner_1)
            with TestClient(app1) as client1:
                j1 = client1.post("/api/jobs", json={"arxiv_url": "2401.00001"}).json()["job"]
                j2 = client1.post("/api/jobs", json={"arxiv_url": "2401.00002"}).json()["job"]

                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    s1 = client1.get(f"/api/jobs/{j1['job_id']}").json()["job"]
                    s2 = client1.get(f"/api/jobs/{j2['job_id']}").json()["job"]
                    if s1["status"] == "failed" and s2["status"] == "completed":
                        break
                    time.sleep(0.05)

                s1 = client1.get(f"/api/jobs/{j1['job_id']}").json()["job"]
                s2 = client1.get(f"/api/jobs/{j2['job_id']}").json()["job"]
                self.assertEqual(s1["status"], "failed")
                self.assertEqual(s1["error_type"], "RuntimeError")
                self.assertIn("simulated boom", s1["error_message"])
                self.assertEqual(s2["status"], "completed")

            # Seed a stale 'running' record to simulate an ungraceful server restart.
            jobs_file = data_dir / "jobs" / "jobs.json"
            payload = json.loads(jobs_file.read_text(encoding="utf-8"))
            payload["jobs"].append(
                {
                    "job_id": "job-20261125T000000-stale01",
                    "arxiv_input": "2401.00002",
                    "arxiv_id": "2401.00002",
                    "paper_id": "2401.00002",
                    "html_url": "https://arxiv.org/html/2401.00002",
                    "version_id": "v1",
                    "label": None,
                    "force": False,
                    "status": "running",
                    "created_at": "2026-11-25T00:00:00+00:00",
                    "started_at": "2026-11-25T00:00:01+00:00",
                    "finished_at": None,
                    "updated_at": "2026-11-25T00:00:01+00:00",
                    "error_type": None,
                    "error_message": None,
                }
            )
            jobs_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

            def runner_2(job, cfg):
                if job.version_id == "v1":
                    store = _seed_sample_paper(cfg.data_dir, job.paper_id, with_final=True)
                    return store.load_manifest()
                v1_store = PaperStore(cfg.data_dir, job.paper_id, version_id="v1")
                v2_store = PaperStore(cfg.data_dir, job.paper_id, version_id=job.version_id)
                return v2_store.fork_from(v1_store, label=job.label)

            app2 = create_app(data_dir, frontend_dir=DEFAULT_FRONTEND_DIR, pipeline_runner=runner_2)
            with TestClient(app2) as client2:
                stale = client2.get("/api/jobs/job-20261125T000000-stale01").json()["job"]
                self.assertEqual(stale["status"], "failed")
                self.assertEqual(stale["error_type"], "ServerRestarted")

                r_v2 = client2.post(
                    "/api/jobs",
                    json={"arxiv_url": "2401.00002", "new_version": True, "label": "rerun"},
                )
                self.assertEqual(r_v2.status_code, 202)
                j_v2 = r_v2.json()["job"]
                self.assertEqual(j_v2["version_id"], "v2")

                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    cur = client2.get(f"/api/jobs/{j_v2['job_id']}").json()["job"]
                    if cur["status"] == "completed":
                        break
                    time.sleep(0.05)

                cur = client2.get(f"/api/jobs/{j_v2['job_id']}").json()["job"]
                self.assertEqual(cur["status"], "completed")
                self.assertEqual(PaperStore.list_versions(data_dir, "2401.00002"), ["v1", "v2"])

    def test_job_queue_retry_failed_and_cancelled_jobs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            started_hold = threading.Event()
            release_hold = threading.Event()
            attempt_counts: dict[str, int] = {}

            def runner(job, cfg):
                attempt_counts[job.paper_id] = attempt_counts.get(job.paper_id, 0) + 1
                if job.paper_id == "2401.00001" and attempt_counts["2401.00001"] == 1:
                    raise RuntimeError("transient connection timeout")
                if job.paper_id == "2401.00003":
                    started_hold.set()
                    self.assertTrue(release_hold.wait(timeout=5.0))
                store = _seed_sample_paper(cfg.data_dir, job.paper_id, with_final=True)
                return store.load_manifest()

            app = create_app(data_dir, frontend_dir=DEFAULT_FRONTEND_DIR, pipeline_runner=runner)
            with TestClient(app) as client:
                j_fail = client.post(
                    "/api/jobs",
                    json={"arxiv_url": "2401.00001", "label": "exp-a", "force": True},
                ).json()["job"]
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if client.get(f"/api/jobs/{j_fail['job_id']}").json()["job"]["status"] == "failed":
                        break
                    time.sleep(0.05)

                # Retry failed job: preserves version/label, resets force=False, and completes.
                r_retry = client.post(f"/api/jobs/{j_fail['job_id']}/retry")
                self.assertEqual(r_retry.status_code, 202)
                self.assertEqual(r_retry.headers["cache-control"], "no-store")
                retried = r_retry.json()["job"]
                self.assertEqual(retried["version_id"], j_fail["version_id"])
                self.assertEqual(retried["label"], "exp-a")
                self.assertFalse(retried["force"])

                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if client.get(f"/api/jobs/{retried['job_id']}").json()["job"]["status"] == "completed":
                        break
                    time.sleep(0.05)
                self.assertEqual(
                    client.get(f"/api/jobs/{retried['job_id']}").json()["job"]["status"],
                    "completed",
                )

                # Completed jobs cannot be retried.
                r_bad = client.post(f"/api/jobs/{retried['job_id']}/retry")
                self.assertEqual(r_bad.status_code, 409)
                self.assertEqual(r_bad.json()["detail"], "job_not_retryable")

                # Duplicate active job guard blocks retrying while same paper is active.
                j_hold = client.post("/api/jobs", json={"arxiv_url": "2401.00003"}).json()["job"]
                self.assertTrue(started_hold.wait(timeout=5.0))
                j_cancel = client.post("/api/jobs", json={"arxiv_url": "2401.00002"}).json()["job"]
                self.assertEqual(
                    client.post(f"/api/jobs/{j_cancel['job_id']}/cancel").status_code,
                    200,
                )

                # Cancelled job can be retried; while j_hold is running it stays queued.
                # Another cancelled version for the same paper hits 409 duplicate_active_job on retry.
                j_cancel_v2 = client.post(
                    "/api/jobs",
                    json={"arxiv_url": "2401.00002", "version_id": "v2"},
                ).json()["job"]
                self.assertEqual(
                    client.post(f"/api/jobs/{j_cancel_v2['job_id']}/cancel").status_code,
                    200,
                )
                r_retry_c = client.post(f"/api/jobs/{j_cancel['job_id']}/retry")
                self.assertEqual(r_retry_c.status_code, 202)
                retried_c = r_retry_c.json()["job"]
                self.assertEqual(client.get(f"/api/jobs/{j_cancel['job_id']}").status_code, 404)
                r_dup = client.post(f"/api/jobs/{j_cancel_v2['job_id']}/retry")
                self.assertEqual(r_dup.status_code, 409)
                self.assertEqual(r_dup.json()["detail"], "duplicate_active_job")
                self.assertEqual(r_dup.json()["active_job_id"], retried_c["job_id"])

                release_hold.set()
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if client.get(f"/api/jobs/{retried_c['job_id']}").json()["job"]["status"] == "completed":
                        break
                    time.sleep(0.05)
                self.assertEqual(
                    client.get(f"/api/jobs/{retried_c['job_id']}").json()["job"]["status"],
                    "completed",
                )

    def test_job_queue_delete_clear_supersede_and_static_nocache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            started_hold = threading.Event()
            release_hold = threading.Event()
            attempts: dict[str, int] = {}

            def runner(job, cfg):
                attempts[job.paper_id] = attempts.get(job.paper_id, 0) + 1
                if job.paper_id == "2401.00001" and attempts["2401.00001"] == 1:
                    raise RuntimeError("boom first try")
                if job.paper_id == "2401.00003":
                    started_hold.set()
                    self.assertTrue(release_hold.wait(timeout=5.0))
                store = _seed_sample_paper(cfg.data_dir, job.paper_id, with_final=True)
                return store.load_manifest()

            app = create_app(data_dir, frontend_dir=DEFAULT_FRONTEND_DIR, pipeline_runner=runner)
            with TestClient(app) as client:
                r_index = client.get("/")
                self.assertEqual(r_index.status_code, 200)
                self.assertEqual(r_index.headers.get("cache-control"), "no-cache")
                self.assertIn("/static/app.js?v=3", r_index.text)
                self.assertIn('id="tab-btn-search"', r_index.text)
                self.assertIn('class="mode-tab active"', r_index.text)
                self.assertIn('id="search-form"', r_index.text)
                self.assertIn('data-tab-panel="url"\n          hidden', r_index.text)
                self.assertEqual(client.get("/static/app.js").headers.get("cache-control"), "no-cache")
                self.assertNotEqual(
                    client.get("/static/vendor/katex/katex.min.css").headers.get("cache-control"),
                    "no-cache",
                )

                # Fail 2401.00001 once, then retry -> old failed job is superseded automatically.
                j_fail = client.post("/api/jobs", json={"arxiv_url": "2401.00001"}).json()["job"]
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if client.get(f"/api/jobs/{j_fail['job_id']}").json()["job"]["status"] == "failed":
                        break
                    time.sleep(0.05)

                j_retry = client.post(f"/api/jobs/{j_fail['job_id']}/retry").json()["job"]
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if client.get(f"/api/jobs/{j_retry['job_id']}").json()["job"]["status"] == "completed":
                        break
                    time.sleep(0.05)
                job_ids = [j["job_id"] for j in client.get("/api/jobs").json()["jobs"]]
                self.assertNotIn(j_fail["job_id"], job_ids)
                self.assertIn(j_retry["job_id"], job_ids)

                # Hold 2401.00003 running, queue 2401.00002 -> cancel -> delete terminal jobs.
                j_run = client.post("/api/jobs", json={"arxiv_url": "2401.00003"}).json()["job"]
                self.assertTrue(started_hold.wait(timeout=5.0))
                j_cancel = client.post("/api/jobs", json={"arxiv_url": "2401.00002"}).json()["job"]
                self.assertEqual(client.post(f"/api/jobs/{j_cancel['job_id']}/cancel").status_code, 200)

                # Active job deletion is rejected with 409 job_active; unknown ID is 404.
                r_del_active = client.delete(f"/api/jobs/{j_run['job_id']}")
                self.assertEqual(r_del_active.status_code, 409)
                self.assertEqual(r_del_active.json()["detail"], "job_active")
                self.assertEqual(client.delete("/api/jobs/nonexistent").status_code, 404)

                # Deleting cancelled job removes it cleanly.
                self.assertEqual(client.delete(f"/api/jobs/{j_cancel['job_id']}").status_code, 200)
                self.assertEqual(client.get(f"/api/jobs/{j_cancel['job_id']}").status_code, 404)

                # Clear removes remaining finished jobs (j_retry) while keeping active j_run.
                r_clear = client.post("/api/jobs/clear")
                self.assertEqual(r_clear.status_code, 200)
                self.assertEqual(r_clear.json()["cleared"], 1)
                remaining_ids = [j["job_id"] for j in client.get("/api/jobs").json()["jobs"]]
                self.assertEqual(remaining_ids, [j_run["job_id"]])

                release_hold.set()
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if client.get(f"/api/jobs/{j_run['job_id']}").json()["job"]["status"] == "completed":
                        break
                    time.sleep(0.05)

    def test_reader_three_level_tree_summaries_footnotes_and_print_open(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            store = _seed_sample_paper(data_dir, "2401.00001")
            store.save_final_markdown(
                "# Tree Paper\n\n"
                "- **arXiv ID:** `2401.00001`\n"
                "- **Source HTML:** https://arxiv.org/html/2401.00001\n"
                "- **Authors:** Alice Kim\n\n"
                "## 학습 목표 및 가이드\n\n"
                "- **학습 목표:** Tree rendering.\n\n"
                "## 목차\n\n"
                "1. **핵심 개념** (`LU-01`) — Learn core equation\n\n"
                "## 핵심 용어\n\n"
                "- **Surrogate Model** (`LU-01`): Approximation model.\n\n"
                "## 핵심 개념\n\n"
                "> **핵심 요약:** 단원 전체를 한눈에 요약합니다.\n\n"
                "### 세부 원리 1\n\n"
                "> **요약:** 첫 번째 세부주제 요약입니다.\n\n"
                "본문 설명 $x < y$ [S1.p1].\n\n"
                "![Algorithm 1](alg1)\n\n"
                "### 세부 원리 2 (요약 블록 없음)\n\n"
                "첫 문장이 미리보기 요약으로 추출됩니다 [S1.E1]. 두 번째 문장은 펼쳤을 때만 보입니다.\n\n"
                "## 원문 섹션 인덱스\n\n"
                "- `S1`: 1 Introduction\n"
            )
            fetcher = _FakeAssetFetcher()
            app = create_app(data_dir, frontend_dir=DEFAULT_FRONTEND_DIR, asset_fetcher=fetcher)
            with TestClient(app) as client:
                r = client.get("/papers/2401.00001")
                self.assertEqual(r.status_code, 200)
                body = r.text

                # Toolbar controls and tree levels present; collapsed by default in interactive mode.
                self.assertIn('id="tree-collapse-all"', body)
                self.assertIn('id="tree-expand-sub"', body)
                self.assertIn('id="tree-expand-all"', body)
                self.assertIn('id="toggle-loc-ids"', body)
                self.assertIn('class="tree-node tree-meta"', body)
                self.assertIn('class="tree-node tree-unit"', body)
                self.assertIn('class="tree-node tree-sub"', body)
                self.assertIn("단원 전체를 한눈에 요약합니다.", body)
                self.assertIn("첫 번째 세부주제 요약입니다.", body)
                self.assertIn("첫 문장이 미리보기 요약으로 추출됩니다.", body)
                self.assertNotIn('<details class="tree-node tree-unit" id="sec-2" open', body)

                # Footnote numbered chips [1], [2] with toggleable loc_id spans, and broken non-URL img fixed.
                self.assertIn('data-loc="S1.p1" data-ref-num="1"', body)
                self.assertIn('class="loc-ref-num">[1]</span>', body)
                self.assertIn('class="loc-ref-id">[S1.p1]</span>', body)
                self.assertIn('data-loc="S1.E1" data-ref-num="2"', body)
                self.assertIn('class="missing-media-note"', body)
                self.assertNotIn('<img src="alg1"', body)

                # Offline export keeps collapsible details and numbered footnotes.
                r_off = client.get("/api/papers/2401.00001/export/html")
                self.assertEqual(r_off.status_code, 200)
                self.assertIn('class="tree-node tree-unit"', r_off.text)
                self.assertIn('class="tree-node tree-sub"', r_off.text)
                self.assertIn('class="loc-ref-num">[1]</span>', r_off.text)

            # Print HTML opens all details nodes automatically for PDF rendering.
            from arxtract.web.services.library import PaperLibrary
            from arxtract.web.services.render import render_print_html

            bundle = PaperLibrary(data_dir).load_bundle("2401.00001")
            print_html = render_print_html(bundle, asset_map={}, frontend_dir=DEFAULT_FRONTEND_DIR)
            self.assertIn('<details class="tree-node tree-unit" id="sec-2" open="">', print_html)
            self.assertIn('<details class="tree-node tree-sub" id="sec-3" open="">', print_html)
            self.assertIn('class="loc-ref loc-ref-print">[1]</span>', print_html)

    def test_search_api_endpoints_and_validation(self) -> None:
        class _StubSearchService(PaperSearchService):
            def __init__(self, data_dir: Path) -> None:
                from arxtract.config import AppConfig
                from arxtract.web.services.jobs import JobQueueService
                from arxtract.web.services.library import PaperLibrary

                super().__init__(
                    config=AppConfig(),
                    library=PaperLibrary(data_dir),
                    jobs=JobQueueService(data_dir),
                )

            def search(self, query: str, *, sort: str = "relevance", limit: int = 8, use_llm: str = "auto"):
                if query.strip() == "upstream-error":
                    raise SearchUpstreamError("arXiv API rate limited")
                if not query.strip():
                    return super().search(query, sort=sort, limit=limit, use_llm=use_llm)
                return SearchResponse(
                    query=query,
                    effective_query='all:"bayesian optimization"',
                    query_mode="llm_translated",
                    translated_keywords=["bayesian optimization"],
                    results=[
                        SearchResultItem(
                            arxiv_id="2602.07904",
                            paper_id="2602.07904",
                            title="Bayesian LLM Paper",
                            authors=["Giang Ngo"],
                            summary="Test summary.",
                            published="2026-02-09",
                            primary_category="cs.LG",
                            categories=["cs.LG"],
                            abs_url="https://arxiv.org/abs/2602.07904",
                            html_url="https://arxiv.org/html/2602.07904",
                            pdf_url="https://arxiv.org/pdf/2602.07904",
                            library_status="none",
                            html_available=None,
                        )
                    ],
                )

            def check_html_statuses(self, arxiv_ids):
                # Keep real ID validation while returning deterministic statuses.
                from arxtract.arxiv_html import is_valid_arxiv_id
                from arxtract.web.services.search import InvalidSearchQueryError

                for aid in arxiv_ids:
                    if not is_valid_arxiv_id(aid):
                        raise InvalidSearchQueryError(f"Invalid arXiv identifier: {aid!r}")
                return {aid: (aid == "2602.07904") for aid in arxiv_ids}

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            app = create_app(
                data_dir,
                frontend_dir=DEFAULT_FRONTEND_DIR,
                search_service=_StubSearchService(data_dir),
            )
            with TestClient(app) as client:
                r_ok = client.get("/api/search", params={"q": "베이지안 최적화"})
                self.assertEqual(r_ok.status_code, 200)
                self.assertEqual(r_ok.headers["cache-control"], "no-store")
                body = r_ok.json()
                self.assertEqual(body["query_mode"], "llm_translated")
                self.assertEqual(body["results"][0]["arxiv_id"], "2602.07904")

                r_empty = client.get("/api/search", params={"q": "   "})
                self.assertEqual(r_empty.status_code, 400)
                self.assertEqual(r_empty.headers["cache-control"], "no-store")

                r_up = client.get("/api/search", params={"q": "upstream-error"})
                self.assertEqual(r_up.status_code, 502)

                r_html = client.post(
                    "/api/search/html-status",
                    json={"arxiv_ids": ["2602.07904", "9999.99999"]},
                )
                self.assertEqual(r_html.status_code, 200)
                self.assertEqual(r_html.headers["cache-control"], "no-store")
                self.assertEqual(
                    r_html.json(),
                    {"statuses": {"2602.07904": True, "9999.99999": False}},
                )

                r_bad_id = client.post(
                    "/api/search/html-status",
                    json={"arxiv_ids": ["https://evil.example/ssrf"]},
                )
                self.assertEqual(r_bad_id.status_code, 400)


if __name__ == "__main__":
    unittest.main()
