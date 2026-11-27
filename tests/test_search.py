"""Unit tests for natural-language arXiv paper search, LLM translation, and HTML checks."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path

import httpx

from arxtract.config import AppConfig
from arxtract.llm import LLMConnectionError, LLMResponse
from arxtract.schemas import LLMCallRecord
from arxtract.web.services.jobs import JobQueueService
from arxtract.web.services.library import PaperLibrary
from arxtract.web.services.search import (
    ArxivApiSearchProvider,
    ArxivHtmlAvailabilityChecker,
    InvalidSearchQueryError,
    LocalLLMQueryTranslator,
    PaperSearchService,
    RawSearchPaper,
    SearchUpstreamError,
    TranslatedQuery,
    build_direct_arxiv_query,
    needs_llm_translation,
    parse_arxiv_atom_feed,
)
from tests.test_web import _seed_sample_paper

SAMPLE_ATOM_XML = """<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"
      xmlns:arxiv="http://arxiv.org/schemas/atom"
      xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/1706.03762v7</id>
    <updated>2023-08-02T00:00:00Z</updated>
    <published>2017-06-12T00:00:00Z</published>
    <title>  Attention Is
      All You Need  </title>
    <summary>  We propose a new   simple network architecture.  </summary>
    <author><name>Ashish Vaswani</name></author>
    <author><name>Noam Shazeer</name></author>
    <arxiv:primary_category term="cs.CL"/>
    <category term="cs.CL"/>
    <category term="cs.LG"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2602.07904v1</id>
    <updated>2026-02-10T00:00:00Z</updated>
    <published>2026-02-09T00:00:00Z</published>
    <title>Adaptive Acquisition Selection for Bayesian Optimization with LLMs</title>
    <summary>Bayesian Optimization critically depends on acquisition functions.</summary>
    <author><name>Giang Ngo</name></author>
    <arxiv:primary_category term="cs.LG"/>
    <category term="cs.LG"/>
  </entry>
</feed>
"""


class _FakeLLM:
    def __init__(self, responses: list[str] | None = None, *, error: Exception | None = None) -> None:
        self._responses = list(responses or [])
        self._error = error
        self.calls: list[dict[str, object]] = []

    def complete(self, messages, **kwargs) -> LLMResponse:
        self.calls.append({"messages": messages, **kwargs})
        if self._error is not None:
            raise self._error
        content = self._responses.pop(0) if self._responses else "{}"
        return LLMResponse(
            content=content,
            finish_reason="stop",
            prompt_tokens=20,
            completion_tokens=30,
            total_tokens=50,
            duration_sec=0.2,
            raw_response={},
        )

    def drain_records(self) -> list[LLMCallRecord]:
        return []


class _FakeSearchProvider:
    def __init__(self, results_by_query: dict[str, list[RawSearchPaper]] | None = None) -> None:
        self.results_by_query = results_by_query or {}
        self.search_calls: list[tuple[str, str, int]] = []
        self.lookup_calls: list[str] = []

    def search(self, query: str, *, sort_by: str, max_results: int) -> list[RawSearchPaper]:
        self.search_calls.append((query, sort_by, max_results))
        return list(self.results_by_query.get(query, []))

    def lookup_by_id(self, arxiv_id: str) -> list[RawSearchPaper]:
        self.lookup_calls.append(arxiv_id)
        return list(self.results_by_query.get(f"id:{arxiv_id}", []))


class _FakeHtmlChecker:
    def __init__(self, cached: dict[str, bool] | None = None, checks: dict[str, bool | None] | None = None) -> None:
        self.cached = dict(cached or {})
        self.checks = dict(checks or {})
        self.checked_batches: list[list[str]] = []

    def get_cached(self, arxiv_id: str) -> bool | None:
        return self.cached.get(arxiv_id)

    def check_many(self, arxiv_ids) -> dict[str, bool | None]:
        ids = list(arxiv_ids)
        self.checked_batches.append(ids)
        return {aid: self.checks.get(aid) for aid in ids}


def _make_raw_paper(arxiv_id: str, title: str = "Sample Paper") -> RawSearchPaper:
    pid = arxiv_id.replace("/", "_")
    return RawSearchPaper(
        arxiv_id=arxiv_id,
        paper_id=pid,
        title=title,
        authors=["Alice Kim"],
        summary="Sample abstract text.",
        published="2026-02-09",
        updated="2026-02-10",
        primary_category="cs.LG",
        categories=["cs.LG"],
        abs_url=f"https://arxiv.org/abs/{arxiv_id}",
        html_url=f"https://arxiv.org/html/{arxiv_id}",
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
    )


class TestSearchServices(unittest.TestCase):
    def test_parse_arxiv_atom_feed_strips_version_and_collapses_whitespace(self) -> None:
        papers = parse_arxiv_atom_feed(SAMPLE_ATOM_XML)
        self.assertEqual(len(papers), 2)
        self.assertEqual(papers[0].arxiv_id, "1706.03762")
        self.assertEqual(papers[0].paper_id, "1706.03762")
        self.assertEqual(papers[0].title, "Attention Is All You Need")
        self.assertEqual(papers[0].summary, "We propose a new simple network architecture.")
        self.assertEqual(papers[0].authors, ["Ashish Vaswani", "Noam Shazeer"])
        self.assertEqual(papers[0].published, "2017-06-12")
        self.assertEqual(papers[0].primary_category, "cs.CL")
        self.assertEqual(papers[0].html_url, "https://arxiv.org/html/1706.03762")

    def test_arxiv_api_provider_throttling_and_ttl_cache(self) -> None:
        now = [100.0]
        sleeps: list[float] = []
        http_calls: list[str] = []

        def fake_clock() -> float:
            return now[0]

        def fake_sleep(sec: float) -> None:
            sleeps.append(sec)
            now[0] += sec

        def handler(request: httpx.Request) -> httpx.Response:
            http_calls.append(str(request.url))
            return httpx.Response(200, text=SAMPLE_ATOM_XML)

        client = httpx.Client(transport=httpx.MockTransport(handler))
        provider = ArxivApiSearchProvider(
            http_client=client,
            min_interval_sec=3.0,
            cache_ttl_sec=600.0,
            clock=fake_clock,
            sleeper=fake_sleep,
        )

        first = provider.search("all:attention", sort_by="relevance", max_results=5)
        self.assertEqual(len(first), 2)
        self.assertEqual(sleeps, [])

        # Identical query within TTL hits cache with zero sleep or HTTP call.
        cached = provider.search("all:attention", sort_by="relevance", max_results=5)
        self.assertEqual(len(cached), 2)
        self.assertEqual(len(http_calls), 1)
        self.assertEqual(sleeps, [])

        # Distinct query 0.5s later triggers 2.5s politeness sleep.
        now[0] += 0.5
        provider.search("all:diffusion", sort_by="relevance", max_results=5)
        self.assertEqual(len(http_calls), 2)
        self.assertEqual(len(sleeps), 1)
        self.assertAlmostEqual(sleeps[0], 2.5, places=3)

        # 429 raises clear SearchUpstreamError.
        err_client = httpx.Client(
            transport=httpx.MockTransport(lambda _req: httpx.Response(429, text="Too Many Requests"))
        )
        err_provider = ArxivApiSearchProvider(http_client=err_client, min_interval_sec=0.0)
        with self.assertRaises(SearchUpstreamError):
            err_provider.search("all:test", sort_by="relevance", max_results=5)

    def test_query_heuristics_and_local_llm_translator(self) -> None:
        self.assertFalse(needs_llm_translation("flash attention"))
        self.assertFalse(needs_llm_translation("ti:transformer AND all:attention"))
        self.assertTrue(needs_llm_translation("LLM으로 베이지안 최적화하는 논문"))
        self.assertTrue(needs_llm_translation("recent papers about speculative decoding"))
        self.assertEqual(
            build_direct_arxiv_query('find papers on "flash attention" and transformer'),
            'all:"flash attention" AND all:transformer',
        )
        self.assertEqual(build_direct_arxiv_query("베이지안 최적화"), "")

        cfg = AppConfig()
        good_llm = _FakeLLM(
            [
                json.dumps(
                    {
                        "keywords": ["bayesian optimization", "large language model", "acquisition function"],
                        "primary_query": 'all:"bayesian optimization" AND all:"large language model"',
                        "fallback_query": 'all:"bayesian optimization"',
                    }
                )
            ]
        )
        translator = LocalLLMQueryTranslator(cfg, llm_client=good_llm)
        translated = translator.translate("LLM으로 베이지안 최적화")
        self.assertEqual(translated.primary_query, 'all:"bayesian optimization" AND all:"large language model"')
        self.assertEqual(translated.fallback_query, 'all:"bayesian optimization"')
        self.assertEqual(len(good_llm.calls), 1)
        self.assertEqual(good_llm.calls[0]["enable_thinking"], False)

        # Non-JSON LLM response raises error so caller falls back gracefully.
        bad_llm = _FakeLLM(["not json"])
        with self.assertRaises(Exception):
            LocalLLMQueryTranslator(cfg, llm_client=bad_llm).translate("테스트")

    def test_paper_search_service_modes_gpu_busy_and_library_enrichment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            _seed_sample_paper(data_dir, "2602.07904", title="Bayesian LLM", with_final=True)

            started = threading.Event()
            release = threading.Event()

            def fake_runner(job, cfg):
                started.set()
                self.assertTrue(release.wait(timeout=5.0))
                store = _seed_sample_paper(cfg.data_dir, job.paper_id, with_final=True)
                return store.load_manifest()

            library = PaperLibrary(data_dir)
            jobs = JobQueueService(data_dir, runner=fake_runner)
            provider = _FakeSearchProvider(
                {
                    "id:1706.03762": [_make_raw_paper("1706.03762", "Attention Is All You Need")],
                    'all:"bayesian optimization" AND all:"llm"': [],
                    'all:"bayesian optimization"': [
                        _make_raw_paper("2602.07904", "Bayesian LLM"),
                        _make_raw_paper("2401.00001", "Queued Paper"),
                        _make_raw_paper("2401.00099", "New Paper"),
                    ],
                    "all:transformer": [_make_raw_paper("1706.03762", "Attention Is All You Need")],
                }
            )

            class _FakeTranslator:
                def __init__(self) -> None:
                    self.calls: list[str] = []

                def translate(self, query: str) -> TranslatedQuery:
                    self.calls.append(query)
                    return TranslatedQuery(
                        primary_query='all:"bayesian optimization" AND all:"llm"',
                        fallback_query='all:"bayesian optimization"',
                        keywords=["bayesian optimization", "llm"],
                    )

            translator = _FakeTranslator()
            checker = _FakeHtmlChecker(cached={"2602.07904": True, "2401.00099": False})
            service = PaperSearchService(
                config=AppConfig(),
                library=library,
                jobs=jobs,
                provider=provider,
                translator=translator,
                html_checker=checker,
            )

            # 1) Direct alphaXiv URL triggers ID lookup without LLM.
            r_id = service.search("https://www.alphaxiv.org/overview/1706.03762.md")
            self.assertEqual(r_id.query_mode, "arxiv_id_lookup")
            self.assertEqual(provider.lookup_calls, ["1706.03762"])
            self.assertEqual(translator.calls, [])

            # 2) Korean natural-language query translates via LLM and triggers 0-hit fallback query.
            r_ko = service.search("LLM으로 베이지안 최적화하는 논문")
            self.assertEqual(r_ko.query_mode, "llm_translated")
            self.assertTrue(r_ko.fallback_used)
            self.assertEqual(r_ko.effective_query, 'all:"bayesian optimization"')
            by_id = {item.arxiv_id: item for item in r_ko.results}
            self.assertEqual(by_id["2602.07904"].library_status, "saved")
            self.assertEqual(by_id["2602.07904"].html_available, True)
            self.assertEqual(by_id["2401.00099"].library_status, "none")
            self.assertEqual(by_id["2401.00099"].html_available, False)

            # 3) When a pipeline job is running, Korean-only query skips LLM and avoids calling arXiv.
            jobs.submit_job("2401.00001")
            self.assertTrue(started.wait(timeout=5.0))
            try:
                r_busy_ko = service.search("베이지안 최적화 논문")
                self.assertEqual(r_busy_ko.llm_skipped_reason, "job_running")
                self.assertEqual(r_busy_ko.results, [])
                self.assertEqual(len(translator.calls), 1)

                # Short English keyword query works directly even while GPU is busy.
                r_busy_en = service.search("transformer")
                self.assertEqual(r_busy_en.query_mode, "direct_keywords")
                self.assertEqual(len(r_busy_en.results), 1)
            finally:
                release.set()
                jobs.shutdown()

            # 4) LLM connection failure degrades gracefully for English natural language.
            failing_service = PaperSearchService(
                config=AppConfig(),
                library=library,
                jobs=jobs,
                provider=provider,
                translator=LocalLLMQueryTranslator(
                    AppConfig(),
                    llm_client=_FakeLLM(error=LLMConnectionError("down")),
                ),
                html_checker=checker,
            )
            r_fallback = failing_service.search("papers about transformer")
            self.assertEqual(r_fallback.llm_skipped_reason, "llm_unavailable")
            self.assertEqual(r_fallback.effective_query, "all:transformer")
            self.assertEqual(len(r_fallback.results), 1)

    def test_html_availability_checker_handles_200_404_small_notice_and_cache(self) -> None:
        calls: list[tuple[str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append((request.method, str(request.url)))
            url = str(request.url)
            if url.endswith("/1706.03762"):
                return httpx.Response(200, headers={"content-length": "180000"})
            if url.endswith("/2401.00001"):
                if request.method == "HEAD":
                    return httpx.Response(200, headers={"content-length": "3000"})
                return httpx.Response(200, text="<html><body>HTML is not available</body></html>")
            if url.endswith("/9999.99999"):
                return httpx.Response(404)
            return httpx.Response(503)

        client = httpx.Client(transport=httpx.MockTransport(handler))
        checker = ArxivHtmlAvailabilityChecker(http_client=client, ttl_sec=1800.0, max_workers=2)
        res = checker.check_many(["1706.03762", "2401.00001", "9999.99999", "2401.55555"])
        self.assertEqual(
            res,
            {
                "1706.03762": True,
                "2401.00001": False,
                "9999.99999": False,
                "2401.55555": None,
            },
        )
        first_call_count = len(calls)

        # Cached boolean statuses do not re-fetch; None (2401.55555) is retried.
        res2 = checker.check_many(["1706.03762", "2401.00001", "9999.99999"])
        self.assertEqual(res2, {"1706.03762": True, "2401.00001": False, "9999.99999": False})
        self.assertEqual(len(calls), first_call_count)

        # Invalid arXiv IDs are rejected by PaperSearchService.check_html_statuses.
        with tempfile.TemporaryDirectory() as tmp:
            svc = PaperSearchService(
                config=AppConfig(),
                library=PaperLibrary(Path(tmp)),
                jobs=JobQueueService(Path(tmp)),
                provider=_FakeSearchProvider(),
                html_checker=checker,
            )
            with self.assertRaises(InvalidSearchQueryError):
                svc.check_html_statuses(["https://evil.example/payload"])


if __name__ == "__main__":
    unittest.main()
