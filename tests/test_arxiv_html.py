"""Unit tests for arXiv URL parsing, HTML unavailability reporting, and LaTeXML parsing."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from arxtract.arxiv_html import (
    ArxivHtmlUnavailableError,
    ArxivInputError,
    ArxivParseError,
    fetch_arxiv_html,
    is_valid_arxiv_id,
    parse_arxiv_html,
    parse_arxiv_url,
)

FIXTURE_HTML = (Path(__file__).parent / "fixtures" / "sample_arxiv.html").read_text(encoding="utf-8")


class TestArxivHtml(unittest.TestCase):
    def test_parse_arxiv_url_variants(self) -> None:
        self.assertEqual(
            parse_arxiv_url("https://arxiv.org/abs/1706.03762"),
            ("1706.03762", "1706.03762", "https://arxiv.org/html/1706.03762"),
        )
        self.assertEqual(
            parse_arxiv_url("https://arxiv.org/pdf/2401.00001v2.pdf"),
            ("2401.00001v2", "2401.00001v2", "https://arxiv.org/html/2401.00001v2"),
        )
        self.assertEqual(
            parse_arxiv_url("hep-th/9901001"),
            ("hep-th/9901001", "hep-th_9901001", "https://arxiv.org/html/hep-th/9901001"),
        )
        self.assertEqual(
            parse_arxiv_url("https://www.alphaxiv.org/overview/2602.07904.md"),
            ("2602.07904", "2602.07904", "https://arxiv.org/html/2602.07904"),
        )
        self.assertEqual(
            parse_arxiv_url("https://alphaxiv.org/abs/1706.03762.md"),
            ("1706.03762", "1706.03762", "https://arxiv.org/html/1706.03762"),
        )
        self.assertEqual(
            parse_arxiv_url("https://alphaxiv.org/pdf/1706.03762v7.pdf"),
            ("1706.03762v7", "1706.03762v7", "https://arxiv.org/html/1706.03762v7"),
        )
        self.assertTrue(is_valid_arxiv_id("1706.03762"))
        self.assertTrue(is_valid_arxiv_id("hep-th/9901001"))
        self.assertFalse(is_valid_arxiv_id("not-an-id"))

    def test_parse_arxiv_url_rejects_invalid(self) -> None:
        for bad in ("", "https://example.com/abs/1706.03762", "not-an-arxiv-id"):
            with self.assertRaises(ArxivInputError):
                parse_arxiv_url(bad)

    def test_parse_sample_latxml_preserves_structure_without_duplication(self) -> None:
        paper = parse_arxiv_html(
            FIXTURE_HTML,
            arxiv_id="2401.00001",
            paper_id="2401.00001",
            source_url="https://arxiv.org/abs/2401.00001",
            html_url="https://arxiv.org/html/2401.00001",
        )
        self.assertEqual(paper.title, "Sparse Flash Kernel Networks")
        self.assertEqual(paper.authors, ["Alice Kim", "Bob Park"])
        self.assertEqual(len(paper.abstract_paragraphs), 1)
        self.assertIn("$O(N \\log N)$", paper.abstract_paragraphs[0].text)
        # Ensure MathML text was NOT duplicated alongside LaTeX annotation.
        self.assertNotIn("O ( N log N )", paper.abstract_paragraphs[0].text)

        sec_ids = [s.section_id for s in paper.sections]
        self.assertEqual(sec_ids, ["S1", "S2", "S3", "S3.SS1", "S4"])
        sec_map = paper.section_by_id()
        # S3 should NOT duplicate S3.SS1's paragraph.
        self.assertEqual(len(sec_map["S3"].paragraphs), 0)
        self.assertEqual(sec_map["S3"].subsection_ids, ["S3.SS1"])
        self.assertEqual(len(sec_map["S3.SS1"].paragraphs), 1)
        self.assertIn("S3.E1", sec_map["S3.SS1"].paragraphs[0].equation_ids)

        self.assertEqual(len(paper.equations), 1)
        self.assertEqual(paper.equations[0].eq_id, "S3.E1")
        self.assertEqual(paper.equations[0].number, "1")
        self.assertIn("\\mathrm{SFK}", paper.equations[0].latex)

        self.assertEqual(len(paper.figures), 1)
        self.assertEqual(
            paper.figures[0].image_urls,
            ["https://arxiv.org/html/2401.00001v1/arch.png"],
        )

        self.assertEqual(len(paper.tables), 1)
        self.assertEqual(paper.tables[0].table_id, "S4.T1")
        self.assertIn("92.4%", paper.tables[0].markdown_table)
        self.assertIn("6.2 GB", paper.tables[0].markdown_table)

        self.assertEqual(len(paper.references), 1)
        self.assertEqual(paper.references[0].bib_id, "bib.bib1")
        self.assertEqual(paper.section_by_id()["S1"].paragraphs[0].citation_keys, ["bib.bib1"])
        self.assertTrue({"S3.F1", "S3.E1"}.issubset(set(paper.section_by_id()["S3.SS1"].paragraphs[0].ref_targets)))

    def test_parse_non_latxml_raises_clear_error(self) -> None:
        with self.assertRaises(ArxivParseError):
            parse_arxiv_html(
                "<html><body><h1>Just a page</h1></body></html>",
                arxiv_id="2401.00001",
                paper_id="2401.00001",
                source_url="https://arxiv.org/abs/2401.00001",
                html_url="https://arxiv.org/html/2401.00001",
            )

    def test_fetch_html_404_reports_unavailable_without_pdf_fallback(self) -> None:
        transport = httpx.MockTransport(lambda req: httpx.Response(404, text="Not Found"))
        real_client = httpx.Client

        def _client_factory(*args, **kwargs):
            kwargs["transport"] = transport
            return real_client(*args, **kwargs)

        with patch("arxtract.arxiv_html.httpx.Client", side_effect=_client_factory):
            with self.assertRaises(ArxivHtmlUnavailableError) as ctx:
                fetch_arxiv_html("https://arxiv.org/html/2401.99999")
        self.assertIn("404", str(ctx.exception))
        self.assertIn("PDF fallback", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
