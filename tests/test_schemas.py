"""Unit tests for strict Pydantic schemas and runtime configuration validation."""

from __future__ import annotations

import unittest

from pydantic import ValidationError

from arxtract.config import AppConfig
from arxtract.schemas import (
    DeterministicCheckResult,
    ExtractedKnowledgeUnit,
    ReviewReport,
)


class TestSchemasAndConfig(unittest.TestCase):
    def test_config_rejects_out_of_range_max_tokens_and_language(self) -> None:
        with self.assertRaises(ValueError):
            AppConfig(llm_max_tokens=4097)
        with self.assertRaises(ValueError):
            AppConfig(llm_max_tokens=0)
        with self.assertRaises(ValueError):
            AppConfig(output_language="fr")

    def test_extracted_unit_forbids_empty_locs_and_extra_fields(self) -> None:
        with self.assertRaises(ValidationError):
            ExtractedKnowledgeUnit(
                eku_id="EKU-0001",
                chunk_id="S1#1",
                section_id="S1",
                category="core_contribution",
                topic="SFK",
                title="Title",
                summary="Summary",
                source_locs=[],
                claim_type="paper_claim",
            )
        with self.assertRaises(ValidationError):
            ExtractedKnowledgeUnit.model_validate(
                {
                    "eku_id": "EKU-0001",
                    "chunk_id": "S1#1",
                    "section_id": "S1",
                    "category": "core_contribution",
                    "topic": "SFK",
                    "title": "Title",
                    "summary": "Summary",
                    "source_locs": ["S1.p1"],
                    "claim_type": "paper_claim",
                    "unexpected_key": 123,
                }
            )

    def test_review_report_caps_revision_count_at_one(self) -> None:
        ok = ReviewReport(
            paper_id="2401.00001",
            status="passed",
            revision_count=1,
            deterministic_checks=DeterministicCheckResult(),
        )
        self.assertEqual(ok.revision_count, 1)
        with self.assertRaises(ValidationError):
            ReviewReport(
                paper_id="2401.00001",
                status="issues_remaining",
                revision_count=2,
                deterministic_checks=DeterministicCheckResult(),
            )


if __name__ == "__main__":
    unittest.main()
