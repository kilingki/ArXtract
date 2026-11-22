"""Unit tests for atomic file storage, manifest caching, and downstream invalidation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from arxtract.schemas import (
    ContentPlan,
    DeterministicCheckResult,
    ExtractedKnowledge,
    ExtractedKnowledgeUnit,
    PlannedUnit,
    ReviewReport,
    StructuredPaper,
    UnifiedKnowledge,
    UnifiedKnowledgeUnit,
)
from arxtract.storage import PaperStore, compute_hash


class TestStorage(unittest.TestCase):
    def test_rejects_unsafe_paper_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                PaperStore(Path(tmp), "../escape")

    def test_reusability_and_downstream_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = PaperStore(Path(tmp), "2401.00001")
            manifest = store.load_or_init_manifest("https://arxiv.org/html/2401.00001")

            paper = StructuredPaper(
                paper_id="2401.00001",
                arxiv_id="2401.00001",
                source_url="https://arxiv.org/html/2401.00001",
                html_url="https://arxiv.org/html/2401.00001",
                title="Test",
            )
            store.save_raw_html("<html></html>")
            store.save_structured_paper(paper)
            manifest.stages["parse"].status = "completed"
            manifest.stages["parse"].input_hash = "in-parse"
            manifest.stages["parse"].output_hash = "out-parse"
            manifest.stages["parse"].artifacts = ["source/raw.html", "source/structured_paper.json"]

            extracted = ExtractedKnowledge(
                paper_id="2401.00001",
                chunk_count=1,
                units=[
                    ExtractedKnowledgeUnit(
                        eku_id="EKU-0001",
                        chunk_id="S1#1",
                        section_id="S1",
                        category="core_contribution",
                        topic="SFK",
                        title="SFK",
                        summary="Summary",
                        source_locs=["S1.p1"],
                        claim_type="paper_claim",
                    )
                ],
            )
            store.save_extracted(extracted)
            manifest.stages["extract"].status = "completed"
            manifest.stages["extract"].input_hash = "in-extract"
            manifest.stages["extract"].output_hash = "out-extract"
            manifest.stages["extract"].artifacts = ["knowledge/extracted.json"]

            unified = UnifiedKnowledge(
                paper_id="2401.00001",
                units=[
                    UnifiedKnowledgeUnit(
                        uku_id="UKU-0001",
                        category="core_contribution",
                        topic="SFK",
                        title="SFK",
                        summary="Summary",
                        claim_type="paper_claim",
                        source_eku_ids=["EKU-0001"],
                        source_locs=["S1.p1"],
                    )
                ],
            )
            store.save_unified(unified)
            manifest.stages["integrate"].status = "completed"
            manifest.stages["integrate"].input_hash = "in-integrate"
            manifest.stages["integrate"].output_hash = "out-integrate"
            manifest.stages["integrate"].artifacts = ["knowledge/unified.json"]

            plan = ContentPlan(
                paper_id="2401.00001",
                learning_goal="Learn SFK",
                target_audience="Researchers",
                units=[
                    PlannedUnit(
                        unit_id="LU-01",
                        title="Unit 1",
                        objective="Objective",
                        depth="overview",
                        primary_uku_ids=["UKU-0001"],
                        pedagogical_notes="Notes",
                        source_order_rationale="First",
                    )
                ],
            )
            store.save_plan(plan)
            store.save_final_markdown("# Final")
            store.save_review_report(
                ReviewReport(
                    paper_id="2401.00001",
                    status="passed",
                    deterministic_checks=DeterministicCheckResult(),
                )
            )
            for st, art in [
                ("plan", ["content/plan.json"]),
                ("write", ["content/final.md"]),
                ("review", ["review/report.json"]),
            ]:
                manifest.stages[st].status = "completed"
                manifest.stages[st].input_hash = f"in-{st}"
                manifest.stages[st].output_hash = f"out-{st}"
                manifest.stages[st].artifacts = art
            store.save_manifest(manifest)

            self.assertTrue(store.is_stage_reusable(manifest, "extract", "in-extract"))
            self.assertFalse(store.is_stage_reusable(manifest, "extract", "different-hash"))

            invalidated = store.invalidate_downstream(manifest, "extract", "extract re-ran")
            self.assertEqual(invalidated, ["integrate", "plan", "write", "review"])
            self.assertTrue(store.extracted_path.is_file())
            self.assertFalse(store.unified_path.exists())
            self.assertFalse(store.plan_path.exists())
            self.assertFalse(store.final_markdown_path.exists())
            self.assertFalse(store.review_report_path.exists())
            self.assertEqual(manifest.stages["plan"].status, "invalidated")
            self.assertEqual(compute_hash({"a": 1, "b": 2}), compute_hash({"b": 2, "a": 1}))


if __name__ == "__main__":
    unittest.main()
