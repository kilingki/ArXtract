"""End-to-end pipeline integration tests using sample_arxiv.html and deterministic Mock LLM."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from typing import Any

from arxtract.config import AppConfig
from arxtract.llm import LLMResponse
from arxtract.pipeline import ArXtractPipeline, StageExecutionError
from arxtract.schemas import DimensionAssessment, LLMCallRecord, ReviewIssue
from arxtract.stages.review import (
    _build_final_assessments,
    _equation_present,
    _extract_inline_citations,
    _parse_unit_llm_issues,
    _run_deterministic_checks,
)
from arxtract.storage import PaperStore

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "sample_arxiv.html"


class MockLLMClient:
    """Deterministic Mock LLM driven by (stage, label) and request JSON payloads."""

    def __init__(
        self,
        *,
        bad_extract_loc: bool = False,
        persistent_error_on_lu02: bool = False,
        fail_write_once: bool = False,
        malformed_extract_once_label: str | None = None,
        fail_extract_label: str | None = None,
        fail_integrate_label: str | None = None,
    ) -> None:
        self.bad_extract_loc = bad_extract_loc
        self.persistent_error_on_lu02 = persistent_error_on_lu02
        self.fail_write_once = fail_write_once
        self.malformed_extract_once_label = malformed_extract_once_label
        self.fail_extract_label = fail_extract_label
        self.fail_integrate_label = fail_integrate_label
        self.calls: list[tuple[str, str]] = []
        self.recorded_requests: list[tuple[str, str, list[dict[str, str]], dict[str, Any]]] = []
        self._records: list[LLMCallRecord] = []

    def drain_records(self) -> list[LLMCallRecord]:
        drained = list(self._records)
        self._records.clear()
        return drained

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        json_mode: bool = True,
        json_schema: dict[str, Any] | None = None,
        schema_name: str = "response",
        enable_thinking: bool | None = None,
        stage: str = "",
        label: str = "",
        prompt_version: str = "",
    ) -> LLMResponse:
        self.calls.append((stage, label))
        payload = json.loads(messages[1]["content"])
        self.recorded_requests.append((stage, label, messages, payload))
        base_label = re.sub(r":retry\d+$", "", label)
        content = self._dispatch(stage, base_label, label, payload)
        self._records.append(
            LLMCallRecord(
                stage=stage,
                label=label,
                prompt_version=prompt_version,
                model="mock-qwen3.8-27b",
                prompt_tokens=100,
                completion_tokens=50,
                total_tokens=150,
                duration_sec=0.01,
                finish_reason="stop",
            )
        )
        return LLMResponse(
            content=content,
            finish_reason="stop",
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
            duration_sec=0.01,
            raw_response={},
        )

    def _dispatch(self, stage: str, label: str, raw_label: str, payload: dict[str, Any]) -> str:
        if stage == "extract":
            if self.malformed_extract_once_label == raw_label:
                self.malformed_extract_once_label = None
                return "{not valid json"
            if self.fail_extract_label == label:
                self.fail_extract_label = None
                return "{broken extract chunk"
            locs = payload["allowed_locs"]
            if self.bad_extract_loc and label.startswith("S1"):
                locs = ["S99.p99"]
            topic = "Sparse Flash Kernel" if label in {"abstract#1", "S1#1", "S3.SS1#1", "S4#1"} else "Attention Matrices"
            cat_map = {
                "abstract#1": "core_contribution",
                "S1#1": "problem_motivation",
                "S2#1": "background_definition",
                "S3#1": "method_architecture",
                "S3.SS1#1": "math_formulation",
                "S4#1": "experiment_result",
            }
            return json.dumps(
                {
                    "units": [
                        {
                            "category": cat_map.get(label, "method_architecture"),
                            "topic": topic,
                            "title": f"{topic} ({label})",
                            "summary": f"Extracted knowledge from {label}.",
                            "key_points": [f"Key fact from {label}"],
                            "equations": payload["allowed_equations"],
                            "figures": payload["allowed_figures"],
                            "tables": payload["allowed_tables"],
                            "source_locs": [locs[0]],
                            "evidence_quotes": ["evidence quote"],
                            "claim_type": "experimental_finding" if label == "S4#1" else "paper_claim",
                        }
                    ]
                }
            )

        if stage == "integrate":
            if self.fail_integrate_label == label:
                self.fail_integrate_label = None
                return "{broken integrate batch"
            if label == "global-consolidate":
                units = payload["units"]
                rels = []
                if len(units) >= 2:
                    rels.append(
                        {
                            "from_id": units[0]["uku_id"],
                            "to_id": units[1]["uku_id"],
                            "relation": "prerequisite_of",
                            "description": "Background precedes SFK method.",
                        }
                    )
                return json.dumps({"duplicate_groups": [], "relations": rels})

            ekus = payload["input_ekus"]
            # Group by topic so repeated SFK EKUs across Abstract/Intro/Method/Exp merge cleanly.
            by_topic: dict[str, list[dict[str, Any]]] = {}
            for eku in ekus:
                by_topic.setdefault(eku["topic"], []).append(eku)
            merged_units = []
            notes = []
            for topic, group in by_topic.items():
                merged_units.append(
                    {
                        "category": group[0]["category"],
                        "topic": topic,
                        "title": topic,
                        "summary": " ".join(u["summary"] for u in group),
                        "detailed_points": [pt for u in group for pt in u["key_points"]],
                        "complementary_aspects": [f"{u['section_id']}: {u['summary']}" for u in group],
                        "claim_type": group[0]["claim_type"],
                        "source_eku_ids": [u["eku_id"] for u in group],
                        "source_locs": list(dict.fromkeys(loc for u in group for loc in u["source_locs"])),
                        "equations": list(dict.fromkeys(eq for u in group for eq in u["equations"])),
                        "figures": list(dict.fromkeys(fg for u in group for fg in u["figures"])),
                        "tables": list(dict.fromkeys(tb for u in group for tb in u["tables"])),
                        "evidence_quotes": [q for u in group for q in u["evidence_quotes"]],
                    }
                )
                if len(group) > 1:
                    notes.append({"merged_eku_ids": [u["eku_id"] for u in group], "reason": f"Shared topic {topic}"})
            return json.dumps({"units": merged_units, "merge_notes": notes})

        if stage == "plan":
            ukus = payload["uku_catalog"]
            mid = max(1, len(ukus) // 2)
            bg_ukus = [u for u in ukus if u["topic"] != "Sparse Flash Kernel"]
            sfk_ukus = [u for u in ukus if u["topic"] == "Sparse Flash Kernel"]
            if not bg_ukus:
                bg_ukus = ukus[:mid]
                sfk_ukus = ukus[mid:] or ukus[:1]
            return json.dumps(
                {
                    "learning_goal": "Understand Sparse Flash Kernel Networks end-to-end.",
                    "target_audience": "ML practitioners",
                    "prerequisites": ["Self-attention basics"],
                    "glossary": [
                        {"term": "SFK", "definition_hint": "Block-sparse attention kernel", "introduced_in_unit": "LU-02"}
                    ],
                    "units": [
                        {
                            "unit_id": "LU-01",
                            "title": "Dense Attention Bottleneck & Notation",
                            "objective": "Understand Q, K, V notation and quadratic bottleneck.",
                            "depth": "overview",
                            "primary_uku_ids": [u["uku_id"] for u in bg_ukus],
                            "reference_uku_ids": [],
                            "equation_ids": [],
                            "figure_ids": [],
                            "table_ids": [],
                            "pedagogical_notes": "Introduce matrices before sparse routing.",
                            "source_order_rationale": "Prerequisites first.",
                        },
                        {
                            "unit_id": "LU-02",
                            "title": "Sparse Flash Kernel Architecture & Results",
                            "objective": "Master SFK formulation, complexity, and LongBench gains.",
                            "depth": "deep_dive",
                            "primary_uku_ids": [u["uku_id"] for u in sfk_ukus],
                            "reference_uku_ids": [bg_ukus[0]["uku_id"]],
                            "equation_ids": [e["eq_id"] for e in payload["equations_catalog"]],
                            "figure_ids": [f["fig_id"] for f in payload["figures_catalog"]],
                            "table_ids": [t["table_id"] for t in payload["tables_catalog"]],
                            "pedagogical_notes": "Combine formulation, diagram, and results.",
                            "source_order_rationale": "Synthesizes Intro, Method, and Experiments together.",
                        },
                    ],
                }
            )

        if stage == "write":
            if self.fail_write_once and label == "LU-02":
                self.fail_write_once = False
                return "Malformed output without ARXTRACT_META delimiter"

            unit = payload["current_unit"]
            ukus = payload["primary_knowledge_units"]
            locs = [loc for u in ukus for loc in u["source_locs"]]
            eqs = payload["planned_equations"]
            figs = payload["planned_figures"]
            tbls = payload["planned_tables"]

            lines = [f"## {unit['title']}", ""]
            lines.append(f"This unit explains {', '.join(u['title'] for u in ukus)} [{locs[0]}].")
            for eq in eqs:
                lines.append(f"Equation ({eq['number'] or eq['eq_id']}) is defined as:")
                lines.append(f"$${eq['latex']}$$")
            for fig in figs:
                if fig["image_urls"]:
                    lines.append(f"![{fig['label']}]({fig['image_urls'][0]})")
            for tbl in tbls:
                lines.append(f"### {tbl['label']}")
                lines.append(tbl["markdown_table"])
            lines.append("")
            lines.append("> **보충 해설:** 블록 단위 희소 라우팅을 통해 긴 시퀀스에서도 메모리 증가를 억제합니다.")
            meta = {
                "covered_uku_ids": unit["primary_uku_ids"],
                "cited_source_locs": locs,
                "used_equations": [e["eq_id"] for e in eqs],
                "used_figures": [f["fig_id"] for f in figs],
                "used_tables": [t["table_id"] for t in tbls],
                "context_summary": f"Covered {unit['title']}.",
                "defined_terms": {"SFK": "Block-sparse attention kernel"} if unit["unit_id"] == "LU-02" else {"Q/K/V": "Query, Key, Value matrices"},
            }
            lines.append("")
            lines.append("<!-- ARXTRACT_META")
            lines.append(json.dumps(meta, ensure_ascii=False))
            lines.append("-->")
            return "\n".join(lines)

        if stage == "review":
            if label.startswith("revise-"):
                unit = payload["current_unit"]
                ukus = payload["primary_knowledge_units"]
                locs = [loc for u in ukus for loc in u["source_locs"]]
                eqs = payload["planned_equations"]
                figs = payload["planned_figures"]
                tbls = payload["planned_tables"]
                lines = [
                    f"## {unit['title']}",
                    "",
                    f"Revised explanation [{locs[0]}].",
                    *(f"$${e['latex']}$$ ({e['number'] or e['eq_id']})" for e in eqs),
                    *(f"![{f['label']}]({f['image_urls'][0]})" for f in figs if f["image_urls"]),
                    *(t["markdown_table"] for t in tbls),
                    "",
                    "> **보충 해설:** 수정된 상세 설명입니다.",
                    "",
                    "<!-- ARXTRACT_META",
                    json.dumps(
                        {
                            "covered_uku_ids": unit["primary_uku_ids"],
                            "cited_source_locs": locs,
                            "used_equations": [e["eq_id"] for e in eqs],
                            "used_figures": [f["fig_id"] for f in figs],
                            "used_tables": [t["table_id"] for t in tbls],
                            "context_summary": f"Revised {unit['title']}.",
                            "defined_terms": {"SFK": "Block-sparse attention kernel"},
                        }
                    ),
                    "-->",
                ]
                return "\n".join(lines)

            if label.startswith("global-coherence"):
                return json.dumps(
                    {
                        "issues": [],
                        "assessments": [
                            {"dimension": "completeness", "verdict": "pass", "summary": "Complete."},
                            {"dimension": "faithfulness", "verdict": "pass", "summary": "Faithful."},
                            {"dimension": "redundancy", "verdict": "pass", "summary": "Minimal redundancy."},
                            {"dimension": "coherence", "verdict": "pass", "summary": "Logical progression."},
                        ],
                    }
                )

            if self.persistent_error_on_lu02 and label in {"unit-LU-02", "recheck-LU-02"}:
                return json.dumps(
                    {
                        "issues": [
                            {
                                "dimension": "faithfulness",
                                "severity": "error",
                                "description": "Mock unresolved discrepancy on LU-02.",
                                "evidence_locs": ["S4.p1"],
                            }
                        ]
                    }
                )
            return json.dumps({"issues": []})

        raise AssertionError(f"Unexpected mock stage={stage!r}, label={label!r}")


class TestPipeline(unittest.TestCase):
    def test_full_pipeline_e2e_mock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(data_dir=Path(tmp), output_language="ko")
            mock = MockLLMClient()
            pipeline = ArXtractPipeline(cfg, llm_client=mock)
            manifest = pipeline.run("https://arxiv.org/abs/2401.00001", html_file=FIXTURE_PATH)

            for stage in ("parse", "extract", "integrate", "plan", "write", "review"):
                self.assertEqual(manifest.stages[stage].status, "completed")

            store = PaperStore(Path(tmp), "2401.00001")
            extracted = store.load_extracted()
            unified = store.load_unified()
            plan = store.load_plan()
            report = store.load_review_report()
            final_md = store.load_final_markdown()

            all_ekus = {u.eku_id for u in extracted.units}
            merged_ekus = {eid for u in unified.units for eid in u.source_eku_ids}
            self.assertEqual(all_ekus, merged_ekus)

            primary_ukus = [uid for unit in plan.units for uid in unit.primary_uku_ids]
            self.assertEqual(len(primary_ukus), len(set(primary_ukus)))
            self.assertEqual(set(primary_ukus), {u.uku_id for u in unified.units})

            self.assertIn("# Sparse Flash Kernel Networks", final_md)
            self.assertIn("\\mathrm{SFK}", final_md)
            self.assertIn("> **보충 해설:**", final_md)
            self.assertEqual(report.status, "passed")
            self.assertEqual(report.revision_count, 0)

    def test_mid_stage_rerun_and_resume_after_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(data_dir=Path(tmp), llm_max_retries=0)
            mock = MockLLMClient(fail_write_once=True)
            pipeline = ArXtractPipeline(cfg, llm_client=mock)

            with self.assertRaises(StageExecutionError) as ctx:
                pipeline.run("2401.00001", html_file=FIXTURE_PATH)
            self.assertEqual(ctx.exception.stage, "write")

            store = PaperStore(Path(tmp), "2401.00001")
            failed_manifest = store.load_manifest()
            self.assertEqual(failed_manifest.stages["plan"].status, "completed")
            self.assertEqual(failed_manifest.stages["write"].status, "failed")

            # Resume without --force: parse..plan must be reused with zero LLM calls!
            mock.calls.clear()
            resumed = pipeline.run("2401.00001", html_file=FIXTURE_PATH)
            called_stages = {st for st, _ in mock.calls}
            self.assertEqual(called_stages, {"write", "review"})
            self.assertEqual(resumed.stages["review"].status, "completed")

            # Re-run from plan with force=True: extract & integrate must NOT re-run.
            mock.calls.clear()
            rerun = pipeline.run("2401.00001", from_stage="plan", force=True, html_file=FIXTURE_PATH)
            called_stages_2 = {st for st, _ in mock.calls}
            self.assertEqual(called_stages_2, {"plan", "write", "review"})
            self.assertEqual(rerun.stages["review"].status, "completed")

    def test_stage_failure_records_error_and_stops(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(data_dir=Path(tmp))
            mock = MockLLMClient(bad_extract_loc=True)
            pipeline = ArXtractPipeline(cfg, llm_client=mock)

            with self.assertRaises(StageExecutionError) as ctx:
                pipeline.run("2401.00001", html_file=FIXTURE_PATH)
            self.assertEqual(ctx.exception.stage, "extract")

            store = PaperStore(Path(tmp), "2401.00001")
            manifest = store.load_manifest()
            self.assertEqual(manifest.stages["parse"].status, "completed")
            self.assertEqual(manifest.stages["extract"].status, "failed")
            self.assertIsNotNone(manifest.stages["extract"].error)
            self.assertEqual(manifest.stages["extract"].error.error_type, "LLMValidationError")
            self.assertEqual(manifest.stages["integrate"].status, "pending")
            self.assertFalse(store.unified_path.exists())

    def test_review_revision_capped_at_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(data_dir=Path(tmp))
            mock = MockLLMClient(persistent_error_on_lu02=True)
            pipeline = ArXtractPipeline(cfg, llm_client=mock)
            pipeline.run("2401.00001", html_file=FIXTURE_PATH)

            store = PaperStore(Path(tmp), "2401.00001")
            report = store.load_review_report()
            self.assertEqual(report.revision_count, 1)
            self.assertEqual(report.revised_unit_ids, ["LU-02"])
            self.assertEqual(report.status, "issues_remaining")
            self.assertEqual(report.remaining_error_count, 1)

            revise_calls = [lbl for st, lbl in mock.calls if st == "review" and lbl.startswith("revise-")]
            self.assertEqual(revise_calls, ["revise-LU-02"])

            drafts = {d.unit_id: d for d in store.load_draft_units()}
            self.assertEqual(drafts["LU-01"].revision_number, 0)
            self.assertEqual(drafts["LU-02"].revision_number, 1)

    def test_extract_inline_citations_ignores_non_loc_brackets(self) -> None:
        from arxtract.stages.review import _extract_inline_citations

        sample = (
            "Using [Self-Attention] and [Softmax] with [SGD] [S3.SS2.SSS1.p1, S3.E1] "
            "and figure [Sx1.F3] plus [S3.SS2.SSS1.p1](https://example.com)."
        )
        self.assertEqual(
            _extract_inline_citations(sample),
            ["S3.SS2.SSS1.p1", "S3.E1", "Sx1.F3"],
        )

    def test_review_unit_receives_media_and_reference_context_and_rechecks_global(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(data_dir=Path(tmp), output_language="ko")
            mock = MockLLMClient(persistent_error_on_lu02=True)
            pipeline = ArXtractPipeline(cfg, llm_client=mock)
            pipeline.run("2401.00001", html_file=FIXTURE_PATH)

            unit_reqs = [
                (lbl, msgs, pl)
                for st, lbl, msgs, pl in mock.recorded_requests
                if st == "review" and lbl == "unit-LU-02"
            ]
            self.assertEqual(len(unit_reqs), 1)
            _, msgs, payload = unit_reqs[0]
            self.assertIn("planned_tables", payload)
            self.assertIn("planned_equations", payload)
            self.assertIn("planned_figures", payload)
            self.assertIn("reference_ukus", payload)
            self.assertTrue(len(payload["planned_tables"]) >= 1)
            self.assertTrue(len(payload["planned_equations"]) >= 1)
            self.assertTrue(len(payload["planned_figures"]) >= 1)
            self.assertTrue(len(payload["reference_ukus"]) >= 1)
            self.assertIn("보충 해설:", msgs[0]["content"])

            review_labels = [lbl for st, lbl in mock.calls if st == "review"]
            self.assertIn("global-coherence", review_labels)
            self.assertIn("global-coherence-recheck", review_labels)

    def test_build_final_assessments_prevents_verdict_summary_contradiction(self) -> None:
        base = [
            DimensionAssessment(dimension="completeness", verdict="pass", summary="완벽함"),
            DimensionAssessment(dimension="faithfulness", verdict="pass", summary="기술적 오류나 왜곡이 발견되지 않았습니다."),
            DimensionAssessment(dimension="redundancy", verdict="warning", summary="약간의 중복 있음"),
            DimensionAssessment(dimension="coherence", verdict="pass", summary="일관적임"),
        ]
        issues = [
            ReviewIssue(
                issue_id="UNIT-LU-03-01",
                dimension="faithfulness",
                severity="error",
                unit_id="LU-03",
                description="Mock error",
                source="llm",
            )
        ]
        final = {a.dimension: a for a in _build_final_assessments(base, issues, output_language="ko")}
        self.assertEqual(final["faithfulness"].verdict, "fail")
        self.assertNotIn("발견되지 않았습니다", final["faithfulness"].summary)
        self.assertIn("LU-03", final["faithfulness"].summary)
        # Redundancy shifted from warning -> pass, so stale warning summary must not be reused.
        self.assertEqual(final["redundancy"].verdict, "pass")
        self.assertNotEqual(final["redundancy"].summary, "약간의 중복 있음")
        # Matching verdict keeps base summary.
        self.assertEqual(final["completeness"].summary, "완벽함")

    def test_equation_present_latex_normalization(self) -> None:
        eq_sin = r"PE_{(pos,2i)}=sin(pos/10000^{2i/d_{\text{model}}})"
        eq_cos = r"PE_{(pos,2i+1)}=cos(pos/10000^{2i/d_{\text{model}}})"
        md_sin = r"$$PE_{(pos,2i)} = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$"
        md_cos = r"$$PE_{(pos,2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$"

        self.assertTrue(_equation_present("S3.Ex4", None, eq_sin, md_sin))
        self.assertTrue(_equation_present("S3.Ex5", None, eq_cos, md_cos))
        # sin formula alone must NOT satisfy cos formula.
        self.assertFalse(_equation_present("S3.Ex5", None, eq_cos, md_sin, used_equations=["S3.Ex5"]))
        # \top vs ^T normalization.
        self.assertTrue(
            _equation_present(
                "S3.E1",
                None,
                r"\mathrm{Attention}(Q,K,V)=\mathrm{softmax}(\frac{QK^{T}}{\sqrt{d_{k}}})V",
                r"$$\text{Attention}(Q, K, V) = \operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$",
            )
        )
        # Genuinely absent equation stays false.
        self.assertFalse(_equation_present("S5.E3", None, r"lrate=d_{\text{model}}^{-0.5}", "No math here."))

    def test_extract_retry_and_intermediate_cache_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Self-healing retry succeeds on malformed 1st attempt.
            cfg_retry = AppConfig(data_dir=Path(tmp) / "retry", llm_max_retries=2)
            mock_retry = MockLLMClient(malformed_extract_once_label="S1#1")
            p_retry = ArXtractPipeline(cfg_retry, llm_client=mock_retry)
            manifest = p_retry.run("2401.00001", html_file=FIXTURE_PATH, to_stage="extract")
            self.assertEqual(manifest.stages["extract"].status, "completed")
            self.assertIn(("extract", "S1#1:retry1"), mock_retry.calls)

            # 2) Failed extract preserves completed chunk caches across resume; --force clears cache.
            cfg_cache = AppConfig(data_dir=Path(tmp) / "cache", llm_max_retries=0)
            mock_cache = MockLLMClient(fail_extract_label="S2#1")
            p_cache = ArXtractPipeline(cfg_cache, llm_client=mock_cache)
            with self.assertRaises(StageExecutionError):
                p_cache.run("2401.00001", html_file=FIXTURE_PATH, to_stage="extract")

            # Resume: abstract#1 and S1#1 hit cache and are not called again.
            mock_cache.calls.clear()
            p_cache.run("2401.00001", html_file=FIXTURE_PATH, to_stage="extract")
            resumed_extract_labels = [lbl for st, lbl in mock_cache.calls if st == "extract"]
            self.assertNotIn("abstract#1", resumed_extract_labels)
            self.assertNotIn("S1#1", resumed_extract_labels)
            self.assertIn("S2#1", resumed_extract_labels)

            store = PaperStore(cfg_cache.data_dir, "2401.00001")
            eku_ids = [u.eku_id for u in store.load_extracted().units]
            self.assertEqual(eku_ids, [f"EKU-{i:04d}" for i in range(1, len(eku_ids) + 1)])

            # Integrate intermediate cache: fail on global-consolidate, resume reuses batch-1 cache.
            mock_cache.fail_integrate_label = "global-consolidate"
            with self.assertRaises(StageExecutionError):
                p_cache.run("2401.00001", html_file=FIXTURE_PATH, to_stage="integrate")

            mock_cache.calls.clear()
            p_cache.run("2401.00001", html_file=FIXTURE_PATH, to_stage="integrate")
            resumed_int_labels = [lbl for st, lbl in mock_cache.calls if st == "integrate"]
            self.assertEqual(resumed_int_labels, ["global-consolidate"])

            # --force clears stage cache and invokes all extract chunks again.
            mock_cache.calls.clear()
            p_cache.run("2401.00001", html_file=FIXTURE_PATH, from_stage="extract", to_stage="extract", force=True)
            forced_extract_labels = [lbl for st, lbl in mock_cache.calls if st == "extract"]
            self.assertIn("abstract#1", forced_extract_labels)
            self.assertIn("S1#1", forced_extract_labels)

    def test_pipeline_fork_version_preserves_v1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(data_dir=Path(tmp))
            mock = MockLLMClient()
            pipeline = ArXtractPipeline(cfg, llm_client=mock)

            m_v1 = pipeline.run("2401.00001", html_file=FIXTURE_PATH, label="baseline")
            self.assertEqual(m_v1.version_id, "v1")
            v1_store = PaperStore(Path(tmp), "2401.00001", version_id="v1")
            v1_report_before = v1_store.load_review_report().model_dump(mode="json")

            mock.calls.clear()
            mock.persistent_error_on_lu02 = True
            m_v2 = pipeline.run(
                "2401.00001",
                fork_from="v1",
                label="strict-recheck",
                from_stage="review",
                force=True,
                html_file=FIXTURE_PATH,
            )
            self.assertEqual(m_v2.version_id, "v2")
            self.assertEqual(m_v2.forked_from, "v1")
            self.assertEqual(m_v2.label, "strict-recheck")
            self.assertEqual({st for st, _ in mock.calls}, {"review"})

            v2_store = PaperStore(Path(tmp), "2401.00001", version_id="v2")
            self.assertEqual(v1_store.load_review_report().model_dump(mode="json"), v1_report_before)
            self.assertEqual(v2_store.load_review_report().status, "issues_remaining")
            self.assertEqual(PaperStore.list_versions(Path(tmp), "2401.00001"), ["v1", "v2"])

    def test_extract_inline_citations_catches_internal_uku_eku_ids(self) -> None:
        sample = "Claim [UKU-0003] and [EKU-0001, S1.p1]."
        self.assertEqual(
            _extract_inline_citations(sample),
            ["UKU-0003", "EKU-0001", "S1.p1"],
        )

    def test_parse_unit_llm_issues_filters_unconfirmed_and_self_negated(self) -> None:
        raw = json.dumps(
            {
                "issues": [
                    {
                        "claim_in_draft": "O(1)",
                        "source_fact": "O(1)",
                        "analysis": "일치함",
                        "confirmed": False,
                        "dimension": "faithfulness",
                        "severity": "error",
                        "description": "원래 오탐 후보",
                        "evidence_locs": ["S4.T1"],
                    },
                    {
                        "claim_in_draft": "n < d",
                        "source_fact": "n < d",
                        "analysis": "동일함",
                        "confirmed": True,
                        "dimension": "faithfulness",
                        "severity": "error",
                        "description": "설명 확인 결과 일치합니다. 오류 없음.",
                        "evidence_locs": ["S4.p4"],
                    },
                    {
                        "claim_in_draft": "99.9",
                        "source_fact": "93.3",
                        "analysis": "수치 불일치",
                        "confirmed": True,
                        "dimension": "faithfulness",
                        "severity": "error",
                        "description": "표 4의 F1 수치가 원문(93.3)과 다릅니다.",
                        "evidence_locs": ["S6.T4"],
                    },
                ]
            }
        )
        issues = _parse_unit_llm_issues(raw, unit_id="LU-04", prefix="RECHECK")
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].issue_id, "RECHECK-LU-04-01")
        self.assertIn("93.3", issues[0].description)

    def test_parse_draft_output_includes_json_error_window(self) -> None:
        from arxtract.llm import LLMProtocolError
        from arxtract.stages.write import parse_draft_output

        bad_draft = (
            "## Unit\n\nBody.\n\n<!-- ARXTRACT_META\n"
            '{"covered_uku_ids": ["UKU-0001"], "context_summary": "broken "quote" here"}\n'
            "-->"
        )
        with self.assertRaises(LLMProtocolError) as ctx:
            parse_draft_output(
                bad_draft,
                unit_id="LU-07",
                required_primary_ukus={"UKU-0001"},
                all_valid_ukus={"UKU-0001"},
                valid_locs={"S1.p1"},
                valid_eqs=set(),
                valid_figs=set(),
                valid_tbls=set(),
            )
        self.assertIn("Near error:", str(ctx.exception))
        self.assertIn('broken "quote" here', str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
