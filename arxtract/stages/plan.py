"""Stage 3: Learning-optimized Content Planning."""

from __future__ import annotations

from collections import Counter

from pydantic import ValidationError

from arxtract.config import AppConfig
from arxtract.llm import LLMClient, LLMValidationError, complete_with_retry, parse_json_response
from arxtract.prompts import PLAN_JSON_SCHEMA, PROMPT_VERSIONS, build_plan_messages
from arxtract.schemas import ContentPlan, StructuredPaper, UnifiedKnowledge


def _target_unit_range(uku_count: int) -> str:
    if uku_count <= 6:
        return "2-3"
    if uku_count <= 18:
        return "3-5"
    if uku_count <= 35:
        return "5-7"
    return "6-8"


def run_plan(
    paper: StructuredPaper,
    unified: UnifiedKnowledge,
    llm: LLMClient,
    config: AppConfig,
) -> ContentPlan:
    """Execute Stage 3 (Content Planning) from UnifiedKnowledge."""
    uku_catalog = [
        {
            "uku_id": u.uku_id,
            "category": u.category,
            "topic": u.topic,
            "title": u.title,
            "summary": u.summary[:120],
            "equations": u.equations,
            "figures": u.figures,
            "tables": u.tables,
        }
        for u in unified.units
    ]
    relations_catalog = [
        f"{r.from_id} -[{r.relation}]-> {r.to_id}: {r.description[:60]}"
        for r in unified.relations
    ]
    equations_catalog = [
        {
            "eq_id": eq.eq_id,
            "number": eq.number,
            "latex": eq.latex[:160],
            "section_id": eq.section_id,
        }
        for eq in paper.equations
    ]
    figures_catalog = [
        {
            "fig_id": fig.fig_id,
            "label": fig.label,
            "caption": fig.caption[:200],
            "has_images": bool(fig.image_urls),
            "section_id": fig.section_id,
        }
        for fig in paper.figures
    ]
    tables_catalog = [
        {
            "table_id": tbl.table_id,
            "label": tbl.label,
            "caption": tbl.caption[:200],
            "row_count": len(tbl.rows),
            "section_id": tbl.section_id,
        }
        for tbl in paper.tables
    ]

    messages = build_plan_messages(
        paper_title=paper.title,
        all_uku_ids=[u.uku_id for u in unified.units],
        target_unit_range=_target_unit_range(len(unified.units)),
        uku_catalog=uku_catalog,
        relations=relations_catalog,
        equations_catalog=equations_catalog,
        figures_catalog=figures_catalog,
        tables_catalog=tables_catalog,
        output_language=config.output_language,
    )
    expected_ukus = {u.uku_id for u in unified.units}
    valid_eqs = set(paper.equation_by_id())
    valid_figs = set(paper.figure_by_id())
    valid_tbls = set(paper.table_by_id())

    def _validate_plan_response(raw_content: str) -> ContentPlan:
        parsed = parse_json_response(raw_content)
        candidate = dict(parsed)
        candidate["paper_id"] = paper.paper_id

        try:
            plan = ContentPlan.model_validate(candidate)
        except ValidationError as exc:
            raise LLMValidationError(f"Stage 3 ContentPlan schema validation failed: {exc}") from exc

        unit_ids = [u.unit_id for u in plan.units]
        if len(set(unit_ids)) != len(unit_ids):
            raise LLMValidationError(f"Stage 3 ContentPlan contains duplicate unit_id values: {unit_ids}")

        primary_counts: Counter[str] = Counter()
        for unit in plan.units:
            unknown_primary = [uid for uid in unit.primary_uku_ids if uid not in expected_ukus]
            if unknown_primary:
                raise LLMValidationError(
                    f"Stage 3 unit {unit.unit_id} assigned unknown primary_uku_ids: {unknown_primary}"
                )
            unknown_refs = [uid for uid in unit.reference_uku_ids if uid not in expected_ukus]
            if unknown_refs:
                raise LLMValidationError(
                    f"Stage 3 unit {unit.unit_id} assigned unknown reference_uku_ids: {unknown_refs}"
                )
            bad_eqs = [eid for eid in unit.equation_ids if eid not in valid_eqs]
            if bad_eqs:
                raise LLMValidationError(f"Stage 3 unit {unit.unit_id} referenced unknown equations: {bad_eqs}")
            bad_figs = [fid for fid in unit.figure_ids if fid not in valid_figs]
            if bad_figs:
                raise LLMValidationError(f"Stage 3 unit {unit.unit_id} referenced unknown figures: {bad_figs}")
            bad_tbls = [tid for tid in unit.table_ids if tid not in valid_tbls]
            if bad_tbls:
                raise LLMValidationError(f"Stage 3 unit {unit.unit_id} referenced unknown tables: {bad_tbls}")
            primary_counts.update(unit.primary_uku_ids)

        duplicates = sorted(uid for uid, count in primary_counts.items() if count > 1)
        if duplicates:
            raise LLMValidationError(
                f"Stage 3 placed the same UKUs as primary in multiple units: {duplicates}"
            )

        missing = sorted(expected_ukus - set(primary_counts))
        if missing:
            raise LLMValidationError(
                f"Stage 3 omitted UKUs from primary_uku_ids: {missing}"
            )

        unit_id_set = set(unit_ids)
        bad_glossary_units = [g.introduced_in_unit for g in plan.glossary if g.introduced_in_unit not in unit_id_set]
        if bad_glossary_units:
            raise LLMValidationError(
                f"Stage 3 glossary references unknown unit_ids: {bad_glossary_units}"
            )
        return plan

    _, plan = complete_with_retry(
        llm,
        messages,
        lambda resp: _validate_plan_response(resp.content),
        config=config,
        json_mode=True,
        json_schema=PLAN_JSON_SCHEMA,
        schema_name="content_plan",
        stage="plan",
        label="content-plan",
        prompt_version=PROMPT_VERSIONS["plan"],
        allow_cjk_source=paper.title,
    )
    return plan
