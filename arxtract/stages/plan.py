"""Stage 3: Learning-optimized Content Planning."""

from __future__ import annotations

from collections import Counter
from typing import Any

from pydantic import ValidationError

from arxtract.config import AppConfig
from arxtract.llm import (
    LLMClient,
    LLMValidationError,
    complete_with_retry,
    parse_json_response,
    run_bounded,
)
from arxtract.prompts import (
    PLAN_DETAIL_JSON_SCHEMA,
    PLAN_JSON_SCHEMA,
    PLAN_OUTLINE_JSON_SCHEMA,
    PROMPT_VERSIONS,
    build_plan_detail_messages,
    build_plan_messages,
    build_plan_outline_messages,
)
from arxtract.schemas import ContentPlan, StructuredPaper, UnifiedKnowledge

_CATEGORY_RANK: dict[str, int] = {
    "problem_motivation": 0,
    "prior_limitation": 1,
    "background_definition": 2,
    "core_contribution": 3,
    "method_architecture": 4,
    "math_formulation": 5,
    "experiment_setup": 6,
    "experiment_result": 7,
    "limitation_assumption": 8,
}


def compute_prerequisite_order(unified: UnifiedKnowledge) -> list[str]:
    """Deterministically compute a cycle-safe topological ordering over `prerequisite_of` edges."""
    uku_by_id = {u.uku_id: u for u in unified.units}
    all_ids = [u.uku_id for u in unified.units]
    adj: dict[str, list[str]] = {uid: [] for uid in all_ids}
    in_deg: dict[str, int] = {uid: 0 for uid in all_ids}
    seen_edges: set[tuple[str, str]] = set()

    for rel in unified.relations:
        if (
            rel.relation == "prerequisite_of"
            and rel.from_id in uku_by_id
            and rel.to_id in uku_by_id
            and rel.from_id != rel.to_id
        ):
            edge = (rel.from_id, rel.to_id)
            if edge not in seen_edges:
                seen_edges.add(edge)
                adj[rel.from_id].append(rel.to_id)
                in_deg[rel.to_id] += 1

    def _sort_key(uid: str) -> tuple[int, str]:
        return (_CATEGORY_RANK.get(uku_by_id[uid].category, 99), uid)

    ordered: list[str] = []
    remaining = set(all_ids)
    ready = sorted([uid for uid in remaining if in_deg[uid] == 0], key=_sort_key)

    while remaining:
        if ready:
            nxt = ready.pop(0)
        else:
            # Cycle-safe deterministic tie-breaker: lowest remaining in-degree, then category rank.
            nxt = min(remaining, key=lambda uid: (in_deg[uid], *_sort_key(uid)))
        if nxt not in remaining:
            continue
        remaining.remove(nxt)
        ordered.append(nxt)
        for dst in adj[nxt]:
            if dst in remaining:
                in_deg[dst] -= 1
                if in_deg[dst] == 0 and dst not in ready:
                    ready.append(dst)
                    ready.sort(key=_sort_key)

    return ordered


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
    recommended_order = compute_prerequisite_order(unified)
    uku_by_id = {u.uku_id: u for u in unified.units}
    ordered_ukus = [uku_by_id[uid] for uid in recommended_order]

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
        for u in ordered_ukus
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

    expected_ukus = {u.uku_id for u in unified.units}
    valid_eqs = set(paper.equation_by_id())
    valid_figs = set(paper.figure_by_id())
    valid_tbls = set(paper.table_by_id())

    def _validate_final_plan(candidate: dict[str, Any]) -> ContentPlan:
        candidate = dict(candidate)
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

    if len(unified.units) < config.plan_split_threshold:
        messages = build_plan_messages(
            paper_title=paper.title,
            all_uku_ids=recommended_order,
            target_unit_range=_target_unit_range(len(unified.units)),
            uku_catalog=uku_catalog,
            relations=relations_catalog,
            equations_catalog=equations_catalog,
            figures_catalog=figures_catalog,
            tables_catalog=tables_catalog,
            recommended_order=recommended_order,
            output_language=config.output_language,
        )
        _, plan = complete_with_retry(
            llm,
            messages,
            lambda resp: _validate_final_plan(parse_json_response(resp.content)),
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

    # Stage 3A: Lightweight outline & strict UKU partition.
    def _validate_outline(raw_content: str) -> dict[str, Any]:
        parsed = parse_json_response(raw_content)
        for key in ("learning_goal", "target_audience"):
            val = parsed.get(key)
            if not isinstance(val, str) or not val.strip():
                raise LLMValidationError(f"Stage 3A outline missing non-empty {key!r}")
        prereqs = parsed.get("prerequisites", [])
        if not isinstance(prereqs, list) or not all(isinstance(x, str) for x in prereqs):
            raise LLMValidationError("Stage 3A outline 'prerequisites' must be a list of strings")
        raw_units = parsed.get("units")
        if not isinstance(raw_units, list) or not raw_units:
            raise LLMValidationError("Stage 3A outline missing non-empty 'units' list")

        unit_ids: list[str] = []
        primary_counts: Counter[str] = Counter()
        for item in raw_units:
            if not isinstance(item, dict):
                raise LLMValidationError("Stage 3A outline unit must be a JSON object")
            uid = item.get("unit_id")
            title = item.get("title")
            depth = item.get("depth")
            prim = item.get("primary_uku_ids")
            if (
                not isinstance(uid, str)
                or not uid.strip()
                or not isinstance(title, str)
                or not title.strip()
                or depth not in {"overview", "detailed", "deep_dive"}
                or not isinstance(prim, list)
                or not prim
                or not all(isinstance(x, str) and x.strip() for x in prim)
            ):
                raise LLMValidationError(f"Stage 3A invalid outline unit: {item!r}")
            unknown = [x for x in prim if x not in expected_ukus]
            if unknown:
                raise LLMValidationError(f"Stage 3A unit {uid} assigned unknown primary_uku_ids: {unknown}")
            unit_ids.append(uid.strip())
            primary_counts.update(prim)

        if len(set(unit_ids)) != len(unit_ids):
            raise LLMValidationError(f"Stage 3A outline has duplicate unit_id values: {unit_ids}")
        duplicates = sorted(uid for uid, cnt in primary_counts.items() if cnt > 1)
        if duplicates:
            raise LLMValidationError(f"Stage 3A outline duplicated primary_uku_ids: {duplicates}")
        missing = sorted(expected_ukus - set(primary_counts))
        if missing:
            raise LLMValidationError(f"Stage 3A outline omitted primary_uku_ids: {missing}")
        return parsed

    outline_messages = build_plan_outline_messages(
        paper_title=paper.title,
        all_uku_ids=recommended_order,
        target_unit_range=_target_unit_range(len(unified.units)),
        uku_catalog=uku_catalog,
        recommended_order=recommended_order,
        output_language=config.output_language,
    )
    _, outline = complete_with_retry(
        llm,
        outline_messages,
        lambda resp: _validate_outline(resp.content),
        config=config,
        json_mode=True,
        json_schema=PLAN_OUTLINE_JSON_SCHEMA,
        schema_name="content_plan_outline",
        stage="plan",
        label="plan-outline",
        prompt_version=PROMPT_VERSIONS["plan"],
        allow_cjk_source=paper.title,
    )

    skeleton_units = outline["units"]
    all_unit_ids = [u["unit_id"].strip() for u in skeleton_units]
    all_unit_id_set = set(all_unit_ids)
    chunk_size = 6 if len(skeleton_units) > 8 else len(skeleton_units)
    detail_chunks = [
        skeleton_units[i : i + chunk_size] for i in range(0, len(skeleton_units), chunk_size)
    ]

    def _run_detail_chunk(job: tuple[int, list[dict[str, Any]]]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
        c_idx, chunk_skeletons = job
        d_label = "plan-detail" if len(detail_chunks) == 1 else f"plan-detail-{c_idx + 1}"
        expected_chunk_uids = [u["unit_id"].strip() for u in chunk_skeletons]
        expected_chunk_uid_set = set(expected_chunk_uids)
        include_glossary = c_idx == 0

        def _validate_detail(raw_content: str) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
            parsed = parse_json_response(raw_content)
            glossary = parsed.get("glossary", [])
            if not isinstance(glossary, list):
                raise LLMValidationError(f"Stage 3B {d_label} 'glossary' must be a list")
            for g in glossary:
                if not isinstance(g, dict):
                    raise LLMValidationError(f"Stage 3B {d_label} glossary entry must be an object")
                if g.get("introduced_in_unit") not in all_unit_id_set:
                    raise LLMValidationError(
                        f"Stage 3B {d_label} glossary referenced unknown unit_id: {g.get('introduced_in_unit')!r}"
                    )
            raw_units = parsed.get("units")
            if not isinstance(raw_units, list) or not raw_units:
                raise LLMValidationError(f"Stage 3B {d_label} missing non-empty 'units' list")
            detail_map: dict[str, dict[str, Any]] = {}
            for item in raw_units:
                if not isinstance(item, dict):
                    raise LLMValidationError(f"Stage 3B {d_label} unit must be an object")
                uid = item.get("unit_id")
                if not isinstance(uid, str) or uid.strip() not in expected_chunk_uid_set:
                    raise LLMValidationError(f"Stage 3B {d_label} unexpected unit_id: {uid!r}")
                uid = uid.strip()
                if any(eid not in valid_eqs for eid in item.get("equation_ids", [])):
                    raise LLMValidationError(f"Stage 3B {d_label} unit {uid} unknown equation_ids")
                if any(fid not in valid_figs for fid in item.get("figure_ids", [])):
                    raise LLMValidationError(f"Stage 3B {d_label} unit {uid} unknown figure_ids")
                if any(tid not in valid_tbls for tid in item.get("table_ids", [])):
                    raise LLMValidationError(f"Stage 3B {d_label} unit {uid} unknown table_ids")
                if any(rid not in expected_ukus for rid in item.get("reference_uku_ids", [])):
                    raise LLMValidationError(f"Stage 3B {d_label} unit {uid} unknown reference_uku_ids")
                detail_map[uid] = item
            missing_uids = [uid for uid in expected_chunk_uids if uid not in detail_map]
            if missing_uids:
                raise LLMValidationError(f"Stage 3B {d_label} omitted units: {missing_uids}")
            return glossary if include_glossary else [], detail_map

        d_messages = build_plan_detail_messages(
            paper_title=paper.title,
            unit_skeletons=chunk_skeletons,
            all_unit_ids=all_unit_ids,
            uku_catalog=uku_catalog,
            relations=relations_catalog,
            equations_catalog=equations_catalog,
            figures_catalog=figures_catalog,
            tables_catalog=tables_catalog,
            include_glossary=include_glossary,
            output_language=config.output_language,
        )
        _, result = complete_with_retry(
            llm,
            d_messages,
            lambda resp: _validate_detail(resp.content),
            config=config,
            json_mode=True,
            json_schema=PLAN_DETAIL_JSON_SCHEMA,
            schema_name="content_plan_detail",
            stage="plan",
            label=d_label,
            prompt_version=PROMPT_VERSIONS["plan"],
            allow_cjk_source=paper.title,
        )
        return result

    detail_outputs = run_bounded(
        list(enumerate(detail_chunks)),
        _run_detail_chunk,
        max_workers=config.llm_concurrency,
    )
    merged_glossary: list[dict[str, Any]] = []
    merged_details: dict[str, dict[str, Any]] = {}
    for chunk_glossary, chunk_detail_map in detail_outputs:
        merged_glossary.extend(chunk_glossary)
        merged_details.update(chunk_detail_map)

    merged_units: list[dict[str, Any]] = []
    for skel in skeleton_units:
        uid = skel["unit_id"].strip()
        det = merged_details[uid]
        merged_units.append(
            {
                "unit_id": uid,
                "title": skel["title"],
                "depth": skel["depth"],
                "primary_uku_ids": skel["primary_uku_ids"],
                "objective": det["objective"],
                "reference_uku_ids": det.get("reference_uku_ids", []),
                "equation_ids": det.get("equation_ids", []),
                "figure_ids": det.get("figure_ids", []),
                "table_ids": det.get("table_ids", []),
                "pedagogical_notes": det["pedagogical_notes"],
                "source_order_rationale": det["source_order_rationale"],
            }
        )

    return _validate_final_plan(
        {
            "learning_goal": outline["learning_goal"],
            "target_audience": outline["target_audience"],
            "prerequisites": outline.get("prerequisites", []),
            "glossary": merged_glossary,
            "units": merged_units,
        }
    )
