"""Stage 4: Sequential unit-by-unit Content Writing with compressed WritingContext."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError

from arxtract.config import AppConfig
from arxtract.llm import LLMClient, LLMProtocolError, LLMValidationError, complete_with_retry
from arxtract.prompts import PROMPT_VERSIONS, build_write_messages
from arxtract.schemas import (
    ContentPlan,
    DraftMeta,
    DraftUnit,
    PlannedUnit,
    StructuredPaper,
    UnifiedKnowledge,
    UnifiedKnowledgeUnit,
    WritingContext,
)
from arxtract.storage import PaperStore

_META_BLOCK_RE = re.compile(
    r"<!--\s*ARXTRACT_META\s*\n?(.*?)\n?\s*-->\s*$",
    re.DOTALL,
)


def parse_draft_output(
    raw_text: str,
    *,
    unit_id: str,
    required_primary_ukus: set[str],
    all_valid_ukus: set[str],
    valid_locs: set[str],
    valid_eqs: set[str],
    valid_figs: set[str],
    valid_tbls: set[str],
) -> tuple[str, DraftMeta]:
    """Extract Markdown body and strictly validate trailing ARXTRACT_META JSON."""
    match = _META_BLOCK_RE.search(raw_text)
    if match is None:
        snippet = raw_text[-240:].replace("\n", "\\n")
        raise LLMProtocolError(
            f"Draft output for unit {unit_id} missing trailing <!-- ARXTRACT_META ... --> block. Tail: {snippet!r}"
        )

    markdown = raw_text[: match.start()].strip()
    if not markdown:
        raise LLMValidationError(f"Draft output for unit {unit_id} produced empty Markdown body")

    meta_raw = match.group(1).strip()
    meta_dict: Any = None
    try:
        meta_dict = json.loads(meta_raw)
    except json.JSONDecodeError as exc:
        meta_trimmed = meta_raw.rstrip()
        recovered = False
        if exc.pos >= len(meta_trimmed) and meta_trimmed.endswith("}"):
            try:
                candidate = json.loads(meta_trimmed + "}")
            except json.JSONDecodeError:
                candidate = None
            if isinstance(candidate, dict):
                meta_dict = candidate
                recovered = True
        if not recovered:
            start = max(0, exc.pos - 80)
            end = min(len(meta_raw), exc.pos + 80)
            snippet = meta_raw[start:end].replace("\n", "\\n")
            eof_hint = (
                " Ensure all opening '{' and '[' brackets are closed (e.g., '}}' after defined_terms) before '-->'."
                if exc.pos >= len(meta_trimmed)
                else ""
            )
            raise LLMProtocolError(
                f"Draft output for unit {unit_id} has invalid JSON in ARXTRACT_META: {exc}. "
                f"Near error: {snippet!r}. Escape internal double quotes (\\\") and avoid raw backslashes inside JSON strings.{eof_hint}"
            ) from exc

    if not isinstance(meta_dict, dict):
        raise LLMProtocolError(f"Draft ARXTRACT_META for unit {unit_id} must be a JSON object")

    try:
        meta = DraftMeta.model_validate(meta_dict)
    except ValidationError as exc:
        raise LLMValidationError(
            f"Draft ARXTRACT_META validation failed for unit {unit_id}: {exc}"
        ) from exc

    unknown_ukus = [uid for uid in meta.covered_uku_ids if uid not in all_valid_ukus]
    if unknown_ukus:
        raise LLMValidationError(
            f"Draft unit {unit_id} reported unknown covered_uku_ids: {unknown_ukus}"
        )
    missing_primary = sorted(required_primary_ukus - set(meta.covered_uku_ids))
    if missing_primary:
        raise LLMValidationError(
            f"Draft unit {unit_id} failed to cover assigned primary_uku_ids: {missing_primary}"
        )

    bad_locs = [loc for loc in meta.cited_source_locs if loc not in valid_locs]
    if bad_locs:
        raise LLMValidationError(
            f"Draft unit {unit_id} cited unknown source_locs in metadata: {bad_locs}"
        )
    bad_eqs = [eid for eid in meta.used_equations if eid not in valid_eqs]
    if bad_eqs:
        raise LLMValidationError(
            f"Draft unit {unit_id} cited unknown equations in metadata: {bad_eqs}"
        )
    bad_figs = [fid for fid in meta.used_figures if fid not in valid_figs]
    if bad_figs:
        raise LLMValidationError(
            f"Draft unit {unit_id} cited unknown figures in metadata: {bad_figs}"
        )
    bad_tbls = [tid for tid in meta.used_tables if tid not in valid_tbls]
    if bad_tbls:
        raise LLMValidationError(
            f"Draft unit {unit_id} cited unknown tables in metadata: {bad_tbls}"
        )

    return markdown, meta


def gather_unit_materials(
    paper: StructuredPaper,
    unified: UnifiedKnowledge,
    unit: PlannedUnit,
    *,
    max_supporting_chars: int = 8500,
) -> dict[str, Any]:
    """Assemble exact UKUs, supporting source paragraphs, and media for a single unit."""
    uku_map: dict[str, UnifiedKnowledgeUnit] = {u.uku_id: u for u in unified.units}
    para_map = paper.paragraph_by_loc()
    eq_map = paper.equation_by_id()
    fig_map = paper.figure_by_id()
    tbl_map = paper.table_by_id()

    primary_ukus = [uku_map[uid].model_dump(mode="json") for uid in unit.primary_uku_ids]
    reference_ukus = [
        {
            "uku_id": uku_map[uid].uku_id,
            "title": uku_map[uid].title,
            "summary": uku_map[uid].summary,
        }
        for uid in unit.reference_uku_ids
    ]

    ordered_locs: list[str] = []
    seen_locs: set[str] = set()
    for uid in unit.primary_uku_ids:
        for loc in uku_map[uid].source_locs:
            if loc not in seen_locs:
                seen_locs.add(loc)
                ordered_locs.append(loc)
    for eq_id in unit.equation_ids:
        ctx_loc = eq_map[eq_id].context_loc_id
        if ctx_loc and ctx_loc not in seen_locs:
            seen_locs.add(ctx_loc)
            ordered_locs.append(ctx_loc)

    supporting_paragraphs: list[dict[str, str]] = []
    total_chars = 0
    for loc in ordered_locs:
        para = para_map.get(loc)
        if para is None:
            continue
        if supporting_paragraphs and total_chars + len(para.text) > max_supporting_chars:
            break
        supporting_paragraphs.append(
            {"loc_id": para.loc_id, "section_id": para.section_id, "text": para.text}
        )
        total_chars += len(para.text)

    equations = [
        {
            "eq_id": eq_map[eid].eq_id,
            "number": eq_map[eid].number,
            "latex": eq_map[eid].latex,
            "context_loc_id": eq_map[eid].context_loc_id,
        }
        for eid in unit.equation_ids
    ]
    figures = [
        {
            "fig_id": fig_map[fid].fig_id,
            "label": fig_map[fid].label,
            "caption": fig_map[fid].caption,
            "image_urls": fig_map[fid].image_urls,
        }
        for fid in unit.figure_ids
    ]
    tables = [
        {
            "table_id": tbl_map[tid].table_id,
            "label": tbl_map[tid].label,
            "caption": tbl_map[tid].caption,
            "markdown_table": tbl_map[tid].markdown_table,
        }
        for tid in unit.table_ids
    ]
    return {
        "primary_ukus": primary_ukus,
        "reference_ukus": reference_ukus,
        "supporting_paragraphs": supporting_paragraphs,
        "equations": equations,
        "figures": figures,
        "tables": tables,
    }


def assemble_final_markdown(
    paper: StructuredPaper,
    plan: ContentPlan,
    drafts: list[DraftUnit],
    output_language: str,
) -> str:
    """Deterministically compile all DraftUnits into mobile-friendly final Markdown."""
    is_ko = output_language == "ko"
    authors_str = ", ".join(paper.authors) if paper.authors else "Unknown"

    lines: list[str] = [
        f"# {paper.title}",
        "",
        f"- **arXiv ID:** `{paper.arxiv_id}`",
        f"- **Source HTML:** {paper.html_url}",
        f"- **Authors:** {authors_str}",
        "",
        "## 학습 목표 및 가이드" if is_ko else "## Learning Overview",
        "",
        f"- **{'학습 목표' if is_ko else 'Learning Goal'}:** {plan.learning_goal}",
        f"- **{'대상 독자' if is_ko else 'Target Audience'}:** {plan.target_audience}",
    ]
    if plan.prerequisites:
        prereq_joined = ", ".join(plan.prerequisites)
        lines.append(f"- **{'선행 지식' if is_ko else 'Prerequisites'}:** {prereq_joined}")

    lines.extend(["", "## 목차" if is_ko else "## Table of Contents", ""])
    for idx, unit in enumerate(plan.units, start=1):
        lines.append(f"{idx}. **{unit.title}** (`{unit.unit_id}`) — {unit.objective}")

    if plan.glossary:
        lines.extend(["", "## 핵심 용어" if is_ko else "## Key Glossary", ""])
        for entry in plan.glossary:
            lines.append(f"- **{entry.term}** (`{entry.introduced_in_unit}`): {entry.definition_hint}")

    for draft in drafts:
        lines.extend(["", "---", "", draft.markdown.strip()])

    lines.extend(
        [
            "",
            "---",
            "",
            "## 원문 섹션 인덱스" if is_ko else "## Source Section Index",
            "",
            f"{'본 학습 노트의 `[loc_id]` 표기는 원문 HTML의 문단/수식/표/그림 식별자를 가리킵니다.' if is_ko else 'Inline `[loc_id]` tags reference paragraph, equation, figure, or table IDs in the source arXiv HTML.'}",
            "",
        ]
    )
    if paper.abstract_paragraphs:
        lines.append("- `abstract`: Abstract")
    for sec in paper.sections:
        label = f"{sec.number} {sec.title}".strip() if sec.number else sec.title
        lines.append(f"- `{sec.section_id}`: {label}")

    return "\n".join(lines).rstrip() + "\n"


def run_write(
    paper: StructuredPaper,
    unified: UnifiedKnowledge,
    plan: ContentPlan,
    llm: LLMClient,
    store: PaperStore,
    config: AppConfig,
) -> tuple[list[DraftUnit], str]:
    """Execute Stage 4 (Content Writing) unit by unit and assemble final.md."""
    store.clear_drafts()

    all_valid_ukus = {u.uku_id for u in unified.units}
    valid_locs = paper.valid_loc_ids()
    valid_eqs = set(paper.equation_by_id())
    valid_figs = set(paper.figure_by_id())
    valid_tbls = set(paper.table_by_id())

    context = WritingContext(
        full_toc=[
            {"unit_id": u.unit_id, "title": u.title, "objective": u.objective}
            for u in plan.units
        ],
    )

    drafts: list[DraftUnit] = []
    for unit in plan.units:
        materials = gather_unit_materials(paper, unified, unit)
        messages = build_write_messages(
            paper_title=paper.title,
            planned_unit=unit.model_dump(mode="json"),
            primary_ukus=materials["primary_ukus"],
            reference_ukus=materials["reference_ukus"],
            supporting_paragraphs=materials["supporting_paragraphs"],
            equations=materials["equations"],
            figures=materials["figures"],
            tables=materials["tables"],
            writing_context=context.model_dump(mode="json"),
            output_language=config.output_language,
        )
        _, (markdown, meta) = complete_with_retry(
            llm,
            messages,
            lambda resp, u=unit: parse_draft_output(
                resp.content,
                unit_id=u.unit_id,
                required_primary_ukus=set(u.primary_uku_ids),
                all_valid_ukus=all_valid_ukus,
                valid_locs=valid_locs,
                valid_eqs=valid_eqs,
                valid_figs=valid_figs,
                valid_tbls=valid_tbls,
            ),
            config=config,
            json_mode=False,
            stage="write",
            label=unit.unit_id,
            prompt_version=PROMPT_VERSIONS["write"],
            allow_cjk_source=" ".join(
                [paper.title, *(p["text"] for p in materials["supporting_paragraphs"])]
            ),
        )

        draft = DraftUnit(
            paper_id=paper.paper_id,
            unit_id=unit.unit_id,
            title=unit.title,
            markdown=markdown,
            covered_uku_ids=meta.covered_uku_ids,
            cited_source_locs=meta.cited_source_locs,
            used_equations=meta.used_equations,
            used_figures=meta.used_figures,
            used_tables=meta.used_tables,
            context_summary=meta.context_summary,
            defined_terms=meta.defined_terms,
            revision_number=0,
        )
        store.save_draft_unit(draft)
        drafts.append(draft)

        context.covered_units.append(
            {"unit_id": draft.unit_id, "title": draft.title, "summary": draft.context_summary}
        )
        context.defined_terms.update(draft.defined_terms)

    final_md = assemble_final_markdown(paper, plan, drafts, config.output_language)
    store.save_final_markdown(final_md)
    return drafts, final_md
