"""Stage 1: Split-chunk Knowledge Extraction with strict source provenance."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import ValidationError

from arxtract.config import AppConfig
from arxtract.llm import LLMClient, LLMValidationError, parse_json_response
from arxtract.prompts import PROMPT_VERSIONS, build_extract_messages
from arxtract.schemas import (
    ExtractedKnowledge,
    ExtractedKnowledgeUnit,
    Paragraph,
    Section,
    StructuredPaper,
)


@dataclass(frozen=True)
class ExtractionChunk:
    """Bounded source text slice passed to Stage 1."""

    chunk_id: str
    section_id: str
    section_path: str
    body: str
    allowed_locs: list[str]
    allowed_equations: list[str]
    allowed_figures: list[str]
    allowed_tables: list[str]


def _format_media_block(
    paper: StructuredPaper,
    eq_ids: list[str],
    fig_ids: list[str],
    table_ids: list[str],
) -> str:
    eq_map = paper.equation_by_id()
    fig_map = paper.figure_by_id()
    tbl_map = paper.table_by_id()
    lines: list[str] = []
    for eq_id in eq_ids:
        eq = eq_map[eq_id]
        num = f" ({eq.number})" if eq.number else ""
        lines.append(f"[Equation {eq.eq_id}{num}] $${eq.latex}$$")
    for fig_id in fig_ids:
        fig = fig_map[fig_id]
        lines.append(f"[Figure {fig.fig_id} - {fig.label}] {fig.caption}")
    for table_id in table_ids:
        tbl = tbl_map[table_id]
        tbl_preview = tbl.markdown_table
        if len(tbl_preview) > 2500:
            tbl_preview = tbl_preview[:2500] + "\n... (table truncated in prompt)"
        lines.append(f"[Table {tbl.table_id} - {tbl.label}] {tbl.caption}\n{tbl_preview}")
    return "\n".join(lines)


def _split_section_paragraphs(
    paper: StructuredPaper,
    sec: Section,
    sec_eqs: list[str],
    sec_figs: list[str],
    sec_tables: list[str],
    chunk_max_chars: int,
) -> list[ExtractionChunk]:
    section_path = " > ".join(sec.path) if sec.path else sec.title
    if not sec.paragraphs:
        if not (sec_eqs or sec_figs or sec_tables):
            return []
        body = _format_media_block(paper, sec_eqs, sec_figs, sec_tables)
        return [
            ExtractionChunk(
                chunk_id=f"{sec.section_id}#1",
                section_id=sec.section_id,
                section_path=section_path,
                body=body,
                allowed_locs=[sec.section_id],
                allowed_equations=sec_eqs,
                allowed_figures=sec_figs,
                allowed_tables=sec_tables,
            )
        ]

    groups: list[list[Paragraph]] = []
    current: list[Paragraph] = []
    current_chars = 0
    for para in sec.paragraphs:
        rendered = f"[{para.loc_id}] ({para.block_type}) {para.text}"
        if current and current_chars + len(rendered) + 1 > chunk_max_chars:
            groups.append(current)
            current = [para]
            current_chars = len(rendered)
        else:
            current.append(para)
            current_chars += len(rendered) + 1
    if current:
        groups.append(current)

    chunks: list[ExtractionChunk] = []
    for idx, para_group in enumerate(groups, start=1):
        allowed_locs = [p.loc_id for p in para_group]
        if idx == 1:
            chunk_eqs = list(dict.fromkeys([*sec_eqs, *(eid for p in para_group for eid in p.equation_ids)]))
            chunk_figs = list(sec_figs)
            chunk_tables = list(sec_tables)
        else:
            chunk_eqs = list(dict.fromkeys(eid for p in para_group for eid in p.equation_ids))
            chunk_figs = []
            chunk_tables = []

        parts = [f"[{p.loc_id}] ({p.block_type}) {p.text}" for p in para_group]
        media = _format_media_block(paper, chunk_eqs, chunk_figs, chunk_tables)
        if media:
            parts.append(media)
        chunks.append(
            ExtractionChunk(
                chunk_id=f"{sec.section_id}#{idx}",
                section_id=sec.section_id,
                section_path=section_path,
                body="\n\n".join(parts),
                allowed_locs=allowed_locs,
                allowed_equations=chunk_eqs,
                allowed_figures=chunk_figs,
                allowed_tables=chunk_tables,
            )
        )
    return chunks


def build_extraction_chunks(paper: StructuredPaper, chunk_max_chars: int) -> list[ExtractionChunk]:
    """Deterministically partition a StructuredPaper into bounded extraction chunks."""
    chunks: list[ExtractionChunk] = []

    if paper.abstract_paragraphs:
        abs_eqs = list(dict.fromkeys(eid for p in paper.abstract_paragraphs for eid in p.equation_ids))
        abs_text = "\n\n".join(f"[{p.loc_id}] {p.text}" for p in paper.abstract_paragraphs)
        media = _format_media_block(paper, abs_eqs, [], [])
        if media:
            abs_text = f"{abs_text}\n\n{media}"
        chunks.append(
            ExtractionChunk(
                chunk_id="abstract#1",
                section_id="abstract",
                section_path="Abstract",
                body=abs_text,
                allowed_locs=[p.loc_id for p in paper.abstract_paragraphs],
                allowed_equations=abs_eqs,
                allowed_figures=[],
                allowed_tables=[],
            )
        )

    eqs_by_sec: dict[str, list[str]] = {}
    for eq in paper.equations:
        eqs_by_sec.setdefault(eq.section_id, []).append(eq.eq_id)
    figs_by_sec: dict[str, list[str]] = {}
    for fig in paper.figures:
        figs_by_sec.setdefault(fig.section_id, []).append(fig.fig_id)
    tables_by_sec: dict[str, list[str]] = {}
    for tbl in paper.tables:
        tables_by_sec.setdefault(tbl.section_id, []).append(tbl.table_id)

    for sec in paper.sections:
        chunks.extend(
            _split_section_paragraphs(
                paper,
                sec,
                eqs_by_sec.get(sec.section_id, []),
                figs_by_sec.get(sec.section_id, []),
                tables_by_sec.get(sec.section_id, []),
                chunk_max_chars,
            )
        )
    return chunks


def run_extract(paper: StructuredPaper, llm: LLMClient, config: AppConfig) -> ExtractedKnowledge:
    """Execute Stage 1 (Knowledge Extraction) across all source chunks."""
    chunks = build_extraction_chunks(paper, config.chunk_max_chars)
    if not chunks:
        raise LLMValidationError(f"No extractable chunks found in paper {paper.paper_id}")

    valid_eq_ids = set(paper.equation_by_id())
    valid_fig_ids = set(paper.figure_by_id())
    valid_tbl_ids = set(paper.table_by_id())

    units: list[ExtractedKnowledgeUnit] = []
    counter = 0

    for chunk in chunks:
        messages = build_extract_messages(
            paper_title=paper.title,
            chunk_id=chunk.chunk_id,
            section_id=chunk.section_id,
            section_path=chunk.section_path,
            chunk_body=chunk.body,
            allowed_locs=chunk.allowed_locs,
            allowed_equations=chunk.allowed_equations,
            allowed_figures=chunk.allowed_figures,
            allowed_tables=chunk.allowed_tables,
            output_language=config.output_language,
        )
        response = llm.complete(
            messages,
            json_mode=True,
            stage="extract",
            label=chunk.chunk_id,
            prompt_version=PROMPT_VERSIONS["extract"],
        )
        parsed = parse_json_response(response.content)
        raw_units = parsed.get("units")
        if not isinstance(raw_units, list):
            raise LLMValidationError(
                f"Stage 1 chunk {chunk.chunk_id!r} response missing 'units' list"
            )

        chunk_valid_locs = set(chunk.allowed_locs) | set(chunk.allowed_equations) | set(chunk.allowed_figures) | set(chunk.allowed_tables)
        for item in raw_units:
            if not isinstance(item, dict):
                raise LLMValidationError(
                    f"Stage 1 chunk {chunk.chunk_id!r} unit must be a JSON object, got {type(item).__name__}"
                )
            counter += 1
            candidate = dict(item)
            candidate["eku_id"] = f"EKU-{counter:04d}"
            candidate["chunk_id"] = chunk.chunk_id
            candidate["section_id"] = chunk.section_id
            try:
                unit = ExtractedKnowledgeUnit.model_validate(candidate)
            except ValidationError as exc:
                raise LLMValidationError(
                    f"Stage 1 unit validation failed in chunk {chunk.chunk_id!r}: {exc}"
                ) from exc

            bad_locs = [loc for loc in unit.source_locs if loc not in chunk_valid_locs]
            if bad_locs:
                raise LLMValidationError(
                    f"Stage 1 unit {unit.eku_id} in chunk {chunk.chunk_id!r} cited out-of-chunk or unknown source_locs: {bad_locs}"
                )
            bad_eqs = [eq for eq in unit.equations if eq not in valid_eq_ids]
            if bad_eqs:
                raise LLMValidationError(
                    f"Stage 1 unit {unit.eku_id} cited unknown equations: {bad_eqs}"
                )
            bad_figs = [fig for fig in unit.figures if fig not in valid_fig_ids]
            if bad_figs:
                raise LLMValidationError(
                    f"Stage 1 unit {unit.eku_id} cited unknown figures: {bad_figs}"
                )
            bad_tbls = [tbl for tbl in unit.tables if tbl not in valid_tbl_ids]
            if bad_tbls:
                raise LLMValidationError(
                    f"Stage 1 unit {unit.eku_id} cited unknown tables: {bad_tbls}"
                )
            units.append(unit)

    if not units:
        raise LLMValidationError(f"Stage 1 produced zero knowledge units for paper {paper.paper_id}")

    return ExtractedKnowledge(
        paper_id=paper.paper_id,
        chunk_count=len(chunks),
        units=units,
    )
