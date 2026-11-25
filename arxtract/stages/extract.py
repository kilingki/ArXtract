"""Stage 1: Split-chunk Knowledge Extraction with strict source provenance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from arxtract.config import AppConfig
from arxtract.llm import LLMClient, LLMValidationError, complete_with_retry, parse_json_response
from arxtract.prompts import EXTRACT_JSON_SCHEMA, PROMPT_VERSIONS, build_extract_messages
from arxtract.schemas import (
    ExtractedKnowledge,
    ExtractedKnowledgeUnit,
    Paragraph,
    Section,
    StructuredPaper,
)
from arxtract.storage import PaperStore, compute_hash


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


def _validate_chunk_units(
    raw_parsed: dict[str, Any],
    *,
    chunk: ExtractionChunk,
    valid_eq_ids: set[str],
    valid_fig_ids: set[str],
    valid_tbl_ids: set[str],
) -> list[dict[str, Any]]:
    raw_units = raw_parsed.get("units")
    if not isinstance(raw_units, list):
        raise LLMValidationError(
            f"Stage 1 chunk {chunk.chunk_id!r} response missing 'units' list"
        )

    chunk_valid_locs = (
        set(chunk.allowed_locs)
        | set(chunk.allowed_equations)
        | set(chunk.allowed_figures)
        | set(chunk.allowed_tables)
    )
    validated: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_units, start=1):
        if not isinstance(item, dict):
            raise LLMValidationError(
                f"Stage 1 chunk {chunk.chunk_id!r} unit must be a JSON object, got {type(item).__name__}"
            )
        candidate = dict(item)
        candidate["eku_id"] = f"EKU-{idx:04d}"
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
                f"Stage 1 unit in chunk {chunk.chunk_id!r} cited out-of-chunk or unknown source_locs: {bad_locs}"
            )
        bad_eqs = [eq for eq in unit.equations if eq not in valid_eq_ids]
        if bad_eqs:
            raise LLMValidationError(
                f"Stage 1 unit in chunk {chunk.chunk_id!r} cited unknown equations: {bad_eqs}"
            )
        bad_figs = [fig for fig in unit.figures if fig not in valid_fig_ids]
        if bad_figs:
            raise LLMValidationError(
                f"Stage 1 unit in chunk {chunk.chunk_id!r} cited unknown figures: {bad_figs}"
            )
        bad_tbls = [tbl for tbl in unit.tables if tbl not in valid_tbl_ids]
        if bad_tbls:
            raise LLMValidationError(
                f"Stage 1 unit in chunk {chunk.chunk_id!r} cited unknown tables: {bad_tbls}"
            )
        validated.append(unit.model_dump(mode="json"))
    return validated


def run_extract(
    paper: StructuredPaper,
    llm: LLMClient,
    config: AppConfig,
    *,
    store: PaperStore | None = None,
) -> ExtractedKnowledge:
    """Execute Stage 1 (Knowledge Extraction) across all source chunks."""
    chunks = build_extraction_chunks(paper, config.chunk_max_chars)
    if not chunks:
        raise LLMValidationError(f"No extractable chunks found in paper {paper.paper_id}")

    valid_eq_ids = set(paper.equation_by_id())
    valid_fig_ids = set(paper.figure_by_id())
    valid_tbl_ids = set(paper.table_by_id())
    use_cache = store is not None and config.enable_stage_cache
    model_fp = config.model_fingerprint()

    units: list[ExtractedKnowledgeUnit] = []
    counter = 0

    for chunk in chunks:
        cache_key = compute_hash(
            "extract",
            PROMPT_VERSIONS["extract"],
            model_fp,
            chunk.chunk_id,
            chunk.section_id,
            chunk.body,
            chunk.allowed_locs,
            chunk.allowed_equations,
            chunk.allowed_figures,
            chunk.allowed_tables,
        )
        validated_dicts: list[dict[str, Any]] | None = None
        if use_cache and store is not None:
            cached = store.load_stage_cache("extract", cache_key)
            if cached is not None:
                try:
                    validated_dicts = _validate_chunk_units(
                        cached,
                        chunk=chunk,
                        valid_eq_ids=valid_eq_ids,
                        valid_fig_ids=valid_fig_ids,
                        valid_tbl_ids=valid_tbl_ids,
                    )
                except LLMValidationError:
                    validated_dicts = None

        if validated_dicts is None:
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
            _, validated_dicts = complete_with_retry(
                llm,
                messages,
                lambda resp, c=chunk: _validate_chunk_units(
                    parse_json_response(resp.content),
                    chunk=c,
                    valid_eq_ids=valid_eq_ids,
                    valid_fig_ids=valid_fig_ids,
                    valid_tbl_ids=valid_tbl_ids,
                ),
                config=config,
                json_mode=True,
                json_schema=EXTRACT_JSON_SCHEMA,
                schema_name="extract_units",
                stage="extract",
                label=chunk.chunk_id,
                prompt_version=PROMPT_VERSIONS["extract"],
                allow_cjk_source=chunk.body,
            )
            if use_cache and store is not None:
                store.save_stage_cache("extract", cache_key, {"units": validated_dicts})

        for item in validated_dicts:
            counter += 1
            unit_data = dict(item)
            unit_data["eku_id"] = f"EKU-{counter:04d}"
            units.append(ExtractedKnowledgeUnit.model_validate(unit_data))

    if not units:
        raise LLMValidationError(f"Stage 1 produced zero knowledge units for paper {paper.paper_id}")

    return ExtractedKnowledge(
        paper_id=paper.paper_id,
        chunk_count=len(chunks),
        units=units,
    )
