"""Stage 1: Split-chunk Knowledge Extraction with strict source provenance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from arxtract.config import AppConfig
from arxtract.llm import LLMClient, LLMValidationError, complete_with_retry, parse_json_response, run_bounded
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


def _section_path_str(sec: Section) -> str:
    return " > ".join(sec.path) if sec.path else sec.title


def _build_loc_to_section(paper: StructuredPaper) -> dict[str, str]:
    mapping: dict[str, str] = {}
    if paper.abstract_paragraphs:
        mapping["abstract"] = "abstract"
    for para in paper.abstract_paragraphs:
        mapping[para.loc_id] = para.section_id
    for sec in paper.sections:
        mapping[sec.section_id] = sec.section_id
        for para in sec.paragraphs:
            mapping[para.loc_id] = para.section_id
    for eq in paper.equations:
        mapping[eq.eq_id] = eq.section_id
    for fig in paper.figures:
        mapping[fig.fig_id] = fig.section_id
    for tbl in paper.tables:
        mapping[tbl.table_id] = tbl.section_id
    return mapping


def _build_root_section_chunks(
    paper: StructuredPaper,
    sections: list[Section],
    eqs_by_sec: dict[str, list[str]],
    figs_by_sec: dict[str, list[str]],
    tables_by_sec: dict[str, list[str]],
    chunk_max_chars: int,
) -> list[ExtractionChunk]:
    root_sec = sections[0]
    root_id = root_sec.section_id.split(".")[0]
    root_path = _section_path_str(root_sec)

    group_eqs: list[str] = []
    group_figs: list[str] = []
    group_tables: list[str] = []
    para_entries: list[tuple[Section, Paragraph]] = []
    for sec in sections:
        group_eqs.extend(eqs_by_sec.get(sec.section_id, []))
        group_figs.extend(figs_by_sec.get(sec.section_id, []))
        group_tables.extend(tables_by_sec.get(sec.section_id, []))
        for para in sec.paragraphs:
            para_entries.append((sec, para))

    group_eqs = list(dict.fromkeys(group_eqs))
    group_figs = list(dict.fromkeys(group_figs))
    group_tables = list(dict.fromkeys(group_tables))

    if not para_entries:
        if not (group_eqs or group_figs or group_tables):
            return []
        body = _format_media_block(paper, group_eqs, group_figs, group_tables)
        media_sec_ids = [s.section_id for s in sections if eqs_by_sec.get(s.section_id) or figs_by_sec.get(s.section_id) or tables_by_sec.get(s.section_id)]
        return [
            ExtractionChunk(
                chunk_id=f"{root_id}#1",
                section_id=media_sec_ids[0] if media_sec_ids else root_sec.section_id,
                section_path=root_path,
                body=body,
                allowed_locs=[*(media_sec_ids or [root_sec.section_id])],
                allowed_equations=group_eqs,
                allowed_figures=group_figs,
                allowed_tables=group_tables,
            )
        ]

    # When merging multiple adjacent subsections, keep chunks slightly tighter than chunk_max_chars
    # so extracted EKU arrays stay comfortably within 4096 output tokens.
    effective_limit = min(chunk_max_chars, 5500) if len(sections) > 1 else chunk_max_chars

    groups: list[list[tuple[Section, Paragraph]]] = []
    current: list[tuple[Section, Paragraph]] = []
    current_chars = 0
    prev_sec_id: str | None = None
    for sec, para in para_entries:
        header = f"### [{sec.section_id}] {_section_path_str(sec)}\n" if sec.section_id != prev_sec_id else ""
        rendered = f"{header}[{para.loc_id}] ({para.block_type}) {para.text}"
        if current and current_chars + len(rendered) + 2 > effective_limit:
            groups.append(current)
            header = f"### [{sec.section_id}] {_section_path_str(sec)}\n"
            rendered = f"{header}[{para.loc_id}] ({para.block_type}) {para.text}"
            current = [(sec, para)]
            current_chars = len(rendered)
        else:
            current.append((sec, para))
            current_chars += len(rendered) + 2
        prev_sec_id = sec.section_id
    if current:
        groups.append(current)

    eq_map = paper.equation_by_id()
    group_eq_set = set(group_eqs)
    group_fig_set = set(group_figs)
    group_table_set = set(group_tables)
    ctx_loc_to_eqs: dict[str, list[str]] = {}
    for eid in group_eqs:
        ctx = eq_map[eid].context_loc_id
        if ctx:
            ctx_loc_to_eqs.setdefault(ctx, []).append(eid)

    per_chunk_eqs: list[list[str]] = []
    per_chunk_figs: list[list[str]] = []
    per_chunk_tables: list[list[str]] = []
    assigned_eqs: set[str] = set()
    assigned_figs: set[str] = set()
    assigned_tables: set[str] = set()

    for para_group in groups:
        c_eqs: list[str] = []
        c_figs: list[str] = []
        c_tbls: list[str] = []
        for _sec, para in para_group:
            for eid in para.equation_ids:
                if eid in eq_map and eid not in c_eqs:
                    c_eqs.append(eid)
            for eid in ctx_loc_to_eqs.get(para.loc_id, []):
                if eid not in c_eqs:
                    c_eqs.append(eid)
            for target in para.ref_targets:
                if target in group_eq_set and target not in c_eqs:
                    c_eqs.append(target)
                elif target in group_fig_set and target not in c_figs:
                    c_figs.append(target)
                elif target in group_table_set and target not in c_tbls:
                    c_tbls.append(target)
        assigned_eqs.update(c_eqs)
        assigned_figs.update(c_figs)
        assigned_tables.update(c_tbls)
        per_chunk_eqs.append(c_eqs)
        per_chunk_figs.append(c_figs)
        per_chunk_tables.append(c_tbls)

    # Fallback: attach any unreferenced group media to chunk 0 so nothing is dropped.
    unassigned_eqs = [eid for eid in group_eqs if eid not in assigned_eqs]
    unassigned_figs = [fid for fid in group_figs if fid not in assigned_figs]
    unassigned_tables = [tid for tid in group_tables if tid not in assigned_tables]
    if unassigned_eqs:
        per_chunk_eqs[0] = list(dict.fromkeys([*unassigned_eqs, *per_chunk_eqs[0]]))
    if unassigned_figs:
        per_chunk_figs[0] = list(dict.fromkeys([*unassigned_figs, *per_chunk_figs[0]]))
    if unassigned_tables:
        per_chunk_tables[0] = list(dict.fromkeys([*unassigned_tables, *per_chunk_tables[0]]))

    chunks: list[ExtractionChunk] = []
    for idx, para_group in enumerate(groups):
        allowed_locs = [para.loc_id for _sec, para in para_group]
        parts: list[str] = []
        last_sec_id: str | None = None
        for sec, para in para_group:
            line = f"[{para.loc_id}] ({para.block_type}) {para.text}"
            if sec.section_id != last_sec_id and len(sections) > 1:
                line = f"### [{sec.section_id}] {_section_path_str(sec)}\n{line}"
            parts.append(line)
            last_sec_id = sec.section_id
        chunk_eqs = per_chunk_eqs[idx]
        chunk_figs = per_chunk_figs[idx]
        chunk_tables = per_chunk_tables[idx]
        media = _format_media_block(paper, chunk_eqs, chunk_figs, chunk_tables)
        if media:
            parts.append(media)
        chunks.append(
            ExtractionChunk(
                chunk_id=f"{root_id}#{idx + 1}",
                section_id=para_group[0][0].section_id,
                section_path=root_path,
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

    section_groups: list[list[Section]] = []
    current_root: str | None = None
    for sec in paper.sections:
        root_id = sec.section_id.split(".")[0]
        if current_root == root_id and section_groups:
            section_groups[-1].append(sec)
        else:
            section_groups.append([sec])
            current_root = root_id

    for group in section_groups:
        chunks.extend(
            _build_root_section_chunks(
                paper,
                group,
                eqs_by_sec,
                figs_by_sec,
                tables_by_sec,
                chunk_max_chars,
            )
        )
    return chunks


def _validate_chunk_units(
    raw_parsed: dict[str, Any],
    *,
    chunk: ExtractionChunk,
    loc_to_section: dict[str, str],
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
        raw_locs = item.get("source_locs")
        leaf_sec = chunk.section_id
        if isinstance(raw_locs, list) and raw_locs and isinstance(raw_locs[0], str):
            leaf_sec = loc_to_section.get(raw_locs[0].strip(), chunk.section_id)
        candidate["section_id"] = leaf_sec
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

    loc_to_section = _build_loc_to_section(paper)
    valid_eq_ids = set(paper.equation_by_id())
    valid_fig_ids = set(paper.figure_by_id())
    valid_tbl_ids = set(paper.table_by_id())
    use_cache = store is not None and config.enable_stage_cache
    model_fp = config.model_fingerprint()

    chunk_results: list[list[dict[str, Any]] | None] = [None] * len(chunks)
    cache_keys: list[str] = []
    pending_indices: list[int] = []

    for idx, chunk in enumerate(chunks):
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
        cache_keys.append(cache_key)
        if use_cache and store is not None:
            cached = store.load_stage_cache("extract", cache_key)
            if cached is not None:
                try:
                    chunk_results[idx] = _validate_chunk_units(
                        cached,
                        chunk=chunk,
                        loc_to_section=loc_to_section,
                        valid_eq_ids=valid_eq_ids,
                        valid_fig_ids=valid_fig_ids,
                        valid_tbl_ids=valid_tbl_ids,
                    )
                    continue
                except LLMValidationError:
                    pass
        pending_indices.append(idx)

    def _extract_one(idx: int) -> tuple[int, list[dict[str, Any]]]:
        chunk = chunks[idx]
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
                loc_to_section=loc_to_section,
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
            store.save_stage_cache("extract", cache_keys[idx], {"units": validated_dicts})
        return idx, validated_dicts

    for idx, validated_dicts in run_bounded(
        pending_indices,
        _extract_one,
        max_workers=config.llm_concurrency,
    ):
        chunk_results[idx] = validated_dicts

    units: list[ExtractedKnowledgeUnit] = []
    counter = 0
    for validated_dicts in chunk_results:
        assert validated_dicts is not None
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
