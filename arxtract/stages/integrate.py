"""Stage 2: Global Knowledge Integration across sections with bounded batches."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError

from arxtract.config import AppConfig
from arxtract.llm import LLMClient, LLMValidationError, parse_json_response
from arxtract.prompts import (
    PROMPT_VERSIONS,
    build_integrate_batch_messages,
    build_integrate_global_messages,
)
from arxtract.schemas import (
    ExtractedKnowledge,
    ExtractedKnowledgeUnit,
    KnowledgeRelation,
    StructuredPaper,
    UnifiedKnowledge,
    UnifiedKnowledgeUnit,
)

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "into", "using", "based",
    "model", "paper", "method", "approach", "system", "result", "results", "data",
    "are", "was", "were", "can", "use", "used", "have", "has", "been",
}


def _tokenize(text: str) -> set[str]:
    return {tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union)


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, idx: int) -> int:
        while self.parent[idx] != idx:
            self.parent[idx] = self.parent[self.parent[idx]]
            idx = self.parent[idx]
        return idx

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _eku_to_payload(eku: ExtractedKnowledgeUnit) -> dict[str, Any]:
    return {
        "eku_id": eku.eku_id,
        "section_id": eku.section_id,
        "category": eku.category,
        "topic": eku.topic,
        "title": eku.title,
        "summary": eku.summary,
        "key_points": eku.key_points,
        "equations": eku.equations,
        "figures": eku.figures,
        "tables": eku.tables,
        "source_locs": eku.source_locs,
        "evidence_quotes": eku.evidence_quotes,
        "claim_type": eku.claim_type,
    }


def _estimate_chars(eku: ExtractedKnowledgeUnit) -> int:
    return len(json.dumps(_eku_to_payload(eku), ensure_ascii=False))


def build_integration_batches(
    units: list[ExtractedKnowledgeUnit],
    *,
    max_units: int,
    max_chars: int,
) -> list[list[ExtractedKnowledgeUnit]]:
    """Group related EKUs into bounded candidate batches for merging."""
    n = len(units)
    uf = _UnionFind(n)

    topic_norm = [re.sub(r"\s+", " ", u.topic.strip().lower()) for u in units]
    head_tokens = [_tokenize(f"{u.topic} {u.title}") for u in units]
    full_tokens = [_tokenize(f"{u.topic} {u.title} {' '.join(u.key_points)}") for u in units]
    media_sets = [set(u.equations) | set(u.figures) | set(u.tables) for u in units]

    for i in range(n):
        for j in range(i + 1, n):
            if topic_norm[i] and topic_norm[i] == topic_norm[j]:
                uf.union(i, j)
                continue
            if media_sets[i] & media_sets[j]:
                uf.union(i, j)
                continue
            if _jaccard(head_tokens[i], head_tokens[j]) >= 0.35:
                uf.union(i, j)
                continue
            if _jaccard(full_tokens[i], full_tokens[j]) >= 0.28:
                uf.union(i, j)

    components_map: dict[int, list[ExtractedKnowledgeUnit]] = {}
    for idx, unit in enumerate(units):
        components_map.setdefault(uf.find(idx), []).append(unit)

    multi_components: list[list[ExtractedKnowledgeUnit]] = []
    singletons_by_cat: dict[str, list[ExtractedKnowledgeUnit]] = {}
    for root in sorted(components_map):
        comp = components_map[root]
        if len(comp) == 1:
            singletons_by_cat.setdefault(comp[0].category, []).append(comp[0])
        else:
            multi_components.append(comp)

    batches: list[list[ExtractedKnowledgeUnit]] = []

    def _emit_bounded(items: list[ExtractedKnowledgeUnit]) -> None:
        current: list[ExtractedKnowledgeUnit] = []
        current_chars = 0
        for item in items:
            cost = _estimate_chars(item)
            if current and (len(current) >= max_units or current_chars + cost > max_chars):
                batches.append(current)
                current = [item]
                current_chars = cost
            else:
                current.append(item)
                current_chars += cost
        if current:
            batches.append(current)

    for comp in multi_components:
        _emit_bounded(comp)

    # Pack singletons across categories when small so we avoid excessive tiny calls,
    # while keeping same-category singletons adjacent.
    ordered_singletons: list[ExtractedKnowledgeUnit] = []
    for cat in sorted(singletons_by_cat):
        ordered_singletons.extend(singletons_by_cat[cat])
    _emit_bounded(ordered_singletons)

    return batches


def _validate_batch_output(
    *,
    raw_parsed: dict[str, Any],
    batch_ekus: list[ExtractedKnowledgeUnit],
    paper_valid_locs: set[str],
    valid_eqs: set[str],
    valid_figs: set[str],
    valid_tbls: set[str],
    id_prefix: str,
    start_counter: int,
    label: str,
) -> tuple[list[UnifiedKnowledgeUnit], list[dict[str, Any]], int]:
    raw_units = raw_parsed.get("units")
    if not isinstance(raw_units, list) or not raw_units:
        raise LLMValidationError(f"Stage 2 {label} response missing non-empty 'units' list")

    batch_eku_ids = {u.eku_id for u in batch_ekus}
    covered_eku_ids: set[str] = set()
    output_units: list[UnifiedKnowledgeUnit] = []
    counter = start_counter

    for item in raw_units:
        if not isinstance(item, dict):
            raise LLMValidationError(f"Stage 2 {label} unit must be a JSON object")
        counter += 1
        candidate = dict(item)
        candidate["uku_id"] = f"{id_prefix}-{counter:04d}"
        try:
            unit = UnifiedKnowledgeUnit.model_validate(candidate)
        except ValidationError as exc:
            raise LLMValidationError(f"Stage 2 {label} unit validation failed: {exc}") from exc

        unknown_ekus = [eid for eid in unit.source_eku_ids if eid not in batch_eku_ids]
        if unknown_ekus:
            raise LLMValidationError(
                f"Stage 2 {label} unit {unit.uku_id} referenced unknown or out-of-batch source_eku_ids: {unknown_ekus}"
            )
        covered_eku_ids.update(unit.source_eku_ids)

        bad_locs = [loc for loc in unit.source_locs if loc not in paper_valid_locs]
        if bad_locs:
            raise LLMValidationError(
                f"Stage 2 {label} unit {unit.uku_id} cited unknown source_locs: {bad_locs}"
            )
        if any(eq not in valid_eqs for eq in unit.equations):
            raise LLMValidationError(f"Stage 2 {label} unit {unit.uku_id} cited unknown equations")
        if any(fig not in valid_figs for fig in unit.figures):
            raise LLMValidationError(f"Stage 2 {label} unit {unit.uku_id} cited unknown figures")
        if any(tbl not in valid_tbls for tbl in unit.tables):
            raise LLMValidationError(f"Stage 2 {label} unit {unit.uku_id} cited unknown tables")

        output_units.append(unit)

    missing_ekus = sorted(batch_eku_ids - covered_eku_ids)
    if missing_ekus:
        raise LLMValidationError(
            f"Stage 2 {label} dropped input EKUs without integration: {missing_ekus}"
        )

    merge_notes = raw_parsed.get("merge_notes")
    if merge_notes is None:
        merge_notes = []
    elif not isinstance(merge_notes, list):
        raise LLMValidationError(f"Stage 2 {label} 'merge_notes' must be a list when present")

    cleaned_notes = [n for n in merge_notes if isinstance(n, dict)]
    return output_units, cleaned_notes, counter


def _singleton_to_uku(eku: ExtractedKnowledgeUnit, uku_id: str) -> UnifiedKnowledgeUnit:
    return UnifiedKnowledgeUnit(
        uku_id=uku_id,
        category=eku.category,
        topic=eku.topic,
        title=eku.title,
        summary=eku.summary,
        detailed_points=list(eku.key_points),
        complementary_aspects=[f"{eku.section_id}: {eku.summary}"],
        claim_type=eku.claim_type,
        source_eku_ids=[eku.eku_id],
        source_locs=list(eku.source_locs),
        equations=list(eku.equations),
        figures=list(eku.figures),
        tables=list(eku.tables),
        evidence_quotes=list(eku.evidence_quotes),
    )


def run_integrate(
    paper: StructuredPaper,
    extracted: ExtractedKnowledge,
    llm: LLMClient,
    config: AppConfig,
) -> UnifiedKnowledge:
    """Execute Stage 2 (Global Knowledge Integration) over extracted units."""
    eku_by_id = {u.eku_id: u for u in extracted.units}
    paper_valid_locs = paper.valid_loc_ids()
    valid_eqs = set(paper.equation_by_id())
    valid_figs = set(paper.figure_by_id())
    valid_tbls = set(paper.table_by_id())

    batches = build_integration_batches(
        extracted.units,
        max_units=config.integrate_batch_max_units,
        max_chars=config.integrate_batch_max_chars,
    )

    provisional_units: list[UnifiedKnowledgeUnit] = []
    merge_groups: list[dict[str, Any]] = []
    counter = 0

    for batch_idx, batch in enumerate(batches, start=1):
        if len(batch) == 1:
            counter += 1
            provisional_units.append(_singleton_to_uku(batch[0], f"UKU-{counter:04d}"))
            continue

        batch_label = f"batch-{batch_idx}"
        messages = build_integrate_batch_messages(
            paper_title=paper.title,
            batch_id=batch_label,
            units_payload=[_eku_to_payload(u) for u in batch],
            output_language=config.output_language,
        )
        response = llm.complete(
            messages,
            json_mode=True,
            stage="integrate",
            label=batch_label,
            prompt_version=PROMPT_VERSIONS["integrate"],
        )
        parsed = parse_json_response(response.content)
        batch_ukus, notes, counter = _validate_batch_output(
            raw_parsed=parsed,
            batch_ekus=batch,
            paper_valid_locs=paper_valid_locs,
            valid_eqs=valid_eqs,
            valid_figs=valid_figs,
            valid_tbls=valid_tbls,
            id_prefix="UKU",
            start_counter=counter,
            label=batch_label,
        )
        provisional_units.extend(batch_ukus)
        merge_groups.extend(notes)

    # Global consolidation & relation linking across all provisional UKUs.
    headers = [
        {
            "uku_id": u.uku_id,
            "category": u.category,
            "topic": u.topic,
            "title": u.title,
            "summary": u.summary,
            "equations": u.equations,
            "figures": u.figures,
            "tables": u.tables,
        }
        for u in provisional_units
    ]
    global_messages = build_integrate_global_messages(
        paper_title=paper.title,
        unit_headers=headers,
        output_language=config.output_language,
    )
    global_response = llm.complete(
        global_messages,
        json_mode=True,
        stage="integrate",
        label="global-consolidate",
        prompt_version=PROMPT_VERSIONS["integrate"],
    )
    global_parsed = parse_json_response(global_response.content)

    provisional_ids = [u.uku_id for u in provisional_units]
    provisional_id_set = set(provisional_ids)
    id_to_idx = {uid: idx for idx, uid in enumerate(provisional_ids)}

    raw_dup_groups = global_parsed.get("duplicate_groups", [])
    if not isinstance(raw_dup_groups, list):
        raise LLMValidationError("Stage 2 global response 'duplicate_groups' must be a list")

    uf = _UnionFind(len(provisional_units))
    for grp in raw_dup_groups:
        if not isinstance(grp, list) or len(grp) < 2:
            continue
        first = grp[0]
        if first not in provisional_id_set:
            raise LLMValidationError(f"Stage 2 global duplicate_groups referenced unknown ID: {first!r}")
        for other in grp[1:]:
            if other not in provisional_id_set:
                raise LLMValidationError(f"Stage 2 global duplicate_groups referenced unknown ID: {other!r}")
            uf.union(id_to_idx[first], id_to_idx[other])

    grouped_indices: dict[int, list[int]] = {}
    for idx in range(len(provisional_units)):
        grouped_indices.setdefault(uf.find(idx), []).append(idx)

    merged_units: list[UnifiedKnowledgeUnit] = []
    old_to_new_id: dict[str, str] = {}
    final_counter = 0

    for root_idx in sorted(grouped_indices):
        member_indices = grouped_indices[root_idx]
        if len(member_indices) == 1:
            final_counter += 1
            new_id = f"UKU-{final_counter:04d}"
            orig = provisional_units[member_indices[0]]
            old_to_new_id[orig.uku_id] = new_id
            merged_units.append(orig.model_copy(update={"uku_id": new_id}))
            continue

        # Cross-batch duplicate group found: re-integrate its underlying EKUs cleanly.
        member_ukus = [provisional_units[i] for i in member_indices]
        member_eku_ids = list(dict.fromkeys(eid for u in member_ukus for eid in u.source_eku_ids))
        member_ekus = [eku_by_id[eid] for eid in member_eku_ids]
        group_label = f"cross-merge-{root_idx}"
        merge_messages = build_integrate_batch_messages(
            paper_title=paper.title,
            batch_id=group_label,
            units_payload=[_eku_to_payload(u) for u in member_ekus],
            output_language=config.output_language,
        )
        merge_resp = llm.complete(
            merge_messages,
            json_mode=True,
            stage="integrate",
            label=group_label,
            prompt_version=PROMPT_VERSIONS["integrate"],
        )
        merge_parsed = parse_json_response(merge_resp.content)
        reintegrated, notes, final_counter = _validate_batch_output(
            raw_parsed=merge_parsed,
            batch_ekus=member_ekus,
            paper_valid_locs=paper_valid_locs,
            valid_eqs=valid_eqs,
            valid_figs=valid_figs,
            valid_tbls=valid_tbls,
            id_prefix="UKU",
            start_counter=final_counter,
            label=group_label,
        )
        merged_units.extend(reintegrated)
        merge_groups.extend(notes)
        for old_u in member_ukus:
            old_to_new_id[old_u.uku_id] = reintegrated[0].uku_id

    raw_relations = global_parsed.get("relations", [])
    if not isinstance(raw_relations, list):
        raise LLMValidationError("Stage 2 global response 'relations' must be a list")

    relations: list[KnowledgeRelation] = []
    seen_rel_keys: set[tuple[str, str, str]] = set()
    for rel_item in raw_relations:
        if not isinstance(rel_item, dict):
            raise LLMValidationError("Stage 2 relation entry must be a JSON object")
        raw_from = rel_item.get("from_id")
        raw_to = rel_item.get("to_id")
        if raw_from not in provisional_id_set or raw_to not in provisional_id_set:
            raise LLMValidationError(
                f"Stage 2 relation references unknown uku_id: {raw_from!r} -> {raw_to!r}"
            )
        mapped_from = old_to_new_id[raw_from]
        mapped_to = old_to_new_id[raw_to]
        if mapped_from == mapped_to:
            continue
        candidate_rel = dict(rel_item)
        candidate_rel["from_id"] = mapped_from
        candidate_rel["to_id"] = mapped_to
        try:
            rel_obj = KnowledgeRelation.model_validate(candidate_rel)
        except ValidationError as exc:
            raise LLMValidationError(f"Stage 2 relation validation failed: {exc}") from exc
        key = (rel_obj.from_id, rel_obj.to_id, rel_obj.relation)
        if key not in seen_rel_keys:
            seen_rel_keys.add(key)
            relations.append(rel_obj)

    covered_all_ekus = {eid for u in merged_units for eid in u.source_eku_ids}
    expected_all_ekus = set(eku_by_id)
    if covered_all_ekus != expected_all_ekus:
        missing = sorted(expected_all_ekus - covered_all_ekus)
        raise LLMValidationError(f"Stage 2 final units failed EKU completeness check, missing: {missing}")

    return UnifiedKnowledge(
        paper_id=paper.paper_id,
        units=merged_units,
        relations=relations,
        merge_groups=merge_groups,
    )
