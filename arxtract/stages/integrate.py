"""Stage 2: Global Knowledge Integration across sections with bounded batches."""

from __future__ import annotations

import json
import re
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
    INTEGRATE_BATCH_JSON_SCHEMA,
    INTEGRATE_DEDUP_JSON_SCHEMA,
    INTEGRATE_GLOBAL_JSON_SCHEMA,
    INTEGRATE_RELATIONS_JSON_SCHEMA,
    PROMPT_VERSIONS,
    build_integrate_batch_messages,
    build_integrate_dedup_messages,
    build_integrate_global_messages,
    build_integrate_relations_messages,
)
from arxtract.schemas import (
    ExtractedKnowledge,
    ExtractedKnowledgeUnit,
    KnowledgeRelation,
    StructuredPaper,
    UnifiedKnowledge,
    UnifiedKnowledgeUnit,
)
from arxtract.storage import PaperStore, compute_hash

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "into", "using", "based",
    "model", "paper", "method", "approach", "system", "result", "results", "data",
    "are", "was", "were", "can", "use", "used", "have", "has", "been",
}


def _tokenize(text: str) -> set[str]:
    return {tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS}


def _bigrams(text: str) -> set[tuple[str, str]]:
    tokens = [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS]
    if len(tokens) < 2:
        return set()
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def _jaccard(a: set[Any], b: set[Any]) -> float:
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
    paper: StructuredPaper | None = None,
) -> list[list[ExtractedKnowledgeUnit]]:
    """Group related EKUs into bounded candidate batches; keep singletons separate for zero-LLM promotion."""
    n = len(units)
    uf = _UnionFind(n)

    para_map = paper.paragraph_by_loc() if paper is not None else {}
    topic_norm = [re.sub(r"\s+", " ", u.topic.strip().lower()) for u in units]
    head_tokens = [_tokenize(f"{u.topic} {u.title}") for u in units]
    head_bigrams = [_bigrams(f"{u.topic} {u.title}") for u in units]
    full_tokens = [_tokenize(f"{u.topic} {u.title} {' '.join(u.key_points)}") for u in units]
    media_sets = [set(u.equations) | set(u.figures) | set(u.tables) for u in units]
    ref_sets = [
        {
            target
            for loc in u.source_locs
            if loc in para_map
            for target in para_map[loc].ref_targets
        }
        for u in units
    ]

    for i in range(n):
        for j in range(i + 1, n):
            if topic_norm[i] and topic_norm[i] == topic_norm[j]:
                uf.union(i, j)
                continue
            if media_sets[i] & media_sets[j]:
                uf.union(i, j)
                continue
            if ref_sets[i] & ref_sets[j]:
                uf.union(i, j)
                continue
            if _jaccard(head_tokens[i], head_tokens[j]) >= 0.35:
                uf.union(i, j)
                continue
            if _jaccard(head_bigrams[i], head_bigrams[j]) >= 0.25:
                uf.union(i, j)
                continue
            if _jaccard(full_tokens[i], full_tokens[j]) >= 0.28:
                uf.union(i, j)

    components_map: dict[int, list[ExtractedKnowledgeUnit]] = {}
    for idx, unit in enumerate(units):
        components_map.setdefault(uf.find(idx), []).append(unit)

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

    for root in sorted(components_map):
        comp = components_map[root]
        if len(comp) == 1:
            # Emit ungrouped singletons directly as 1-item batches so run_integrate
            # promotes them deterministically without LLM calls.
            batches.append(comp)
        else:
            _emit_bounded(comp)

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


def _validate_global_response(
    raw_parsed: dict[str, Any],
    provisional_id_set: set[str],
) -> tuple[dict[str, Any], list[list[str]], list[dict[str, Any]]]:
    raw_dup_groups = raw_parsed.get("duplicate_groups", [])
    if not isinstance(raw_dup_groups, list):
        raise LLMValidationError("Stage 2 global response 'duplicate_groups' must be a list")

    valid_dup_groups: list[list[str]] = []
    for grp in raw_dup_groups:
        if not isinstance(grp, list) or len(grp) < 2:
            continue
        first = grp[0]
        if first not in provisional_id_set:
            raise LLMValidationError(f"Stage 2 global duplicate_groups referenced unknown ID: {first!r}")
        for other in grp[1:]:
            if other not in provisional_id_set:
                raise LLMValidationError(f"Stage 2 global duplicate_groups referenced unknown ID: {other!r}")
        valid_dup_groups.append(grp)

    raw_relations = raw_parsed.get("relations", [])
    if not isinstance(raw_relations, list):
        raise LLMValidationError("Stage 2 global response 'relations' must be a list")

    valid_relations: list[dict[str, Any]] = []
    for rel_item in raw_relations:
        if not isinstance(rel_item, dict):
            raise LLMValidationError("Stage 2 relation entry must be a JSON object")
        raw_from = rel_item.get("from_id")
        raw_to = rel_item.get("to_id")
        if raw_from not in provisional_id_set or raw_to not in provisional_id_set:
            raise LLMValidationError(
                f"Stage 2 relation references unknown uku_id: {raw_from!r} -> {raw_to!r}"
            )
        try:
            KnowledgeRelation.model_validate(rel_item)
        except ValidationError as exc:
            raise LLMValidationError(f"Stage 2 relation validation failed: {exc}") from exc
        valid_relations.append(rel_item)

    return raw_parsed, valid_dup_groups, valid_relations


def _validate_dedup_response(
    raw_parsed: dict[str, Any],
    allowed_ids: set[str],
    *,
    label: str,
) -> tuple[dict[str, Any], list[list[str]]]:
    raw_dup_groups = raw_parsed.get("duplicate_groups", [])
    if not isinstance(raw_dup_groups, list):
        raise LLMValidationError(f"Stage 2 {label} 'duplicate_groups' must be a list")

    valid_dup_groups: list[list[str]] = []
    for grp in raw_dup_groups:
        if not isinstance(grp, list) or len(grp) < 2:
            continue
        for uid in grp:
            if uid not in allowed_ids:
                raise LLMValidationError(
                    f"Stage 2 {label} duplicate_groups referenced unknown ID: {uid!r}"
                )
        valid_dup_groups.append(grp)
    return raw_parsed, valid_dup_groups


def _validate_relations_response(
    raw_parsed: dict[str, Any],
    allowed_ids: set[str],
    *,
    label: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    raw_relations = raw_parsed.get("relations", [])
    if not isinstance(raw_relations, list):
        raise LLMValidationError(f"Stage 2 {label} 'relations' must be a list")

    valid_relations: list[dict[str, Any]] = []
    for rel_item in raw_relations:
        if not isinstance(rel_item, dict):
            raise LLMValidationError(f"Stage 2 {label} relation entry must be a JSON object")
        raw_from = rel_item.get("from_id")
        raw_to = rel_item.get("to_id")
        if raw_from not in allowed_ids or raw_to not in allowed_ids:
            raise LLMValidationError(
                f"Stage 2 {label} relation references unknown uku_id: {raw_from!r} -> {raw_to!r}"
            )
        try:
            KnowledgeRelation.model_validate(rel_item)
        except ValidationError as exc:
            raise LLMValidationError(f"Stage 2 {label} relation validation failed: {exc}") from exc
        valid_relations.append(rel_item)
    return raw_parsed, valid_relations


def _build_relation_windows(units: list[UnifiedKnowledgeUnit]) -> list[list[UnifiedKnowledgeUnit]]:
    if len(units) <= 60:
        return [units]
    anchors = [
        u for u in units if u.category in {"core_contribution", "method_architecture"}
    ][:6]
    anchor_ids = {u.uku_id for u in anchors}
    sorted_units = sorted(units, key=lambda u: (u.category, u.topic.lower(), u.uku_id))
    windows: list[list[UnifiedKnowledgeUnit]] = []
    window_size = 34
    for start in range(0, len(sorted_units), window_size):
        chunk = sorted_units[start : start + window_size]
        chunk_ids = {u.uku_id for u in chunk}
        combined = [*chunk, *(a for a in anchors if a.uku_id not in chunk_ids and a.uku_id in anchor_ids)]
        windows.append(combined)
    return windows


def run_integrate(
    paper: StructuredPaper,
    extracted: ExtractedKnowledge,
    llm: LLMClient,
    config: AppConfig,
    *,
    store: PaperStore | None = None,
) -> UnifiedKnowledge:
    """Execute Stage 2 (Global Knowledge Integration) over extracted units."""
    eku_by_id = {u.eku_id: u for u in extracted.units}
    paper_valid_locs = paper.valid_loc_ids()
    valid_eqs = set(paper.equation_by_id())
    valid_figs = set(paper.figure_by_id())
    valid_tbls = set(paper.table_by_id())
    use_cache = store is not None and config.enable_stage_cache
    model_fp = config.model_fingerprint()

    batches = build_integration_batches(
        extracted.units,
        max_units=config.integrate_batch_max_units,
        max_chars=config.integrate_batch_max_chars,
        paper=paper,
    )

    batch_slots: list[tuple[list[UnifiedKnowledgeUnit], list[dict[str, Any]]] | None] = [None] * len(batches)
    pending_batch_jobs: list[tuple[int, str, list[dict[str, Any]], str]] = []

    for idx, batch in enumerate(batches):
        if len(batch) == 1:
            batch_slots[idx] = ([_singleton_to_uku(batch[0], "UKU-0000")], [])
            continue

        batch_label = f"batch-{idx + 1}"
        units_payload = [_eku_to_payload(u) for u in batch]
        cache_key = compute_hash(
            "integrate-batch",
            PROMPT_VERSIONS["integrate"],
            model_fp,
            units_payload,
        )
        if use_cache and store is not None:
            cached_raw = store.load_stage_cache("integrate", cache_key)
            if cached_raw is not None:
                try:
                    ukus, notes, _ = _validate_batch_output(
                        raw_parsed=cached_raw,
                        batch_ekus=batch,
                        paper_valid_locs=paper_valid_locs,
                        valid_eqs=valid_eqs,
                        valid_figs=valid_figs,
                        valid_tbls=valid_tbls,
                        id_prefix="UKU",
                        start_counter=0,
                        label=batch_label,
                    )
                    batch_slots[idx] = (ukus, notes)
                    continue
                except LLMValidationError:
                    pass
        pending_batch_jobs.append((idx, batch_label, units_payload, cache_key))

    def _run_batch_job(job: tuple[int, str, list[dict[str, Any]], str]) -> tuple[int, list[UnifiedKnowledgeUnit], list[dict[str, Any]]]:
        idx, batch_label, units_payload, cache_key = job
        batch = batches[idx]

        def _validate(parsed_obj: dict[str, Any]) -> tuple[dict[str, Any], list[UnifiedKnowledgeUnit], list[dict[str, Any]]]:
            ukus, notes, _ = _validate_batch_output(
                raw_parsed=parsed_obj,
                batch_ekus=batch,
                paper_valid_locs=paper_valid_locs,
                valid_eqs=valid_eqs,
                valid_figs=valid_figs,
                valid_tbls=valid_tbls,
                id_prefix="UKU",
                start_counter=0,
                label=batch_label,
            )
            return parsed_obj, ukus, notes

        messages = build_integrate_batch_messages(
            paper_title=paper.title,
            batch_id=batch_label,
            units_payload=units_payload,
            output_language=config.output_language,
        )
        _, (parsed_obj, ukus, notes) = complete_with_retry(
            llm,
            messages,
            lambda resp: _validate(parse_json_response(resp.content)),
            config=config,
            json_mode=True,
            json_schema=INTEGRATE_BATCH_JSON_SCHEMA,
            schema_name="integrate_batch",
            stage="integrate",
            label=batch_label,
            prompt_version=PROMPT_VERSIONS["integrate"],
            allow_cjk_source=json.dumps(units_payload, ensure_ascii=False),
        )
        if use_cache and store is not None:
            store.save_stage_cache("integrate", cache_key, parsed_obj)
        return idx, ukus, notes

    for idx, ukus, notes in run_bounded(
        pending_batch_jobs,
        _run_batch_job,
        max_workers=config.llm_concurrency,
    ):
        batch_slots[idx] = (ukus, notes)

    provisional_units: list[UnifiedKnowledgeUnit] = []
    merge_groups: list[dict[str, Any]] = []
    counter = 0
    for slot in batch_slots:
        assert slot is not None
        slot_ukus, slot_notes = slot
        for u in slot_ukus:
            counter += 1
            provisional_units.append(u.model_copy(update={"uku_id": f"UKU-{counter:04d}"}))
        merge_groups.extend(slot_notes)

    provisional_ids = [u.uku_id for u in provisional_units]
    provisional_id_set = set(provisional_ids)
    id_to_idx = {uid: idx for idx, uid in enumerate(provisional_ids)}

    hierarchical = len(provisional_units) > config.integrate_split_threshold
    raw_dup_groups: list[list[str]] = []
    pre_extracted_relations: list[dict[str, Any]] | None = None

    if not hierarchical:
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
        global_cache_key = compute_hash(
            "integrate-global",
            PROMPT_VERSIONS["integrate"],
            model_fp,
            headers,
        )
        global_validated: tuple[dict[str, Any], list[list[str]], list[dict[str, Any]]] | None = None
        if use_cache and store is not None:
            cached_global = store.load_stage_cache("integrate", global_cache_key)
            if cached_global is not None:
                try:
                    global_validated = _validate_global_response(cached_global, provisional_id_set)
                except LLMValidationError:
                    global_validated = None

        if global_validated is None:
            global_messages = build_integrate_global_messages(
                paper_title=paper.title,
                unit_headers=headers,
                output_language=config.output_language,
            )
            _, global_validated = complete_with_retry(
                llm,
                global_messages,
                lambda resp: _validate_global_response(
                    parse_json_response(resp.content), provisional_id_set
                ),
                config=config,
                json_mode=True,
                json_schema=INTEGRATE_GLOBAL_JSON_SCHEMA,
                schema_name="integrate_global",
                stage="integrate",
                label="global-consolidate",
                prompt_version=PROMPT_VERSIONS["integrate"],
                allow_cjk_source=json.dumps(headers, ensure_ascii=False),
            )
            if use_cache and store is not None:
                store.save_stage_cache("integrate", global_cache_key, global_validated[0])

        _, raw_dup_groups, pre_extracted_relations = global_validated
    else:
        compact_headers = sorted(
            [
                {
                    "uku_id": u.uku_id,
                    "category": u.category,
                    "topic": u.topic,
                    "title": u.title,
                }
                for u in provisional_units
            ],
            key=lambda h: (str(h["category"]), str(h["topic"]).lower(), str(h["uku_id"])),
        )
        dedup_windows = [compact_headers[i : i + 80] for i in range(0, len(compact_headers), 80)]
        dedup_results: list[list[list[str]] | None] = [None] * len(dedup_windows)
        pending_dedup: list[tuple[int, str, list[dict[str, Any]], set[str], str]] = []

        for w_idx, win_headers in enumerate(dedup_windows):
            w_label = "global-dedup" if len(dedup_windows) == 1 else f"global-dedup-{w_idx + 1}"
            w_ids = {str(h["uku_id"]) for h in win_headers}
            w_cache_key = compute_hash("integrate-dedup", PROMPT_VERSIONS["integrate"], model_fp, win_headers)
            if use_cache and store is not None:
                cached = store.load_stage_cache("integrate", w_cache_key)
                if cached is not None:
                    try:
                        _, grps = _validate_dedup_response(cached, w_ids, label=w_label)
                        dedup_results[w_idx] = grps
                        continue
                    except LLMValidationError:
                        pass
            pending_dedup.append((w_idx, w_label, win_headers, w_ids, w_cache_key))

        def _run_dedup(job: tuple[int, str, list[dict[str, Any]], set[str], str]) -> tuple[int, list[list[str]]]:
            w_idx, w_label, win_headers, w_ids, w_cache_key = job
            msgs = build_integrate_dedup_messages(
                paper_title=paper.title,
                window_id=w_label,
                unit_headers=win_headers,
                output_language=config.output_language,
            )
            _, (raw_obj, grps) = complete_with_retry(
                llm,
                msgs,
                lambda resp, ids=w_ids, lbl=w_label: _validate_dedup_response(
                    parse_json_response(resp.content), ids, label=lbl
                ),
                config=config,
                json_mode=True,
                json_schema=INTEGRATE_DEDUP_JSON_SCHEMA,
                schema_name="integrate_dedup",
                stage="integrate",
                label=w_label,
                prompt_version=PROMPT_VERSIONS["integrate"],
                allow_cjk_source=json.dumps(win_headers, ensure_ascii=False),
            )
            if use_cache and store is not None:
                store.save_stage_cache("integrate", w_cache_key, raw_obj)
            return w_idx, grps

        for w_idx, grps in run_bounded(pending_dedup, _run_dedup, max_workers=config.llm_concurrency):
            dedup_results[w_idx] = grps

        for grps in dedup_results:
            if grps:
                raw_dup_groups.extend(grps)

    uf = _UnionFind(len(provisional_units))
    for grp in raw_dup_groups:
        first = grp[0]
        for other in grp[1:]:
            uf.union(id_to_idx[first], id_to_idx[other])

    grouped_indices: dict[int, list[int]] = {}
    for idx in range(len(provisional_units)):
        grouped_indices.setdefault(uf.find(idx), []).append(idx)

    sorted_roots = sorted(grouped_indices)
    cross_slots: list[tuple[list[str], list[UnifiedKnowledgeUnit], list[dict[str, Any]]] | None] = [
        None
    ] * len(sorted_roots)
    pending_cross_jobs: list[tuple[int, str, list[ExtractedKnowledgeUnit], list[dict[str, Any]], list[str], str]] = []

    for pos, root_idx in enumerate(sorted_roots):
        member_indices = grouped_indices[root_idx]
        if len(member_indices) == 1:
            orig = provisional_units[member_indices[0]]
            cross_slots[pos] = ([orig.uku_id], [orig], [])
            continue

        member_ukus = [provisional_units[i] for i in member_indices]
        member_eku_ids = list(dict.fromkeys(eid for u in member_ukus for eid in u.source_eku_ids))
        member_ekus = [eku_by_id[eid] for eid in member_eku_ids]
        group_label = f"cross-merge-{root_idx}"
        member_payload = [_eku_to_payload(u) for u in member_ekus]
        cross_cache_key = compute_hash(
            "integrate-cross",
            PROMPT_VERSIONS["integrate"],
            model_fp,
            member_payload,
        )
        old_ids = [u.uku_id for u in member_ukus]
        if use_cache and store is not None:
            cached_cross = store.load_stage_cache("integrate", cross_cache_key)
            if cached_cross is not None:
                try:
                    reintegrated, notes, _ = _validate_batch_output(
                        raw_parsed=cached_cross,
                        batch_ekus=member_ekus,
                        paper_valid_locs=paper_valid_locs,
                        valid_eqs=valid_eqs,
                        valid_figs=valid_figs,
                        valid_tbls=valid_tbls,
                        id_prefix="UKU",
                        start_counter=0,
                        label=group_label,
                    )
                    cross_slots[pos] = (old_ids, reintegrated, notes)
                    continue
                except LLMValidationError:
                    pass
        pending_cross_jobs.append(
            (pos, group_label, member_ekus, member_payload, old_ids, cross_cache_key)
        )

    def _run_cross_job(
        job: tuple[int, str, list[ExtractedKnowledgeUnit], list[dict[str, Any]], list[str], str],
    ) -> tuple[int, list[str], list[UnifiedKnowledgeUnit], list[dict[str, Any]]]:
        pos, group_label, member_ekus, member_payload, old_ids, cross_cache_key = job

        def _validate(parsed_obj: dict[str, Any]) -> tuple[dict[str, Any], list[UnifiedKnowledgeUnit], list[dict[str, Any]]]:
            ukus, notes, _ = _validate_batch_output(
                raw_parsed=parsed_obj,
                batch_ekus=member_ekus,
                paper_valid_locs=paper_valid_locs,
                valid_eqs=valid_eqs,
                valid_figs=valid_figs,
                valid_tbls=valid_tbls,
                id_prefix="UKU",
                start_counter=0,
                label=group_label,
            )
            return parsed_obj, ukus, notes

        merge_messages = build_integrate_batch_messages(
            paper_title=paper.title,
            batch_id=group_label,
            units_payload=member_payload,
            output_language=config.output_language,
        )
        _, (raw_obj, reintegrated, notes) = complete_with_retry(
            llm,
            merge_messages,
            lambda resp: _validate(parse_json_response(resp.content)),
            config=config,
            json_mode=True,
            json_schema=INTEGRATE_BATCH_JSON_SCHEMA,
            schema_name="integrate_batch",
            stage="integrate",
            label=group_label,
            prompt_version=PROMPT_VERSIONS["integrate"],
            allow_cjk_source=json.dumps(member_payload, ensure_ascii=False),
        )
        if use_cache and store is not None:
            store.save_stage_cache("integrate", cross_cache_key, raw_obj)
        return pos, old_ids, reintegrated, notes

    for pos, old_ids, reintegrated, notes in run_bounded(
        pending_cross_jobs,
        _run_cross_job,
        max_workers=config.llm_concurrency,
    ):
        cross_slots[pos] = (old_ids, reintegrated, notes)

    merged_units: list[UnifiedKnowledgeUnit] = []
    old_to_new_id: dict[str, str] = {}
    final_counter = 0
    for slot in cross_slots:
        assert slot is not None
        old_ids, slot_units, slot_notes = slot
        assigned_ids: list[str] = []
        for u in slot_units:
            final_counter += 1
            new_id = f"UKU-{final_counter:04d}"
            assigned_ids.append(new_id)
            merged_units.append(u.model_copy(update={"uku_id": new_id}))
        for old_uid in old_ids:
            old_to_new_id[old_uid] = assigned_ids[0]
        merge_groups.extend(slot_notes)

    relations: list[KnowledgeRelation] = []
    seen_rel_keys: set[tuple[str, str, str]] = set()

    if pre_extracted_relations is not None:
        for rel_item in pre_extracted_relations:
            mapped_from = old_to_new_id[rel_item["from_id"]]
            mapped_to = old_to_new_id[rel_item["to_id"]]
            if mapped_from == mapped_to:
                continue
            candidate_rel = dict(rel_item)
            candidate_rel["from_id"] = mapped_from
            candidate_rel["to_id"] = mapped_to
            rel_obj = KnowledgeRelation.model_validate(candidate_rel)
            key = (rel_obj.from_id, rel_obj.to_id, rel_obj.relation)
            if key not in seen_rel_keys:
                seen_rel_keys.add(key)
                relations.append(rel_obj)
    else:
        rel_windows = _build_relation_windows(merged_units)
        rel_slots: list[list[dict[str, Any]] | None] = [None] * len(rel_windows)
        pending_rel_jobs: list[tuple[int, str, list[dict[str, Any]], set[str], str]] = []

        for w_idx, win_units in enumerate(rel_windows):
            w_label = "global-relations" if len(rel_windows) == 1 else f"global-relations-{w_idx + 1}"
            win_headers = [
                {
                    "uku_id": u.uku_id,
                    "category": u.category,
                    "topic": u.topic,
                    "title": u.title,
                    "summary": u.summary[:160],
                }
                for u in win_units
            ]
            win_ids = {u.uku_id for u in win_units}
            w_cache_key = compute_hash("integrate-rel", PROMPT_VERSIONS["integrate"], model_fp, win_headers)
            if use_cache and store is not None:
                cached_rel = store.load_stage_cache("integrate", w_cache_key)
                if cached_rel is not None:
                    try:
                        _, rels = _validate_relations_response(cached_rel, win_ids, label=w_label)
                        rel_slots[w_idx] = rels
                        continue
                    except LLMValidationError:
                        pass
            pending_rel_jobs.append((w_idx, w_label, win_headers, win_ids, w_cache_key))

        def _run_rel_job(job: tuple[int, str, list[dict[str, Any]], set[str], str]) -> tuple[int, list[dict[str, Any]]]:
            w_idx, w_label, win_headers, win_ids, w_cache_key = job
            msgs = build_integrate_relations_messages(
                paper_title=paper.title,
                window_id=w_label,
                unit_headers=win_headers,
                output_language=config.output_language,
            )
            _, (raw_obj, rels) = complete_with_retry(
                llm,
                msgs,
                lambda resp, ids=win_ids, lbl=w_label: _validate_relations_response(
                    parse_json_response(resp.content), ids, label=lbl
                ),
                config=config,
                json_mode=True,
                json_schema=INTEGRATE_RELATIONS_JSON_SCHEMA,
                schema_name="integrate_relations",
                stage="integrate",
                label=w_label,
                prompt_version=PROMPT_VERSIONS["integrate"],
                allow_cjk_source=json.dumps(win_headers, ensure_ascii=False),
            )
            if use_cache and store is not None:
                store.save_stage_cache("integrate", w_cache_key, raw_obj)
            return w_idx, rels

        for w_idx, rels in run_bounded(pending_rel_jobs, _run_rel_job, max_workers=config.llm_concurrency):
            rel_slots[w_idx] = rels

        for slot_rels in rel_slots:
            if not slot_rels:
                continue
            for rel_item in slot_rels:
                if rel_item["from_id"] == rel_item["to_id"]:
                    continue
                rel_obj = KnowledgeRelation.model_validate(rel_item)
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
