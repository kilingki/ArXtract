"""Stage 5: Deterministic + bounded LLM Content Review with max-1 targeted revision."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from arxtract.config import AppConfig
from arxtract.llm import LLMClient, LLMValidationError, complete_with_retry, parse_json_response, run_bounded
from arxtract.prompts import (
    PROMPT_VERSIONS,
    REVIEW_GLOBAL_JSON_SCHEMA,
    REVIEW_UNIT_JSON_SCHEMA,
    build_review_global_messages,
    build_review_unit_messages,
    build_revise_messages,
)
from arxtract.schemas import (
    ContentPlan,
    DeterministicCheckResult,
    DimensionAssessment,
    DraftUnit,
    IssueSeverity,
    PlannedUnit,
    ReviewDimension,
    ReviewIssue,
    ReviewReport,
    StructuredPaper,
    UnifiedKnowledge,
    WritingContext,
)
from arxtract.stages.write import (
    assemble_final_markdown,
    gather_unit_materials,
    parse_draft_output,
)
from arxtract.storage import PaperStore

MAX_REVISIONS = 1
_BRACKET_RE = re.compile(r"\[([^\[\]]+)\](?!\()")
_SINGLE_LOC_RE = re.compile(
    r"^(?:abstract\d+(?:\.\d+)*|S(?:x?\d+)(?:\.[A-Za-z0-9_-]+)*|sec-\d+(?:\.[A-Za-z0-9_-]+)*|(?:UKU|EKU)-\d+)$"
)
_SELF_NEGATED_ISSUE_RE = re.compile(
    r"(?:(?:^|[.\s])(?:실제\s*)?오류(?:는)?\s*없음\.?\s*$|(?:no\s+(?:actual\s+)?error|is\s+accurate|are\s+accurate)\.?\s*$)",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-zA-Z0-9가-힣]{2,}")
_MATH_SEGMENT_RE = re.compile(
    r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\\\((.+?)\\\)|(?<!\$)\$(?!\$)([^\n$]+?)(?<!\$)\$(?!\$)",
    re.DOTALL,
)
_LATEX_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CRITICAL_MATH_FUNCS = frozenset(
    {"sin", "cos", "tan", "log", "exp", "max", "min", "softmax", "sum", "prod", "int"}
)
_LAYOUT_MACROS_RE = re.compile(
    r"\\(?:left|right)\."
    r"|\\(?:left|right|bigl|bigr|Bigl|Bigr|biggl|biggr|Biggl|Biggr"
    r"|displaystyle|textstyle|scriptstyle|scriptscriptstyle|quad|qquad)(?![a-zA-Z])"
    r"|\\[,;:!]|~"
)
_FONT_WRAPPER_RE = re.compile(
    r"\\(?:mathrm|text|operatorname|mathbf|mathcal|mathit|boldsymbol|mathsf|mathtt|textbf|textit)(?![a-zA-Z])"
)
_FRAC_CMD_RE = re.compile(r"\\(?:d|t)?frac(?![a-zA-Z])")


def _extract_brace_group(text: str, start: int) -> tuple[str, int] | None:
    n = len(text)
    pos = start
    while pos < n and text[pos].isspace():
        pos += 1
    if pos >= n:
        return None
    if text[pos] != "{":
        return text[pos], pos + 1
    depth = 0
    begin = pos + 1
    while pos < n:
        ch = text[pos]
        if ch == "\\" and pos + 1 < n:
            pos += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[begin:pos], pos + 1
        pos += 1
    return None


def _has_top_level_add_sub(expr: str) -> bool:
    depth = 0
    i = 0
    while i < len(expr):
        ch = expr[i]
        if ch == "\\" and i + 1 < len(expr):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        elif depth == 0 and ch in "+-":
            return True
        i += 1
    return False


def _expand_latex_frac(text: str) -> str:
    out: list[str] = []
    idx = 0
    n = len(text)
    while idx < n:
        match = _FRAC_CMD_RE.match(text, idx)
        if match:
            num = _extract_brace_group(text, match.end())
            if num is not None:
                den = _extract_brace_group(text, num[1])
                if den is not None:
                    num_str = _expand_latex_frac(num[0].strip())
                    den_str = _expand_latex_frac(den[0].strip())
                    if _has_top_level_add_sub(num_str):
                        num_str = f"({num_str})"
                    if _has_top_level_add_sub(den_str):
                        den_str = f"({den_str})"
                    out.append(f"{num_str}/{den_str}")
                    idx = den[1]
                    continue
        out.append(text[idx])
        idx += 1
    return "".join(out)


def _normalize_latex(text: str) -> str:
    cleaned = _LAYOUT_MACROS_RE.sub("", text)
    cleaned = re.sub(r"\\top(?![a-zA-Z])", "T", cleaned)
    cleaned = re.sub(r"\\(?:cdot|times)(?![a-zA-Z])", "*", cleaned)
    cleaned = re.sub(r"\\(?:ldots|cdots|dots)(?![a-zA-Z])", "...", cleaned)
    cleaned = cleaned.replace(r"\_", "_")
    cleaned = _FONT_WRAPPER_RE.sub("", cleaned)
    cleaned = _expand_latex_frac(cleaned)
    cleaned = re.sub(r"\\([a-zA-Z]+)", r"\1", cleaned)
    cleaned = cleaned.replace("{", "").replace("}", "")
    cleaned = re.sub(r"\s+", "", cleaned)
    return cleaned.lower()


def _extract_math_segments(markdown: str) -> list[str]:
    segments: list[str] = []
    for match in _MATH_SEGMENT_RE.finditer(markdown):
        for grp in match.groups():
            if grp and grp.strip():
                segments.append(grp)
                break
    return segments


def _latex_tokens(norm_latex: str) -> set[str]:
    return set(_LATEX_TOKEN_RE.findall(norm_latex))


def _equation_present(
    eq_id: str,
    eq_number: str | None,
    eq_latex: str,
    markdown: str,
    *,
    used_equations: list[str] | None = None,
) -> bool:
    if eq_id in markdown:
        return True
    if eq_number and f"({eq_number})" in markdown:
        return True
    compact_latex = re.sub(r"\s+", "", eq_latex)
    compact_md = re.sub(r"\s+", "", markdown)
    if len(compact_latex) >= 6:
        probe = compact_latex[: min(24, len(compact_latex))]
        if probe in compact_md:
            return True

    norm_eq = _normalize_latex(eq_latex)
    if not norm_eq:
        return False

    norm_md = _normalize_latex(markdown)
    if len(norm_eq) >= 6 and norm_eq in norm_md:
        return True

    eq_tokens = _latex_tokens(norm_eq)
    eq_funcs = eq_tokens & _CRITICAL_MATH_FUNCS
    is_meta_used = bool(used_equations and eq_id in used_equations)

    for seg in _extract_math_segments(markdown):
        norm_seg = _normalize_latex(seg)
        if not norm_seg:
            continue
        if len(norm_eq) >= 6 and norm_eq in norm_seg:
            return True
        if len(norm_seg) >= max(6, int(len(norm_eq) * 0.8)) and norm_seg in norm_eq:
            return True
        seg_tokens = _latex_tokens(norm_seg)
        if not eq_funcs.issubset(seg_tokens):
            continue
        if eq_tokens and seg_tokens:
            jaccard = len(eq_tokens & seg_tokens) / len(eq_tokens | seg_tokens)
            if len(eq_tokens) >= 4 and jaccard >= 0.80:
                return True
            if is_meta_used and len(eq_tokens) >= 3 and jaccard >= 0.72:
                return True
    return False
def _extract_inline_citations(markdown: str) -> list[str]:
    found: list[str] = []
    for bracket_inner in _BRACKET_RE.findall(markdown):
        parts = [part.strip() for part in bracket_inner.split(",") if part.strip()]
        if parts and all(_SINGLE_LOC_RE.match(part) for part in parts):
            found.extend(parts)
    return list(dict.fromkeys(found))


def _strip_inline_citations(markdown: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        parts = [part.strip() for part in match.group(1).split(",") if part.strip()]
        if parts and all(_SINGLE_LOC_RE.match(part) for part in parts):
            return ""
        return match.group(0)

    return _BRACKET_RE.sub(_replace, markdown)


def _shingles(text: str, n: int = 5) -> set[tuple[str, ...]]:
    cleaned = _strip_inline_citations(text)
    tokens = _WORD_RE.findall(cleaned.lower())
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _run_deterministic_checks(
    paper: StructuredPaper,
    unified: UnifiedKnowledge,
    plan: ContentPlan,
    drafts: list[DraftUnit],
) -> tuple[DeterministicCheckResult, list[ReviewIssue]]:
    valid_locs = paper.valid_loc_ids()
    eq_map = paper.equation_by_id()
    fig_map = paper.figure_by_id()
    tbl_map = paper.table_by_id()
    plan_by_id: dict[str, PlannedUnit] = {u.unit_id: u for u in plan.units}

    expected_ukus = {u.uku_id for u in unified.units}
    covered_ukus: set[str] = set()
    primary_counts: Counter[str] = Counter()
    for unit in plan.units:
        primary_counts.update(unit.primary_uku_ids)
    duplicate_primary = sorted(uid for uid, count in primary_counts.items() if count > 1)

    invalid_refs: dict[str, list[str]] = {}
    missing_eqs: dict[str, list[str]] = {}
    missing_figs: dict[str, list[str]] = {}
    missing_tbls: dict[str, list[str]] = {}

    issues: list[ReviewIssue] = []
    issue_seq = 0

    def _next_issue_id() -> str:
        nonlocal issue_seq
        issue_seq += 1
        return f"DET-{issue_seq:03d}"

    for draft in drafts:
        covered_ukus.update(draft.covered_uku_ids)
        cited = list(dict.fromkeys([*draft.cited_source_locs, *_extract_inline_citations(draft.markdown)]))
        bad = [loc for loc in cited if loc not in valid_locs]
        if bad:
            invalid_refs[draft.unit_id] = bad
            issues.append(
                ReviewIssue(
                    issue_id=_next_issue_id(),
                    dimension="faithfulness",
                    severity="error",
                    unit_id=draft.unit_id,
                    description=f"Unit {draft.unit_id} contains invalid source references: {bad}",
                    evidence_locs=bad,
                    source="deterministic",
                )
            )

        planned = plan_by_id.get(draft.unit_id)
        if planned is None:
            continue

        unit_missing_eqs = [
            eid
            for eid in planned.equation_ids
            if not _equation_present(
                eid,
                eq_map[eid].number,
                eq_map[eid].latex,
                draft.markdown,
                used_equations=draft.used_equations,
            )
        ]
        if unit_missing_eqs:
            missing_eqs[draft.unit_id] = unit_missing_eqs
            issues.append(
                ReviewIssue(
                    issue_id=_next_issue_id(),
                    dimension="completeness",
                    severity="error",
                    unit_id=draft.unit_id,
                    description=f"Unit {draft.unit_id} omitted planned equations: {unit_missing_eqs}",
                    evidence_locs=unit_missing_eqs,
                    source="deterministic",
                )
            )

        unit_missing_figs = []
        for fid in planned.figure_ids:
            fig = fig_map[fid]
            present = (
                fid in draft.markdown
                or (fig.label and fig.label in draft.markdown)
                or any(url in draft.markdown for url in fig.image_urls)
            )
            if not present:
                unit_missing_figs.append(fid)
        if unit_missing_figs:
            missing_figs[draft.unit_id] = unit_missing_figs
            issues.append(
                ReviewIssue(
                    issue_id=_next_issue_id(),
                    dimension="completeness",
                    severity="warning",
                    unit_id=draft.unit_id,
                    description=f"Unit {draft.unit_id} did not explicitly reference planned figures: {unit_missing_figs}",
                    evidence_locs=unit_missing_figs,
                    source="deterministic",
                )
            )

        unit_missing_tbls = []
        for tid in planned.table_ids:
            tbl = tbl_map[tid]
            present = (
                tid in draft.markdown
                or (tbl.label and tbl.label in draft.markdown)
                or ("|" in draft.markdown and "---" in draft.markdown)
            )
            if not present:
                unit_missing_tbls.append(tid)
        if unit_missing_tbls:
            missing_tbls[draft.unit_id] = unit_missing_tbls
            issues.append(
                ReviewIssue(
                    issue_id=_next_issue_id(),
                    dimension="completeness",
                    severity="warning",
                    unit_id=draft.unit_id,
                    description=f"Unit {draft.unit_id} did not include planned tables: {unit_missing_tbls}",
                    evidence_locs=unit_missing_tbls,
                    source="deterministic",
                )
            )

    missing_ukus = sorted(expected_ukus - covered_ukus)
    if missing_ukus:
        issues.append(
            ReviewIssue(
                issue_id=_next_issue_id(),
                dimension="completeness",
                severity="error",
                unit_id=None,
                description=f"Unified Knowledge Units missing from drafts: {missing_ukus}",
                evidence_locs=[],
                source="deterministic",
            )
        )

    if duplicate_primary:
        issues.append(
            ReviewIssue(
                issue_id=_next_issue_id(),
                dimension="redundancy",
                severity="error",
                unit_id=None,
                description=f"UKUs assigned as primary in multiple units: {duplicate_primary}",
                evidence_locs=[],
                source="deterministic",
            )
        )

    shingle_map = [(d.unit_id, _shingles(d.markdown)) for d in drafts]
    overlap_pairs: list[dict[str, Any]] = []
    for i in range(len(shingle_map)):
        uid_a, sh_a = shingle_map[i]
        if len(sh_a) < 20:
            continue
        for j in range(i + 1, len(shingle_map)):
            uid_b, sh_b = shingle_map[j]
            if len(sh_b) < 20:
                continue
            overlap_ratio = round(len(sh_a & sh_b) / min(len(sh_a), len(sh_b)), 3)
            if overlap_ratio >= 0.25:
                overlap_pairs.append({"unit_a": uid_a, "unit_b": uid_b, "overlap_ratio": overlap_ratio})
                sev: IssueSeverity = "error" if overlap_ratio >= 0.45 else "warning"
                issues.append(
                    ReviewIssue(
                        issue_id=_next_issue_id(),
                        dimension="redundancy",
                        severity=sev,
                        unit_id=uid_b,
                        description=f"High 5-gram overlap ({overlap_ratio:.2f}) between {uid_a} and {uid_b}",
                        evidence_locs=[],
                        source="deterministic",
                    )
                )

    result = DeterministicCheckResult(
        missing_uku_ids=missing_ukus,
        duplicate_primary_uku_ids=duplicate_primary,
        invalid_source_refs=invalid_refs,
        missing_planned_equations=missing_eqs,
        missing_planned_figures=missing_figs,
        missing_planned_tables=missing_tbls,
        high_overlap_pairs=overlap_pairs,
    )
    return result, issues


def _is_self_negated_issue(description: str) -> bool:
    return bool(_SELF_NEGATED_ISSUE_RE.search(description.strip()))


def _parse_unit_llm_issues(
    raw_content: str,
    *,
    unit_id: str,
    prefix: str,
) -> list[ReviewIssue]:
    parsed = parse_json_response(raw_content)
    raw_issues = parsed.get("issues", [])
    if not isinstance(raw_issues, list):
        raise LLMValidationError(f"Stage 5 review response for {unit_id} 'issues' must be a list")

    valid_dims = {"completeness", "faithfulness", "redundancy"}
    valid_sevs = {"error", "warning"}
    issues: list[ReviewIssue] = []
    for item in raw_issues:
        if not isinstance(item, dict):
            raise LLMValidationError(f"Stage 5 issue entry for {unit_id} must be a JSON object")
        confirmed = item.get("confirmed", True)
        if not isinstance(confirmed, bool):
            raise LLMValidationError(
                f"Stage 5 issue 'confirmed' field for {unit_id} must be boolean: {item!r}"
            )
        dim = item.get("dimension")
        sev = item.get("severity")
        desc = item.get("description")
        ev = item.get("evidence_locs", [])
        if dim not in valid_dims or sev not in valid_sevs or not isinstance(desc, str) or not desc.strip():
            raise LLMValidationError(
                f"Stage 5 invalid unit issue fields for {unit_id}: {item!r}"
            )
        cleaned_desc = desc.strip()
        if not confirmed or _is_self_negated_issue(cleaned_desc):
            continue
        if not isinstance(ev, list):
            ev = []
        issue_idx = len(issues) + 1
        issues.append(
            ReviewIssue(
                issue_id=f"{prefix}-{unit_id}-{issue_idx:02d}",
                dimension=dim,
                severity=sev,
                unit_id=unit_id,
                description=cleaned_desc,
                evidence_locs=[str(x) for x in ev if isinstance(x, str) and x.strip()],
                source="llm",
            )
        )
    return issues


def _review_single_unit_with_llm(
    paper: StructuredPaper,
    unified: UnifiedKnowledge,
    planned_unit: PlannedUnit,
    draft: DraftUnit,
    llm: LLMClient,
    config: AppConfig,
    *,
    label_prefix: str,
) -> list[ReviewIssue]:
    materials = gather_unit_materials(paper, unified, planned_unit)
    messages = build_review_unit_messages(
        unit_id=draft.unit_id,
        unit_title=draft.title,
        draft_markdown=draft.markdown,
        assigned_ukus=materials["primary_ukus"],
        supporting_paragraphs=materials["supporting_paragraphs"],
        reference_ukus=materials["reference_ukus"],
        equations=materials["equations"],
        figures=materials["figures"],
        tables=materials["tables"],
        output_language=config.output_language,
    )
    _, issues = complete_with_retry(
        llm,
        messages,
        lambda resp: _parse_unit_llm_issues(
            resp.content,
            unit_id=draft.unit_id,
            prefix=label_prefix.upper(),
        ),
        config=config,
        json_mode=True,
        json_schema=REVIEW_UNIT_JSON_SCHEMA,
        schema_name="review_unit_issues",
        enable_thinking=config.llm_review_enable_thinking,
        stage="review",
        label=f"{label_prefix}-{draft.unit_id}",
        prompt_version=PROMPT_VERSIONS["review"],
        allow_cjk_source=" ".join(
            [paper.title, draft.markdown, *(p["text"] for p in materials["supporting_paragraphs"])]
        ),
    )
    return issues


def _parse_global_llm_response(
    raw_content: str,
) -> tuple[list[ReviewIssue], list[DimensionAssessment]]:
    parsed = parse_json_response(raw_content)

    raw_issues = parsed.get("issues", [])
    if not isinstance(raw_issues, list):
        raise LLMValidationError("Stage 5 global review 'issues' must be a list")

    issues: list[ReviewIssue] = []
    for idx, item in enumerate(raw_issues, start=1):
        if not isinstance(item, dict):
            raise LLMValidationError("Stage 5 global issue must be a JSON object")
        dim = item.get("dimension")
        sev = item.get("severity")
        desc = item.get("description")
        uid = item.get("unit_id")
        if dim not in {"coherence", "redundancy"} or sev not in {"error", "warning"} or not isinstance(desc, str) or not desc.strip():
            raise LLMValidationError(f"Stage 5 invalid global issue: {item!r}")
        issues.append(
            ReviewIssue(
                issue_id=f"GLB-{idx:02d}",
                dimension=dim,
                severity=sev,
                unit_id=uid if isinstance(uid, str) and uid.strip() else None,
                description=desc.strip(),
                evidence_locs=[],
                source="llm",
            )
        )

    raw_assessments = parsed.get("assessments", [])
    if not isinstance(raw_assessments, list):
        raise LLMValidationError("Stage 5 global review 'assessments' must be a list")

    assessments: list[DimensionAssessment] = []
    seen_dims: set[str] = set()
    for item in raw_assessments:
        if not isinstance(item, dict):
            continue
        dim = item.get("dimension")
        verdict = item.get("verdict")
        summary = item.get("summary")
        if dim in {"completeness", "faithfulness", "redundancy", "coherence"} and verdict in {"pass", "warning", "fail"} and isinstance(summary, str) and summary.strip():
            if dim not in seen_dims:
                seen_dims.add(dim)
                assessments.append(DimensionAssessment(dimension=dim, verdict=verdict, summary=summary.strip()))

    return issues, assessments


def _review_global_with_llm(
    paper: StructuredPaper,
    plan: ContentPlan,
    drafts: list[DraftUnit],
    det_result: DeterministicCheckResult,
    llm: LLMClient,
    config: AppConfig,
    *,
    unit_issues: list[ReviewIssue] | None = None,
    label: str = "global-coherence",
) -> tuple[list[ReviewIssue], list[DimensionAssessment]]:
    toc = [{"unit_id": u.unit_id, "title": u.title, "objective": u.objective} for u in plan.units]
    unit_summaries = [
        {"unit_id": d.unit_id, "title": d.title, "summary": d.context_summary}
        for d in drafts
    ]
    merged_terms: dict[str, str] = {}
    for d in drafts:
        merged_terms.update(d.defined_terms)
    unit_issues_summary = [
        {
            "unit_id": iss.unit_id,
            "dimension": iss.dimension,
            "severity": iss.severity,
            "description": iss.description,
        }
        for iss in (unit_issues or [])
    ]

    messages = build_review_global_messages(
        paper_title=paper.title,
        toc=toc,
        unit_summaries=unit_summaries,
        defined_terms=merged_terms,
        deterministic_summary=det_result.model_dump(mode="json"),
        unit_issues_summary=unit_issues_summary,
        output_language=config.output_language,
    )
    _, result = complete_with_retry(
        llm,
        messages,
        lambda resp: _parse_global_llm_response(resp.content),
        config=config,
        json_mode=True,
        json_schema=REVIEW_GLOBAL_JSON_SCHEMA,
        schema_name="review_global",
        stage="review",
        label=label,
        prompt_version=PROMPT_VERSIONS["review"],
        allow_cjk_source=paper.title,
    )
    return result


def _synthesize_dimension_summary(
    dim: ReviewDimension,
    verdict: str,
    dim_issues: list[ReviewIssue],
    output_language: str,
) -> str:
    err_count = sum(1 for i in dim_issues if i.severity == "error")
    warn_count = sum(1 for i in dim_issues if i.severity == "warning")
    units = list(dict.fromkeys(i.unit_id for i in dim_issues if i.unit_id))
    units_str = ", ".join(units)

    if output_language == "ko":
        if verdict == "pass":
            return "남은 이슈 없이 검증 기준을 충족합니다."
        if err_count > 0:
            unit_part = f" ({units_str})" if units_str else ""
            warn_part = f", 경고 {warn_count}건" if warn_count else ""
            return f"{dim} 차원에서 오류 {err_count}건{warn_part}이 남아 있습니다{unit_part}."
        unit_part = f" ({units_str})" if units_str else ""
        return f"{dim} 차원에서 경고 {warn_count}건이 기록되었습니다{unit_part}."

    if verdict == "pass":
        return "No issues remaining."
    if err_count > 0:
        unit_part = f" ({units_str})" if units_str else ""
        warn_part = f" and {warn_count} warning(s)" if warn_count else ""
        return f"{err_count} error(s){warn_part} remaining in {dim}{unit_part}."
    unit_part = f" ({units_str})" if units_str else ""
    return f"{warn_count} warning(s) recorded in {dim}{unit_part}."


def _build_final_assessments(
    base_assessments: list[DimensionAssessment],
    active_issues: list[ReviewIssue],
    *,
    output_language: str = "ko",
) -> list[DimensionAssessment]:
    base_by_dim = {a.dimension: a for a in base_assessments}
    dimensions: tuple[ReviewDimension, ...] = ("completeness", "faithfulness", "redundancy", "coherence")
    result: list[DimensionAssessment] = []
    for dim in dimensions:
        dim_issues = [i for i in active_issues if i.dimension == dim]
        if any(i.severity == "error" for i in dim_issues):
            verdict = "fail"
        elif any(i.severity == "warning" for i in dim_issues):
            verdict = "warning"
        else:
            verdict = "pass"
        base = base_by_dim.get(dim)
        if base is not None and base.verdict == verdict:
            summary = base.summary
        else:
            summary = _synthesize_dimension_summary(dim, verdict, dim_issues, output_language)
        result.append(DimensionAssessment(dimension=dim, verdict=verdict, summary=summary))
    return result


def run_review(
    paper: StructuredPaper,
    unified: UnifiedKnowledge,
    plan: ContentPlan,
    drafts: list[DraftUnit],
    llm: LLMClient,
    store: PaperStore,
    config: AppConfig,
) -> ReviewReport:
    """Execute Stage 5 (Content Review) with at most 1 targeted revision pass."""
    plan_by_id: dict[str, PlannedUnit] = {u.unit_id: u for u in plan.units}
    draft_by_id: dict[str, DraftUnit] = {d.unit_id: d for d in drafts}

    det_result, det_issues = _run_deterministic_checks(paper, unified, plan, drafts)

    unit_review_pairs = run_bounded(
        drafts,
        lambda d: (
            d.unit_id,
            _review_single_unit_with_llm(
                paper,
                unified,
                plan_by_id[d.unit_id],
                d,
                llm,
                config,
                label_prefix="unit",
            ),
        ),
        max_workers=config.llm_concurrency,
    )
    unit_llm_issues: dict[str, list[ReviewIssue]] = dict(unit_review_pairs)

    initial_unit_and_det_issues = [
        *det_issues,
        *(iss for uid in [d.unit_id for d in drafts] for iss in unit_llm_issues.get(uid, [])),
    ]
    global_issues, base_assessments = _review_global_with_llm(
        paper,
        plan,
        drafts,
        det_result,
        llm,
        config,
        unit_issues=initial_unit_and_det_issues,
    )

    initial_issues = [
        *initial_unit_and_det_issues,
        *global_issues,
    ]
    initial_error_count = sum(1 for iss in initial_issues if iss.severity == "error")

    error_unit_ids: list[str] = []
    for iss in initial_issues:
        if iss.severity == "error" and iss.unit_id and iss.unit_id in draft_by_id:
            if iss.unit_id not in error_unit_ids:
                error_unit_ids.append(iss.unit_id)

    revision_count = 0
    revised_unit_ids: list[str] = []
    final_det_result = det_result
    active_issues: list[ReviewIssue] = list(initial_issues)
    recorded_issues: list[ReviewIssue] = list(initial_issues)

    if error_unit_ids and MAX_REVISIONS >= 1:
        revision_count = 1
        revised_unit_ids = list(error_unit_ids)

        all_valid_ukus = {u.uku_id for u in unified.units}
        valid_locs = paper.valid_loc_ids()
        valid_eqs = set(paper.equation_by_id())
        valid_figs = set(paper.figure_by_id())
        valid_tbls = set(paper.table_by_id())

        toc = [{"unit_id": u.unit_id, "title": u.title, "objective": u.objective} for u in plan.units]
        error_set = set(revised_unit_ids)

        running_covered: list[dict[str, str]] = []
        running_terms: dict[str, str] = {}
        updated_drafts: list[DraftUnit] = []

        for draft in drafts:
            if draft.unit_id not in error_set:
                updated_drafts.append(draft)
                running_covered.append(
                    {"unit_id": draft.unit_id, "title": draft.title, "summary": draft.context_summary}
                )
                running_terms.update(draft.defined_terms)
                continue

            planned = plan_by_id[draft.unit_id]
            materials = gather_unit_materials(paper, unified, planned)
            unit_issues_payload = [
                iss.model_dump(mode="json")
                for iss in initial_issues
                if iss.unit_id == draft.unit_id and iss.severity == "error"
            ]
            ctx = WritingContext(
                full_toc=toc,
                covered_units=list(running_covered),
                defined_terms=dict(running_terms),
            )
            revise_messages = build_revise_messages(
                paper_title=paper.title,
                planned_unit=planned.model_dump(mode="json"),
                existing_markdown=draft.markdown,
                issues=unit_issues_payload,
                primary_ukus=materials["primary_ukus"],
                reference_ukus=materials["reference_ukus"],
                supporting_paragraphs=materials["supporting_paragraphs"],
                equations=materials["equations"],
                figures=materials["figures"],
                tables=materials["tables"],
                writing_context=ctx.model_dump(mode="json"),
                output_language=config.output_language,
            )
            _, (new_md, new_meta) = complete_with_retry(
                llm,
                revise_messages,
                lambda resp, u_id=draft.unit_id, req=set(planned.primary_uku_ids): parse_draft_output(
                    resp.content,
                    unit_id=u_id,
                    required_primary_ukus=req,
                    all_valid_ukus=all_valid_ukus,
                    valid_locs=valid_locs,
                    valid_eqs=valid_eqs,
                    valid_figs=valid_figs,
                    valid_tbls=valid_tbls,
                ),
                config=config,
                json_mode=False,
                stage="review",
                label=f"revise-{draft.unit_id}",
                prompt_version=PROMPT_VERSIONS["review"],
                allow_cjk_source=" ".join(
                    [paper.title, *(p["text"] for p in materials["supporting_paragraphs"])]
                ),
            )
            revised_draft = DraftUnit(
                paper_id=paper.paper_id,
                unit_id=draft.unit_id,
                title=draft.title,
                markdown=new_md,
                covered_uku_ids=new_meta.covered_uku_ids,
                cited_source_locs=new_meta.cited_source_locs,
                used_equations=new_meta.used_equations,
                used_figures=new_meta.used_figures,
                used_tables=new_meta.used_tables,
                context_summary=new_meta.context_summary,
                defined_terms=new_meta.defined_terms,
                revision_number=1,
            )
            store.save_draft_unit(revised_draft)
            updated_drafts.append(revised_draft)
            running_covered.append(
                {
                    "unit_id": revised_draft.unit_id,
                    "title": revised_draft.title,
                    "summary": revised_draft.context_summary,
                }
            )
            running_terms.update(revised_draft.defined_terms)

        final_md = assemble_final_markdown(paper, plan, updated_drafts, config.output_language)
        store.save_final_markdown(final_md)

        final_det_result, post_det_issues = _run_deterministic_checks(
            paper, unified, plan, updated_drafts
        )
        updated_by_id = {d.unit_id: d for d in updated_drafts}
        recheck_lists = run_bounded(
            revised_unit_ids,
            lambda uid: _review_single_unit_with_llm(
                paper,
                unified,
                plan_by_id[uid],
                updated_by_id[uid],
                llm,
                config,
                label_prefix="recheck",
            ),
            max_workers=config.llm_concurrency,
        )
        post_revised_unit_issues: list[ReviewIssue] = [
            iss for unit_issues in recheck_lists for iss in unit_issues
        ]

        kept_initial_unit_llm = [
            iss
            for uid in [d.unit_id for d in updated_drafts]
            if uid not in error_set
            for iss in unit_llm_issues.get(uid, [])
        ]
        post_unit_and_det_issues = [*post_det_issues, *post_revised_unit_issues, *kept_initial_unit_llm]
        post_global_issues, post_assessments = _review_global_with_llm(
            paper,
            plan,
            updated_drafts,
            final_det_result,
            llm,
            config,
            unit_issues=post_unit_and_det_issues,
            label="global-coherence-recheck",
        )
        base_assessments = post_assessments
        active_issues = [*post_unit_and_det_issues, *post_global_issues]

        active_error_keys = {
            (iss.unit_id, iss.dimension)
            for iss in active_issues
            if iss.severity == "error"
        }
        resolved_audit: list[ReviewIssue] = []
        for iss in initial_issues:
            if iss.unit_id in error_set and iss.severity == "error":
                if (iss.unit_id, iss.dimension) not in active_error_keys:
                    resolved_audit.append(iss.model_copy(update={"resolved_after_revision": True}))
        recorded_issues = [*resolved_audit, *active_issues]

    remaining_error_count = sum(1 for iss in active_issues if iss.severity == "error")
    remaining_warning_count = sum(1 for iss in active_issues if iss.severity == "warning")

    if remaining_error_count > 0:
        status = "issues_remaining"
    elif remaining_warning_count > 0:
        status = "passed_with_warnings"
    else:
        status = "passed"

    assessments = _build_final_assessments(
        base_assessments,
        active_issues,
        output_language=config.output_language,
    )
    report = ReviewReport(
        paper_id=paper.paper_id,
        status=status,
        revision_count=revision_count,
        revised_unit_ids=revised_unit_ids,
        deterministic_checks=final_det_result,
        assessments=assessments,
        issues=recorded_issues,
        initial_error_count=initial_error_count,
        remaining_error_count=remaining_error_count,
    )
    store.save_review_report(report)
    return report
