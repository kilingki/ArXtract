"""Strict Pydantic v2 schemas for source papers, stage artifacts, and manifests."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _require_non_empty_str(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must be non-empty")
    return stripped


def _clean_str_list(values: list[str], field_name: str) -> list[str]:
    cleaned: list[str] = []
    for item in values:
        s = item.strip()
        if not s:
            raise ValueError(f"{field_name} must not contain blank items")
        cleaned.append(s)
    return cleaned


# ---------------------------------------------------------------------------
# Parsed Source Paper Schema
# ---------------------------------------------------------------------------


class BibEntry(BaseModel):
    """Bibliography entry from arXiv HTML."""

    bib_id: str
    label: str = ""
    text: str


class CrossRef(BaseModel):
    """Internal cross-reference found inside body text."""

    ref_id: str
    target_id: str
    text: str
    ref_type: str = "ref"


class Equation(BaseModel):
    """Display equation parsed from LaTeXML markup."""

    eq_id: str
    number: str | None = None
    latex: str
    section_id: str
    context_loc_id: str | None = None


class Figure(BaseModel):
    """Figure parsed from LaTeXML markup."""

    fig_id: str
    label: str = ""
    caption: str = ""
    image_urls: list[str] = Field(default_factory=list)
    section_id: str


class Table(BaseModel):
    """Table parsed from LaTeXML markup."""

    table_id: str
    label: str = ""
    caption: str = ""
    rows: list[list[str]] = Field(default_factory=list)
    markdown_table: str = ""
    section_id: str


class Paragraph(BaseModel):
    """Paragraph or structured block (theorem, proof, list, algorithm) with stable loc_id."""

    loc_id: str
    section_id: str
    text: str
    block_type: str = "para"
    ref_targets: list[str] = Field(default_factory=list)
    citation_keys: list[str] = Field(default_factory=list)
    equation_ids: list[str] = Field(default_factory=list)


class Section(BaseModel):
    """Hierarchical section or subsection in reading order."""

    section_id: str
    level: int = Field(ge=1)
    number: str | None = None
    title: str
    parent_id: str | None = None
    path: list[str] = Field(default_factory=list)
    paragraphs: list[Paragraph] = Field(default_factory=list)
    subsection_ids: list[str] = Field(default_factory=list)


class StructuredPaper(BaseModel):
    """Deterministic structured representation of an arXiv HTML paper."""

    schema_version: str = "1.0"
    paper_id: str
    arxiv_id: str
    source_url: str
    html_url: str
    title: str
    authors: list[str] = Field(default_factory=list)
    abstract_paragraphs: list[Paragraph] = Field(default_factory=list)
    sections: list[Section] = Field(default_factory=list)
    equations: list[Equation] = Field(default_factory=list)
    figures: list[Figure] = Field(default_factory=list)
    tables: list[Table] = Field(default_factory=list)
    cross_refs: list[CrossRef] = Field(default_factory=list)
    references: list[BibEntry] = Field(default_factory=list)

    def paragraph_by_loc(self) -> dict[str, Paragraph]:
        mapping: dict[str, Paragraph] = {}
        for para in self.abstract_paragraphs:
            mapping[para.loc_id] = para
        for sec in self.sections:
            for para in sec.paragraphs:
                mapping[para.loc_id] = para
        return mapping

    def section_by_id(self) -> dict[str, Section]:
        return {sec.section_id: sec for sec in self.sections}

    def equation_by_id(self) -> dict[str, Equation]:
        return {eq.eq_id: eq for eq in self.equations}

    def figure_by_id(self) -> dict[str, Figure]:
        return {fig.fig_id: fig for fig in self.figures}

    def table_by_id(self) -> dict[str, Table]:
        return {tbl.table_id: tbl for tbl in self.tables}

    def valid_loc_ids(self) -> set[str]:
        ids: set[str] = set()
        if self.abstract_paragraphs:
            ids.add("abstract")
        for para in self.abstract_paragraphs:
            ids.add(para.loc_id)
        for sec in self.sections:
            ids.add(sec.section_id)
            for para in sec.paragraphs:
                ids.add(para.loc_id)
        for eq in self.equations:
            ids.add(eq.eq_id)
        for fig in self.figures:
            ids.add(fig.fig_id)
        for tbl in self.tables:
            ids.add(tbl.table_id)
        return ids


# ---------------------------------------------------------------------------
# Stage 1: Knowledge Extraction
# ---------------------------------------------------------------------------

KnowledgeCategory = Literal[
    "problem_motivation",
    "background_definition",
    "prior_limitation",
    "core_contribution",
    "method_architecture",
    "math_formulation",
    "experiment_setup",
    "experiment_result",
    "limitation_assumption",
]

ClaimType = Literal[
    "paper_claim",
    "background_fact",
    "experimental_finding",
    "limitation",
]


class ExtractedKnowledgeUnit(BaseModel):
    """Independent knowledge unit extracted from one source chunk."""

    model_config = ConfigDict(extra="forbid")

    eku_id: str
    chunk_id: str
    section_id: str
    category: KnowledgeCategory
    topic: str
    title: str
    summary: str
    key_points: list[str] = Field(default_factory=list)
    equations: list[str] = Field(default_factory=list)
    figures: list[str] = Field(default_factory=list)
    tables: list[str] = Field(default_factory=list)
    source_locs: list[str] = Field(min_length=1)
    evidence_quotes: list[str] = Field(default_factory=list)
    claim_type: ClaimType

    @field_validator("eku_id", "chunk_id", "section_id", "topic", "title", "summary")
    @classmethod
    def _non_empty(cls, v: str, info) -> str:
        return _require_non_empty_str(v, info.field_name)

    @field_validator("source_locs")
    @classmethod
    def _non_empty_locs(cls, v: list[str]) -> list[str]:
        cleaned = _clean_str_list(v, "source_locs")
        if not cleaned:
            raise ValueError("source_locs must contain at least one location ID")
        return cleaned


class ExtractedKnowledge(BaseModel):
    """Stage 1 artifact containing all extracted units across all chunks."""

    schema_version: str = "1.0"
    paper_id: str
    chunk_count: int = Field(ge=1)
    units: list[ExtractedKnowledgeUnit] = Field(min_length=1)


# ---------------------------------------------------------------------------
# Stage 2: Knowledge Integration
# ---------------------------------------------------------------------------

RelationType = Literal[
    "prerequisite_of",
    "implements",
    "evaluates",
    "contrasts_with",
    "supports",
    "limits",
    "uses_equation",
]


class KnowledgeRelation(BaseModel):
    """Typed relationship between two unified knowledge units."""

    model_config = ConfigDict(extra="forbid")

    from_id: str
    to_id: str
    relation: RelationType
    description: str

    @field_validator("from_id", "to_id", "description")
    @classmethod
    def _non_empty(cls, v: str, info) -> str:
        return _require_non_empty_str(v, info.field_name)


class UnifiedKnowledgeUnit(BaseModel):
    """Globally merged knowledge unit preserving complementary aspects and provenance."""

    model_config = ConfigDict(extra="forbid")

    uku_id: str
    category: KnowledgeCategory
    topic: str
    title: str
    summary: str
    detailed_points: list[str] = Field(default_factory=list)
    complementary_aspects: list[str] = Field(default_factory=list)
    claim_type: ClaimType
    source_eku_ids: list[str] = Field(min_length=1)
    source_locs: list[str] = Field(min_length=1)
    equations: list[str] = Field(default_factory=list)
    figures: list[str] = Field(default_factory=list)
    tables: list[str] = Field(default_factory=list)
    evidence_quotes: list[str] = Field(default_factory=list)

    @field_validator("uku_id", "topic", "title", "summary")
    @classmethod
    def _non_empty(cls, v: str, info) -> str:
        return _require_non_empty_str(v, info.field_name)

    @field_validator("source_eku_ids", "source_locs")
    @classmethod
    def _non_empty_lists(cls, v: list[str], info) -> list[str]:
        cleaned = _clean_str_list(v, info.field_name)
        if not cleaned:
            raise ValueError(f"{info.field_name} must not be empty")
        return cleaned


class UnifiedKnowledge(BaseModel):
    """Stage 2 artifact containing unified units, global relations, and merge groups."""

    schema_version: str = "1.0"
    paper_id: str
    units: list[UnifiedKnowledgeUnit] = Field(min_length=1)
    relations: list[KnowledgeRelation] = Field(default_factory=list)
    merge_groups: list[dict[str, Any]] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage 3: Content Planning
# ---------------------------------------------------------------------------

DepthLevel = Literal["overview", "detailed", "deep_dive"]


class GlossaryEntry(BaseModel):
    """Key term introduced in the learning plan."""

    model_config = ConfigDict(extra="forbid")

    term: str
    definition_hint: str
    introduced_in_unit: str

    @field_validator("term", "definition_hint", "introduced_in_unit")
    @classmethod
    def _non_empty(cls, v: str, info) -> str:
        return _require_non_empty_str(v, info.field_name)


class PlannedUnit(BaseModel):
    """Single learning unit assigned in the pedagogical content plan."""

    model_config = ConfigDict(extra="forbid")

    unit_id: str
    title: str
    objective: str
    depth: DepthLevel
    primary_uku_ids: list[str] = Field(min_length=1)
    reference_uku_ids: list[str] = Field(default_factory=list)
    equation_ids: list[str] = Field(default_factory=list)
    figure_ids: list[str] = Field(default_factory=list)
    table_ids: list[str] = Field(default_factory=list)
    pedagogical_notes: str
    source_order_rationale: str

    @field_validator("unit_id", "title", "objective", "pedagogical_notes", "source_order_rationale")
    @classmethod
    def _non_empty(cls, v: str, info) -> str:
        return _require_non_empty_str(v, info.field_name)


class ContentPlan(BaseModel):
    """Stage 3 artifact defining the learning-optimized document structure."""

    schema_version: str = "1.0"
    paper_id: str
    learning_goal: str
    target_audience: str
    prerequisites: list[str] = Field(default_factory=list)
    glossary: list[GlossaryEntry] = Field(default_factory=list)
    units: list[PlannedUnit] = Field(min_length=1)

    @field_validator("learning_goal", "target_audience")
    @classmethod
    def _non_empty(cls, v: str, info) -> str:
        return _require_non_empty_str(v, info.field_name)


# ---------------------------------------------------------------------------
# Stage 4: Content Writing
# ---------------------------------------------------------------------------


class WritingContext(BaseModel):
    """Compressed running context shared across sequential unit writing calls."""

    full_toc: list[dict[str, str]] = Field(default_factory=list)
    covered_units: list[dict[str, str]] = Field(default_factory=list)
    defined_terms: dict[str, str] = Field(default_factory=dict)


class DraftMeta(BaseModel):
    """Structured footer metadata emitted alongside unit Markdown."""

    model_config = ConfigDict(extra="forbid")

    covered_uku_ids: list[str] = Field(min_length=1)
    cited_source_locs: list[str] = Field(default_factory=list)
    used_equations: list[str] = Field(default_factory=list)
    used_figures: list[str] = Field(default_factory=list)
    used_tables: list[str] = Field(default_factory=list)
    context_summary: str
    defined_terms: dict[str, str] = Field(default_factory=dict)

    @field_validator("context_summary")
    @classmethod
    def _non_empty(cls, v: str, info) -> str:
        return _require_non_empty_str(v, info.field_name)


class DraftUnit(BaseModel):
    """Stage 4 per-unit draft artifact."""

    schema_version: str = "1.0"
    paper_id: str
    unit_id: str
    title: str
    markdown: str
    covered_uku_ids: list[str] = Field(min_length=1)
    cited_source_locs: list[str] = Field(default_factory=list)
    used_equations: list[str] = Field(default_factory=list)
    used_figures: list[str] = Field(default_factory=list)
    used_tables: list[str] = Field(default_factory=list)
    context_summary: str
    defined_terms: dict[str, str] = Field(default_factory=dict)
    revision_number: int = Field(default=0, ge=0, le=1)

    @field_validator("unit_id", "title", "markdown", "context_summary")
    @classmethod
    def _non_empty(cls, v: str, info) -> str:
        return _require_non_empty_str(v, info.field_name)


# ---------------------------------------------------------------------------
# Stage 5: Content Review
# ---------------------------------------------------------------------------

ReviewDimension = Literal["completeness", "faithfulness", "redundancy", "coherence"]
IssueSeverity = Literal["error", "warning"]


class ReviewIssue(BaseModel):
    """Specific issue identified during deterministic or LLM verification."""

    issue_id: str
    dimension: ReviewDimension
    severity: IssueSeverity
    unit_id: str | None = None
    description: str
    evidence_locs: list[str] = Field(default_factory=list)
    source: Literal["deterministic", "llm"]
    resolved_after_revision: bool = False


class DeterministicCheckResult(BaseModel):
    """Programmatic verification metrics across UKUs, citations, and media."""

    missing_uku_ids: list[str] = Field(default_factory=list)
    duplicate_primary_uku_ids: list[str] = Field(default_factory=list)
    invalid_source_refs: dict[str, list[str]] = Field(default_factory=dict)
    missing_planned_equations: dict[str, list[str]] = Field(default_factory=dict)
    missing_planned_figures: dict[str, list[str]] = Field(default_factory=dict)
    missing_planned_tables: dict[str, list[str]] = Field(default_factory=dict)
    high_overlap_pairs: list[dict[str, Any]] = Field(default_factory=list)


class DimensionAssessment(BaseModel):
    """Overall evaluation for one of the four review dimensions."""

    dimension: ReviewDimension
    verdict: Literal["pass", "warning", "fail"]
    summary: str


class ReviewReport(BaseModel):
    """Stage 5 final verification report."""

    schema_version: str = "1.0"
    paper_id: str
    status: Literal["passed", "passed_with_warnings", "issues_remaining"]
    revision_count: int = Field(default=0, ge=0, le=1)
    revised_unit_ids: list[str] = Field(default_factory=list)
    deterministic_checks: DeterministicCheckResult
    assessments: list[DimensionAssessment] = Field(default_factory=list)
    issues: list[ReviewIssue] = Field(default_factory=list)
    initial_error_count: int = Field(default=0, ge=0)
    remaining_error_count: int = Field(default=0, ge=0)


# ---------------------------------------------------------------------------
# Observability & Manifest
# ---------------------------------------------------------------------------


class LLMCallRecord(BaseModel):
    """Execution telemetry for a single LLM API call."""

    stage: str
    label: str
    prompt_version: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    duration_sec: float
    finish_reason: str | None = None


class StageError(BaseModel):
    """Structured failure record for a pipeline stage."""

    error_type: str
    message: str
    detail: str | None = None


class StageRunRecord(BaseModel):
    """Execution status and provenance for one pipeline stage."""

    stage: str
    status: Literal["pending", "running", "completed", "failed", "invalidated"] = "pending"
    started_at: str | None = None
    finished_at: str | None = None
    duration_sec: float | None = None
    prompt_version: str | None = None
    model_config_snapshot: dict[str, Any] = Field(default_factory=dict)
    input_hash: str | None = None
    output_hash: str | None = None
    llm_call_count: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    artifacts: list[str] = Field(default_factory=list)
    invalidation_reason: str | None = None
    error: StageError | None = None


class PaperManifest(BaseModel):
    """Per-paper execution manifest tracking all stages and LLM calls."""

    schema_version: str = "1.0"
    paper_id: str
    version_id: str = "v1"
    forked_from: str | None = None
    label: str | None = None
    arxiv_url: str
    created_at: str
    updated_at: str
    stages: dict[str, StageRunRecord] = Field(default_factory=dict)
    llm_calls: list[LLMCallRecord] = Field(default_factory=list)
