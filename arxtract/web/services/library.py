"""Read-only library service over local PaperStore artifacts."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from pydantic import ValidationError

from arxtract.schemas import (
    ContentPlan,
    PaperManifest,
    ReviewReport,
    StructuredPaper,
)
from arxtract.storage import STAGE_ORDER, PaperStore

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class InvalidIdentifierError(ValueError):
    """Raised when a user-supplied paper_id or loc_id fails safety checks."""


class PaperNotFoundError(FileNotFoundError):
    """Raised when the requested paper directory or manifest does not exist."""


class PaperNotReadyError(RuntimeError):
    """Raised when a paper exists but lacks required reader/export artifacts."""


class SourceLocNotFoundError(KeyError):
    """Raised when a loc_id does not exist in StructuredPaper."""


def validate_paper_id(paper_id: str) -> str:
    """Validate that paper_id is a safe single path segment."""
    cleaned = paper_id.strip()
    if not cleaned or not _SAFE_ID_RE.match(cleaned) or cleaned in {".", ".."}:
        raise InvalidIdentifierError(f"Invalid paper_id: {paper_id!r}")
    return cleaned


def validate_version_id(version_id: str) -> str:
    """Validate that version_id is a safe single path segment."""
    cleaned = version_id.strip()
    if not cleaned or not _SAFE_ID_RE.match(cleaned) or cleaned in {".", ".."}:
        raise InvalidIdentifierError(f"Invalid version_id: {version_id!r}")
    return cleaned


@dataclass(frozen=True)
class PaperBundle:
    """Loaded paper artifacts needed for web reading and export."""

    store: PaperStore
    version_id: str
    manifest: PaperManifest
    paper: StructuredPaper
    plan: ContentPlan | None
    review: ReviewReport | None
    final_markdown: str
    versions: tuple[dict[str, Any], ...] = ()


def _section_path_str(paper: StructuredPaper, section_id: str) -> str:
    if section_id == "abstract":
        return "Abstract"
    sec = paper.section_by_id().get(section_id)
    if sec is None:
        return section_id
    return " > ".join(sec.path) if sec.path else sec.title


def resolve_source_loc(paper: StructuredPaper, loc_id: str) -> dict[str, Any]:
    """Resolve any valid loc_id against StructuredPaper into a JSON-serializable payload."""
    cleaned = loc_id.strip()
    if not cleaned:
        raise InvalidIdentifierError("Empty loc_id")

    if cleaned == "abstract" and paper.abstract_paragraphs:
        return {
            "kind": "section",
            "loc_id": "abstract",
            "title": "Abstract",
            "number": None,
            "section_path": "Abstract",
            "text": "\n\n".join(p.text for p in paper.abstract_paragraphs),
        }

    para = paper.paragraph_by_loc().get(cleaned)
    if para is not None:
        return {
            "kind": "paragraph",
            "loc_id": para.loc_id,
            "section_id": para.section_id,
            "section_path": _section_path_str(paper, para.section_id),
            "block_type": para.block_type,
            "text": para.text,
            "equation_ids": para.equation_ids,
        }

    eq = paper.equation_by_id().get(cleaned)
    if eq is not None:
        return {
            "kind": "equation",
            "loc_id": eq.eq_id,
            "number": eq.number,
            "latex": eq.latex,
            "section_id": eq.section_id,
            "section_path": _section_path_str(paper, eq.section_id),
            "context_loc_id": eq.context_loc_id,
        }

    fig = paper.figure_by_id().get(cleaned)
    if fig is not None:
        return {
            "kind": "figure",
            "loc_id": fig.fig_id,
            "label": fig.label,
            "caption": fig.caption,
            "image_urls": fig.image_urls,
            "section_id": fig.section_id,
            "section_path": _section_path_str(paper, fig.section_id),
        }

    tbl = paper.table_by_id().get(cleaned)
    if tbl is not None:
        return {
            "kind": "table",
            "loc_id": tbl.table_id,
            "label": tbl.label,
            "caption": tbl.caption,
            "markdown_table": tbl.markdown_table,
            "section_id": tbl.section_id,
            "section_path": _section_path_str(paper, tbl.section_id),
        }

    sec = paper.section_by_id().get(cleaned)
    if sec is not None:
        snippet = "\n\n".join(p.text for p in sec.paragraphs[:2]) if sec.paragraphs else ""
        return {
            "kind": "section",
            "loc_id": sec.section_id,
            "title": sec.title,
            "number": sec.number,
            "section_path": _section_path_str(paper, sec.section_id),
            "text": snippet,
        }

    raise SourceLocNotFoundError(f"Unknown loc_id: {loc_id!r}")


def build_cited_sources_map(
    paper: StructuredPaper,
    loc_ids: Iterable[str],
) -> dict[str, dict[str, Any]]:
    """Collect resolved source payloads for all cited loc_ids (for offline HTML)."""
    sources: dict[str, dict[str, Any]] = {}
    for loc_id in loc_ids:
        if loc_id in sources:
            continue
        try:
            sources[loc_id] = resolve_source_loc(paper, loc_id)
        except (InvalidIdentifierError, SourceLocNotFoundError):
            continue
    return sources


class PaperLibrary:
    """Scans and serves paper artifacts stored under `<data_dir>/papers/`."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.papers_dir = self.data_dir / "papers"

    def _store_for(self, paper_id: str) -> PaperStore:
        validated = validate_paper_id(paper_id)
        return PaperStore(self.data_dir, validated)

    def _try_load_optional(self, loader: Any) -> Any | None:
        try:
            return loader()
        except (OSError, json.JSONDecodeError, ValidationError):
            return None

    def _discover_version_stores(self, paper_id: str) -> list[PaperStore]:
        versions = PaperStore.list_versions(self.data_dir, paper_id)
        if versions:
            return [PaperStore(self.data_dir, paper_id, version_id=ver) for ver in versions]
        paper_root = self.papers_dir / paper_id
        if (
            (paper_root / "manifest.json").is_file()
            or (paper_root / "source" / "structured_paper.json").is_file()
            or (paper_root / "content" / "final.md").is_file()
        ):
            return [PaperStore.from_legacy_dir(self.data_dir, paper_id)]
        return []

    def _summarize_version_store(
        self,
        store: PaperStore,
    ) -> tuple[
        PaperManifest | None,
        StructuredPaper | None,
        ContentPlan | None,
        ReviewReport | None,
        dict[str, Any],
    ] | None:
        manifest = self._try_load_optional(store.load_manifest) if store.manifest_path.is_file() else None
        paper = (
            self._try_load_optional(store.load_structured_paper)
            if store.structured_paper_path.is_file()
            else None
        )
        plan = self._try_load_optional(store.load_plan) if store.plan_path.is_file() else None
        review = (
            self._try_load_optional(store.load_review_report)
            if store.review_report_path.is_file()
            else None
        )
        final_exists = store.final_markdown_path.is_file() and store.final_markdown_path.stat().st_size > 0
        readable = bool(paper is not None and final_exists)

        if not store.manifest_path.is_file() and paper is None and not final_exists:
            return None

        stages = (
            {stage: manifest.stages[stage].status for stage in STAGE_ORDER if stage in manifest.stages}
            if manifest is not None
            else {}
        )
        summary = {
            "version_id": store.version_id,
            "label": manifest.label if manifest is not None else None,
            "forked_from": manifest.forked_from if manifest is not None else None,
            "unit_count": len(plan.units) if plan is not None else 0,
            "review_status": review.status if review is not None else None,
            "remaining_error_count": review.remaining_error_count if review is not None else None,
            "readable": readable,
            "has_cached_pdf": store.export_pdf_path.is_file(),
            "created_at": manifest.created_at if manifest is not None else "",
            "updated_at": manifest.updated_at if manifest is not None else "",
            "stages": stages,
            "corrupted": bool(store.manifest_path.is_file() and manifest is None),
        }
        return manifest, paper, plan, review, summary

    def _resolve_store(
        self,
        paper_id: str,
        version_id: str | None = None,
    ) -> tuple[PaperStore, list[dict[str, Any]]]:
        pid = validate_paper_id(paper_id)
        requested_ver = validate_version_id(version_id) if version_id is not None else None
        stores = self._discover_version_stores(pid)
        if not stores:
            raise PaperNotFoundError(f"Paper not found: {paper_id}")

        records: list[tuple[PaperStore, dict[str, Any]]] = []
        for st in stores:
            summarized = self._summarize_version_store(st)
            if summarized is not None:
                records.append((st, summarized[4]))

        if not records:
            raise PaperNotFoundError(f"Paper not found: {paper_id}")

        records.sort(key=lambda pair: (pair[1]["updated_at"], pair[0].version_id), reverse=True)
        version_summaries = [summary for _, summary in records]

        if requested_ver is not None:
            for st, _ in records:
                if st.version_id == requested_ver:
                    return st, version_summaries
            raise PaperNotFoundError(f"Version {requested_ver!r} not found for paper {paper_id}")

        readable_records = [pair for pair in records if pair[1]["readable"]]
        selected_store = readable_records[0][0] if readable_records else records[0][0]
        return selected_store, version_summaries

    def list_papers(self) -> list[dict[str, Any]]:
        """List all valid paper folders under data_dir/papers sorted by updated_at desc."""
        if not self.papers_dir.is_dir():
            return []

        items: list[dict[str, Any]] = []
        for entry in self.papers_dir.iterdir():
            if not entry.is_dir():
                continue
            name = entry.name
            if not _SAFE_ID_RE.match(name) or name in {".", ".."}:
                continue

            stores = self._discover_version_stores(name)
            if not stores:
                continue

            version_entries: list[
                tuple[
                    PaperStore,
                    PaperManifest | None,
                    StructuredPaper | None,
                    dict[str, Any],
                ]
            ] = []
            for st in stores:
                summarized = self._summarize_version_store(st)
                if summarized is None:
                    continue
                manifest, paper, _plan, _review, summary = summarized
                version_entries.append((st, manifest, paper, summary))

            if not version_entries:
                continue

            version_entries.sort(
                key=lambda row: (row[3]["updated_at"], row[0].version_id),
                reverse=True,
            )
            readable_entries = [row for row in version_entries if row[3]["readable"]]
            default_store, default_manifest, default_paper, default_summary = (
                readable_entries[0] if readable_entries else version_entries[0]
            )
            paper_meta = default_paper or next((row[2] for row in version_entries if row[2] is not None), None)
            manifest_meta = default_manifest or next((row[1] for row in version_entries if row[1] is not None), None)

            items.append(
                {
                    "paper_id": name,
                    "version_id": default_store.version_id,
                    "version_label": default_summary["label"],
                    "version_count": len(version_entries),
                    "versions": [row[3] for row in version_entries],
                    "arxiv_id": paper_meta.arxiv_id if paper_meta is not None else name.replace("_", "/"),
                    "arxiv_url": (
                        manifest_meta.arxiv_url
                        if manifest_meta is not None
                        else (paper_meta.html_url if paper_meta else "")
                    ),
                    "title": paper_meta.title if paper_meta is not None else name,
                    "authors": paper_meta.authors if paper_meta is not None else [],
                    "unit_count": default_summary["unit_count"],
                    "review_status": default_summary["review_status"],
                    "remaining_error_count": default_summary["remaining_error_count"],
                    "readable": default_summary["readable"],
                    "has_cached_pdf": default_summary["has_cached_pdf"],
                    "created_at": default_summary["created_at"],
                    "updated_at": default_summary["updated_at"],
                    "stages": default_summary["stages"],
                    "corrupted": default_summary["corrupted"],
                }
            )

        items.sort(key=lambda item: (item["updated_at"], item["paper_id"]), reverse=True)
        return items

    def load_bundle(self, paper_id: str, version_id: str | None = None) -> PaperBundle:
        """Load complete artifacts required to render or export a paper version."""
        store, version_summaries = self._resolve_store(paper_id, version_id)
        if not store.version_dir.is_dir() or not store.manifest_path.is_file():
            raise PaperNotFoundError(f"Paper not found: {paper_id}")

        try:
            manifest = store.load_manifest()
        except (OSError, json.JSONDecodeError, ValidationError) as exc:
            raise PaperNotReadyError(f"Manifest is unreadable for {paper_id}: {exc}") from exc

        if not store.structured_paper_path.is_file() or not store.final_markdown_path.is_file():
            raise PaperNotReadyError(f"Paper {paper_id} has not completed write stage")

        try:
            paper = store.load_structured_paper()
            final_markdown = store.load_final_markdown()
        except (OSError, json.JSONDecodeError, ValidationError) as exc:
            raise PaperNotReadyError(f"Paper artifacts are invalid for {paper_id}: {exc}") from exc

        if not final_markdown.strip():
            raise PaperNotReadyError(f"Paper {paper_id} final.md is empty")

        plan = self._try_load_optional(store.load_plan) if store.plan_path.is_file() else None
        review = (
            self._try_load_optional(store.load_review_report)
            if store.review_report_path.is_file()
            else None
        )
        return PaperBundle(
            store=store,
            version_id=store.version_id,
            manifest=manifest,
            paper=paper,
            plan=plan,
            review=review,
            final_markdown=final_markdown,
            versions=tuple(version_summaries),
        )

    def get_paper_detail(self, paper_id: str, version_id: str | None = None) -> dict[str, Any]:
        """Return paper metadata, stage status, plan TOC/glossary, and review summary."""
        store, version_summaries = self._resolve_store(paper_id, version_id)
        if not store.version_dir.is_dir() or not store.manifest_path.is_file():
            raise PaperNotFoundError(f"Paper not found: {paper_id}")

        manifest = store.load_manifest()
        paper = (
            self._try_load_optional(store.load_structured_paper)
            if store.structured_paper_path.is_file()
            else None
        )
        plan = self._try_load_optional(store.load_plan) if store.plan_path.is_file() else None
        review = (
            self._try_load_optional(store.load_review_report)
            if store.review_report_path.is_file()
            else None
        )
        final_exists = store.final_markdown_path.is_file() and store.final_markdown_path.stat().st_size > 0
        readable = bool(paper is not None and final_exists)

        return {
            "paper_id": store.paper_id,
            "version_id": store.version_id,
            "version_label": manifest.label,
            "forked_from": manifest.forked_from,
            "versions": version_summaries,
            "arxiv_id": paper.arxiv_id if paper is not None else store.paper_id.replace("_", "/"),
            "arxiv_url": manifest.arxiv_url,
            "html_url": paper.html_url if paper is not None else manifest.arxiv_url,
            "title": paper.title if paper is not None else store.paper_id,
            "authors": paper.authors if paper is not None else [],
            "readable": readable,
            "created_at": manifest.created_at,
            "updated_at": manifest.updated_at,
            "stages": {
                stage: {
                    "status": rec.status,
                    "duration_sec": rec.duration_sec,
                    "llm_call_count": rec.llm_call_count,
                    "total_tokens": rec.total_tokens,
                }
                for stage, rec in manifest.stages.items()
            },
            "plan": (
                {
                    "learning_goal": plan.learning_goal,
                    "target_audience": plan.target_audience,
                    "prerequisites": plan.prerequisites,
                    "glossary": [g.model_dump(mode="json") for g in plan.glossary],
                    "units": [
                        {
                            "unit_id": u.unit_id,
                            "title": u.title,
                            "objective": u.objective,
                            "depth": u.depth,
                        }
                        for u in plan.units
                    ],
                }
                if plan is not None
                else None
            ),
            "review": (
                {
                    "status": review.status,
                    "revision_count": review.revision_count,
                    "initial_error_count": review.initial_error_count,
                    "remaining_error_count": review.remaining_error_count,
                    "assessments": [a.model_dump(mode="json") for a in review.assessments],
                }
                if review is not None
                else None
            ),
        }

    def get_source_loc(
        self,
        paper_id: str,
        loc_id: str,
        version_id: str | None = None,
    ) -> dict[str, Any]:
        """Load StructuredPaper for paper_id (and optional version_id) and resolve loc_id."""
        store, _ = self._resolve_store(paper_id, version_id)
        if not store.version_dir.is_dir() or not store.manifest_path.is_file():
            raise PaperNotFoundError(f"Paper not found: {paper_id}")
        if not store.structured_paper_path.is_file():
            raise PaperNotReadyError(f"StructuredPaper missing for {paper_id}")
        paper = store.load_structured_paper()
        return resolve_source_loc(paper, loc_id)
