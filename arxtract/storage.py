"""Atomic file-based artifact storage, manifest management, and downstream invalidation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from arxtract.schemas import (
    ContentPlan,
    DraftUnit,
    ExtractedKnowledge,
    PaperManifest,
    ReviewReport,
    StageRunRecord,
    StructuredPaper,
    UnifiedKnowledge,
)

STAGE_ORDER: tuple[str, ...] = ("parse", "extract", "integrate", "plan", "write", "review")
DEFAULT_VERSION_ID = "v1"
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_VERSION_NUM_RE = re.compile(r"^v(\d+)$")


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def compute_hash(*parts: Any) -> str:
    """Compute a deterministic SHA-256 hex digest over JSON-serializable inputs."""
    hasher = hashlib.sha256()
    for part in parts:
        serialized = json.dumps(part, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
        hasher.update(serialized.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def _validate_safe_segment(value: str, label: str) -> str:
    if not value or not _SAFE_ID_RE.match(value) or value in {".", ".."}:
        raise ValueError(f"Unsafe {label}: {value!r}")
    return value


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def _atomic_write_json(path: Path, data: Any) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    _atomic_write_text(path, text)


class PaperStore:
    """File-based artifact repository for a single paper version with shared figure assets."""

    def __init__(
        self,
        data_dir: Path,
        paper_id: str,
        version_id: str = DEFAULT_VERSION_ID,
        *,
        _legacy_flat: bool = False,
    ) -> None:
        _validate_safe_segment(paper_id, "paper_id")
        _validate_safe_segment(version_id, "version_id")
        self.data_dir = Path(data_dir)
        self.paper_id = paper_id
        self.version_id = version_id
        self.paper_root_dir = self.data_dir / "papers" / paper_id
        self.version_dir = (
            self.paper_root_dir if _legacy_flat else (self.paper_root_dir / "versions" / version_id)
        )
        self.paper_dir = self.version_dir
        self.source_dir = self.version_dir / "source"
        self.knowledge_dir = self.version_dir / "knowledge"
        self.knowledge_cache_dir = self.knowledge_dir / ".cache"
        self.content_dir = self.version_dir / "content"
        self.drafts_dir = self.content_dir / "drafts"
        self.review_dir = self.version_dir / "review"
        self.assets_dir = self.paper_root_dir / "assets"

        self.manifest_path = self.version_dir / "manifest.json"
        self.raw_html_path = self.source_dir / "raw.html"
        self.structured_paper_path = self.source_dir / "structured_paper.json"
        self.extracted_path = self.knowledge_dir / "extracted.json"
        self.unified_path = self.knowledge_dir / "unified.json"
        self.plan_path = self.content_dir / "plan.json"
        self.final_markdown_path = self.content_dir / "final.md"
        self.export_pdf_path = self.content_dir / "export.pdf"
        self.export_pdf_hash_path = self.content_dir / "export.pdf.sha256"
        self.review_report_path = self.review_dir / "report.json"

    @classmethod
    def from_legacy_dir(cls, data_dir: Path, paper_id: str) -> PaperStore:
        """Construct a read-only/legacy store pointing at a flat `papers/<paper_id>/` directory."""
        return cls(data_dir, paper_id, version_id=DEFAULT_VERSION_ID, _legacy_flat=True)

    @classmethod
    def list_versions(cls, data_dir: Path, paper_id: str) -> list[str]:
        """List sorted valid version IDs under `papers/<paper_id>/versions/`."""
        _validate_safe_segment(paper_id, "paper_id")
        versions_dir = Path(data_dir) / "papers" / paper_id / "versions"
        if not versions_dir.is_dir():
            return []
        versions = [
            entry.name
            for entry in versions_dir.iterdir()
            if entry.is_dir() and _SAFE_ID_RE.match(entry.name) and entry.name not in {".", ".."}
        ]
        versions.sort()
        return versions

    @classmethod
    def next_version_id(cls, data_dir: Path, paper_id: str) -> str:
        """Compute the next sequential `v<N>` version identifier for a paper."""
        existing = cls.list_versions(data_dir, paper_id)
        max_num = 0
        for ver in existing:
            match = _VERSION_NUM_RE.match(ver)
            if match:
                max_num = max(max_num, int(match.group(1)))
        return f"v{max_num + 1}" if max_num > 0 or existing else DEFAULT_VERSION_ID

    @classmethod
    def has_legacy_flat_layout(cls, data_dir: Path, paper_id: str) -> bool:
        """Return True when a paper still uses the legacy flat layout without `versions/`."""
        _validate_safe_segment(paper_id, "paper_id")
        root = Path(data_dir) / "papers" / paper_id
        return (root / "manifest.json").is_file() and not (root / "versions").exists()

    @classmethod
    def migrate_legacy_paper(
        cls,
        data_dir: Path,
        paper_id: str,
        *,
        version_id: str = DEFAULT_VERSION_ID,
    ) -> PaperStore:
        """Migrate a flat `papers/<paper_id>/` directory into `versions/<version_id>/`, keeping `assets/` shared."""
        target = cls(data_dir, paper_id, version_id=version_id)
        if not cls.has_legacy_flat_layout(data_dir, paper_id):
            return target
        target.version_dir.mkdir(parents=True, exist_ok=True)
        for item_name in ("manifest.json", "source", "knowledge", "content", "review"):
            src = target.paper_root_dir / item_name
            dst = target.version_dir / item_name
            if src.exists() and not dst.exists():
                shutil.move(str(src), str(dst))
        if target.manifest_path.is_file():
            raw = json.loads(target.manifest_path.read_text(encoding="utf-8"))
            manifest = PaperManifest.model_validate(raw)
            if manifest.version_id != version_id:
                manifest.version_id = version_id
                _atomic_write_json(target.manifest_path, manifest.model_dump(mode="json"))
        return target

    def fork_from(self, source: PaperStore, *, label: str | None = None) -> PaperManifest:
        """Create this version as an independent copy of an existing version store."""
        if not source.manifest_path.is_file():
            raise FileNotFoundError(
                f"Source version '{source.version_id}' not found for paper {source.paper_id}"
            )
        if self.manifest_path.exists():
            raise FileExistsError(
                f"Target version '{self.version_id}' already exists for paper {self.paper_id}"
            )

        self.ensure_dirs()
        for folder_name in ("source", "knowledge", "review"):
            src_dir = source.version_dir / folder_name
            dst_dir = self.version_dir / folder_name
            if src_dir.is_dir():
                shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)

        if source.content_dir.is_dir():
            shutil.copytree(
                source.content_dir,
                self.content_dir,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("export.pdf", "export.pdf.sha256"),
            )

        manifest = source.load_manifest().model_copy(
            update={
                "version_id": self.version_id,
                "forked_from": source.version_id,
                "label": label,
                "created_at": utc_now_iso(),
            }
        )
        self.save_manifest(manifest)
        return manifest

    def ensure_dirs(self) -> None:
        for directory in (
            self.source_dir,
            self.knowledge_dir,
            self.drafts_dir,
            self.review_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def rel_path(self, path: Path) -> str:
        return path.relative_to(self.version_dir).as_posix()

    def load_or_init_manifest(self, arxiv_url: str, *, label: str | None = None) -> PaperManifest:
        self.ensure_dirs()
        if self.manifest_path.is_file():
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            manifest = PaperManifest.model_validate(raw)
            if arxiv_url and manifest.arxiv_url != arxiv_url:
                manifest.arxiv_url = arxiv_url
            manifest.version_id = self.version_id
            if label is not None:
                manifest.label = label
            for stage in STAGE_ORDER:
                manifest.stages.setdefault(stage, StageRunRecord(stage=stage))
            return manifest
        now = utc_now_iso()
        manifest = PaperManifest(
            paper_id=self.paper_id,
            version_id=self.version_id,
            label=label,
            arxiv_url=arxiv_url,
            created_at=now,
            updated_at=now,
            stages={stage: StageRunRecord(stage=stage) for stage in STAGE_ORDER},
        )
        self.save_manifest(manifest)
        return manifest

    def load_manifest(self) -> PaperManifest:
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found for paper {self.paper_id}: {self.manifest_path}")
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return PaperManifest.model_validate(raw)

    def save_manifest(self, manifest: PaperManifest) -> None:
        manifest.updated_at = utc_now_iso()
        _atomic_write_json(self.manifest_path, manifest.model_dump(mode="json"))

    def is_stage_reusable(
        self,
        manifest: PaperManifest,
        stage_name: str,
        expected_input_hash: str,
    ) -> bool:
        record = manifest.stages.get(stage_name)
        if record is None or record.status != "completed":
            return False
        if record.input_hash != expected_input_hash or not record.output_hash:
            return False
        if not record.artifacts:
            return False
        return all((self.paper_dir / rel).is_file() for rel in record.artifacts)

    def _clear_stage_artifacts(self, stage_name: str) -> None:
        if stage_name == "parse":
            self.raw_html_path.unlink(missing_ok=True)
            self.structured_paper_path.unlink(missing_ok=True)
        elif stage_name == "extract":
            self.extracted_path.unlink(missing_ok=True)
            self.clear_stage_cache("extract")
        elif stage_name == "integrate":
            self.unified_path.unlink(missing_ok=True)
            self.clear_stage_cache("integrate")
        elif stage_name == "plan":
            self.plan_path.unlink(missing_ok=True)
        elif stage_name == "write":
            if self.drafts_dir.is_dir():
                for draft_file in self.drafts_dir.glob("*.json"):
                    draft_file.unlink(missing_ok=True)
            self.final_markdown_path.unlink(missing_ok=True)
            self.export_pdf_path.unlink(missing_ok=True)
            self.export_pdf_hash_path.unlink(missing_ok=True)
        elif stage_name == "review":
            self.review_report_path.unlink(missing_ok=True)

    def clear_drafts(self) -> None:
        if self.drafts_dir.is_dir():
            for draft_file in self.drafts_dir.glob("*.json"):
                draft_file.unlink(missing_ok=True)

    def invalidate_downstream(self, manifest: PaperManifest, stage_name: str, reason: str) -> list[str]:
        """Invalidate and remove artifacts of all stages strictly after stage_name."""
        if stage_name not in STAGE_ORDER:
            raise ValueError(f"Unknown stage name: {stage_name!r}")
        idx = STAGE_ORDER.index(stage_name)
        invalidated: list[str] = []
        for downstream in STAGE_ORDER[idx + 1 :]:
            self._clear_stage_artifacts(downstream)
            prev = manifest.stages.get(downstream)
            if prev is None or prev.status != "pending":
                manifest.stages[downstream] = StageRunRecord(
                    stage=downstream,
                    status="invalidated",
                    invalidation_reason=reason,
                )
                invalidated.append(downstream)
        if invalidated:
            self.save_manifest(manifest)
        return invalidated

    # ---- Typed save/load helpers ----

    def save_raw_html(self, html: str) -> Path:
        _atomic_write_text(self.raw_html_path, html)
        return self.raw_html_path

    def load_raw_html(self) -> str:
        return self.raw_html_path.read_text(encoding="utf-8")

    def save_structured_paper(self, paper: StructuredPaper) -> Path:
        _atomic_write_json(self.structured_paper_path, paper.model_dump(mode="json"))
        return self.structured_paper_path

    def load_structured_paper(self) -> StructuredPaper:
        raw = json.loads(self.structured_paper_path.read_text(encoding="utf-8"))
        return StructuredPaper.model_validate(raw)

    def save_extracted(self, extracted: ExtractedKnowledge) -> Path:
        _atomic_write_json(self.extracted_path, extracted.model_dump(mode="json"))
        return self.extracted_path

    def load_extracted(self) -> ExtractedKnowledge:
        raw = json.loads(self.extracted_path.read_text(encoding="utf-8"))
        return ExtractedKnowledge.model_validate(raw)

    def save_unified(self, unified: UnifiedKnowledge) -> Path:
        _atomic_write_json(self.unified_path, unified.model_dump(mode="json"))
        return self.unified_path

    def load_unified(self) -> UnifiedKnowledge:
        raw = json.loads(self.unified_path.read_text(encoding="utf-8"))
        return UnifiedKnowledge.model_validate(raw)

    def save_plan(self, plan: ContentPlan) -> Path:
        _atomic_write_json(self.plan_path, plan.model_dump(mode="json"))
        return self.plan_path

    def load_plan(self) -> ContentPlan:
        raw = json.loads(self.plan_path.read_text(encoding="utf-8"))
        return ContentPlan.model_validate(raw)

    def draft_path(self, unit_id: str) -> Path:
        _validate_safe_segment(unit_id, "unit_id")
        return self.drafts_dir / f"{unit_id}.json"

    def save_draft_unit(self, draft: DraftUnit) -> Path:
        path = self.draft_path(draft.unit_id)
        _atomic_write_json(path, draft.model_dump(mode="json"))
        return path

    def load_draft_units(self, unit_ids: list[str] | None = None) -> list[DraftUnit]:
        if unit_ids is not None:
            paths = [self.draft_path(uid) for uid in unit_ids]
        else:
            paths = sorted(self.drafts_dir.glob("*.json"))
        drafts: list[DraftUnit] = []
        for path in paths:
            raw = json.loads(path.read_text(encoding="utf-8"))
            drafts.append(DraftUnit.model_validate(raw))
        return drafts

    def save_final_markdown(self, markdown: str) -> Path:
        _atomic_write_text(self.final_markdown_path, markdown)
        self.export_pdf_path.unlink(missing_ok=True)
        self.export_pdf_hash_path.unlink(missing_ok=True)
        return self.final_markdown_path

    def load_final_markdown(self) -> str:
        return self.final_markdown_path.read_text(encoding="utf-8")

    def asset_path(self, filename: str) -> Path:
        _validate_safe_segment(filename, "asset filename")
        return self.assets_dir / filename

    def save_asset_bytes(self, filename: str, data: bytes) -> Path:
        path = self.asset_path(filename)
        _atomic_write_bytes(path, data)
        return path

    def save_export_pdf(self, pdf_bytes: bytes, content_hash: str) -> Path:
        _atomic_write_bytes(self.export_pdf_path, pdf_bytes)
        _atomic_write_text(self.export_pdf_hash_path, content_hash + "\n")
        return self.export_pdf_path

    def load_cached_export_pdf(self, expected_hash: str) -> bytes | None:
        if not (self.export_pdf_path.is_file() and self.export_pdf_hash_path.is_file()):
            return None
        stored_hash = self.export_pdf_hash_path.read_text(encoding="utf-8").strip()
        if stored_hash != expected_hash:
            return None
        return self.export_pdf_path.read_bytes()

    def save_review_report(self, report: ReviewReport) -> Path:
        _atomic_write_json(self.review_report_path, report.model_dump(mode="json"))
        return self.review_report_path

    def load_review_report(self) -> ReviewReport:
        raw = json.loads(self.review_report_path.read_text(encoding="utf-8"))
        return ReviewReport.model_validate(raw)

    # ---- Intermediate per-chunk / per-batch stage cache ----

    def stage_cache_dir(self, stage_name: str) -> Path:
        _validate_safe_segment(stage_name, "stage_name")
        return self.knowledge_cache_dir / stage_name

    def stage_cache_path(self, stage_name: str, cache_key: str) -> Path:
        _validate_safe_segment(cache_key, "cache_key")
        return self.stage_cache_dir(stage_name) / f"{cache_key}.json"

    def load_stage_cache(self, stage_name: str, cache_key: str) -> dict[str, Any] | None:
        path = self.stage_cache_path(stage_name, cache_key)
        if not path.is_file():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return raw if isinstance(raw, dict) else None

    def save_stage_cache(self, stage_name: str, cache_key: str, payload: dict[str, Any]) -> Path:
        path = self.stage_cache_path(stage_name, cache_key)
        _atomic_write_json(path, payload)
        return path

    def clear_stage_cache(self, stage_name: str) -> None:
        cache_dir = self.stage_cache_dir(stage_name)
        if cache_dir.is_dir():
            for cache_file in cache_dir.glob("*.json"):
                cache_file.unlink(missing_ok=True)
