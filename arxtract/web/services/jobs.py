"""Sequential single-worker background job queue for ArXtract pipeline runs."""

from __future__ import annotations

import json
import re
import threading
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from arxtract.arxiv_html import parse_arxiv_url
from arxtract.config import AppConfig
from arxtract.pipeline import ArXtractPipeline
from arxtract.schemas import PaperManifest
from arxtract.storage import DEFAULT_VERSION_ID, STAGE_ORDER, PaperStore, _atomic_write_json, utc_now_iso
from arxtract.web.services.library import InvalidIdentifierError, validate_version_id

JobStatus = Literal["queued", "running", "completed", "failed", "cancelled"]
_ACTIVE_STATUSES: frozenset[str] = frozenset({"queued", "running"})
_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_VERSION_NUM_RE = re.compile(r"^v(\d+)$")


class InvalidJobRequestError(ValueError):
    """Raised when a job submission or lookup identifier is malformed."""


class DuplicateJobError(RuntimeError):
    """Raised when an active queued/running job already exists for the paper."""

    def __init__(self, paper_id: str, active_job_id: str) -> None:
        self.paper_id = paper_id
        self.active_job_id = active_job_id
        super().__init__(f"Active job {active_job_id} already exists for paper {paper_id}")


class JobNotFoundError(KeyError):
    """Raised when a job_id does not exist."""


class JobConflictError(RuntimeError):
    """Raised when a job state transition is not permitted."""

    def __init__(self, message: str, *, code: str = "job_not_cancellable") -> None:
        self.code = code
        super().__init__(message)


class JobRecord(BaseModel):
    """Persistent state of a single pipeline execution request."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    arxiv_input: str
    arxiv_id: str
    paper_id: str
    html_url: str
    version_id: str
    label: str | None = None
    force: bool = False
    status: JobStatus = "queued"
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    updated_at: str
    error_type: str | None = None
    error_message: str | None = None


PipelineRunner = Callable[[JobRecord, AppConfig], PaperManifest]


def _default_pipeline_runner(job: JobRecord, config: AppConfig) -> PaperManifest:
    pipeline = ArXtractPipeline(config)
    return pipeline.run(
        job.arxiv_input,
        version_id=job.version_id,
        label=job.label,
        force=job.force,
    )


def _new_job_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return f"job-{stamp}-{uuid.uuid4().hex[:6]}"


def _validate_job_id(job_id: str) -> str:
    cleaned = job_id.strip()
    if not cleaned or not _SAFE_JOB_ID_RE.match(cleaned) or cleaned in {".", ".."}:
        raise InvalidJobRequestError(f"Invalid job_id: {job_id!r}")
    return cleaned


def _latest_version_id(data_dir: Path, paper_id: str) -> str:
    versions = PaperStore.list_versions(data_dir, paper_id)
    if not versions:
        return DEFAULT_VERSION_ID

    def _sort_key(ver: str) -> tuple[int, int, str]:
        match = _VERSION_NUM_RE.match(ver)
        return (1, int(match.group(1)), ver) if match else (0, 0, ver)

    return max(versions, key=_sort_key)


class JobQueueService:
    """Single-process sequential job runner backed by atomic `jobs/jobs.json`."""

    def __init__(
        self,
        data_dir: Path,
        *,
        config: AppConfig | None = None,
        runner: PipelineRunner | None = None,
        max_history: int = 100,
    ) -> None:
        self.data_dir = Path(data_dir)
        base_config = config if config is not None else AppConfig.from_env()
        self.config = replace(base_config, data_dir=self.data_dir)
        self._runner: PipelineRunner = runner if runner is not None else _default_pipeline_runner
        self._max_history = max(1, max_history)
        self.jobs_path = self.data_dir / "jobs" / "jobs.json"

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._jobs: list[JobRecord] = []

        self._load_and_recover()

    def _load_and_recover(self) -> None:
        if not self.jobs_path.is_file():
            self._jobs = []
            return
        try:
            raw = json.loads(self.jobs_path.read_text(encoding="utf-8"))
            items = raw.get("jobs", []) if isinstance(raw, dict) else []
            loaded = [JobRecord.model_validate(item) for item in items]
        except (OSError, json.JSONDecodeError, ValidationError):
            self._jobs = []
            return

        now = utc_now_iso()
        dirty = False
        recovered: list[JobRecord] = []
        for job in loaded:
            if job.status == "running":
                dirty = True
                recovered.append(
                    job.model_copy(
                        update={
                            "status": "failed",
                            "finished_at": now,
                            "updated_at": now,
                            "error_type": "ServerRestarted",
                            "error_message": "서버가 재시작되어 이전 실행이 중단되었습니다. 다시 요청해 주세요.",
                        }
                    )
                )
            else:
                recovered.append(job)
        self._jobs = recovered
        self._trim_history_locked()
        if dirty:
            self._save_locked()

    def _trim_history_locked(self) -> None:
        if len(self._jobs) <= self._max_history:
            return
        active = [j for j in self._jobs if j.status in _ACTIVE_STATUSES]
        terminal = [j for j in self._jobs if j.status not in _ACTIVE_STATUSES]
        keep_terminal = max(0, self._max_history - len(active))
        trimmed_terminal = terminal[-keep_terminal:] if keep_terminal > 0 else []
        keep_ids = {j.job_id for j in active} | {j.job_id for j in trimmed_terminal}
        self._jobs = [j for j in self._jobs if j.job_id in keep_ids]

    def _save_locked(self) -> None:
        self._trim_history_locked()
        payload = {"jobs": [job.model_dump(mode="json") for job in self._jobs]}
        _atomic_write_json(self.jobs_path, payload)

    def _ensure_worker_locked(self) -> None:
        if self._stop_event.is_set():
            return
        if self._worker is not None and self._worker.is_alive():
            return
        worker = threading.Thread(
            target=self._worker_loop,
            name="arxtract-job-worker",
            daemon=True,
        )
        self._worker = worker
        worker.start()

    def start_if_pending(self) -> None:
        """Start background worker during app lifespan if queued jobs remain on disk."""
        with self._cond:
            self._stop_event.clear()
            if any(job.status == "queued" for job in self._jobs):
                self._ensure_worker_locked()
                self._cond.notify_all()

    def shutdown(self, timeout: float = 5.0) -> None:
        """Stop the background worker cleanly without hanging server shutdown."""
        with self._cond:
            self._stop_event.set()
            self._cond.notify_all()
            worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=timeout)

    def has_active_job(self, paper_id: str) -> str | None:
        """Return active job_id for paper_id if one is queued or running."""
        with self._lock:
            for job in self._jobs:
                if job.paper_id == paper_id and job.status in _ACTIVE_STATUSES:
                    return job.job_id
            return None

    def has_running_job(self) -> bool:
        """Return True if any pipeline job is currently running on the local worker."""
        with self._lock:
            return any(job.status == "running" for job in self._jobs)

    def active_paper_statuses(self) -> dict[str, tuple[str, str]]:
        """Return `{paper_id: (status, job_id)}` for all queued or running jobs."""
        with self._lock:
            return {
                job.paper_id: (job.status, job.job_id)
                for job in self._jobs
                if job.status in _ACTIVE_STATUSES
            }

    def submit_job(
        self,
        arxiv_input: str,
        *,
        new_version: bool = False,
        version_id: str | None = None,
        label: str | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Validate an arXiv URL/ID and enqueue a sequential pipeline job."""
        cleaned_input = arxiv_input.strip()
        if not cleaned_input:
            raise InvalidJobRequestError("arXiv URL 또는 논문 ID를 입력해 주세요.")
        try:
            arxiv_id, paper_id, html_url = parse_arxiv_url(cleaned_input)
        except ValueError as exc:
            raise InvalidJobRequestError(str(exc)) from exc

        cleaned_label: str | None = None
        if label is not None:
            stripped_label = label.strip()
            if stripped_label:
                if len(stripped_label) > 80:
                    raise InvalidJobRequestError("버전 라벨은 80자 이하로 입력해 주세요.")
                cleaned_label = stripped_label

        if version_id is not None and version_id.strip():
            try:
                target_version = validate_version_id(version_id)
            except InvalidIdentifierError as exc:
                raise InvalidJobRequestError(str(exc)) from exc
        elif new_version:
            target_version = PaperStore.next_version_id(self.data_dir, paper_id)
        else:
            target_version = _latest_version_id(self.data_dir, paper_id)

        with self._cond:
            active_id = self.has_active_job(paper_id)
            if active_id is not None:
                raise DuplicateJobError(paper_id, active_id)

            now = utc_now_iso()
            self._jobs = [
                existing
                for existing in self._jobs
                if not (
                    existing.paper_id == paper_id
                    and existing.version_id == target_version
                    and existing.status in {"failed", "cancelled"}
                )
            ]
            job = JobRecord(
                job_id=_new_job_id(),
                arxiv_input=cleaned_input,
                arxiv_id=arxiv_id,
                paper_id=paper_id,
                html_url=html_url,
                version_id=target_version,
                label=cleaned_label,
                force=bool(force),
                status="queued",
                created_at=now,
                updated_at=now,
            )
            self._jobs.append(job)
            self._save_locked()
            self._stop_event.clear()
            self._ensure_worker_locked()
            self._cond.notify_all()
            return self._enrich(job)

    def list_jobs(self) -> dict[str, Any]:
        """Return newest-first job summaries plus currently active job_id."""
        with self._lock:
            snapshot = list(reversed(self._jobs))
            active_id = next(
                (j.job_id for j in self._jobs if j.status == "running"),
                next((j.job_id for j in self._jobs if j.status == "queued"), None),
            )
        return {
            "jobs": [self._enrich(job) for job in snapshot],
            "active_job_id": active_id,
        }

    def get_job(self, job_id: str) -> dict[str, Any]:
        """Return enriched status for one job_id."""
        validated = _validate_job_id(job_id)
        with self._lock:
            for job in self._jobs:
                if job.job_id == validated:
                    snapshot = job.model_copy()
                    break
            else:
                raise JobNotFoundError(f"Job not found: {validated}")
        return self._enrich(snapshot)

    def retry_job(self, job_id: str) -> dict[str, Any]:
        """Re-enqueue a failed or cancelled job while preserving version and cached stages."""
        validated = _validate_job_id(job_id)
        with self._lock:
            target = next((job for job in self._jobs if job.job_id == validated), None)
            if target is None:
                raise JobNotFoundError(f"Job not found: {validated}")
            if target.status not in {"failed", "cancelled"}:
                raise JobConflictError(
                    f"Cannot retry job {validated} in status {target.status!r}",
                    code="job_not_retryable",
                )
            snapshot = target.model_copy()
        return self.submit_job(
            snapshot.arxiv_input,
            version_id=snapshot.version_id,
            label=snapshot.label,
            force=False,
        )

    def delete_job(self, job_id: str) -> None:
        """Delete a terminal (non-active) job record from the queue history."""
        validated = _validate_job_id(job_id)
        with self._lock:
            for idx, job in enumerate(self._jobs):
                if job.job_id == validated:
                    if job.status in _ACTIVE_STATUSES:
                        raise JobConflictError(
                            f"Cannot delete active job {validated} in status {job.status!r}",
                            code="job_active",
                        )
                    self._jobs.pop(idx)
                    self._save_locked()
                    return
            raise JobNotFoundError(f"Job not found: {validated}")

    def clear_finished_jobs(self) -> int:
        """Remove all completed, failed, and cancelled jobs while keeping active ones."""
        with self._lock:
            before = len(self._jobs)
            self._jobs = [job for job in self._jobs if job.status in _ACTIVE_STATUSES]
            removed = before - len(self._jobs)
            if removed > 0:
                self._save_locked()
            return removed

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        """Cancel a queued job; running or terminal jobs cannot be cancelled."""
        validated = _validate_job_id(job_id)
        with self._cond:
            for idx, job in enumerate(self._jobs):
                if job.job_id == validated:
                    if job.status != "queued":
                        raise JobConflictError(
                            f"Cannot cancel job {validated} in status {job.status!r}"
                        )
                    now = utc_now_iso()
                    updated = job.model_copy(
                        update={
                            "status": "cancelled",
                            "finished_at": now,
                            "updated_at": now,
                        }
                    )
                    self._jobs[idx] = updated
                    self._save_locked()
                    snapshot = updated.model_copy()
                    break
            else:
                raise JobNotFoundError(f"Job not found: {validated}")
        return self._enrich(snapshot)

    def retry_job(self, job_id: str) -> dict[str, Any]:
        """Re-enqueue a failed or cancelled job while preserving version and cached stages."""
        validated = _validate_job_id(job_id)
        with self._lock:
            target = next((job for job in self._jobs if job.job_id == validated), None)
            if target is None:
                raise JobNotFoundError(f"Job not found: {validated}")
            if target.status not in {"failed", "cancelled"}:
                raise JobConflictError(
                    f"Cannot retry job {validated} in status {target.status!r}",
                    code="job_not_retryable",
                )
            snapshot = target.model_copy()
        return self.submit_job(
            snapshot.arxiv_input,
            version_id=snapshot.version_id,
            label=snapshot.label,
            force=False,
        )

    def delete_job(self, job_id: str) -> None:
        """Delete a terminal (non-active) job record from the queue history."""
        validated = _validate_job_id(job_id)
        with self._lock:
            for idx, job in enumerate(self._jobs):
                if job.job_id == validated:
                    if job.status in _ACTIVE_STATUSES:
                        raise JobConflictError(
                            f"Cannot delete active job {validated} in status {job.status!r}",
                            code="job_active",
                        )
                    self._jobs.pop(idx)
                    self._save_locked()
                    return
            raise JobNotFoundError(f"Job not found: {validated}")

    def clear_finished_jobs(self) -> int:
        """Remove all completed, failed, and cancelled jobs while keeping active ones."""
        with self._lock:
            before = len(self._jobs)
            self._jobs = [job for job in self._jobs if job.status in _ACTIVE_STATUSES]
            removed = before - len(self._jobs)
            if removed > 0:
                self._save_locked()
            return removed

    def _enrich(self, job: JobRecord) -> dict[str, Any]:
        store = PaperStore(self.data_dir, job.paper_id, version_id=job.version_id)
        stages: dict[str, str] = {}
        current_stage: str | None = None
        if store.manifest_path.is_file():
            try:
                manifest = store.load_manifest()
                stages = {
                    stage: manifest.stages[stage].status
                    for stage in STAGE_ORDER
                    if stage in manifest.stages
                }
            except (OSError, json.JSONDecodeError, ValidationError):
                stages = {}

        running_stage = next((s for s in STAGE_ORDER if stages.get(s) == "running"), None)
        failed_stage = next((s for s in STAGE_ORDER if stages.get(s) == "failed"), None)
        completed_stages = [s for s in STAGE_ORDER if stages.get(s) == "completed"]
        if running_stage is not None:
            current_stage = running_stage
        elif job.status == "failed" and failed_stage is not None:
            current_stage = failed_stage
        elif completed_stages:
            current_stage = completed_stages[-1]

        paper_title: str | None = None
        if store.structured_paper_path.is_file():
            try:
                raw_paper = json.loads(store.structured_paper_path.read_text(encoding="utf-8"))
                if isinstance(raw_paper, dict) and isinstance(raw_paper.get("title"), str):
                    paper_title = raw_paper["title"]
            except (OSError, json.JSONDecodeError):
                paper_title = None

        readable = bool(
            paper_title is not None
            and store.final_markdown_path.is_file()
            and store.final_markdown_path.stat().st_size > 0
        )

        data = job.model_dump(mode="json")
        data.update(
            {
                "paper_title": paper_title,
                "stages": stages,
                "current_stage": current_stage,
                "readable": readable,
            }
        )
        return data

    def _next_queued_job_locked(self) -> tuple[int, JobRecord] | None:
        for idx, job in enumerate(self._jobs):
            if job.status == "queued":
                return idx, job
        return None

    def _update_job_status(
        self,
        job_id: str,
        *,
        status: JobStatus,
        started_at: str | None = None,
        finished_at: str | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
    ) -> None:
        with self._lock:
            now = utc_now_iso()
            for idx, job in enumerate(self._jobs):
                if job.job_id == job_id:
                    updates: dict[str, Any] = {
                        "status": status,
                        "updated_at": now,
                        "error_type": error_type,
                        "error_message": error_message,
                    }
                    if started_at is not None:
                        updates["started_at"] = started_at
                    if finished_at is not None:
                        updates["finished_at"] = finished_at
                    self._jobs[idx] = job.model_copy(update=updates)
                    self._save_locked()
                    return

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._stop_event.is_set() and self._next_queued_job_locked() is None:
                    self._cond.wait(timeout=0.5)
                if self._stop_event.is_set():
                    return
                picked = self._next_queued_job_locked()
                if picked is None:
                    continue
                idx, queued_job = picked
                now = utc_now_iso()
                running_job = queued_job.model_copy(
                    update={
                        "status": "running",
                        "started_at": now,
                        "updated_at": now,
                        "error_type": None,
                        "error_message": None,
                    }
                )
                self._jobs[idx] = running_job
                self._save_locked()
                job_snapshot = running_job.model_copy()

            try:
                self._runner(job_snapshot, self.config)
            except Exception as exc:
                self._update_job_status(
                    job_snapshot.job_id,
                    status="failed",
                    finished_at=utc_now_iso(),
                    error_type=type(exc).__name__,
                    error_message=str(exc)[:500],
                )
            else:
                self._update_job_status(
                    job_snapshot.job_id,
                    status="completed",
                    finished_at=utc_now_iso(),
                )
