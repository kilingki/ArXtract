"""5-stage pipeline orchestrator with caching, downstream invalidation, and observability."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from arxtract.arxiv_html import fetch_arxiv_html, parse_arxiv_html, parse_arxiv_url
from arxtract.config import AppConfig
from arxtract.llm import LLMClient, OpenAICompatibleLLMClient
from arxtract.prompts import PROMPT_VERSIONS
from arxtract.schemas import PaperManifest, StageError, StageRunRecord
from arxtract.stages.extract import run_extract
from arxtract.stages.integrate import run_integrate
from arxtract.stages.plan import run_plan
from arxtract.stages.review import run_review
from arxtract.stages.write import run_write
from arxtract.storage import DEFAULT_VERSION_ID, STAGE_ORDER, PaperStore, compute_hash, utc_now_iso


class StageExecutionError(RuntimeError):
    """Raised when a pipeline stage fails after recording failure state in manifest."""

    def __init__(self, stage: str, cause: Exception) -> None:
        self.stage = stage
        self.cause = cause
        super().__init__(f"Stage '{stage}' failed ({type(cause).__name__}): {cause}")


class ArXtractPipeline:
    """Orchestrates deterministic HTML parsing and the 5 LLM stages."""

    def __init__(self, config: AppConfig, llm_client: LLMClient | None = None) -> None:
        self.config = config
        self._injected_llm = llm_client

    def _stage_input_hash(
        self,
        stage_name: str,
        *,
        arxiv_id: str,
        html_url: str,
        html_file: Path | None,
        manifest: PaperManifest,
    ) -> str:
        if stage_name == "parse":
            if html_file is not None:
                raw_bytes = html_file.read_bytes()
                return compute_hash(
                    {
                        "arxiv_id": arxiv_id,
                        "html_url": html_url,
                        "html_sha256": compute_hash(raw_bytes.decode("utf-8", errors="replace")),
                    }
                )
            return compute_hash({"arxiv_id": arxiv_id, "html_url": html_url})

        model_fp = self.config.model_fingerprint()
        if stage_name == "extract":
            return compute_hash(
                manifest.stages["parse"].output_hash,
                PROMPT_VERSIONS["extract"],
                self.config.output_language,
                self.config.chunk_max_chars,
                model_fp,
            )
        if stage_name == "integrate":
            return compute_hash(
                manifest.stages["extract"].output_hash,
                PROMPT_VERSIONS["integrate"],
                self.config.output_language,
                self.config.integrate_batch_max_units,
                self.config.integrate_batch_max_chars,
                model_fp,
            )
        if stage_name == "plan":
            return compute_hash(
                manifest.stages["integrate"].output_hash,
                PROMPT_VERSIONS["plan"],
                self.config.output_language,
                model_fp,
            )
        if stage_name == "write":
            return compute_hash(
                manifest.stages["plan"].output_hash,
                PROMPT_VERSIONS["write"],
                self.config.output_language,
                model_fp,
            )
        if stage_name == "review":
            return compute_hash(
                manifest.stages["write"].output_hash,
                PROMPT_VERSIONS["review"],
                self.config.output_language,
                model_fp,
            )
        raise ValueError(f"Unknown stage: {stage_name!r}")

    def run(
        self,
        arxiv_url_or_id: str,
        *,
        from_stage: str | None = None,
        to_stage: str | None = None,
        force: bool = False,
        html_file: Path | None = None,
        version_id: str | None = None,
        fork_from: str | None = None,
        label: str | None = None,
    ) -> PaperManifest:
        """Run the pipeline (or a stage slice) for an arXiv paper."""
        if from_stage is not None and from_stage not in STAGE_ORDER:
            raise ValueError(f"Invalid from_stage {from_stage!r}; expected one of {STAGE_ORDER}")
        if to_stage is not None and to_stage not in STAGE_ORDER:
            raise ValueError(f"Invalid to_stage {to_stage!r}; expected one of {STAGE_ORDER}")

        start_idx = 0 if from_stage is None else STAGE_ORDER.index(from_stage)
        end_idx = len(STAGE_ORDER) - 1 if to_stage is None else STAGE_ORDER.index(to_stage)
        if start_idx > end_idx:
            raise ValueError(f"from_stage ({from_stage}) cannot come after to_stage ({to_stage})")

        if html_file is not None and not html_file.is_file():
            raise FileNotFoundError(f"Local HTML file not found: {html_file}")

        arxiv_id, paper_id, html_url = parse_arxiv_url(arxiv_url_or_id)
        if PaperStore.has_legacy_flat_layout(self.config.data_dir, paper_id):
            PaperStore.migrate_legacy_paper(self.config.data_dir, paper_id)

        if fork_from is not None:
            target_version = version_id or PaperStore.next_version_id(self.config.data_dir, paper_id)
            source_store = PaperStore(self.config.data_dir, paper_id, version_id=fork_from)
            store = PaperStore(self.config.data_dir, paper_id, version_id=target_version)
            manifest = store.fork_from(source_store, label=label)
        else:
            target_version = version_id or DEFAULT_VERSION_ID
            store = PaperStore(self.config.data_dir, paper_id, version_id=target_version)
            manifest = store.load_or_init_manifest(html_url, label=label)

        owns_llm = self._injected_llm is None
        llm: LLMClient = (
            self._injected_llm
            if self._injected_llm is not None
            else OpenAICompatibleLLMClient(self.config)
        )

        # Verify prerequisite stages when starting mid-pipeline.
        for pre_idx in range(start_idx):
            pre_stage = STAGE_ORDER[pre_idx]
            pre_rec = manifest.stages.get(pre_stage)
            if (
                pre_rec is None
                or pre_rec.status != "completed"
                or not pre_rec.artifacts
                or not all((store.paper_dir / rel).is_file() for rel in pre_rec.artifacts)
            ):
                raise RuntimeError(
                    f"Cannot start from stage '{STAGE_ORDER[start_idx]}': "
                    f"prerequisite stage '{pre_stage}' is not completed."
                )

        upstream_ran = False
        try:
            for idx in range(start_idx, end_idx + 1):
                stage_name = STAGE_ORDER[idx]
                expected_in_hash = self._stage_input_hash(
                    stage_name,
                    arxiv_id=arxiv_id,
                    html_url=html_url,
                    html_file=html_file,
                    manifest=manifest,
                )

                should_run = (
                    upstream_ran
                    or (force and idx == start_idx)
                    or not store.is_stage_reusable(manifest, stage_name, expected_in_hash)
                )
                if not should_run:
                    continue

                upstream_ran = True
                if force and idx == start_idx and stage_name in {"extract", "integrate"}:
                    store.clear_stage_cache(stage_name)
                store.invalidate_downstream(
                    manifest,
                    stage_name,
                    reason=f"Upstream stage '{stage_name}' re-executed",
                )

                prompt_ver = None if stage_name == "parse" else PROMPT_VERSIONS[stage_name]
                model_snapshot: dict[str, Any] = (
                    {} if stage_name == "parse" else self.config.model_fingerprint()
                )
                record = StageRunRecord(
                    stage=stage_name,
                    status="running",
                    started_at=utc_now_iso(),
                    prompt_version=prompt_ver,
                    model_config_snapshot=model_snapshot,
                    input_hash=expected_in_hash,
                )
                manifest.stages[stage_name] = record
                store.save_manifest(manifest)

                llm.drain_records()
                t0 = time.perf_counter()
                try:
                    output_hash, artifacts = self._execute_stage(
                        stage_name,
                        arxiv_id=arxiv_id,
                        paper_id=paper_id,
                        source_url=arxiv_url_or_id,
                        html_url=html_url,
                        html_file=html_file,
                        store=store,
                        llm=llm,
                    )
                except Exception as exc:
                    calls = llm.drain_records()
                    manifest.llm_calls.extend(calls)
                    record.status = "failed"
                    record.finished_at = utc_now_iso()
                    record.duration_sec = round(time.perf_counter() - t0, 3)
                    record.llm_call_count = len(calls)
                    record.prompt_tokens = sum(c.prompt_tokens or 0 for c in calls)
                    record.completion_tokens = sum(c.completion_tokens or 0 for c in calls)
                    record.total_tokens = sum(c.total_tokens or 0 for c in calls)
                    record.error = StageError(
                        error_type=type(exc).__name__,
                        message=str(exc),
                    )
                    manifest.stages[stage_name] = record
                    store.save_manifest(manifest)
                    raise StageExecutionError(stage_name, exc) from exc

                calls = llm.drain_records()
                manifest.llm_calls.extend(calls)
                record.status = "completed"
                record.finished_at = utc_now_iso()
                record.duration_sec = round(time.perf_counter() - t0, 3)
                record.output_hash = output_hash
                record.artifacts = artifacts
                record.llm_call_count = len(calls)
                record.prompt_tokens = sum(c.prompt_tokens or 0 for c in calls)
                record.completion_tokens = sum(c.completion_tokens or 0 for c in calls)
                record.total_tokens = sum(c.total_tokens or 0 for c in calls)
                record.error = None
                manifest.stages[stage_name] = record
                store.save_manifest(manifest)
        finally:
            if owns_llm and hasattr(llm, "close"):
                llm.close()

        return manifest

    def _execute_stage(
        self,
        stage_name: str,
        *,
        arxiv_id: str,
        paper_id: str,
        source_url: str,
        html_url: str,
        html_file: Path | None,
        store: PaperStore,
        llm: LLMClient,
    ) -> tuple[str, list[str]]:
        if stage_name == "parse":
            if html_file is not None:
                final_url = html_url
                raw_html = html_file.read_text(encoding="utf-8")
            else:
                final_url, raw_html = fetch_arxiv_html(html_url)
            paper = parse_arxiv_html(
                raw_html,
                arxiv_id=arxiv_id,
                paper_id=paper_id,
                source_url=source_url,
                html_url=final_url,
            )
            raw_path = store.save_raw_html(raw_html)
            paper_path = store.save_structured_paper(paper)
            out_hash = compute_hash(paper.model_dump(mode="json"))
            return out_hash, [store.rel_path(raw_path), store.rel_path(paper_path)]

        if stage_name == "extract":
            paper = store.load_structured_paper()
            extracted = run_extract(paper, llm, self.config, store=store)
            out_path = store.save_extracted(extracted)
            return compute_hash(extracted.model_dump(mode="json")), [store.rel_path(out_path)]

        if stage_name == "integrate":
            paper = store.load_structured_paper()
            extracted = store.load_extracted()
            unified = run_integrate(paper, extracted, llm, self.config, store=store)
            out_path = store.save_unified(unified)
            return compute_hash(unified.model_dump(mode="json")), [store.rel_path(out_path)]

        if stage_name == "plan":
            paper = store.load_structured_paper()
            unified = store.load_unified()
            plan = run_plan(paper, unified, llm, self.config)
            out_path = store.save_plan(plan)
            return compute_hash(plan.model_dump(mode="json")), [store.rel_path(out_path)]

        if stage_name == "write":
            paper = store.load_structured_paper()
            unified = store.load_unified()
            plan = store.load_plan()
            drafts, final_md = run_write(paper, unified, plan, llm, store, self.config)
            artifacts = [
                *(store.rel_path(store.draft_path(d.unit_id)) for d in drafts),
                store.rel_path(store.final_markdown_path),
            ]
            out_hash = compute_hash([d.model_dump(mode="json") for d in drafts], final_md)
            return out_hash, artifacts

        if stage_name == "review":
            paper = store.load_structured_paper()
            unified = store.load_unified()
            plan = store.load_plan()
            drafts = store.load_draft_units([u.unit_id for u in plan.units])
            report = run_review(paper, unified, plan, drafts, llm, store, self.config)
            # Include any revised draft paths and final.md hash in review record.
            out_hash = compute_hash(report.model_dump(mode="json"))
            return out_hash, [store.rel_path(store.review_report_path)]

        raise ValueError(f"Unknown stage: {stage_name!r}")
