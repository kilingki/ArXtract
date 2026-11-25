"""Command-line interface for running and inspecting ArXtract pipelines."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from arxtract.arxiv_html import ArxivInputError, parse_arxiv_url
from arxtract.config import AppConfig
from arxtract.pipeline import ArXtractPipeline, StageExecutionError
from arxtract.storage import DEFAULT_VERSION_ID, STAGE_ORDER, PaperStore


def _resolve_paper_id(value: str) -> str:
    try:
        _, paper_id, _ = parse_arxiv_url(value)
        return paper_id
    except ArxivInputError:
        return value.strip().replace("/", "_")


def _resolve_cli_store(data_dir: Path, paper_id: str, version_id: str | None) -> PaperStore:
    if version_id is not None:
        if PaperStore.has_legacy_flat_layout(data_dir, paper_id) and version_id == DEFAULT_VERSION_ID:
            return PaperStore.from_legacy_dir(data_dir, paper_id)
        return PaperStore(data_dir, paper_id, version_id=version_id)

    versions = PaperStore.list_versions(data_dir, paper_id)
    if versions:
        stores = [PaperStore(data_dir, paper_id, version_id=v) for v in versions]
        best = max(
            stores,
            key=lambda s: (
                s.load_manifest().updated_at if s.manifest_path.is_file() else "",
                s.version_id,
            ),
        )
        return best
    if PaperStore.has_legacy_flat_layout(data_dir, paper_id):
        return PaperStore.from_legacy_dir(data_dir, paper_id)
    return PaperStore(data_dir, paper_id)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="arxtract", description="ArXtract local LLM arXiv learning pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run full or partial pipeline for an arXiv URL or ID")
    run_p.add_argument("target", help="arXiv URL (abs/html/pdf) or arXiv ID (e.g. 1706.03762)")
    run_p.add_argument("--version", default=None, help="Target version ID (default: v1, or next vN with --fork-from)")
    run_p.add_argument("--fork-from", default=None, help="Fork a new version from an existing version ID")
    run_p.add_argument("--label", default=None, help="Optional human-readable label for this version")
    run_p.add_argument("--from-stage", choices=STAGE_ORDER, default=None, help="Start execution at this stage")
    run_p.add_argument("--to-stage", choices=STAGE_ORDER, default=None, help="Stop execution after this stage")
    run_p.add_argument("--force", action="store_true", help="Re-run from --from-stage (or parse) ignoring cache")
    run_p.add_argument("--html-file", type=Path, default=None, help="Read local LaTeXML HTML file instead of fetching")
    run_p.add_argument("--language", choices=["ko", "en"], default=None, help="Override output language")
    run_p.add_argument("--concurrency", type=int, default=None, help="Override bounded LLM concurrency (1-8)")
    run_p.add_argument("--data-dir", type=Path, default=None, help="Override data directory")

    status_p = sub.add_parser("status", help="Show stage execution status and telemetry for a paper")
    status_p.add_argument("target", help="Paper ID or arXiv URL")
    status_p.add_argument("--version", default=None, help="Specific version ID (default: latest)")
    status_p.add_argument("--data-dir", type=Path, default=None, help="Override data directory")

    inspect_p = sub.add_parser("inspect", help="Print a stored stage artifact for a paper")
    inspect_p.add_argument("target", help="Paper ID or arXiv URL")
    inspect_p.add_argument("--version", default=None, help="Specific version ID (default: latest)")
    inspect_p.add_argument("--stage", choices=STAGE_ORDER, default="review", help="Stage artifact to display")
    inspect_p.add_argument("--data-dir", type=Path, default=None, help="Override data directory")

    versions_p = sub.add_parser("versions", help="List stored versions for a paper")
    versions_p.add_argument("target", help="Paper ID or arXiv URL")
    versions_p.add_argument("--data-dir", type=Path, default=None, help="Override data directory")

    serve_p = sub.add_parser("serve", help="Start the local PWA web server for reading and exporting papers")
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    serve_p.add_argument("--port", type=int, default=8110, help="Bind port (default: 8110)")
    serve_p.add_argument("--data-dir", type=Path, default=None, help="Override data directory")

    return parser


def _cmd_run(args: argparse.Namespace) -> int:
    config = AppConfig.from_env()
    if args.language is not None:
        config = replace(config, output_language=args.language)
    if args.concurrency is not None:
        config = replace(config, llm_concurrency=args.concurrency)
    if args.data_dir is not None:
        config = replace(config, data_dir=args.data_dir)

    pipeline = ArXtractPipeline(config)
    manifest = pipeline.run(
        args.target,
        from_stage=args.from_stage,
        to_stage=args.to_stage,
        force=args.force,
        html_file=args.html_file,
        version_id=args.version,
        fork_from=args.fork_from,
        label=args.label,
    )
    label_info = f", label={manifest.label!r}" if manifest.label else ""
    print(f"Paper: {manifest.paper_id} [version={manifest.version_id}{label_info}] ({manifest.arxiv_url})")
    for stage in STAGE_ORDER:
        rec = manifest.stages.get(stage)
        if rec is None:
            continue
        dur = f"{rec.duration_sec:.2f}s" if rec.duration_sec is not None else "-"
        print(
            f"  {stage:10s} status={rec.status:11s} calls={rec.llm_call_count:2d} "
            f"tokens={rec.total_tokens:6d} duration={dur}"
        )
    store = PaperStore(config.data_dir, manifest.paper_id, version_id=manifest.version_id)
    if store.final_markdown_path.is_file():
        print(f"Final Markdown: {store.final_markdown_path}")
    if store.review_report_path.is_file():
        report = store.load_review_report()
        print(
            f"Review Status: {report.status} "
            f"(revisions={report.revision_count}, initial_errors={report.initial_error_count}, "
            f"remaining_errors={report.remaining_error_count})"
        )
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    config = AppConfig.from_env()
    if args.data_dir is not None:
        config = replace(config, data_dir=args.data_dir)
    paper_id = _resolve_paper_id(args.target)
    store = _resolve_cli_store(config.data_dir, paper_id, args.version)
    manifest = store.load_manifest()
    versions = PaperStore.list_versions(config.data_dir, paper_id)
    ver_note = f" | Versions: {', '.join(versions)}" if len(versions) > 1 else ""
    print(f"Paper: {manifest.paper_id} [version={store.version_id}] ({manifest.arxiv_url})")
    print(f"Updated: {manifest.updated_at} | Total LLM calls: {len(manifest.llm_calls)}{ver_note}")
    for stage in STAGE_ORDER:
        rec = manifest.stages.get(stage)
        if rec is None:
            continue
        dur = f"{rec.duration_sec:.2f}s" if rec.duration_sec is not None else "-"
        err = f" | ERROR: {rec.error.error_type}: {rec.error.message}" if rec.error else ""
        print(
            f"  {stage:10s} status={rec.status:11s} calls={rec.llm_call_count:2d} "
            f"tokens={rec.total_tokens:6d} duration={dur}{err}"
        )
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    config = AppConfig.from_env()
    if args.data_dir is not None:
        config = replace(config, data_dir=args.data_dir)
    paper_id = _resolve_paper_id(args.target)
    store = _resolve_cli_store(config.data_dir, paper_id, args.version)

    stage = args.stage
    if stage == "parse":
        print(json.dumps(store.load_structured_paper().model_dump(mode="json"), ensure_ascii=False, indent=2))
    elif stage == "extract":
        print(json.dumps(store.load_extracted().model_dump(mode="json"), ensure_ascii=False, indent=2))
    elif stage == "integrate":
        print(json.dumps(store.load_unified().model_dump(mode="json"), ensure_ascii=False, indent=2))
    elif stage == "plan":
        print(json.dumps(store.load_plan().model_dump(mode="json"), ensure_ascii=False, indent=2))
    elif stage == "write":
        print(store.load_final_markdown())
    elif stage == "review":
        print(json.dumps(store.load_review_report().model_dump(mode="json"), ensure_ascii=False, indent=2))
    return 0


def _cmd_versions(args: argparse.Namespace) -> int:
    config = AppConfig.from_env()
    if args.data_dir is not None:
        config = replace(config, data_dir=args.data_dir)
    paper_id = _resolve_paper_id(args.target)
    versions = PaperStore.list_versions(config.data_dir, paper_id)
    stores: list[PaperStore] = [PaperStore(config.data_dir, paper_id, version_id=v) for v in versions]
    if not stores and PaperStore.has_legacy_flat_layout(config.data_dir, paper_id):
        stores = [PaperStore.from_legacy_dir(config.data_dir, paper_id)]
    if not stores:
        raise FileNotFoundError(f"No stored versions found for paper {paper_id}")

    print(f"Versions for {paper_id}:")
    for st in stores:
        manifest = st.load_manifest()
        review_str = "-"
        if st.review_report_path.is_file():
            rep = st.load_review_report()
            review_str = f"{rep.status} (errors={rep.remaining_error_count})"
        fork_str = f" from={manifest.forked_from}" if manifest.forked_from else ""
        label_str = f" label={manifest.label!r}" if manifest.label else ""
        print(
            f"  {st.version_id:8s} review={review_str:30s} updated={manifest.updated_at}"
            f"{fork_str}{label_str}"
        )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from arxtract.web.app import create_app

    config = AppConfig.from_env()
    data_dir = args.data_dir if args.data_dir is not None else config.data_dir
    app = create_app(data_dir=data_dir, config=config)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return _cmd_run(args)
        if args.command == "status":
            return _cmd_status(args)
        if args.command == "inspect":
            return _cmd_inspect(args)
        if args.command == "versions":
            return _cmd_versions(args)
        if args.command == "serve":
            return _cmd_serve(args)
        parser.error(f"Unknown command: {args.command}")
        return 2
    except (
        StageExecutionError,
        ArxivInputError,
        FileNotFoundError,
        FileExistsError,
        ValueError,
        RuntimeError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
