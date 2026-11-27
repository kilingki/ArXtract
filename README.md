# ArXtract

ArXtract is a local-LLM pipeline and mobile-first PWA for analyzing arXiv LaTeXML HTML papers, integrating knowledge across sections, reorganizing concepts into a pedagogical learning order, and generating structured Markdown notes with strict source provenance (`Qwen3.8-27B` via an InferSwap / OpenAI-compatible API).

## Design Principles

- **Split Extraction -> Global Integration -> Pedagogical Writing**: Extract knowledge chunk-by-chunk without losing details, merge complementary or overlapping concepts across sections, and reorganize the material into a dependency-aware learning curriculum.
- **Strict Source Provenance**: Every knowledge unit and explanation in the final learning notes links back to stable `StructuredPaper` location identifiers (`loc_id`, `eq_id`, `fig_id`, `table_id`).
- **Minimal File-Based Architecture**: Stores stage JSON/Markdown artifacts under `data/papers/<paper_id>/versions/<version_id>/` (with shared `assets/` per paper) without a database or external agent framework, supporting stage caching, downstream invalidation, and multi-version branching.
- **Explicit Exclusions**: PDF fallback, authentication, multi-paper comparison, and automated image generation are excluded by design.

## Pipeline Stages

1. **HTML Fetch & Parse (`parse`)**: Fetches LaTeXML HTML from `https://arxiv.org/html/<id>` (accepting `arxiv.org`, `ar5iv.org`, and `alphaxiv.org` URLs or bare arXiv IDs) and builds `source/structured_paper.json`. Fails explicitly without PDF fallback if HTML is unavailable.
2. **Stage 1 — Knowledge Extraction (`extract`)**: Extracts knowledge units across bounded section/subsection chunks into `knowledge/extracted.json`.
3. **Stage 2 — Knowledge Integration (`integrate`)**: Clusters merge candidates, consolidates concepts globally, and builds typed cross-unit relationships into `knowledge/unified.json`.
4. **Stage 3 — Content Planning (`plan`)**: Uses prerequisite ordering to design `content/plan.json`, assigning every unified knowledge unit to exactly one primary learning unit.
5. **Stage 4 — Content Writing (`write`)**: Writes per-unit drafts (`content/drafts/<unit_id>.json`) with a compressed `WritingContext` and assembles `content/final.md`.
6. **Stage 5 — Content Review (`review`)**: Combines deterministic checks (IDs, citations, equations, figures, tables) with LLM review, performs at most one targeted revision pass, and saves `review/report.json`.

## Web PWA & Paper Discovery

Running `arxtract serve` launches a local FastAPI server (default `127.0.0.1:8110`) with a buildless vanilla HTML/CSS/JS PWA:

- **Tabbed Paper Discovery**: Defaults to **Natural Language Search** alongside **URL / ID Input**.
- **arXiv Official API Search**: Enforces the 3-second request interval with a TTL cache, translates natural-language queries (Korean or English) via the local LLM when idle (automatically skipping translation while a pipeline job is running on the GPU), and checks `arxiv.org/html/<id>` availability asynchronously.
- **Sequential Background Job Queue**: Queues and executes one `ArXtractPipeline.run()` job at a time via `data/jobs/jobs.json` to avoid GPU contention.
- **Interactive Reader & Exports**: 3-level collapsible tree layout, self-hosted KaTeX math rendering, numbered `[loc_id]` source-comparison bottom sheets, single-file offline HTML export, and Headless Chromium A4 PDF export.

## Directory Structure

```text
arxtract/
├── cli.py           # CLI entrypoints (run, status, inspect, versions, serve)
├── config.py        # Explicit environment-based settings (AppConfig)
├── schemas.py       # Pydantic v2 schemas for paper, stage artifacts, and manifests
├── storage.py       # Atomic file storage, asset/PDF cache, and downstream invalidation
├── llm.py           # InferSwap / OpenAI-compatible HTTP client with bounded retries
├── arxiv_html.py    # arXiv/alphaXiv URL parsing, HTML fetch, and LaTeXML DOM parser
├── prompts.py       # Versioned 5-stage prompt builders
├── pipeline.py      # 5-stage pipeline orchestrator
├── stages/
│   ├── extract.py
│   ├── integrate.py
│   ├── plan.py
│   ├── write.py
│   └── review.py
└── web/
    ├── __main__.py  # python -m arxtract.web entrypoint
    ├── app.py       # FastAPI PWA server, search, job queue, and export APIs
    └── services/
        ├── library.py
        ├── assets.py
        ├── jobs.py
        ├── search.py
        ├── render.py
        └── pdf.py

frontend/            # Buildless mobile-first PWA static assets (including KaTeX)
```

## Local Infrastructure Defaults

- Default InferSwap endpoint: `http://127.0.0.1:8095/infer?model=qwen-vlm`
- Runtime model: `qwen3.8-27b` (`max_tokens` must be within `1..4096`)
- Environment variables are not loaded automatically from `.env`; configure them explicitly using `.env.example` as a reference.

## Usage

```sh
uv sync --locked

# Run the full pipeline
uv run --locked arxtract run https://arxiv.org/html/1706.03762

# Re-run from a specific stage
uv run --locked arxtract run 1706.03762 --from-stage plan --force

# Fork a new version from an existing version and re-run from a stage
uv run --locked arxtract run 1706.03762 --version v2 --fork-from v1 --label "review-v2" --from-stage review --force
uv run --locked arxtract versions 1706.03762

# Inspect status and stage artifacts
uv run --locked arxtract status 1706.03762 --version v2
uv run --locked arxtract inspect 1706.03762 --version v2 --stage review

# Start the local web reader and PWA server (default 127.0.0.1:8110)
# One-time Chromium setup required for server-side PDF export: uv run --locked playwright install chromium
uv run --locked arxtract serve
```

### Accessing the PWA on Mobile via Tailscale Serve

Use a dedicated HTTPS port (e.g. `8443`) to avoid conflicting with services bound to port `443`:

```sh
tailscale serve --bg --https=8443 http://127.0.0.1:8110
tailscale serve status
```

Open `https://<tailnet-host>:8443` in your mobile browser and install it to the home screen.

## Testing

```sh
uv run --locked python -m unittest discover -s tests -v
uv run --locked python -m compileall -q arxtract tests
```
