# ArXtract

ArXtract is a local-LLM CLI pipeline and mobile-first web reader (PWA) that converts arXiv LaTeXML HTML papers into structured Markdown study notes using an OpenAI-compatible HTTP endpoint.

## Features

- Accepts `arxiv.org`, `ar5iv.org`, and `alphaxiv.org` URLs or bare arXiv IDs (requires LaTeXML HTML; no PDF fallback).
- Staged CLI execution (`parse`, `extract`, `integrate`, `plan`, `write`, `review`) with stage caching and multi-version branching.
- Local FastAPI PWA with natural-language arXiv search, a sequential background job queue, a collapsible KaTeX reader with source citation lookup, and Markdown, offline HTML, and A4 PDF exports.

## Requirements

- Python 3.12+
- [`uv`](https://docs.astral.sh/uv/)
- An OpenAI-compatible LLM HTTP endpoint
- Playwright Chromium (optional, required only for server-side PDF export)

## Installation

```sh
uv sync --locked

# Optional: one-time Chromium setup for server-side PDF export
uv run --locked playwright install chromium
```

## Configuration

Environment variables are read explicitly from the process environment (`.env` files are not loaded automatically). See [`.env.example`](.env.example) for all supported settings, including:

- `ARXTRACT_LLM_URL`: OpenAI-compatible inference endpoint URL
- `ARXTRACT_LLM_MODEL`: Model identifier sent to the endpoint
- `ARXTRACT_DATA_DIR`: Directory for generated paper artifacts and job state (default: `data`)
- `ARXTRACT_OUTPUT_LANGUAGE`: Output language for study notes (`ko` or `en`)

## Usage

```sh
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

# Start the local web reader and PWA server (default: 127.0.0.1:8110)
uv run --locked arxtract serve
```

## Testing

```sh
uv run --locked python -m unittest discover -s tests -v
uv run --locked python -m compileall -q arxtract tests
```
