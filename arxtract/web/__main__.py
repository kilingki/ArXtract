"""Module entrypoint for `python -m arxtract.web`."""

from __future__ import annotations

import os

import uvicorn

from arxtract.config import AppConfig
from arxtract.web.app import create_app


def main() -> None:
    config = AppConfig.from_env()
    host = os.environ.get("ARXTRACT_WEB_HOST", "127.0.0.1").strip() or "127.0.0.1"
    raw_port = os.environ.get("ARXTRACT_WEB_PORT", "8110").strip()
    port = int(raw_port) if raw_port else 8110
    app = create_app(data_dir=config.data_dir, config=config)
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
