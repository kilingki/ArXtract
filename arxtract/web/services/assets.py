"""Lazy local caching and safe serving of arXiv paper figure assets."""

from __future__ import annotations

import base64
import hashlib
import logging
import re
from pathlib import Path
from typing import Iterable, Protocol
from urllib.parse import urljoin, urlsplit

import httpx

from arxtract.schemas import StructuredPaper
from arxtract.storage import PaperStore
from arxtract.web.services.library import validate_paper_id

logger = logging.getLogger(__name__)

ALLOWED_ASSET_HOSTS = frozenset(
    {"arxiv.org", "www.arxiv.org", "ar5iv.org", "ar5iv.labs.arxiv.org"}
)
MAX_ASSET_BYTES = 20 * 1024 * 1024

MIME_TO_EXT: dict[str, str] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/svg+xml": ".svg",
}
EXT_TO_MIME: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".svg": "image/svg+xml",
}

_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]+\.(?:png|jpg|jpeg|webp|gif|svg)$")


class AssetNotFoundError(FileNotFoundError):
    """Raised when a cached paper asset file is missing."""


class InvalidAssetNameError(ValueError):
    """Raised when an asset filename fails path-safety or extension checks."""


class AssetFetchError(RuntimeError):
    """Raised when fetching a remote figure asset fails validation."""


class AssetFetcher(Protocol):
    """Protocol for fetching remote figure bytes (supports test doubles)."""

    def fetch(self, url: str) -> tuple[bytes, str]: ...


def _is_allowed_asset_url(url: str) -> bool:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    return parts.scheme in {"https", "http"} and host in ALLOWED_ASSET_HOSTS


class HttpxAssetFetcher:
    """Downloads arXiv figure assets safely with strict host and byte limits."""

    def __init__(self, timeout: float = 20.0) -> None:
        self._timeout = timeout

    def fetch(self, url: str) -> tuple[bytes, str]:
        current_url = url
        headers = {"User-Agent": "ArXtract/0.1 (local arXiv paper reader)"}
        with httpx.Client(follow_redirects=False, timeout=self._timeout, headers=headers) as client:
            for _ in range(5):
                if not _is_allowed_asset_url(current_url):
                    raise AssetFetchError(f"Disallowed asset URL: {current_url!r}")
                response = client.get(current_url)
                if response.status_code in {301, 302, 303, 307, 308}:
                    location = response.headers.get("location")
                    if not location:
                        raise AssetFetchError(f"Redirect without location for {current_url}")
                    current_url = urljoin(current_url, location)
                    continue
                if response.status_code != 200:
                    raise AssetFetchError(
                        f"Asset HTTP {response.status_code} for {current_url}"
                    )
                raw_len = response.headers.get("content-length")
                if raw_len and raw_len.isdigit() and int(raw_len) > MAX_ASSET_BYTES:
                    raise AssetFetchError(f"Asset exceeds {MAX_ASSET_BYTES} bytes: {current_url}")
                data = response.content
                if len(data) > MAX_ASSET_BYTES:
                    raise AssetFetchError(f"Asset body exceeds {MAX_ASSET_BYTES} bytes: {current_url}")
                content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
                return data, content_type
        raise AssetFetchError(f"Too many redirects fetching {url}")


def collect_image_urls(paper: StructuredPaper, markdown: str) -> list[str]:
    """Collect unique allowed remote image URLs referenced in markdown or StructuredPaper."""
    seen: set[str] = set()
    ordered: list[str] = []

    def _add(candidate: str) -> None:
        cleaned = candidate.strip()
        if not cleaned or cleaned in seen or not _is_allowed_asset_url(cleaned):
            return
        seen.add(cleaned)
        ordered.append(cleaned)

    for match in _MD_IMAGE_RE.finditer(markdown):
        _add(match.group(1))
    for fig in paper.figures:
        for url in fig.image_urls:
            _add(url)
    return ordered


def _extension_for(url: str, content_type: str) -> str | None:
    if content_type in MIME_TO_EXT:
        return MIME_TO_EXT[content_type]
    suffix = Path(urlsplit(url).path).suffix.lower()
    if suffix == ".jpeg":
        return ".jpg"
    if suffix in EXT_TO_MIME:
        return suffix
    return None


class AssetService:
    """Manages per-paper cached figure assets under `data/papers/<paper_id>/assets/`."""

    def __init__(self, data_dir: Path, fetcher: AssetFetcher | None = None) -> None:
        self.data_dir = Path(data_dir)
        self._fetcher: AssetFetcher = fetcher if fetcher is not None else HttpxAssetFetcher()

    def _find_cached(self, store: PaperStore, digest: str) -> str | None:
        for ext in (".png", ".jpg", ".svg", ".webp", ".gif"):
            candidate = f"{digest}{ext}"
            if store.asset_path(candidate).is_file():
                return candidate
        return None

    def ensure_assets(self, paper_id: str, urls: Iterable[str]) -> dict[str, str]:
        """Lazily cache allowed remote figure URLs locally and return `{url: filename}`."""
        pid = validate_paper_id(paper_id)
        store = PaperStore(self.data_dir, pid)
        mapping: dict[str, str] = {}

        for url in urls:
            cleaned = url.strip()
            if not cleaned or cleaned in mapping or not _is_allowed_asset_url(cleaned):
                continue

            digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:16]
            cached = self._find_cached(store, digest)
            if cached is not None:
                mapping[cleaned] = cached
                continue

            try:
                data, content_type = self._fetcher.fetch(cleaned)
            except Exception as exc:
                logger.warning("Failed caching figure asset %s for %s: %s", cleaned, pid, exc)
                continue

            if not data or len(data) > MAX_ASSET_BYTES:
                logger.warning("Skipped empty/oversized asset %s for %s", cleaned, pid)
                continue

            ext = _extension_for(cleaned, content_type)
            if ext is None:
                logger.warning(
                    "Skipped unsupported asset type %r for %s (%s)", content_type, cleaned, pid
                )
                continue

            filename = f"{digest}{ext}"
            store.save_asset_bytes(filename, data)
            mapping[cleaned] = filename

        return mapping

    def resolve_asset_file(self, paper_id: str, filename: str) -> tuple[Path, str]:
        """Validate filename and return `(path, media_type)` for a cached asset."""
        pid = validate_paper_id(paper_id)
        if not _SAFE_FILENAME_RE.match(filename) or filename in {".", ".."}:
            raise InvalidAssetNameError(f"Invalid asset filename: {filename!r}")
        store = PaperStore(self.data_dir, pid)
        path = store.asset_path(filename)
        if not path.is_file():
            raise AssetNotFoundError(f"Asset not found: {pid}/{filename}")
        media_type = EXT_TO_MIME[path.suffix.lower()]
        return path, media_type

    def asset_data_uri(self, paper_id: str, filename: str) -> str:
        """Encode a cached asset file as a Base64 data URI for offline HTML export."""
        path, media_type = self.resolve_asset_file(paper_id, filename)
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{media_type};base64,{encoded}"
