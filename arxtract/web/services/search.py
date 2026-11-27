"""Natural-language arXiv paper search, local LLM query translation, and HTML availability checks."""

from __future__ import annotations

import logging
import re
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from typing import Literal, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, Field

from arxtract.arxiv_html import ArxivInputError, is_valid_arxiv_id, parse_arxiv_url
from arxtract.config import AppConfig
from arxtract.llm import LLMClient, LLMError, OpenAICompatibleLLMClient, parse_json_response
from arxtract.web.services.jobs import JobQueueService
from arxtract.web.services.library import PaperLibrary

logger = logging.getLogger(__name__)

_ATOM_NS = "http://www.w3.org/2005/Atom"
_ARXIV_NS = "http://arxiv.org/schemas/atom"
_ARXIV_API_URL = "https://export.arxiv.org/api/query"
_USER_AGENT = "ArXtract/0.1 (local arXiv paper analyzer)"

_VERSION_SUFFIX_RE = re.compile(r"v\d+$")
_EXPLICIT_ARXIV_SYNTAX_RE = re.compile(r"\b(?:ti|abs|au|cat|all|co|jr|rn):", re.IGNORECASE)
_NON_ASCII_LETTER_RE = re.compile(r"[^\x00-\x7f]")
_QUOTED_PHRASE_RE = re.compile(r'"([^"]+)"')
_ASCII_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*")
_NATURAL_FILLER_WORDS = frozenset(
    {
        "about",
        "and",
        "are",
        "based",
        "best",
        "can",
        "find",
        "for",
        "from",
        "how",
        "into",
        "method",
        "methods",
        "new",
        "paper",
        "papers",
        "recent",
        "research",
        "search",
        "show",
        "study",
        "that",
        "the",
        "using",
        "what",
        "which",
        "with",
    }
)
_STOPWORDS = _NATURAL_FILLER_WORDS | frozenset(
    {
        "a",
        "an",
        "as",
        "at",
        "by",
        "in",
        "is",
        "of",
        "on",
        "or",
        "to",
        "via",
    }
)

VALID_SORTS = frozenset({"relevance", "submittedDate"})
VALID_USE_LLM = frozenset({"auto", "off"})


class InvalidSearchQueryError(ValueError):
    """Raised when a search query, sort option, or ID list fails validation."""


class SearchUpstreamError(RuntimeError):
    """Raised when the upstream arXiv search API fails or returns invalid data."""


class RawSearchPaper(BaseModel):
    """Normalized metadata for one paper returned by an external search provider."""

    model_config = ConfigDict(extra="forbid")

    arxiv_id: str
    paper_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    summary: str
    published: str = ""
    updated: str = ""
    primary_category: str | None = None
    categories: list[str] = Field(default_factory=list)
    abs_url: str
    html_url: str
    pdf_url: str


class SearchResultItem(RawSearchPaper):
    """Search result enriched with local library, job queue, and HTML availability status."""

    library_status: Literal["saved", "running", "queued", "none"] = "none"
    saved_version_id: str | None = None
    active_job_id: str | None = None
    html_available: bool | None = None


class SearchResponse(BaseModel):
    """Structured response payload for `GET /api/search`."""

    model_config = ConfigDict(extra="forbid")

    query: str
    effective_query: str
    fallback_used: bool = False
    query_mode: Literal["llm_translated", "direct_keywords", "arxiv_id_lookup"]
    llm_skipped_reason: str | None = None
    translated_keywords: list[str] = Field(default_factory=list)
    results: list[SearchResultItem] = Field(default_factory=list)


@dataclass(frozen=True)
class TranslatedQuery:
    """Output of translating a natural-language request into arXiv API syntax."""

    primary_query: str
    fallback_query: str | None = None
    keywords: list[str] = ()  # type: ignore[assignment]

    def __post_init__(self) -> None:
        object.__setattr__(self, "keywords", list(self.keywords))


class SearchProvider(Protocol):
    """Protocol for external paper search backends (e.g. arXiv API, future alphaXiv)."""

    def search(self, query: str, *, sort_by: str, max_results: int) -> list[RawSearchPaper]: ...

    def lookup_by_id(self, arxiv_id: str) -> list[RawSearchPaper]: ...


class QueryTranslator(Protocol):
    """Protocol for translating natural-language queries into provider queries."""

    def translate(self, query: str) -> TranslatedQuery: ...


class HtmlAvailabilityChecker(Protocol):
    """Protocol for checking whether `https://arxiv.org/html/{id}` is available."""

    def get_cached(self, arxiv_id: str) -> bool | None: ...

    def check_many(self, arxiv_ids: Sequence[str]) -> dict[str, bool | None]: ...


def _collapse_ws(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def strip_arxiv_version(arxiv_id: str) -> str:
    """Strip trailing version suffix (`v1`, `v2`, ...) from an arXiv ID."""
    return _VERSION_SUFFIX_RE.sub("", arxiv_id.strip())


def contains_non_ascii_letters(text: str) -> bool:
    """Return True if text contains non-ASCII characters (e.g. Korean/CJK)."""
    return bool(_NON_ASCII_LETTER_RE.search(text))


def has_explicit_arxiv_syntax(text: str) -> bool:
    """Return True if query already uses arXiv field prefixes (`ti:`, `abs:`, `all:`, etc.)."""
    return bool(_EXPLICIT_ARXIV_SYNTAX_RE.search(text))


def needs_llm_translation(query: str) -> bool:
    """Decide whether a search query benefits from local LLM query translation."""
    cleaned = query.strip()
    if not cleaned or has_explicit_arxiv_syntax(cleaned):
        return False
    if contains_non_ascii_letters(cleaned):
        return True
    if "?" in cleaned:
        return True
    words = re.findall(r"[A-Za-z0-9-]+", cleaned.lower())
    if len(words) >= 4:
        return True
    return any(word in _NATURAL_FILLER_WORDS for word in words)


def _format_arxiv_term(term: str) -> str:
    cleaned = term.strip().strip('"').strip()
    if not cleaned:
        return ""
    if " " in cleaned or "-" in cleaned:
        return f'all:"{cleaned}"'
    return f"all:{cleaned}"


def build_direct_arxiv_query(text: str) -> str:
    """Build a safe arXiv API query string from keywords or explicit syntax without LLM."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    if has_explicit_arxiv_syntax(cleaned) and not contains_non_ascii_letters(cleaned):
        return cleaned

    terms: list[str] = []
    seen: set[str] = set()

    def _add_term(raw_term: str) -> None:
        norm = raw_term.strip().lower()
        if not norm or norm in seen:
            return
        seen.add(norm)
        formatted = _format_arxiv_term(raw_term)
        if formatted:
            terms.append(formatted)

    remainder = cleaned
    for match in _QUOTED_PHRASE_RE.finditer(cleaned):
        phrase = _collapse_ws(match.group(1))
        if phrase and not contains_non_ascii_letters(phrase):
            _add_term(phrase)
    remainder = _QUOTED_PHRASE_RE.sub(" ", remainder)

    for token in _ASCII_TOKEN_RE.findall(remainder):
        low = token.lower()
        if low in _STOPWORDS:
            continue
        if len(low) == 1 and not low.isdigit():
            continue
        _add_term(token)
        if len(terms) >= 6:
            break

    return " AND ".join(terms[:6])


def _extract_canonical_id_from_atom_id(raw_id: str) -> str | None:
    text = raw_id.strip()
    if "/abs/" not in text:
        return None
    suffix = text.split("/abs/", 1)[1].strip("/")
    canonical = strip_arxiv_version(suffix)
    if not is_valid_arxiv_id(canonical):
        return None
    return canonical


def parse_arxiv_atom_feed(xml_text: str) -> list[RawSearchPaper]:
    """Parse arXiv Atom 1.0 XML feed into normalized `RawSearchPaper` entries."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise SearchUpstreamError(f"Failed parsing arXiv API XML response: {exc}") from exc

    papers: list[RawSearchPaper] = []
    error_messages: list[str] = []

    for entry in root.findall(f"{{{_ATOM_NS}}}entry"):
        raw_id = _collapse_ws(entry.findtext(f"{{{_ATOM_NS}}}id"))
        title = _collapse_ws(entry.findtext(f"{{{_ATOM_NS}}}title"))
        summary = _collapse_ws(entry.findtext(f"{{{_ATOM_NS}}}summary"))

        if "/api/errors" in raw_id or (title.lower() == "error" and not _extract_canonical_id_from_atom_id(raw_id)):
            if summary:
                error_messages.append(summary)
            continue

        arxiv_id = _extract_canonical_id_from_atom_id(raw_id)
        if arxiv_id is None or not title:
            continue

        authors: list[str] = []
        for author_el in entry.findall(f"{{{_ATOM_NS}}}author"):
            name = _collapse_ws(author_el.findtext(f"{{{_ATOM_NS}}}name"))
            if name:
                authors.append(name)

        published = _collapse_ws(entry.findtext(f"{{{_ATOM_NS}}}published"))[:10]
        updated = _collapse_ws(entry.findtext(f"{{{_ATOM_NS}}}updated"))[:10]

        prim_el = entry.find(f"{{{_ARXIV_NS}}}primary_category")
        primary_category = prim_el.get("term") if prim_el is not None else None
        categories = [
            term
            for cat_el in entry.findall(f"{{{_ATOM_NS}}}category")
            if (term := (cat_el.get("term") or "").strip())
        ]

        papers.append(
            RawSearchPaper(
                arxiv_id=arxiv_id,
                paper_id=arxiv_id.replace("/", "_"),
                title=title,
                authors=authors,
                summary=summary,
                published=published,
                updated=updated,
                primary_category=primary_category,
                categories=categories,
                abs_url=f"https://arxiv.org/abs/{arxiv_id}",
                html_url=f"https://arxiv.org/html/{arxiv_id}",
                pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
            )
        )

    if not papers and error_messages:
        raise SearchUpstreamError(f"arXiv API error: {error_messages[0]}")

    return papers


class ArxivApiSearchProvider:
    """Official arXiv API search client with 3-second politeness throttling and TTL cache."""

    def __init__(
        self,
        *,
        http_client: httpx.Client | None = None,
        min_interval_sec: float = 3.0,
        cache_ttl_sec: float = 600.0,
        max_cache_entries: int = 128,
        timeout_sec: float = 15.0,
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            follow_redirects=True,
            timeout=httpx.Timeout(timeout_sec, connect=min(10.0, timeout_sec)),
            headers={"User-Agent": _USER_AGENT},
        )
        self._min_interval_sec = max(0.0, min_interval_sec)
        self._cache_ttl_sec = max(0.0, cache_ttl_sec)
        self._max_cache_entries = max(1, max_cache_entries)
        self._clock = clock or time.monotonic
        self._sleeper = sleeper or time.sleep

        self._request_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._last_request_at: float | None = None
        self._cache: dict[tuple[str, ...], tuple[float, list[RawSearchPaper]]] = {}

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _get_cached(self, key: tuple[str, ...]) -> list[RawSearchPaper] | None:
        if self._cache_ttl_sec <= 0:
            return None
        now = self._clock()
        with self._cache_lock:
            entry = self._cache.get(key)
            if entry is None:
                return None
            expires_at, items = entry
            if now >= expires_at:
                del self._cache[key]
                return None
            return [item.model_copy() for item in items]

    def _put_cached(self, key: tuple[str, ...], items: list[RawSearchPaper]) -> None:
        if self._cache_ttl_sec <= 0:
            return
        expires_at = self._clock() + self._cache_ttl_sec
        with self._cache_lock:
            if len(self._cache) >= self._max_cache_entries:
                oldest_key = min(self._cache, key=lambda k: self._cache[k][0])
                del self._cache[oldest_key]
            self._cache[key] = (expires_at, [item.model_copy() for item in items])

    def _fetch_atom(self, params: dict[str, str | int]) -> list[RawSearchPaper]:
        with self._request_lock:
            if self._last_request_at is not None and self._min_interval_sec > 0:
                elapsed = self._clock() - self._last_request_at
                wait_sec = self._min_interval_sec - elapsed
                if wait_sec > 0:
                    self._sleeper(wait_sec)
            try:
                response = self._client.get(_ARXIV_API_URL, params=params)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                self._last_request_at = self._clock()
                raise SearchUpstreamError(f"arXiv API request failed: {exc}") from exc
            self._last_request_at = self._clock()

        if response.status_code in {429, 503}:
            raise SearchUpstreamError(
                f"arXiv API rate-limited or temporarily unavailable (HTTP {response.status_code}). "
                "Please wait a few seconds and try again."
            )
        if response.status_code != 200:
            raise SearchUpstreamError(f"arXiv API returned HTTP {response.status_code}")

        return parse_arxiv_atom_feed(response.text)

    def search(self, query: str, *, sort_by: str, max_results: int) -> list[RawSearchPaper]:
        cache_key = ("search", query, sort_by, str(max_results))
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached
        papers = self._fetch_atom(
            {
                "search_query": query,
                "start": 0,
                "max_results": max_results,
                "sortBy": sort_by,
                "sortOrder": "descending",
            }
        )
        self._put_cached(cache_key, papers)
        return papers

    def lookup_by_id(self, arxiv_id: str) -> list[RawSearchPaper]:
        canonical = strip_arxiv_version(arxiv_id)
        cache_key = ("id", canonical)
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached
        papers = self._fetch_atom({"id_list": canonical, "start": 0, "max_results": 1})
        self._put_cached(cache_key, papers)
        return papers


class LocalLLMQueryTranslator:
    """Translates natural-language queries (Korean/English) into arXiv API syntax via local LLM."""

    def __init__(
        self,
        config: AppConfig,
        *,
        llm_client: LLMClient | None = None,
        timeout_sec: float = 120.0,
    ) -> None:
        self._config = config
        self._injected_llm = llm_client
        self._timeout_sec = timeout_sec

    def _build_messages(self, query: str) -> list[dict[str, str]]:
        system = (
            "You convert user research queries (in Korean or English) into concise arXiv API search queries.\n"
            "Return ONLY a valid JSON object with keys:\n"
            '- "keywords": array of 2-4 core English technical terms or short phrases\n'
            '- "primary_query": valid arXiv search_query string using field prefixes (all:, ti:, abs:) and boolean operators (AND, OR), keeping 2-4 broad core concepts so recall is good\n'
            '- "fallback_query": a broader arXiv search_query string with fewer constraints (1-2 core concepts) in case primary_query returns zero results\n'
            "Rules:\n"
            "- Use ASCII English technical terms only inside primary_query and fallback_query.\n"
            "- Wrap multi-word phrases in double quotes, e.g. all:\"bayesian optimization\" AND all:\"large language model\".\n"
            "- Do not invent paper IDs or author names unless the user named them.\n"
            "- Never use overly long exact-sentence quotes."
        )
        user = f"User query: {query}"
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def _sanitize_arxiv_query(self, raw_query: object) -> str:
        if not isinstance(raw_query, str):
            return ""
        cleaned = _collapse_ws(raw_query)
        if not cleaned or contains_non_ascii_letters(cleaned):
            return ""
        return cleaned

    def translate(self, query: str) -> TranslatedQuery:
        owns_llm = self._injected_llm is None
        if self._injected_llm is not None:
            llm: LLMClient = self._injected_llm
        else:
            search_cfg = replace(
                self._config,
                llm_timeout_sec=min(self._config.llm_timeout_sec, self._timeout_sec),
            )
            llm = OpenAICompatibleLLMClient(search_cfg)

        try:
            resp = llm.complete(
                self._build_messages(query),
                max_tokens=300,
                temperature=0.1,
                json_mode=True,
                enable_thinking=False,
                stage="search",
                label="query-translate",
                prompt_version="search-v1",
            )
        finally:
            if owns_llm and hasattr(llm, "close"):
                llm.close()

        parsed = parse_json_response(resp.content)
        raw_keywords = parsed.get("keywords")
        keywords: list[str] = []
        if isinstance(raw_keywords, list):
            for item in raw_keywords:
                if isinstance(item, str):
                    kw = _collapse_ws(item)
                    if kw and not contains_non_ascii_letters(kw):
                        keywords.append(kw)

        primary = self._sanitize_arxiv_query(parsed.get("primary_query"))
        if not primary and keywords:
            primary = build_direct_arxiv_query(" ".join(f'"{k}"' if " " in k else k for k in keywords))
        if not primary:
            raise ValueError("LLM query translation returned no usable ASCII arXiv query")
        if not has_explicit_arxiv_syntax(primary):
            primary = build_direct_arxiv_query(primary)
            if not primary:
                raise ValueError("LLM query translation produced empty arXiv query after formatting")

        fallback = self._sanitize_arxiv_query(parsed.get("fallback_query"))
        if fallback and not has_explicit_arxiv_syntax(fallback):
            fallback = build_direct_arxiv_query(fallback)
        if not fallback and len(keywords) >= 2:
            fallback = build_direct_arxiv_query(" ".join(f'"{k}"' if " " in k else k for k in keywords[:2]))
        if fallback == primary:
            fallback = None

        return TranslatedQuery(
            primary_query=primary,
            fallback_query=fallback or None,
            keywords=keywords[:6],
        )


class ArxivHtmlAvailabilityChecker:
    """Checks `https://arxiv.org/html/{arxiv_id}` availability with bounded concurrency and TTL cache."""

    def __init__(
        self,
        *,
        http_client: httpx.Client | None = None,
        ttl_sec: float = 1800.0,
        max_cache_entries: int = 512,
        max_workers: int = 2,
        timeout_sec: float = 8.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            follow_redirects=True,
            timeout=httpx.Timeout(timeout_sec, connect=min(5.0, timeout_sec)),
            headers={"User-Agent": _USER_AGENT},
        )
        self._ttl_sec = max(0.0, ttl_sec)
        self._max_cache_entries = max(1, max_cache_entries)
        self._max_workers = max(1, min(4, max_workers))
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[float, bool]] = {}

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def get_cached(self, arxiv_id: str) -> bool | None:
        canonical = strip_arxiv_version(arxiv_id)
        if self._ttl_sec <= 0:
            return None
        now = self._clock()
        with self._lock:
            entry = self._cache.get(canonical)
            if entry is None:
                return None
            expires_at, available = entry
            if now >= expires_at:
                del self._cache[canonical]
                return None
            return available

    def _put_cached(self, canonical: str, available: bool) -> None:
        if self._ttl_sec <= 0:
            return
        expires_at = self._clock() + self._ttl_sec
        with self._lock:
            if len(self._cache) >= self._max_cache_entries:
                oldest_key = min(self._cache, key=lambda k: self._cache[k][0])
                del self._cache[oldest_key]
            self._cache[canonical] = (expires_at, available)

    def _verify_via_get(self, url: str) -> bool | None:
        try:
            resp = self._client.get(url)
        except (httpx.TimeoutException, httpx.TransportError):
            return None
        if resp.status_code == 404:
            return False
        if resp.status_code != 200:
            return None
        lower = resp.text[:16384].lower()
        if "ltx_document" in lower:
            return True
        if "html is not available" in lower or "no html available" in lower:
            return False
        return False

    def _check_one(self, canonical_id: str) -> bool | None:
        if not is_valid_arxiv_id(canonical_id):
            return None
        url = f"https://arxiv.org/html/{canonical_id}"
        try:
            resp = self._client.head(url)
        except (httpx.TimeoutException, httpx.TransportError):
            return None

        if resp.status_code == 404:
            result: bool | None = False
        elif resp.status_code == 405:
            result = self._verify_via_get(url)
        elif resp.status_code == 200:
            raw_len = resp.headers.get("content-length")
            if raw_len and raw_len.isdigit() and int(raw_len) < 12000:
                result = self._verify_via_get(url)
            else:
                result = True
        else:
            result = None

        if result is not None:
            self._put_cached(canonical_id, result)
        return result

    def check_many(self, arxiv_ids: Sequence[str]) -> dict[str, bool | None]:
        ordered_ids: list[str] = []
        seen: set[str] = set()
        for raw_id in arxiv_ids:
            canonical = strip_arxiv_version(raw_id)
            if canonical and canonical not in seen:
                seen.add(canonical)
                ordered_ids.append(canonical)

        statuses: dict[str, bool | None] = {}
        pending: list[str] = []
        for canonical in ordered_ids:
            cached = self.get_cached(canonical)
            if cached is not None:
                statuses[canonical] = cached
            else:
                pending.append(canonical)

        if not pending:
            return statuses

        if self._max_workers <= 1 or len(pending) <= 1:
            for canonical in pending:
                statuses[canonical] = self._check_one(canonical)
            return statuses

        with ThreadPoolExecutor(max_workers=min(self._max_workers, len(pending))) as pool:
            future_to_id = {pool.submit(self._check_one, cid): cid for cid in pending}
            for fut in as_completed(future_to_id):
                cid = future_to_id[fut]
                try:
                    statuses[cid] = fut.result()
                except Exception:
                    logger.warning("HTML availability check failed for %s", cid, exc_info=True)
                    statuses[cid] = None

        return {cid: statuses.get(cid) for cid in ordered_ids}


class PaperSearchService:
    """Coordinates natural-language search, GPU-aware LLM translation, and local status enrichment."""

    def __init__(
        self,
        *,
        config: AppConfig,
        library: PaperLibrary,
        jobs: JobQueueService,
        provider: SearchProvider | None = None,
        translator: QueryTranslator | None = None,
        html_checker: HtmlAvailabilityChecker | None = None,
    ) -> None:
        self._config = config
        self._library = library
        self._jobs = jobs
        self._provider: SearchProvider = provider or ArxivApiSearchProvider()
        self._translator: QueryTranslator = translator or LocalLLMQueryTranslator(config)
        self._html_checker: HtmlAvailabilityChecker = html_checker or ArxivHtmlAvailabilityChecker()

    def _enrich_results(self, raw_papers: Sequence[RawSearchPaper]) -> list[SearchResultItem]:
        active_jobs = self._jobs.active_paper_statuses()
        saved_versions: dict[str, str] = {}
        for entry in self._library.list_papers():
            if entry.get("readable"):
                saved_versions[str(entry["paper_id"])] = str(entry.get("version_id") or "v1")

        enriched: list[SearchResultItem] = []
        for paper in raw_papers:
            saved_ver = saved_versions.get(paper.paper_id)
            active = active_jobs.get(paper.paper_id)
            if active is not None:
                job_status, job_id = active
                lib_status: Literal["saved", "running", "queued", "none"] = (
                    "running" if job_status == "running" else "queued"
                )
                active_job_id: str | None = job_id
            elif saved_ver is not None:
                lib_status = "saved"
                active_job_id = None
            else:
                lib_status = "none"
                active_job_id = None

            enriched.append(
                SearchResultItem(
                    **paper.model_dump(),
                    library_status=lib_status,
                    saved_version_id=saved_ver,
                    active_job_id=active_job_id,
                    html_available=self._html_checker.get_cached(paper.arxiv_id),
                )
            )
        return enriched

    def search(
        self,
        query: str,
        *,
        sort: str = "relevance",
        limit: int = 8,
        use_llm: str = "auto",
    ) -> SearchResponse:
        cleaned = query.strip()
        if not cleaned:
            raise InvalidSearchQueryError("검색어를 입력해 주세요.")
        if len(cleaned) > 300:
            raise InvalidSearchQueryError("검색어는 300자 이하로 입력해 주세요.")
        if sort not in VALID_SORTS:
            raise InvalidSearchQueryError(f"Unsupported sort option: {sort!r}")
        if not (1 <= limit <= 15):
            raise InvalidSearchQueryError("limit must be between 1 and 15")
        if use_llm not in VALID_USE_LLM:
            raise InvalidSearchQueryError(f"Unsupported use_llm option: {use_llm!r}")

        # Direct arXiv / alphaXiv URL or ID lookup.
        try:
            arxiv_id, _paper_id, _html_url = parse_arxiv_url(cleaned)
        except ArxivInputError:
            arxiv_id = ""

        if arxiv_id:
            canonical = strip_arxiv_version(arxiv_id)
            raw_papers = self._provider.lookup_by_id(canonical)
            return SearchResponse(
                query=cleaned,
                effective_query=f"id:{canonical}",
                query_mode="arxiv_id_lookup",
                results=self._enrich_results(raw_papers),
            )

        query_mode: Literal["llm_translated", "direct_keywords"] = "direct_keywords"
        llm_skipped_reason: str | None = None
        translated_keywords: list[str] = []
        fallback_query: str | None = None
        effective_query = ""

        if use_llm == "off":
            llm_skipped_reason = "disabled_by_user"
        elif not needs_llm_translation(cleaned):
            llm_skipped_reason = "not_needed"
        elif self._jobs.has_running_job():
            llm_skipped_reason = "job_running"
        else:
            try:
                translated = self._translator.translate(cleaned)
                effective_query = translated.primary_query
                fallback_query = translated.fallback_query
                translated_keywords = list(translated.keywords)
                query_mode = "llm_translated"
            except (LLMError, ValueError) as exc:
                logger.warning("Local LLM query translation failed, falling back: %s", exc)
                llm_skipped_reason = "llm_unavailable"

        if query_mode != "llm_translated":
            effective_query = build_direct_arxiv_query(cleaned)
            if not effective_query:
                return SearchResponse(
                    query=cleaned,
                    effective_query="",
                    query_mode="direct_keywords",
                    llm_skipped_reason=llm_skipped_reason,
                    results=[],
                )

        raw_papers = self._provider.search(effective_query, sort_by=sort, max_results=limit)
        fallback_used = False
        if not raw_papers and fallback_query and fallback_query != effective_query:
            raw_papers = self._provider.search(fallback_query, sort_by=sort, max_results=limit)
            effective_query = fallback_query
            fallback_used = True

        return SearchResponse(
            query=cleaned,
            effective_query=effective_query,
            fallback_used=fallback_used,
            query_mode=query_mode,
            llm_skipped_reason=llm_skipped_reason,
            translated_keywords=translated_keywords,
            results=self._enrich_results(raw_papers),
        )

    def check_html_statuses(self, arxiv_ids: Sequence[str]) -> dict[str, bool | None]:
        cleaned_ids: list[str] = []
        for raw_id in arxiv_ids:
            candidate = strip_arxiv_version(raw_id)
            if not is_valid_arxiv_id(candidate):
                raise InvalidSearchQueryError(f"Invalid arXiv identifier: {raw_id!r}")
            cleaned_ids.append(candidate)

        if not cleaned_ids:
            raise InvalidSearchQueryError("arxiv_ids must not be empty")
        if len(cleaned_ids) > 15:
            raise InvalidSearchQueryError("At most 15 arxiv_ids can be checked per request")

        return self._html_checker.check_many(cleaned_ids)
