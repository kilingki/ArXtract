"""Markdown-to-HTML rendering for interactive reader, offline HTML export, and A4 PDF print."""

from __future__ import annotations

import base64
import html
import json
import re
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from bs4 import BeautifulSoup, NavigableString, Tag
from markdown_it import MarkdownIt

from arxtract.storage import PaperStore
from arxtract.web.services.assets import AssetService
from arxtract.web.services.library import PaperBundle, build_cited_sources_map

RenderMode = Literal["interactive", "offline", "print"]

_FENCED_CODE_RE = re.compile(r"(```[^\n]*\n.*?```|~~~[^\n]*\n.*?~~~)", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"(`+)([^`]|[^`].*?[^`])\1")
_DISPLAY_MATH_RE = re.compile(r"(?<!\\)\$\$(.+?)(?<!\\)\$\$", re.DOTALL)
_INLINE_MATH_RE = re.compile(r"(?<!\\)\$(?!\$)(?!\s)([^\n$]+?)(?<!\s)(?<!\\)\$(?!\$)")
_BRACKET_CITE_RE = re.compile(r"\[([^\[\]]+)\](?!\()")
_KATEX_FONT_SRC_RE = re.compile(
    r'src:url\((fonts/[^)]+\.woff2)\)\s*format\("woff2"\)'
    r'(?:,url\([^)]+\)\s*format\("[^"]+"\))*'
)

_SKIP_CITE_PARENTS = frozenset({"code", "pre", "a", "button", "script", "style"})
_SKIP_CITE_CLASSES = frozenset({"math-inline", "math-display", "math-display-inline"})


def _safe_json_for_script(data: object) -> str:
    return json.dumps(data, ensure_ascii=False).replace("</", "<\\/")


def _unique_prefix(text: str) -> str:
    prefix = "ARXPH"
    while prefix in text:
        prefix += "X"
    return prefix


def _render_markdown_with_protected_math(markdown: str) -> str:
    """Convert Markdown to HTML while keeping LaTeX formulas intact for KaTeX."""
    prefix = _unique_prefix(markdown)
    code_store: dict[str, str] = {}
    dmath_store: dict[str, str] = {}
    imath_store: dict[str, str] = {}

    def _stash_code(match: re.Match[str]) -> str:
        key = f"{prefix}CODE{len(code_store)}Z"
        code_store[key] = match.group(0)
        return key

    def _stash_dmath(match: re.Match[str]) -> str:
        key = f"{prefix}DMATH{len(dmath_store)}Z"
        dmath_store[key] = match.group(1).strip()
        return key

    def _stash_imath(match: re.Match[str]) -> str:
        key = f"{prefix}IMATH{len(imath_store)}Z"
        imath_store[key] = match.group(1).strip()
        return key

    protected = _FENCED_CODE_RE.sub(_stash_code, markdown)
    protected = _INLINE_CODE_RE.sub(_stash_code, protected)
    protected = _DISPLAY_MATH_RE.sub(_stash_dmath, protected)
    protected = _INLINE_MATH_RE.sub(_stash_imath, protected)

    # Restore code spans before CommonMark parsing so fenced/inline code renders natively.
    for key, original in code_store.items():
        protected = protected.replace(key, original)

    md = MarkdownIt("commonmark", {"html": False, "linkify": False}).enable("table").enable("strikethrough")
    rendered = md.render(protected)

    soup = BeautifulSoup(rendered, "html.parser")
    dmath_pattern = re.compile(rf"{re.escape(prefix)}DMATH(\d+)Z")
    imath_pattern = re.compile(rf"{re.escape(prefix)}IMATH(\d+)Z")
    any_math_pattern = re.compile(rf"{re.escape(prefix)}(D|I)MATH(\d+)Z")

    for p_tag in list(soup.find_all("p")):
        stripped = p_tag.get_text().strip()
        full_dmatch = dmath_pattern.fullmatch(stripped)
        if full_dmatch and not p_tag.find(True):
            key = full_dmatch.group(0)
            div = soup.new_tag("div", attrs={"class": "math-display"})
            div.string = f"$${dmath_store[key]}$$"
            p_tag.replace_with(div)

    for text_node in list(soup.descendants):
        if not isinstance(text_node, NavigableString):
            continue
        if any(parent.name in {"code", "pre", "script", "style"} for parent in text_node.parents if isinstance(parent, Tag)):
            continue
        raw_str = str(text_node)
        if not any_math_pattern.search(raw_str):
            continue

        pos = 0
        for m in any_math_pattern.finditer(raw_str):
            if m.start() > pos:
                text_node.insert_before(NavigableString(raw_str[pos : m.start()]))
            kind = m.group(1)
            key = m.group(0)
            if kind == "D":
                span = soup.new_tag("span", attrs={"class": "math-display-inline"})
                span.string = f"$${dmath_store[key]}$$"
            else:
                span = soup.new_tag("span", attrs={"class": "math-inline"})
                span.string = f"${imath_store[key]}$"
            text_node.insert_before(span)
            pos = m.end()
        if pos < len(raw_str):
            text_node.insert_before(NavigableString(raw_str[pos:]))
        text_node.extract()

    return str(soup)


def _rewrite_katex_css(frontend_dir: Path, *, mode: RenderMode) -> str:
    katex_dir = frontend_dir / "vendor" / "katex"
    css = (katex_dir / "katex.min.css").read_text(encoding="utf-8")
    if mode == "interactive":
        return css

    def _replace(match: re.Match[str]) -> str:
        rel = match.group(1)  # e.g. fonts/KaTeX_AMS-Regular.woff2
        font_file = (katex_dir / rel).resolve()
        if not font_file.is_file():
            return match.group(0)
        if mode == "offline":
            b64 = base64.b64encode(font_file.read_bytes()).decode("ascii")
            return f'src:url(data:font/woff2;base64,{b64}) format("woff2")'
        return f'src:url({font_file.as_uri()}) format("woff2")'

    return _KATEX_FONT_SRC_RE.sub(_replace, css)


def _review_badge_info(bundle: PaperBundle) -> tuple[str, str]:
    if bundle.review is None:
        return "리뷰 미실행", "badge-muted"
    if bundle.review.status == "passed":
        return "검증 통과", "badge-pass"
    if bundle.review.status == "passed_with_warnings":
        return "경고 있음", "badge-warn"
    return f"검토 필요 ({bundle.review.remaining_error_count})", "badge-fail"


def _postprocess_article_html(
    bundle: PaperBundle,
    raw_article_html: str,
    *,
    mode: RenderMode,
    asset_map: dict[str, str],
    asset_service: AssetService | None,
    store: PaperStore,
) -> tuple[str, list[dict[str, object]], list[str]]:
    """Enhance rendered HTML with tables, callouts, TOC IDs, assets, and [loc_id] chips."""
    soup = BeautifulSoup(raw_article_html, "html.parser")

    # Strip leading duplicate `# Title` + metadata bullets when rendered in hero header.
    first_el = next((c for c in soup.children if isinstance(c, Tag)), None)
    if first_el is not None and first_el.name == "h1":
        next_el = first_el.find_next_sibling()
        if next_el is not None and next_el.name == "ul":
            ul_text = next_el.get_text(" ", strip=True)
            if "arXiv ID:" in ul_text or "Source HTML:" in ul_text:
                next_el.decompose()
        first_el.decompose()

    # Wrap tables for horizontal mobile scrolling.
    for table in list(soup.find_all("table")):
        if table.parent and isinstance(table.parent, Tag) and "table-wrap" in (table.parent.get("class") or []):
            continue
        wrapper = soup.new_tag("div", attrs={"class": "table-wrap"})
        table.wrap(wrapper)

    # Mark explanatory note blockquotes.
    for bq in soup.find_all("blockquote"):
        text = bq.get_text(" ", strip=True)
        if text.startswith("보충 해설:") or text.startswith("Explanatory Note:"):
            classes = list(bq.get("class") or [])
            if "callout-note" not in classes:
                classes.append("callout-note")
            bq["class"] = classes

    # Assign heading IDs and build TOC.
    toc: list[dict[str, object]] = []
    sec_seq = 0
    for heading in soup.find_all(["h2", "h3"]):
        sec_seq += 1
        hid = f"sec-{sec_seq}"
        heading["id"] = hid
        toc.append(
            {
                "id": hid,
                "level": int(heading.name[1]),
                "text": heading.get_text(" ", strip=True),
            }
        )

    # Rewrite figure image sources.
    for img in soup.find_all("img"):
        src = str(img.get("src") or "").strip()
        filename = asset_map.get(src)
        if filename:
            if mode == "interactive":
                img["src"] = f"/api/papers/{bundle.paper.paper_id}/assets/{filename}"
                img["loading"] = "lazy"
                img["decoding"] = "async"
            elif mode == "offline" and asset_service is not None:
                img["src"] = asset_service.asset_data_uri(bundle.paper.paper_id, filename)
            elif mode == "print":
                img["src"] = store.asset_path(filename).resolve().as_uri()
        elif mode == "interactive":
            img["loading"] = "lazy"

    # Convert valid inline [loc_id] citations into clickable buttons (or print spans).
    valid_locs = bundle.paper.valid_loc_ids()
    cited_locs: list[str] = []
    seen_cited: set[str] = set()

    for text_node in list(soup.descendants):
        if not isinstance(text_node, NavigableString):
            continue
        skip = False
        for parent in text_node.parents:
            if not isinstance(parent, Tag):
                continue
            if parent.name in _SKIP_CITE_PARENTS:
                skip = True
                break
            p_classes = set(parent.get("class") or [])
            if p_classes & _SKIP_CITE_CLASSES:
                skip = True
                break
        if skip:
            continue

        raw_str = str(text_node)
        matches = [
            m
            for m in _BRACKET_CITE_RE.finditer(raw_str)
            if (parts := [p.strip() for p in m.group(1).split(",") if p.strip()])
            and all(p in valid_locs for p in parts)
        ]
        if not matches:
            continue

        pos = 0
        for m in matches:
            parts = [p.strip() for p in m.group(1).split(",") if p.strip()]
            if m.start() > pos:
                text_node.insert_before(NavigableString(raw_str[pos : m.start()]))

            if mode == "print":
                span = soup.new_tag("span", attrs={"class": "loc-ref loc-ref-print"})
                span.string = "[" + ", ".join(parts) + "]"
                text_node.insert_before(span)
            else:
                group = soup.new_tag("span", attrs={"class": "loc-ref-group"})
                for idx, loc in enumerate(parts):
                    if loc not in seen_cited:
                        seen_cited.add(loc)
                        cited_locs.append(loc)
                    if idx > 0:
                        group.append(NavigableString(" "))
                    btn = soup.new_tag(
                        "button",
                        attrs={
                            "type": "button",
                            "class": "loc-ref",
                            "data-loc": loc,
                            "aria-label": f"원문 {loc} 보기",
                        },
                    )
                    btn.string = loc
                    group.append(btn)
                text_node.insert_before(group)
            pos = m.end()

        if pos < len(raw_str):
            text_node.insert_before(NavigableString(raw_str[pos:]))
        text_node.extract()

    return str(soup), toc, cited_locs


def _render_hero_html(bundle: PaperBundle, *, mode: RenderMode) -> str:
    title = html.escape(bundle.paper.title)
    arxiv_id = html.escape(bundle.paper.arxiv_id)
    html_url = html.escape(bundle.paper.html_url)
    authors = html.escape(", ".join(bundle.paper.authors) if bundle.paper.authors else "Unknown")
    badge_text, badge_cls = _review_badge_info(bundle)
    vid = html.escape(bundle.version_id)
    ver_label = bundle.manifest.label
    ver_pill_text = f"{vid} · {html.escape(ver_label)}" if ver_label else vid

    version_switcher = ""
    if mode == "interactive" and len(bundle.versions) > 1:
        options: list[str] = []
        for ver in bundle.versions:
            v_id = str(ver["version_id"])
            v_lbl = f" · {ver['label']}" if ver.get("label") else ""
            selected = " selected" if v_id == bundle.version_id else ""
            disabled = " disabled" if not ver.get("readable") else ""
            options.append(
                f'<option value="{html.escape(v_id)}"{selected}{disabled}>'
                f"{html.escape(v_id)}{html.escape(v_lbl)}</option>"
            )
        version_switcher = (
            f'<label class="version-switch-wrap">'
            f'<span class="sr-only">버전 선택</span>'
            f'<select id="version-switcher" class="version-select" aria-label="버전 선택">'
            f"{''.join(options)}</select></label>"
        )

    links = ""
    if mode == "interactive":
        pid = quote(bundle.paper.paper_id, safe="")
        v_q = f"?version={quote(bundle.version_id, safe='')}"
        links = (
            f'<div class="hero-actions">'
            f'<a class="action-btn primary" href="/api/papers/{pid}/export/pdf{v_q}" download>PDF 다운로드</a>'
            f'<a class="action-btn" href="/api/papers/{pid}/export/html{v_q}" download>오프라인 HTML</a>'
            f'<a class="action-btn" href="/api/papers/{pid}/export/md{v_q}" download>Markdown</a>'
            f'<a class="action-btn" href="{html_url}" target="_blank" rel="noopener noreferrer">arXiv 원문</a>'
            f"</div>"
        )
    elif mode == "offline":
        links = (
            f'<p class="offline-note">오프라인 저장본 ({ver_pill_text}) · arXiv 원문: '
            f'<a href="{html_url}" target="_blank" rel="noopener noreferrer">{html_url}</a></p>'
        )

    return (
        f'<header class="paper-hero">'
        f'<div class="hero-meta-row">'
        f'<span class="arxiv-pill">arXiv:{arxiv_id}</span>'
        f'<span class="version-pill">{ver_pill_text}</span>'
        f'<span class="review-badge {badge_cls}">{html.escape(badge_text)}</span>'
        f"{version_switcher}"
        f"</div>"
        f'<h1 class="paper-title">{title}</h1>'
        f'<p class="paper-authors">{authors}</p>'
        f"{links}"
        f"</header>"
    )


def _render_toc_list_html(toc: list[dict[str, object]]) -> str:
    items = []
    for entry in toc:
        hid = html.escape(str(entry["id"]))
        level = int(entry["level"])  # type: ignore[arg-type]
        text = html.escape(str(entry["text"]))
        items.append(f'<li class="toc-item toc-l{level}"><a href="#{hid}">{text}</a></li>')
    return "\n".join(items)


def _render_reader_shell(
    bundle: PaperBundle,
    *,
    article_html: str,
    toc: list[dict[str, object]],
    mode: RenderMode,
    head_assets: str,
    body_scripts: str,
) -> str:
    title = html.escape(bundle.paper.title)
    pid = html.escape(bundle.paper.paper_id)
    vid = html.escape(bundle.version_id)
    hero_html = _render_hero_html(bundle, mode=mode)

    if mode == "print":
        return (
            f'<!doctype html>\n<html lang="ko">\n<head>\n'
            f'<meta charset="utf-8">\n'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f'<title>{title} · ArXtract PDF</title>\n'
            f"{head_assets}\n"
            f"</head>\n"
            f'<body class="print-mode">\n'
            f'<main class="reader-main">\n'
            f"{hero_html}\n"
            f'<article id="paper-article" class="paper-article">{article_html}</article>\n'
            f"</main>\n"
            f"{body_scripts}\n"
            f"</body>\n</html>"
        )

    back_link = '<a class="icon-btn" href="/" aria-label="논문 목록으로">목록</a>' if mode == "interactive" else ""
    toc_items = _render_toc_list_html(toc)
    return (
        f'<!doctype html>\n<html lang="ko">\n<head>\n'
        f'<meta charset="utf-8">\n'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f'<meta name="theme-color" content="#1b365d">\n'
        f'<title>{title} · ArXtract</title>\n'
        f"{head_assets}\n"
        f"</head>\n"
        f'<body data-paper-id="{pid}" data-version-id="{vid}" data-mode="{mode}">\n'
        f'<header class="reader-topbar">\n'
        f'  <div class="topbar-left">{back_link}'
        f'    <button type="button" id="toc-toggle" class="icon-btn" aria-expanded="false" aria-controls="toc-drawer">목차</button>'
        f'  </div>\n'
        f'  <span class="topbar-title">{title}</span>\n'
        f'  <div class="topbar-right">\n'
        f'    <button type="button" id="search-toggle" class="icon-btn" aria-expanded="false" aria-controls="search-panel">검색</button>\n'
        f'  </div>\n'
        f'</header>\n'
        f'<div id="search-panel" class="search-panel" hidden>\n'
        f'  <label for="reader-search" class="sr-only">본문 검색</label>\n'
        f'  <input type="search" id="reader-search" placeholder="본문 내 키워드 검색..." autocomplete="off">\n'
        f'  <button type="button" id="search-prev" aria-label="이전 결과">이전</button>\n'
        f'  <button type="button" id="search-next" aria-label="다음 결과">다음</button>\n'
        f'  <span id="search-status" role="status"></span>\n'
        f'</div>\n'
        f'<div id="toc-backdrop" class="backdrop" hidden></div>\n'
        f'<aside id="toc-drawer" class="toc-drawer" aria-label="문서 목차" hidden>\n'
        f'  <div class="drawer-header">\n'
        f'    <h2>목차</h2>\n'
        f'    <button type="button" id="toc-close" class="icon-btn" aria-label="목차 닫기">닫기</button>\n'
        f'  </div>\n'
        f'  <nav><ul class="toc-list">{toc_items}</ul></nav>\n'
        f'</aside>\n'
        f'<main class="reader-main">\n'
        f"{hero_html}\n"
        f'<article id="paper-article" class="paper-article">{article_html}</article>\n'
        f'</main>\n'
        f'<div id="source-backdrop" class="backdrop" hidden></div>\n'
        f'<section id="source-sheet" class="source-sheet" role="dialog" aria-modal="true" aria-labelledby="source-sheet-title" hidden>\n'
        f'  <div class="sheet-header">\n'
        f'    <div>\n'
        f'      <p id="source-sheet-path" class="sheet-path"></p>\n'
        f'      <h2 id="source-sheet-title">원문 출처</h2>\n'
        f'    </div>\n'
        f'    <button type="button" id="source-close" class="icon-btn" aria-label="원문 창 닫기">닫기</button>\n'
        f'  </div>\n'
        f'  <div id="source-sheet-body" class="sheet-body"></div>\n'
        f'</section>\n'
        f"{body_scripts}\n"
        f"</body>\n</html>"
    )


_KATEX_INIT_SCRIPT = """
(function() {
  function runMath() {
    var root = document.getElementById('paper-article');
    if (root && typeof window.renderMathInElement === 'function') {
      window.renderMathInElement(root, {
        delimiters: [
          {left: '$$', right: '$$', display: true},
          {left: '$', right: '$', display: false}
        ],
        throwOnError: false,
        strict: false
      });
    }
    window.__arxtractMathReady = true;
  }
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', runMath);
  } else {
    runMath();
  }
})();
"""


def render_reader_html(
    bundle: PaperBundle,
    *,
    asset_map: dict[str, str],
    frontend_dir: Path,
) -> str:
    """Render the interactive online PWA reader page."""
    raw_html = _render_markdown_with_protected_math(bundle.final_markdown)
    article_html, toc, _ = _postprocess_article_html(
        bundle,
        raw_html,
        mode="interactive",
        asset_map=asset_map,
        asset_service=None,
        store=bundle.store,
    )
    head_assets = (
        '<link rel="manifest" href="/manifest.webmanifest">\n'
        '<link rel="icon" href="/static/icon-192.png" type="image/png">\n'
        '<link rel="stylesheet" href="/static/vendor/katex/katex.min.css">\n'
        '<link rel="stylesheet" href="/static/styles.css">\n'
        '<link rel="stylesheet" href="/static/reader.css">'
    )
    body_scripts = (
        '<script defer src="/static/vendor/katex/katex.min.js"></script>\n'
        '<script defer src="/static/vendor/katex/auto-render.min.js"></script>\n'
        '<script defer src="/static/reader.js"></script>'
    )
    return _render_reader_shell(
        bundle,
        article_html=article_html,
        toc=toc,
        mode="interactive",
        head_assets=head_assets,
        body_scripts=body_scripts,
    )


def render_offline_html(
    bundle: PaperBundle,
    *,
    asset_map: dict[str, str],
    asset_service: AssetService,
    frontend_dir: Path,
) -> str:
    """Render a self-contained single HTML file readable offline in airplane mode."""
    raw_html = _render_markdown_with_protected_math(bundle.final_markdown)
    article_html, toc, cited_locs = _postprocess_article_html(
        bundle,
        raw_html,
        mode="offline",
        asset_map=asset_map,
        asset_service=asset_service,
        store=bundle.store,
    )
    katex_css = _rewrite_katex_css(frontend_dir, mode="offline")
    styles_css = (frontend_dir / "styles.css").read_text(encoding="utf-8")
    reader_css = (frontend_dir / "reader.css").read_text(encoding="utf-8")
    katex_js = (frontend_dir / "vendor" / "katex" / "katex.min.js").read_text(encoding="utf-8")
    autorender_js = (frontend_dir / "vendor" / "katex" / "auto-render.min.js").read_text(encoding="utf-8")
    reader_js = (frontend_dir / "reader.js").read_text(encoding="utf-8")
    sources_map = build_cited_sources_map(bundle.paper, cited_locs)

    head_assets = (
        f"<style>{katex_css}\n{styles_css}\n{reader_css}</style>"
    )
    body_scripts = (
        f'<script type="application/json" id="arxtract-offline-sources">{_safe_json_for_script(sources_map)}</script>\n'
        f"<script>{katex_js}</script>\n"
        f"<script>{autorender_js}</script>\n"
        f"<script>{reader_js}</script>"
    )
    return _render_reader_shell(
        bundle,
        article_html=article_html,
        toc=toc,
        mode="offline",
        head_assets=head_assets,
        body_scripts=body_scripts,
    )


def render_print_html(
    bundle: PaperBundle,
    *,
    asset_map: dict[str, str],
    frontend_dir: Path,
) -> str:
    """Render an A4 print HTML document targeting Playwright headless Chromium."""
    raw_html = _render_markdown_with_protected_math(bundle.final_markdown)
    article_html, toc, _ = _postprocess_article_html(
        bundle,
        raw_html,
        mode="print",
        asset_map=asset_map,
        asset_service=None,
        store=bundle.store,
    )
    katex_css = _rewrite_katex_css(frontend_dir, mode="print")
    styles_css = (frontend_dir / "styles.css").read_text(encoding="utf-8")
    reader_css = (frontend_dir / "reader.css").read_text(encoding="utf-8")
    print_css = (frontend_dir / "print.css").read_text(encoding="utf-8")
    katex_js = (frontend_dir / "vendor" / "katex" / "katex.min.js").read_text(encoding="utf-8")
    autorender_js = (frontend_dir / "vendor" / "katex" / "auto-render.min.js").read_text(encoding="utf-8")

    head_assets = f"<style>{katex_css}\n{styles_css}\n{reader_css}\n{print_css}</style>"
    body_scripts = (
        f"<script>{katex_js}</script>\n"
        f"<script>{autorender_js}</script>\n"
        f"<script>{_KATEX_INIT_SCRIPT}</script>"
    )
    return _render_reader_shell(
        bundle,
        article_html=article_html,
        toc=toc,
        mode="print",
        head_assets=head_assets,
        body_scripts=body_scripts,
    )
