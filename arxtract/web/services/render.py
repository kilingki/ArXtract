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

from arxtract.schemas import PlannedUnit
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

_META_OVERVIEW_HEADINGS = frozenset({"학습 목표 및 가이드", "learning overview"})
_META_TOC_HEADINGS = frozenset({"목차", "table of contents"})
_META_GLOSSARY_HEADINGS = frozenset({"핵심 용어", "key glossary"})
_META_INDEX_HEADINGS = frozenset({"원문 섹션 인덱스", "source section index"})
_UNIT_SUMMARY_PREFIXES = ("핵심 요약:", "단원 요약:", "Unit Summary:")
_SUB_SUMMARY_PREFIXES = ("요약:", "핵심 요약:", "Summary:")
_URL_PREFIXES = ("http://", "https://", "/", "data:", "file:")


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


def _norm_heading(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def _extract_summary_blockquote(
    soup: BeautifulSoup,
    node: Tag,
    prefixes: tuple[str, ...],
) -> Tag | None:
    """Extract a `> **핵심 요약:**` / `> **요약:**` blockquote into a `.tree-preview` `<p>`."""
    if node.name != "blockquote":
        return None
    full_text = node.get_text(" ", strip=True)
    matched_prefix = next((p for p in prefixes if full_text.startswith(p)), None)
    if matched_prefix is None:
        return None

    preview_p = soup.new_tag("p", attrs={"class": "tree-preview"})
    p_blocks = [child for child in node.children if isinstance(child, Tag) and child.name == "p"]
    blocks = p_blocks if p_blocks else [node]

    for block_idx, block in enumerate(blocks):
        if block_idx > 0:
            preview_p.append(NavigableString(" "))
        children = list(block.contents)
        if block_idx == 0:
            # Strip leading whitespace nodes before the prefix label.
            while children and isinstance(children[0], NavigableString) and not str(children[0]).strip():
                children.pop(0)
            if children and isinstance(children[0], Tag) and children[0].name in {"strong", "b"}:
                label_txt = children[0].get_text(" ", strip=True)
                if label_txt.startswith(matched_prefix):
                    children.pop(0)
                    if children and isinstance(children[0], NavigableString):
                        children[0] = NavigableString(str(children[0]).lstrip())
            elif children and isinstance(children[0], NavigableString):
                raw_first = str(children[0]).lstrip()
                if raw_first.startswith(matched_prefix):
                    children[0] = NavigableString(raw_first[len(matched_prefix) :].lstrip())
        for child in children:
            preview_p.append(child.extract() if isinstance(child, (Tag, NavigableString)) else child)

    if not preview_p.get_text(" ", strip=True):
        return None
    return preview_p


def _build_fallback_preview(soup: BeautifulSoup, nodes: list[Tag], *, max_chars: int = 160) -> Tag | None:
    """Create a concise non-destructive preview from the first prose node when no summary exists."""
    for node in nodes:
        if node.name not in {"p", "ul", "ol"}:
            continue
        source_node = node.find("li") if node.name in {"ul", "ol"} else node
        if source_node is None:
            continue
        clone = BeautifulSoup(str(source_node), "html.parser")
        for ref_el in clone.select(".loc-ref-group, .loc-ref"):
            ref_el.decompose()
        text = re.sub(r"\s+", " ", clone.get_text(" ", strip=True)).strip()
        text = re.sub(r"\s+([.,!?;:])", r"\1", text)
        if not text:
            continue
        # Cut cleanly at sentence end or max_chars.
        snippet = text
        sentence_end = re.search(r"(?<=[.!?다])\s+", text)
        if sentence_end and 25 <= sentence_end.start() <= max_chars:
            snippet = text[: sentence_end.start() + 1].strip()
        elif len(text) > max_chars:
            snippet = text[: max_chars - 1].rstrip(" ,;:") + "…"
        p = soup.new_tag("p", attrs={"class": "tree-preview"})
        p.string = snippet
        return p
    return None


def _make_caret(soup: BeautifulSoup) -> Tag:
    caret = soup.new_tag("span", attrs={"class": "tree-caret", "aria-hidden": "true"})
    caret.string = "▸"
    return caret


def _build_tree_dom(
    soup: BeautifulSoup,
    bundle: PaperBundle,
    *,
    mode: RenderMode,
) -> list[dict[str, object]]:
    """Transform flat h2/h3 sections into a 3-level collapsible `<details>` tree."""
    is_print = mode == "print"
    raw_children = [
        node
        for node in list(soup.contents)
        if isinstance(node, Tag) and node.name != "hr"
    ]

    preamble: list[Tag] = []
    sections: list[tuple[Tag, list[Tag]]] = []
    cur_h2: Tag | None = None
    cur_nodes: list[Tag] = []

    for node in raw_children:
        if node.name == "h2":
            if cur_h2 is None:
                cur_h2 = node
                cur_nodes = []
            else:
                sections.append((cur_h2, cur_nodes))
                cur_h2 = node
                cur_nodes = []
        elif cur_h2 is None:
            preamble.append(node)
        else:
            cur_nodes.append(node)
    if cur_h2 is not None:
        sections.append((cur_h2, cur_nodes))

    if not sections:
        return []

    overview_blocks: list[tuple[Tag, list[Tag]]] = []
    index_blocks: list[tuple[Tag, list[Tag]]] = []
    content_sections: list[tuple[Tag, list[Tag]]] = []

    for h2_tag, body_nodes in sections:
        key = _norm_heading(h2_tag.get_text(" ", strip=True))
        if key in _META_OVERVIEW_HEADINGS or key in _META_GLOSSARY_HEADINGS:
            overview_blocks.append((h2_tag, body_nodes))
        elif key in _META_TOC_HEADINGS:
            if is_print:
                overview_blocks.append((h2_tag, body_nodes))
        elif key in _META_INDEX_HEADINGS:
            index_blocks.append((h2_tag, body_nodes))
        else:
            content_sections.append((h2_tag, body_nodes))

    plan_units: list[PlannedUnit] = list(bundle.plan.units) if bundle.plan is not None else []
    plan_by_norm = {_norm_heading(u.title): u for u in plan_units}
    use_positional_plan = len(content_sections) == len(plan_units) and len(plan_units) > 0

    toc: list[dict[str, object]] = []
    seq = 0
    tree_roots: list[Tag] = []

    if preamble:
        pre_div = soup.new_tag("div", attrs={"class": "tree-preamble"})
        for tag in preamble:
            pre_div.append(tag.extract())
        tree_roots.append(pre_div)

    if overview_blocks:
        seq += 1
        meta_id = f"sec-{seq}"
        meta_attrs: dict[str, str] = {"class": "tree-node tree-meta", "id": meta_id}
        if is_print:
            meta_attrs["open"] = ""
        meta_details = soup.new_tag("details", attrs=meta_attrs)
        meta_summary = soup.new_tag("summary", attrs={"class": "tree-summary tree-meta-summary"})
        meta_summary.append(_make_caret(soup))
        meta_title = soup.new_tag("span", attrs={"class": "tree-meta-title"})
        is_english_overview = any("overview" in _norm_heading(h.get_text(" ", strip=True)) for h, _ in overview_blocks)
        meta_title_text = "Learning Overview & Key Glossary" if is_english_overview else "학습 가이드 · 핵심 용어"
        meta_title.string = meta_title_text
        meta_summary.append(meta_title)
        meta_details.append(meta_summary)

        meta_body = soup.new_tag("div", attrs={"class": "tree-detail"})
        for h2_tag, body_nodes in overview_blocks:
            sub_h = soup.new_tag("h3", attrs={"class": "meta-sub-heading"})
            sub_h.string = h2_tag.get_text(" ", strip=True)
            meta_body.append(sub_h)
            for node in body_nodes:
                meta_body.append(node.extract())
        meta_details.append(meta_body)
        tree_roots.append(meta_details)
        toc.append({"id": meta_id, "level": 2, "text": meta_title_text})

    for idx, (h2_tag, body_nodes) in enumerate(content_sections):
        seq += 1
        unit_sec_id = f"sec-{seq}"
        unit_title_text = h2_tag.get_text(" ", strip=True)
        matched_unit = plan_by_norm.get(_norm_heading(unit_title_text))
        if matched_unit is None and use_positional_plan:
            matched_unit = plan_units[idx]

        extracted_nodes = [node.extract() for node in body_nodes]
        unit_preview: Tag | None = None
        if extracted_nodes:
            unit_preview = _extract_summary_blockquote(soup, extracted_nodes[0], _UNIT_SUMMARY_PREFIXES)
            if unit_preview is not None:
                extracted_nodes.pop(0)
        if unit_preview is None and matched_unit is not None and matched_unit.objective:
            unit_preview = soup.new_tag("p", attrs={"class": "tree-preview"})
            unit_preview.string = matched_unit.objective
        if unit_preview is None:
            unit_preview = _build_fallback_preview(soup, extracted_nodes)

        # Group body nodes into unit intro + h3 subtopics.
        intro_nodes: list[Tag] = []
        sub_groups: list[tuple[Tag, list[Tag]]] = []
        cur_h3: Tag | None = None
        cur_sub_nodes: list[Tag] = []
        for node in extracted_nodes:
            if node.name == "h3":
                if cur_h3 is not None:
                    sub_groups.append((cur_h3, cur_sub_nodes))
                cur_h3 = node
                cur_sub_nodes = []
            elif cur_h3 is None:
                intro_nodes.append(node)
            else:
                cur_sub_nodes.append(node)
        if cur_h3 is not None:
            sub_groups.append((cur_h3, cur_sub_nodes))

        unit_attrs: dict[str, str] = {"class": "tree-node tree-unit", "id": unit_sec_id}
        if is_print:
            unit_attrs["open"] = ""
        unit_details = soup.new_tag("details", attrs=unit_attrs)
        unit_summary = soup.new_tag("summary", attrs={"class": "tree-summary tree-unit-summary"})
        unit_summary.append(_make_caret(soup))

        heading_block = soup.new_tag("div", attrs={"class": "tree-heading-block"})
        unit_head = soup.new_tag("div", attrs={"class": "tree-unit-head"})
        if matched_unit is not None:
            ubadge = soup.new_tag("span", attrs={"class": "unit-badge"})
            ubadge.string = matched_unit.unit_id
            unit_head.append(ubadge)
        h2_el = soup.new_tag("h2", attrs={"class": "tree-unit-title"})
        for child in list(h2_tag.contents):
            h2_el.append(child.extract() if isinstance(child, (Tag, NavigableString)) else child)
        unit_head.append(h2_el)
        if sub_groups:
            cbadge = soup.new_tag("span", attrs={"class": "tree-count-badge"})
            cbadge.string = f"{len(sub_groups)}개 세부주제"
            unit_head.append(cbadge)
        heading_block.append(unit_head)
        if unit_preview is not None:
            heading_block.append(unit_preview)
        unit_summary.append(heading_block)
        unit_details.append(unit_summary)

        toc_label = f"{matched_unit.unit_id} · {unit_title_text}" if matched_unit is not None else unit_title_text
        toc.append({"id": unit_sec_id, "level": 2, "text": toc_label})

        children_wrap = soup.new_tag(
            "div",
            attrs={"class": "tree-children" if sub_groups else "tree-children tree-detail"},
        )
        if intro_nodes:
            if sub_groups:
                intro_wrap = soup.new_tag("div", attrs={"class": "tree-unit-intro"})
                for node in intro_nodes:
                    intro_wrap.append(node)
                children_wrap.append(intro_wrap)
            else:
                for node in intro_nodes:
                    children_wrap.append(node)

        for h3_tag, sub_nodes in sub_groups:
            seq += 1
            sub_sec_id = f"sec-{seq}"
            sub_title_text = h3_tag.get_text(" ", strip=True)
            sub_preview: Tag | None = None
            if sub_nodes:
                sub_preview = _extract_summary_blockquote(soup, sub_nodes[0], _SUB_SUMMARY_PREFIXES)
                if sub_preview is not None:
                    sub_nodes.pop(0)
            if sub_preview is None:
                sub_preview = _build_fallback_preview(soup, sub_nodes)

            sub_attrs: dict[str, str] = {"class": "tree-node tree-sub", "id": sub_sec_id}
            if is_print:
                sub_attrs["open"] = ""
            sub_details = soup.new_tag("details", attrs=sub_attrs)
            sub_summary = soup.new_tag("summary", attrs={"class": "tree-summary tree-sub-summary"})
            sub_summary.append(_make_caret(soup))

            sub_head_block = soup.new_tag("div", attrs={"class": "tree-heading-block"})
            h3_el = soup.new_tag("h3", attrs={"class": "tree-sub-title"})
            for child in list(h3_tag.contents):
                h3_el.append(child.extract() if isinstance(child, (Tag, NavigableString)) else child)
            sub_head_block.append(h3_el)
            if sub_preview is not None:
                sub_head_block.append(sub_preview)
            sub_summary.append(sub_head_block)
            sub_details.append(sub_summary)

            if sub_nodes:
                detail_div = soup.new_tag("div", attrs={"class": "tree-detail"})
                for node in sub_nodes:
                    detail_div.append(node)
                sub_details.append(detail_div)

            children_wrap.append(sub_details)
            toc.append({"id": sub_sec_id, "level": 3, "text": sub_title_text})

        unit_details.append(children_wrap)
        tree_roots.append(unit_details)

    if index_blocks:
        seq += 1
        idx_id = f"sec-{seq}"
        idx_attrs: dict[str, str] = {"class": "tree-node tree-meta", "id": idx_id}
        if is_print:
            idx_attrs["open"] = ""
        idx_details = soup.new_tag("details", attrs=idx_attrs)
        idx_summary = soup.new_tag("summary", attrs={"class": "tree-summary tree-meta-summary"})
        idx_summary.append(_make_caret(soup))
        idx_title = soup.new_tag("span", attrs={"class": "tree-meta-title"})
        idx_title_text = index_blocks[0][0].get_text(" ", strip=True)
        idx_title.string = idx_title_text
        idx_summary.append(idx_title)
        idx_details.append(idx_summary)
        idx_body = soup.new_tag("div", attrs={"class": "tree-detail"})
        for _, body_nodes in index_blocks:
            for node in body_nodes:
                idx_body.append(node.extract())
        idx_details.append(idx_body)
        tree_roots.append(idx_details)
        toc.append({"id": idx_id, "level": 2, "text": idx_title_text})

    soup.clear()
    for root_el in tree_roots:
        soup.append(root_el)

    return toc


def _postprocess_article_html(
    bundle: PaperBundle,
    raw_article_html: str,
    *,
    mode: RenderMode,
    asset_map: dict[str, str],
    asset_service: AssetService | None,
    store: PaperStore,
) -> tuple[str, list[dict[str, object]], list[str]]:
    """Enhance rendered HTML with tables, callouts, numbered [loc_id] chips, assets, and 3-level tree."""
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

    # Rewrite figure image sources and replace non-URL placeholders (e.g., alg1/LST1).
    for img in list(soup.find_all("img")):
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
        elif not src.startswith(_URL_PREFIXES):
            alt_text = str(img.get("alt") or src or "Figure").strip()
            note = soup.new_tag("div", attrs={"class": "missing-media-note"})
            note.string = f"[{alt_text}] (이미지 없는 알고리즘/리스팅 항목)"
            img.replace_with(note)
        elif mode == "interactive":
            img["loading"] = "lazy"

    # Convert valid inline [loc_id] citations into numbered footnote chips (toggleable to full IDs).
    valid_locs = bundle.paper.valid_loc_ids()
    cited_locs: list[str] = []
    loc_to_num: dict[str, int] = {}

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

            nums: list[int] = []
            for loc in parts:
                if loc not in loc_to_num:
                    loc_to_num[loc] = len(cited_locs) + 1
                    cited_locs.append(loc)
                nums.append(loc_to_num[loc])

            if mode == "print":
                span = soup.new_tag("span", attrs={"class": "loc-ref loc-ref-print"})
                span.string = "[" + ", ".join(str(n) for n in nums) + "]"
                text_node.insert_before(span)
            else:
                group = soup.new_tag("span", attrs={"class": "loc-ref-group"})
                for idx, (loc, num) in enumerate(zip(parts, nums)):
                    if idx > 0:
                        group.append(NavigableString(" "))
                    btn = soup.new_tag(
                        "button",
                        attrs={
                            "type": "button",
                            "class": "loc-ref",
                            "data-loc": loc,
                            "data-ref-num": str(num),
                            "title": f"원문 {loc} 보기",
                            "aria-label": f"원문 {loc} 보기",
                        },
                    )
                    num_span = soup.new_tag("span", attrs={"class": "loc-ref-num"})
                    num_span.string = f"[{num}]"
                    id_span = soup.new_tag("span", attrs={"class": "loc-ref-id"})
                    id_span.string = f"[{loc}]"
                    btn.append(num_span)
                    btn.append(id_span)
                    group.append(btn)
                text_node.insert_before(group)
            pos = m.end()

        if pos < len(raw_str):
            text_node.insert_before(NavigableString(raw_str[pos:]))
        text_node.extract()

    toc = _build_tree_dom(soup, bundle, mode=mode)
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
        f'<div class="tree-toolbar" role="region" aria-label="보기 설정">\n'
        f'  <div class="tree-toolbar-group" role="group" aria-label="트리 펼침 깊이">\n'
        f'    <button type="button" id="tree-collapse-all" class="tree-tool-btn active">큰 주제만</button>\n'
        f'    <button type="button" id="tree-expand-sub" class="tree-tool-btn">세부주제까지</button>\n'
        f'    <button type="button" id="tree-expand-all" class="tree-tool-btn">전체 펼치기</button>\n'
        f'  </div>\n'
        f'  <button type="button" id="toggle-loc-ids" class="tree-tool-btn" aria-pressed="false">원문 ID 표시</button>\n'
        f'</div>\n'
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
        '<link rel="stylesheet" href="/static/styles.css?v=3">\n'
        '<link rel="stylesheet" href="/static/reader.css?v=3">'
    )
    body_scripts = (
        '<script defer src="/static/vendor/katex/katex.min.js"></script>\n'
        '<script defer src="/static/vendor/katex/auto-render.min.js"></script>\n'
        '<script defer src="/static/reader.js?v=3"></script>'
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
