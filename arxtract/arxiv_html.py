"""arXiv URL parsing, HTML fetching, and deterministic LaTeXML DOM extraction."""

from __future__ import annotations

import re
from typing import Iterable
from urllib.parse import urljoin, urlsplit

import httpx
from bs4 import BeautifulSoup, NavigableString, Tag

from arxtract.schemas import (
    BibEntry,
    CrossRef,
    Equation,
    Figure,
    Paragraph,
    Section,
    StructuredPaper,
    Table,
)

_NEW_ID_RE = re.compile(r"^\d{4}\.\d{4,5}(?:v\d+)?$")
_OLD_ID_RE = re.compile(r"^[a-z-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?$")
_SECTION_CLASSES: dict[str, int] = {
    "ltx_section": 1,
    "ltx_appendix": 1,
    "ltx_subsection": 2,
    "ltx_subsubsection": 3,
    "ltx_paragraph": 4,
    "ltx_subparagraph": 5,
}
_CONTENT_BLOCK_CLASSES = {
    "ltx_para",
    "ltx_theorem",
    "ltx_proof",
    "ltx_float",
    "ltx_itemize",
    "ltx_enumerate",
    "ltx_quote",
}


class ArxivInputError(ValueError):
    """Raised when the user input is not a valid arXiv URL or ID."""


class ArxivHtmlUnavailableError(RuntimeError):
    """Raised when arXiv HTML cannot be fetched or is unavailable for the paper."""


class ArxivParseError(RuntimeError):
    """Raised when fetched HTML cannot be parsed as a valid LaTeXML arXiv paper."""


def _is_valid_arxiv_id(candidate: str) -> bool:
    return bool(_NEW_ID_RE.match(candidate) or _OLD_ID_RE.match(candidate))


def is_valid_arxiv_id(candidate: str) -> bool:
    """Return True if candidate matches a supported modern or legacy arXiv ID."""
    return _is_valid_arxiv_id(candidate.strip())


def parse_arxiv_url(url_or_id: str) -> tuple[str, str, str]:
    """Parse an arXiv or alphaXiv URL or identifier into (arxiv_id, paper_id, html_url)."""
    raw = url_or_id.strip()
    if not raw:
        raise ArxivInputError("Empty arXiv URL or identifier")

    if "://" in raw:
        parts = urlsplit(raw)
        host = (parts.hostname or "").lower()
        if host not in {
            "arxiv.org",
            "www.arxiv.org",
            "ar5iv.org",
            "ar5iv.labs.arxiv.org",
            "alphaxiv.org",
            "www.alphaxiv.org",
        }:
            raise ArxivInputError(f"Unsupported host for arXiv URL: {host!r}")
        path = parts.path.strip("/")
        for prefix in ("abs/", "html/", "pdf/", "overview/"):
            if path.startswith(prefix):
                arxiv_id = path[len(prefix) :]
                if prefix == "pdf/" and arxiv_id.endswith(".pdf"):
                    arxiv_id = arxiv_id[:-4]
                elif prefix in {"abs/", "overview/"} and arxiv_id.endswith(".md"):
                    arxiv_id = arxiv_id[:-3]
                break
        else:
            raise ArxivInputError(f"Unrecognized arXiv URL path: {parts.path!r}")
    else:
        arxiv_id = raw

    arxiv_id = arxiv_id.strip("/")
    if not _is_valid_arxiv_id(arxiv_id):
        raise ArxivInputError(f"Invalid arXiv identifier: {arxiv_id!r}")

    paper_id = arxiv_id.replace("/", "_")
    html_url = f"https://arxiv.org/html/{arxiv_id}"
    return arxiv_id, paper_id, html_url


def fetch_arxiv_html(html_url: str, timeout: float = 30.0) -> tuple[str, str]:
    """Fetch arXiv HTML without PDF fallback. Fails loudly when unavailable."""
    headers = {"User-Agent": "ArXtract/0.1 (local arXiv paper analyzer)"}
    try:
        with httpx.Client(follow_redirects=True, timeout=timeout, headers=headers) as client:
            response = client.get(html_url)
    except (httpx.TimeoutException, httpx.TransportError) as exc:
        raise ArxivHtmlUnavailableError(f"Failed fetching arXiv HTML from {html_url}: {exc}") from exc

    if response.status_code != 200:
        raise ArxivHtmlUnavailableError(
            f"arXiv HTML is unavailable at {html_url} (HTTP {response.status_code}); "
            "PDF fallback is excluded by specification."
        )

    html = response.text
    lower = html.lower()
    if "ltx_document" not in lower and (
        "html is not available" in lower or "no html available" in lower
    ):
        raise ArxivHtmlUnavailableError(
            f"arXiv reports that HTML is not available for {html_url}; "
            "PDF fallback is excluded by specification."
        )

    return str(response.url), html


def _has_class(tag: Tag, name: str) -> bool:
    classes = tag.get("class")
    return isinstance(classes, list) and name in classes


def _has_any_class(tag: Tag, names: Iterable[str]) -> bool:
    classes = tag.get("class")
    if not isinstance(classes, list):
        return False
    class_set = set(classes)
    return any(name in class_set for name in names)


def _strip_tex_prefix(tex: str) -> str:
    cleaned = tex.strip()
    for prefix in (r"\displaystyle", r"\textstyle", r"\scriptstyle"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :].lstrip()
    return cleaned


def _extract_math_latex(math_tag: Tag) -> str:
    annotation = math_tag.find("annotation", attrs={"encoding": "application/x-tex"})
    if annotation is not None:
        tex = annotation.get_text()
        if tex and tex.strip():
            return _strip_tex_prefix(tex)
    alt = math_tag.get("alttext")
    if isinstance(alt, str) and alt.strip():
        return _strip_tex_prefix(alt)
    return _normalize_whitespace(math_tag.get_text(" ", strip=True))


def _normalize_whitespace(text: str) -> str:
    collapsed = re.sub(r"\s+", " ", text).strip()
    collapsed = re.sub(r"\$\s+([,.;:)\]}?!])", r"$\1", collapsed)
    collapsed = re.sub(r"([(\[{])\s+\$", r"\1$", collapsed)
    return collapsed


def _extract_clean_text(node: Tag | NavigableString, *, skip_classes: set[str] | None = None) -> str:
    """Convert a DOM subtree to clean text, extracting LaTeX from <math> without MathML duplication."""
    pieces: list[str] = []

    def _walk(current: Tag | NavigableString) -> None:
        if isinstance(current, NavigableString):
            pieces.append(str(current))
            return
        if not isinstance(current, Tag):
            return
        if skip_classes and _has_any_class(current, skip_classes):
            return
        if current.name == "math":
            latex = _extract_math_latex(current)
            if latex:
                if current.get("display") == "block":
                    pieces.append(f" $${latex}$$ ")
                else:
                    pieces.append(f"${latex}$")
            return
        if _has_class(current, "ltx_note_outer"):
            content = current.find(class_="ltx_note_content")
            if content is not None:
                note_text = _extract_clean_text(content, skip_classes={"ltx_note_type", "ltx_note_mark"})
                if note_text:
                    pieces.append(f" [Note: {note_text}]")
            return
        if current.name == "br":
            pieces.append(" ")
            return
        for child in current.children:
            if isinstance(child, (Tag, NavigableString)):
                _walk(child)

    _walk(node)
    return _normalize_whitespace("".join(pieces))


def _collect_refs_and_cites(
    node: Tag,
    *,
    cross_refs: list[CrossRef],
    ref_counter: list[int],
) -> tuple[list[str], list[str]]:
    ref_targets: list[str] = []
    citation_keys: list[str] = []
    seen_targets: set[str] = set()
    seen_cites: set[str] = set()

    for cite_tag in node.find_all("cite", class_="ltx_cite"):
        for link in cite_tag.find_all("a", class_="ltx_ref"):
            href = link.get("href")
            if isinstance(href, str) and href.startswith("#"):
                target = href[1:]
                if target and target not in seen_cites:
                    seen_cites.add(target)
                    citation_keys.append(target)

    for link in node.find_all("a", class_="ltx_ref"):
        if link.find_parent("cite", class_="ltx_cite") is not None:
            continue
        href = link.get("href")
        if not isinstance(href, str) or not href.startswith("#"):
            continue
        target = href[1:]
        if not target:
            continue
        if target not in seen_targets:
            seen_targets.add(target)
            ref_targets.append(target)
        ref_counter[0] += 1
        cross_refs.append(
            CrossRef(
                ref_id=f"ref-{ref_counter[0]}",
                target_id=target,
                text=_extract_clean_text(link),
                ref_type="citation" if target.startswith("bib.") else "ref",
            )
        )

    return ref_targets, citation_keys


def _parse_equation_row(
    row: Tag,
    *,
    default_id: str,
    section_id: str,
    context_loc_id: str | None,
) -> Equation | None:
    tag_span = row.find(class_="ltx_tag_equation")
    number = _extract_clean_text(tag_span).strip("() ") if tag_span is not None else None
    if number == "":
        number = None
    math_parts = [_extract_math_latex(m) for m in row.find_all("math")]
    math_parts = [part for part in math_parts if part]
    if not math_parts:
        return None
    latex = " ".join(math_parts)
    eq_id = row.get("id") if isinstance(row.get("id"), str) and row.get("id") else default_id
    return Equation(
        eq_id=eq_id,
        number=number,
        latex=latex,
        section_id=section_id,
        context_loc_id=context_loc_id,
    )


def _extract_equations_from_table(
    eq_table: Tag,
    *,
    section_id: str,
    context_loc_id: str | None,
    eq_counter: list[int],
) -> list[Equation]:
    extracted: list[Equation] = []
    if _has_class(eq_table, "ltx_equationgroup"):
        tbodies = eq_table.find_all("tbody", recursive=False)
        containers = tbodies if tbodies else [eq_table]
        for container in containers:
            container_id = container.get("id")
            rows = container.find_all("tr", class_="ltx_equation")
            if rows:
                for idx, row in enumerate(rows):
                    eq_counter[0] += 1
                    fallback = (
                        f"{container_id}" if container_id and idx == 0 else f"{eq_table.get('id') or section_id}.eq{eq_counter[0]}"
                    )
                    eq = _parse_equation_row(
                        row,
                        default_id=fallback,
                        section_id=section_id,
                        context_loc_id=context_loc_id,
                    )
                    if eq is not None:
                        extracted.append(eq)
    else:
        eq_counter[0] += 1
        table_id = eq_table.get("id")
        fallback = table_id if isinstance(table_id, str) and table_id else f"{section_id}.eq{eq_counter[0]}"
        rows = eq_table.find_all("tr", class_="ltx_equation")
        if rows:
            for idx, row in enumerate(rows):
                eq = _parse_equation_row(
                    row,
                    default_id=fallback if idx == 0 else f"{fallback}.{idx + 1}",
                    section_id=section_id,
                    context_loc_id=context_loc_id,
                )
                if eq is not None:
                    extracted.append(eq)
        else:
            math_parts = [_extract_math_latex(m) for m in eq_table.find_all("math")]
            math_parts = [part for part in math_parts if part]
            if math_parts:
                tag_span = eq_table.find(class_="ltx_tag_equation")
                number = _extract_clean_text(tag_span).strip("() ") if tag_span is not None else None
                extracted.append(
                    Equation(
                        eq_id=fallback,
                        number=number or None,
                        latex=" ".join(math_parts),
                        section_id=section_id,
                        context_loc_id=context_loc_id,
                    )
                )
    return extracted


def _parse_figure(fig_tag: Tag, *, section_id: str, base_url: str, fig_counter: list[int]) -> Figure:
    fig_counter[0] += 1
    fig_id = fig_tag.get("id")
    if not isinstance(fig_id, str) or not fig_id.strip():
        fig_id = f"{section_id}.F{fig_counter[0]}"

    caption_tag = fig_tag.find("figcaption", class_="ltx_caption")
    label = ""
    caption = ""
    if caption_tag is not None:
        tag_span = caption_tag.find(class_="ltx_tag_figure")
        if tag_span is not None:
            label = _extract_clean_text(tag_span).rstrip(": ")
        caption = _extract_clean_text(caption_tag, skip_classes={"ltx_tag_figure"})

    image_urls: list[str] = []
    for img in fig_tag.find_all("img"):
        src = img.get("src")
        if isinstance(src, str) and src.strip():
            image_urls.append(urljoin(base_url, src.strip()))
    for obj in fig_tag.find_all("object"):
        data = obj.get("data")
        obj_type = obj.get("type") or ""
        if isinstance(data, str) and data.strip() and (
            "image" in str(obj_type).lower()
            or data.lower().endswith((".svg", ".png", ".jpg", ".jpeg", ".webp"))
        ):
            resolved = urljoin(base_url, data.strip())
            if resolved not in image_urls:
                image_urls.append(resolved)

    return Figure(
        fig_id=fig_id,
        label=label or fig_id,
        caption=caption,
        image_urls=image_urls,
        section_id=section_id,
    )


def _tabular_to_rows(tabular: Tag) -> list[list[str]]:
    grid: list[list[str]] = []
    pending_rowspans: dict[int, tuple[int, str]] = {}

    for tr in tabular.find_all("tr"):
        row: list[str] = []
        col_idx = 0

        def _flush_pending() -> None:
            nonlocal col_idx
            while col_idx in pending_rowspans:
                rem, text = pending_rowspans[col_idx]
                row.append(text)
                if rem <= 1:
                    del pending_rowspans[col_idx]
                else:
                    pending_rowspans[col_idx] = (rem - 1, text)
                col_idx += 1

        _flush_pending()
        for cell in tr.find_all(["th", "td"], recursive=False):
            _flush_pending()
            text = _extract_clean_text(cell)
            colspan = int(cell.get("colspan", 1) or 1)
            rowspan = int(cell.get("rowspan", 1) or 1)
            for offset in range(max(1, colspan)):
                row.append(text if offset == 0 else "")
                if rowspan > 1:
                    pending_rowspans[col_idx] = (rowspan - 1, text if offset == 0 else "")
                col_idx += 1
        _flush_pending()
        if any(cell for cell in row):
            grid.append(row)

    if not grid:
        return []
    width = max(len(r) for r in grid)
    return [r + [""] * (width - len(r)) for r in grid]


def _rows_to_markdown(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    escaped = [[cell.replace("|", "\\|") for cell in row] for row in rows]
    header = "| " + " | ".join(escaped[0]) + " |"
    sep = "| " + " | ".join("---" for _ in escaped[0]) + " |"
    body = ["| " + " | ".join(row) + " |" for row in escaped[1:]]
    return "\n".join([header, sep, *body])


def _parse_table(table_fig: Tag, *, section_id: str, table_counter: list[int]) -> Table:
    table_counter[0] += 1
    table_id = table_fig.get("id")
    if not isinstance(table_id, str) or not table_id.strip():
        table_id = f"{section_id}.T{table_counter[0]}"

    caption_tag = table_fig.find("figcaption", class_="ltx_caption")
    label = ""
    caption = ""
    if caption_tag is not None:
        tag_span = caption_tag.find(class_="ltx_tag_table")
        if tag_span is not None:
            label = _extract_clean_text(tag_span).rstrip(": ")
        caption = _extract_clean_text(caption_tag, skip_classes={"ltx_tag_table"})

    tabular = table_fig.find("table", class_="ltx_tabular")
    rows = _tabular_to_rows(tabular) if tabular is not None else []
    markdown_table = _rows_to_markdown(rows)
    return Table(
        table_id=table_id,
        label=label or table_id,
        caption=caption,
        rows=rows,
        markdown_table=markdown_table,
        section_id=section_id,
    )


def _extract_block_text_excluding_equations(
    block: Tag,
    *,
    section_id: str,
    context_loc_id: str,
    equations: list[Equation],
    eq_counter: list[int],
    used_eq_ids: set[str],
) -> tuple[str, list[str]]:
    """Extract paragraph text while moving display equation tables into structured equations."""
    block_eq_ids: list[str] = []
    # Find display equation tables inside this block before extracting prose.
    eq_tables = [
        t
        for t in block.find_all("table")
        if _has_class(t, "ltx_equation") or _has_class(t, "ltx_equationgroup")
    ]
    # Ignore nested tables that live inside an already-captured ltx_equationgroup.
    top_eq_tables = [
        t
        for t in eq_tables
        if t.find_parent("table", class_=lambda c: c in {"ltx_equation", "ltx_equationgroup"}) is None
    ]

    placeholders: dict[int, str] = {}
    for eq_table in top_eq_tables:
        parsed_eqs = _extract_equations_from_table(
            eq_table,
            section_id=section_id,
            context_loc_id=context_loc_id,
            eq_counter=eq_counter,
        )
        labels: list[str] = []
        for eq in parsed_eqs:
            if eq.eq_id not in used_eq_ids:
                used_eq_ids.add(eq.eq_id)
                equations.append(eq)
            block_eq_ids.append(eq.eq_id)
            labels.append(f"[Equation {eq.eq_id}: $${eq.latex}$$]")
        placeholders[id(eq_table)] = " ".join(labels)

    pieces: list[str] = []

    def _walk(current: Tag | NavigableString) -> None:
        if isinstance(current, NavigableString):
            pieces.append(str(current))
            return
        if not isinstance(current, Tag):
            return
        if id(current) in placeholders:
            pieces.append(" " + placeholders[id(current)] + " ")
            return
        if current.name == "figure":
            return
        if current.name == "math":
            latex = _extract_math_latex(current)
            if latex:
                if current.get("display") == "block":
                    pieces.append(f" $${latex}$$ ")
                else:
                    pieces.append(f"${latex}$")
            return
        if _has_class(current, "ltx_note_outer"):
            content = current.find(class_="ltx_note_content")
            if content is not None:
                note_text = _extract_clean_text(content, skip_classes={"ltx_note_type", "ltx_note_mark"})
                if note_text:
                    pieces.append(f" [Note: {note_text}]")
            return
        if current.name == "br":
            pieces.append(" ")
            return
        for child in current.children:
            if isinstance(child, (Tag, NavigableString)):
                _walk(child)

    _walk(block)
    return _normalize_whitespace("".join(pieces)), block_eq_ids


def parse_arxiv_html(
    html: str,
    *,
    arxiv_id: str,
    paper_id: str,
    source_url: str,
    html_url: str,
) -> StructuredPaper:
    """Parse arXiv LaTeXML HTML into a deterministic StructuredPaper model."""
    soup = BeautifulSoup(html, "html.parser")
    doc = soup.find("article", class_="ltx_document")
    title_tag = soup.find("h1", class_="ltx_title_document")
    if doc is None and title_tag is None:
        raise ArxivParseError("HTML does not appear to be an arXiv LaTeXML document (missing ltx_document / ltx_title_document)")

    root: Tag = doc if doc is not None else soup

    base_tag = soup.find("base", href=True)
    base_url = str(base_tag["href"]).strip() if base_tag is not None else html_url.rstrip("/")

    if title_tag is not None:
        title = _extract_clean_text(title_tag)
    elif soup.title is not None:
        title = _normalize_whitespace(soup.title.get_text(" ", strip=True))
    else:
        title = ""
    if not title:
        raise ArxivParseError("Could not locate paper title in LaTeXML HTML")

    authors: list[str] = []
    for person in root.select(".ltx_authors .ltx_personname"):
        name = _extract_clean_text(person, skip_classes={"ltx_note", "ltx_note_frontmatter", "ltx_thanks_contribution"})
        if name:
            authors.append(name)

    cross_refs: list[CrossRef] = []
    ref_counter = [0]
    eq_counter = [0]
    fig_counter = [0]
    table_counter = [0]
    used_loc_ids: set[str] = set()
    used_eq_ids: set[str] = set()

    def _unique_loc(preferred: str | None, fallback_prefix: str, index: int) -> str:
        candidate = preferred.strip() if isinstance(preferred, str) and preferred.strip() else f"{fallback_prefix}.p{index}"
        base = candidate
        suffix = 2
        while candidate in used_loc_ids:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used_loc_ids.add(candidate)
        return candidate

    equations: list[Equation] = []
    figures: list[Figure] = []
    tables: list[Table] = []

    abstract_paragraphs: list[Paragraph] = []
    abstract_div = root.find(class_="ltx_abstract")
    if abstract_div is not None:
        p_tags = abstract_div.find_all("p", class_="ltx_p")
        if not p_tags:
            p_tags = [abstract_div]
        for idx, p_tag in enumerate(p_tags, start=1):
            loc_id = _unique_loc(p_tag.get("id"), "abstract", idx)
            text, block_eqs = _extract_block_text_excluding_equations(
                p_tag,
                section_id="abstract",
                context_loc_id=loc_id,
                equations=equations,
                eq_counter=eq_counter,
                used_eq_ids=used_eq_ids,
            )
            if not text:
                continue
            refs, cites = _collect_refs_and_cites(p_tag, cross_refs=cross_refs, ref_counter=ref_counter)
            abstract_paragraphs.append(
                Paragraph(
                    loc_id=loc_id,
                    section_id="abstract",
                    text=text,
                    block_type="abstract",
                    ref_targets=refs,
                    citation_keys=cites,
                    equation_ids=block_eqs,
                )
            )

    sections: list[Section] = []
    section_counter = [0]

    def _section_level(sec_tag: Tag) -> int:
        classes = sec_tag.get("class") or []
        for cls in classes:
            if cls in _SECTION_CLASSES:
                return _SECTION_CLASSES[cls]
        return 1

    def _walk_section(sec_tag: Tag, parent_id: str | None, parent_path: list[str]) -> Section | None:
        if _has_class(sec_tag, "ltx_bibliography"):
            return None

        section_counter[0] += 1
        sec_id = sec_tag.get("id")
        if not isinstance(sec_id, str) or not sec_id.strip():
            sec_id = f"sec-{section_counter[0]}"

        heading = None
        for child in sec_tag.children:
            if isinstance(child, Tag) and child.name in {"h1", "h2", "h3", "h4", "h5", "h6"} and _has_class(child, "ltx_title"):
                heading = child
                break

        number: str | None = None
        sec_title = sec_id
        if heading is not None:
            tag_span = heading.find(class_="ltx_tag")
            if tag_span is not None:
                number = _extract_clean_text(tag_span) or None
            sec_title = _extract_clean_text(heading, skip_classes={"ltx_tag"}) or sec_id

        label_for_path = f"{number} {sec_title}".strip() if number else sec_title
        path = [*parent_path, label_for_path]
        level = _section_level(sec_tag)

        sec_paragraphs: list[Paragraph] = []
        para_idx = 0
        subsection_ids: list[str] = []

        section_obj = Section(
            section_id=sec_id,
            level=level,
            number=number,
            title=sec_title,
            parent_id=parent_id,
            path=path,
        )
        sections.append(section_obj)

        def _scan_children(container: Tag) -> None:
            nonlocal para_idx
            for child in container.children:
                if not isinstance(child, Tag):
                    continue
                if child is heading:
                    continue
                if child.name == "section":
                    if _has_class(child, "ltx_bibliography"):
                        continue
                    sub_sec = _walk_section(child, sec_id, path)
                    if sub_sec is not None:
                        subsection_ids.append(sub_sec.section_id)
                    continue
                if child.name == "figure":
                    if _has_class(child, "ltx_table"):
                        tables.append(_parse_table(child, section_id=sec_id, table_counter=table_counter))
                    else:
                        figures.append(_parse_figure(child, section_id=sec_id, base_url=base_url, fig_counter=fig_counter))
                    continue
                if child.name == "table" and (_has_class(child, "ltx_equation") or _has_class(child, "ltx_equationgroup")):
                    for eq in _extract_equations_from_table(
                        child,
                        section_id=sec_id,
                        context_loc_id=sec_paragraphs[-1].loc_id if sec_paragraphs else None,
                        eq_counter=eq_counter,
                    ):
                        if eq.eq_id not in used_eq_ids:
                            used_eq_ids.add(eq.eq_id)
                            equations.append(eq)
                    continue
                if _has_any_class(child, _CONTENT_BLOCK_CLASSES) or child.name == "p":
                    para_idx += 1
                    loc_id = _unique_loc(child.get("id"), sec_id, para_idx)
                    text, block_eqs = _extract_block_text_excluding_equations(
                        child,
                        section_id=sec_id,
                        context_loc_id=loc_id,
                        equations=equations,
                        eq_counter=eq_counter,
                        used_eq_ids=used_eq_ids,
                    )
                    if text:
                        refs, cites = _collect_refs_and_cites(child, cross_refs=cross_refs, ref_counter=ref_counter)
                        block_type = "para"
                        for cls in ("ltx_theorem", "ltx_proof", "ltx_float", "ltx_itemize", "ltx_enumerate"):
                            if _has_class(child, cls):
                                block_type = cls.replace("ltx_", "")
                                break
                        sec_paragraphs.append(
                            Paragraph(
                                loc_id=loc_id,
                                section_id=sec_id,
                                text=text,
                                block_type=block_type,
                                ref_targets=refs,
                                citation_keys=cites,
                                equation_ids=block_eqs,
                            )
                        )
                    for nested_fig in child.find_all("figure"):
                        if nested_fig.find_parent("figure") is not None:
                            continue
                        if _has_class(nested_fig, "ltx_table"):
                            tables.append(_parse_table(nested_fig, section_id=sec_id, table_counter=table_counter))
                        else:
                            figures.append(_parse_figure(nested_fig, section_id=sec_id, base_url=base_url, fig_counter=fig_counter))
                    continue
                # Descend into generic wrapper divs (e.g., ltx_logical-block) without crossing into sections.
                _scan_children(child)

        _scan_children(sec_tag)
        section_obj.paragraphs = sec_paragraphs
        section_obj.subsection_ids = subsection_ids
        return section_obj

    def _walk_top(container: Tag) -> None:
        for top_child in container.children:
            if not isinstance(top_child, Tag):
                continue
            if top_child.name == "section":
                _walk_section(top_child, None, [])
            elif not _has_class(top_child, "ltx_abstract"):
                _walk_top(top_child)

    _walk_top(root)

    references: list[BibEntry] = []
    for bib_item in root.find_all("li", class_="ltx_bibitem"):
        bib_id = bib_item.get("id")
        if not isinstance(bib_id, str) or not bib_id.strip():
            bib_id = f"bib-{len(references) + 1}"
        tag_span = bib_item.find(class_="ltx_tag_bibitem")
        label = _extract_clean_text(tag_span).strip("[] ") if tag_span is not None else ""
        text = _extract_clean_text(bib_item, skip_classes={"ltx_tag_bibitem"})
        if text:
            references.append(BibEntry(bib_id=bib_id, label=label, text=text))

    if not abstract_paragraphs and not any(sec.paragraphs for sec in sections):
        raise ArxivParseError("Parsed LaTeXML document contains no abstract or section content")

    return StructuredPaper(
        paper_id=paper_id,
        arxiv_id=arxiv_id,
        source_url=source_url,
        html_url=html_url,
        title=title,
        authors=authors,
        abstract_paragraphs=abstract_paragraphs,
        sections=sections,
        equations=equations,
        figures=figures,
        tables=tables,
        cross_refs=cross_refs,
        references=references,
    )
