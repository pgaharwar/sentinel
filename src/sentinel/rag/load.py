"""RAG step 1, load: download a filing and turn its HTML into clean, sectioned text.

Why this step exists: embeddings and models work on plain text, but a 10-K is ~100 pages of
HTML full of styling, hidden XBRL data and layout tables. Search also works much better when
every piece of text knows which part of the filing it came from ("Item 1A. Risk Factors"), so
we keep the filing's own section structure instead of one big blob.

The four steps, in order:
1. find_filing()       the latest 10-K or 10-Q for a ticker (SEC submissions API)
2. download_once()     download its main HTML document, once (kept in .data/raw/)
3. html_to_text()      drop hidden data, styling and page numbers; tables become "a | b" rows
4. split_sections()    cut the text at the filing's "Item" headings

Alternatives: LangChain document loaders (for example `UnstructuredHTMLLoader`) or libraries
such as `edgartools` do steps 2 to 4 for you. Doing them by hand shows what a loader does and
where it can go wrong (the table of contents, hidden text, tables).
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

from sentinel.config import Settings
from sentinel.data import edgar
from sentinel.data.companies import Company, normalize_ticker
from sentinel.data.http import DataSourceError

FORMS = ("10-K", "10-Q")


@dataclass
class Section:
    part: str | None  # "I", "II", ... (10-Qs reuse item numbers in each part)
    item: str  # "1A"
    title: str  # "Risk Factors"
    text: str


@dataclass
class LoadedFiling:
    ticker: str
    company: str
    cik: int
    form: str
    filed: str
    period: str | None
    url: str
    sections: list[Section]


async def load_filing(ticker: str, form: str, settings: Settings) -> LoadedFiling:
    """Steps 1 to 4 for the latest filing of `form` ("10-K" or "10-Q")."""
    if form not in FORMS:
        raise DataSourceError(f"form must be one of {', '.join(FORMS)}")
    company = await edgar.lookup_company(normalize_ticker(ticker), settings)
    filing = await find_filing(company, form, settings)
    html = await download_once(company, filing, settings)
    # Parsing a multi-megabyte page takes about a second of CPU: run it in a thread so the
    # event loop (and every other request on the server) isn't blocked meanwhile.
    text = await asyncio.to_thread(html_to_text, html)
    return LoadedFiling(
        ticker=company.ticker,
        company=company.name,
        cik=company.cik,
        form=filing["form"],
        filed=filing["filed"],
        period=filing["period"],
        url=filing["url"],
        sections=split_sections(text),
    )


async def find_filing(company: Company, form: str, settings: Settings) -> dict[str, Any]:
    """The latest original `form` filing. Amendments ("10-K/A") often hold only a few pages."""
    candidates = await edgar.recent_filings(company, [form], 10, settings)
    for filing in candidates:
        if filing["form"] == form:
            return filing
    raise DataSourceError(f"No original {form} found for {company.ticker}, only amendments")


# GAP G9: raw filings are cached on local disk, not in shared object storage.
async def download_once(company: Company, filing: dict[str, Any], settings: Settings) -> str:
    """The filing's HTML, downloaded once and kept in `.data/raw/`.

    A filed document never changes, so re-running load (with new cleaning rules, say) doesn't
    need the SEC again. In production this would be an object-storage bucket (S3 or MinIO).
    """
    name = f"{company.ticker}_{filing['form']}_{filing['filed']}.html"
    path = settings.data_dir / "raw" / name
    if path.exists():
        return await asyncio.to_thread(path.read_text, encoding="utf-8")
    html = await edgar.fetch_document(filing["url"], settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    await asyncio.to_thread(path.write_text, html, encoding="utf-8")
    return html


# --- step 3: HTML to text ---------------------------------------------------------------------

HIDDEN_STYLE = re.compile(r"display:\s*none", re.IGNORECASE)
BLOCK_TAGS = ["p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"]


def html_to_text(html: str) -> str:
    """Readable text from filing HTML: one line per paragraph, tables as "a | b" rows."""
    soup = BeautifulSoup(html, "lxml")

    # Inline XBRL filings carry a hidden copy of the financial data in <ix:header>; it is
    # machine-readable data, not part of what a reader sees.
    for tag in soup.find_all(["script", "style", "ix:header"]):
        tag.decompose()
    for tag in soup.find_all(style=HIDDEN_STYLE):
        tag.decompose()

    # Tables: one line per row with the cells joined, so a number stays next to its label.
    # SEC tables use many empty spacer cells; drop them.
    for table in soup.find_all("table"):
        rows = []
        for tr in table.find_all("tr"):
            cells = [cell.get_text(" ", strip=True) for cell in tr.find_all(["td", "th"])]
            cells = [cell for cell in cells if cell]
            if cells:
                rows.append(" | ".join(cells))
        table.replace_with("\n" + "\n".join(rows) + "\n")

    # A line break after each block element; inline elements (spans, XBRL number tags)
    # stay inside their sentence.
    for tag in soup.find_all(BLOCK_TAGS):
        tag.insert_after("\n")

    return drop_page_markers(tidy(soup.get_text()))


# Curly quotes become straight ones, so a search for "management's" matches the text.
STRAIGHT_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})


def tidy(text: str) -> str:
    """Straighten quotes, collapse whitespace inside lines and runs of blank lines."""
    text = text.replace("\xa0", " ").translate(STRAIGHT_QUOTES)
    lines = [" ".join(line.split()) for line in text.splitlines()]
    kept: list[str] = []
    for line in lines:
        if line or (kept and kept[-1]):  # at most one blank line in a row
            kept.append(line)
    return "\n".join(kept).strip()


# A printed filing repeats a page number and a "Table of Contents" link (back to the top) on
# every page. In the text they become stray lines, often in the middle of a sentence:
#     "...may not be able to adopt our new" / "16" / "Table of Contents" / "products as fast..."
# They add noise to embeddings, keyword search and what the model reads. "F-12" is the
# numbering of the financial statement pages; 1 to 3 digits, so a year on its own line stays.
PAGE_MARKER = re.compile(r"^(?:page\s+)?(?:F-)?\d{1,3}$|^table of contents$", re.IGNORECASE)
SENTENCE_END = (".", "!", "?", ":", ";", '"', ")")


def drop_page_markers(text: str) -> str:
    """Remove page numbers and "Table of Contents" lines, and rejoin a paragraph that a page
    break cut in two (the next line starts in lower case and the previous one didn't end)."""
    kept: list[str] = []
    after_break = False
    for line in text.splitlines():
        if PAGE_MARKER.match(line):
            while kept and not kept[-1]:  # blank lines before the page break
                kept.pop()
            after_break = True
            continue
        if after_break and not line:  # blank lines after it
            continue
        if after_break and kept and line[:1].islower() and not kept[-1].endswith(SENTENCE_END):
            kept[-1] += " " + line  # the same paragraph, continued on the next page
        elif after_break and kept:
            kept += ["", line]  # a new paragraph: keep the blank line between them
        else:
            kept.append(line)
        after_break = False
    return "\n".join(kept)


# --- step 4: split into sections ----------------------------------------------------------------

# "Item 1A. Risk Factors", "ITEM 7 - MANAGEMENT'S DISCUSSION ...", "Item 2.Properties"
# The dashes \u2013 and \u2014 are the en and em dashes some filings use in headings.
ITEM_HEADING = re.compile(r"^item\s+(\d{1,2}[a-c]?)\s*[.:\-\u2013\u2014|]?\s*(.*)$", re.IGNORECASE)
PART_HEADING = re.compile(r"^part\s+(iv|i{1,3})\b", re.IGNORECASE)
MAX_HEADING_CHARS = 120  # longer lines are sentences that mention an item ("see Item 7 ...")
MIN_SECTION_CHARS = 300  # the table of contents lists every heading with (almost) no text


def split_sections(text: str) -> list[Section]:
    """Cut the text at "Item" headings. If none are found, return the whole text as one."""
    lines = text.splitlines()
    headings = []  # (first line of the section's text, part, item, title)
    boundaries = []  # line numbers of every heading, "Part" ones included: sections end there
    part = None
    for number, line in enumerate(lines):
        if len(line) > MAX_HEADING_CHARS:
            continue
        if match := PART_HEADING.match(line):
            part = match.group(1).upper()
            boundaries.append(number)
        elif match := ITEM_HEADING.match(line):
            boundaries.append(number)
            title = match.group(2).strip(" |.")
            text_starts = number + 1
            if not title:
                # The heading is split over two lines ("Item 1A." / "Risk Factors"): the title
                # is the next non-blank line, and the section's text starts after it.
                title_line = _next_non_blank(lines, number + 1)
                if title_line is not None:
                    title = lines[title_line]
                    text_starts = title_line + 1
            headings.append((text_starts, part, match.group(1).upper(), title))

    # Every heading appears twice: once in the table of contents, once above the real text.
    # Keep the occurrence with the most text under it.
    best: dict[tuple[str | None, str], tuple[int, Section]] = {}
    for start, part, item, title in headings:
        end = next((b for b in boundaries if b >= start), len(lines))
        body = "\n".join(lines[start:end]).strip()
        if len(body) < MIN_SECTION_CHARS:
            continue
        current = best.get((part, item))
        if current is None or len(body) > len(current[1].text):
            best[(part, item)] = (start, Section(part, item, title, body))

    if not best:
        return [Section(None, "ALL", "Full document", text)]
    return [section for _, section in sorted(best.values(), key=lambda pair: pair[0])]


def _next_non_blank(lines: list[str], start: int) -> int | None:
    for number in range(start, min(start + 3, len(lines))):
        if lines[number]:
            return number
    return None


# --- saving, so each step's output can be opened and the next step can start from it ---------


def save(filing: LoadedFiling, data_dir: Path) -> Path:
    path = data_dir / "filings" / f"{filing.ticker}_{filing.form}_{filing.filed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(filing), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def read_saved(path: Path) -> LoadedFiling:
    data = json.loads(path.read_text(encoding="utf-8"))
    data["sections"] = [Section(**section) for section in data["sections"]]
    return LoadedFiling(**data)
