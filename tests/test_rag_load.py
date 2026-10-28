"""RAG step 1 (load): HTML to text, splitting into sections, and the whole step end to end."""

from __future__ import annotations

from pathlib import Path

import pytest

from fakes import mock_transport
from sentinel.cli import main
from sentinel.config import get_settings
from sentinel.data import http
from sentinel.data.http import DataSourceError
from sentinel.rag.load import (
    drop_page_markers,
    html_to_text,
    load_filing,
    read_saved,
    save,
    split_sections,
)

SAMPLE_HTML = (Path(__file__).parent / "fixtures" / "sample_10k.html").read_text()

SEC_TICKERS = {"0": {"cik_str": 1045810, "ticker": "NVDA", "title": "NVIDIA CORP"}}
SUBMISSIONS = {
    "filings": {
        "recent": {
            # Newest first: an amendment, then the original 10-K the loader should pick.
            "form": ["10-K/A", "10-K", "10-Q"],
            "filingDate": ["2025-04-01", "2025-02-26", "2024-11-20"],
            "reportDate": ["2025-01-26", "2025-01-26", "2024-10-27"],
            "accessionNumber": [
                "0001045810-25-000050",
                "0001045810-25-000023",
                "0001045810-24-000316",
            ],
            "primaryDocument": ["nvda-10ka.htm", "nvda-20250126.htm", "nvda-20241027.htm"],
        }
    }
}
DOC_PATH = "/Archives/edgar/data/1045810/000104581025000023/nvda-20250126.htm"


@pytest.fixture
def sec_up(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    routes = {
        "/files/company_tickers.json": SEC_TICKERS,
        "/submissions/CIK0001045810.json": SUBMISSIONS,
        DOC_PATH: SAMPLE_HTML,
    }
    monkeypatch.setattr(http, "transport", mock_transport(routes))
    monkeypatch.setenv("SENTINEL_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()


# --- step 3: HTML to text ----------------------------------------------------------------------


def test_html_to_text_drops_hidden_data_and_markup() -> None:
    text = html_to_text(SAMPLE_HTML)
    assert "HIDDEN XBRL DATA" not in text  # the inline XBRL header
    assert "must not appear" not in text  # display:none
    assert "tracking" not in text and "color: red" not in text  # script and style


def test_inline_numbers_stay_in_their_sentence() -> None:
    text = html_to_text(SAMPLE_HTML)
    assert "Revenue was $60.9 billion in fiscal year 2025" in text


def test_tables_become_rows_without_spacer_cells() -> None:
    lines = html_to_text(SAMPLE_HTML).splitlines()
    assert "Data Center | $ | 47,525 | $ | 15,005" in lines
    assert "Fiscal 2025 | Fiscal 2024" in lines


def test_page_numbers_and_contents_links_are_dropped_and_split_paragraphs_rejoined() -> None:
    text = "\n".join(
        [
            "Customers may not be able to adopt our new",
            "",
            "16",
            "",
            "Table of Contents",
            "",
            "products as fast as forecasted.",
            "F-12",
            "TABLE OF CONTENTS",
            "Item 7. Management's Discussion",
        ]
    )
    assert drop_page_markers(text).splitlines() == [
        "Customers may not be able to adopt our new products as fast as forecasted.",
        "",
        "Item 7. Management's Discussion",  # capitalised: a new paragraph, not a continuation
    ]


def test_page_markers_leave_real_text_alone() -> None:
    text = "Revenue | $ | 16\n2025\nWe had 16 customers.\nSee the Table of Contents above."
    assert drop_page_markers(text) == text  # numbers in rows and sentences, a year, a mention


def test_html_page_breaks_disappear_from_the_text() -> None:
    html = (
        "<p>Customers may not be able to adopt our new</p>"
        '<div style="text-align:center">16</div><hr style="page-break-after:always"/>'
        '<div><a href="#toc">Table of Contents</a></div>'
        "<p>products as fast as forecasted.</p>"
    )
    assert html_to_text(html) == (
        "Customers may not be able to adopt our new products as fast as forecasted."
    )


# --- step 4: sections ------------------------------------------------------------------------


def test_sections_skip_the_table_of_contents() -> None:
    sections = split_sections(html_to_text(SAMPLE_HTML))
    assert [(s.part, s.item, s.title) for s in sections] == [
        ("I", "1", "Business"),
        ("I", "1A", "Risk Factors"),  # heading split over two lines
        (
            "II",
            "7",
            "Management's Discussion and Analysis of Financial Condition and Results of Operations",
        ),
    ]
    business, risks, mdna = sections
    assert business.text.startswith("Example Chips designs accelerated computing")
    assert "Page" not in business.text  # the real section, not the table-of-contents row
    # A sentence that mentions "Item 7" is text, not a heading.
    assert "see Item 7 of this report" in risks.text
    assert "Data Center | $ | 47,525" in mdna.text


def test_10q_items_repeat_in_each_part() -> None:
    body = "Lorem ipsum dolor sit amet. " * 20
    text = "\n".join(
        [
            "PART I",
            "Item 1. Financial Statements",
            body,
            "Item 2. Management's Discussion and Analysis",
            body,
            "PART II",
            "Item 1. Legal Proceedings",
            body,
            "Item 1A. Risk Factors",
            body,
        ]
    )
    keys = [(s.part, s.item) for s in split_sections(text)]
    assert keys == [("I", "1"), ("I", "2"), ("II", "1"), ("II", "1A")]


def test_text_without_headings_is_one_section() -> None:
    sections = split_sections("An 8-K style document.\nNo item headings here.")
    assert len(sections) == 1 and sections[0].item == "ALL"


# --- the whole step ------------------------------------------------------------------------


async def test_load_picks_the_original_filing_and_saves_it(sec_up: None, tmp_path: Path) -> None:
    filing = await load_filing("nvda", "10-K", get_settings())
    assert (filing.ticker, filing.form, filing.filed) == ("NVDA", "10-K", "2025-02-26")
    assert filing.url.endswith(DOC_PATH)
    assert [s.item for s in filing.sections] == ["1", "1A", "7"]

    path = save(filing, tmp_path)
    assert path == tmp_path / "filings" / "NVDA_10-K_2025-02-26.json"
    assert read_saved(path) == filing  # what step 2 will start from


async def test_load_rejects_other_forms() -> None:
    with pytest.raises(DataSourceError, match="form must be one of 10-K, 10-Q"):
        await load_filing("NVDA", "8-K", get_settings())


def test_cli_prints_sections_and_one_in_full(
    sec_up: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["rag", "load", "NVDA", "--show", "1a"]) == 0
    out = capsys.readouterr().out
    assert "NVIDIA CORP (NVDA) 10-K" in out
    assert "I     1A" in out and "Risk Factors" in out
    assert "3 sections" in out
    assert "--- Part I, Item 1A. Risk Factors ---" in out
    assert (tmp_path / "filings" / "NVDA_10-K_2025-02-26.json").exists()


def test_cli_reports_a_failed_download(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(http, "transport", mock_transport({}))  # every URL: 404
    assert main(["rag", "load", "NVDA"]) == 1
    assert "Could not load the filing" in capsys.readouterr().err
