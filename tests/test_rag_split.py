"""RAG step 2 (split): the chunking rules, chunk headers and ids, and the command end to end."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from fakes import mock_transport
from sentinel.cli import main
from sentinel.config import get_settings
from sentinel.data import http
from sentinel.rag.load import LoadedFiling, Section, load_filing, save
from sentinel.rag.split import (
    count_words,
    overlap_tail,
    read_chunks,
    save_chunks,
    split_filing,
    split_text,
)
from test_rag_load import DOC_PATH, SAMPLE_HTML, SEC_TICKERS, SUBMISSIONS


def paragraph(label: str, words: int) -> str:
    """A paragraph of `words` words made of 10-word sentences: "A1 a2 ... a10. A11 ..."."""
    out = []
    for i in range(1, words + 1):
        word = f"{label}{i}"
        out.append(word.capitalize() if i % 10 == 1 else word)
        if i % 10 == 0:
            out[-1] += "."
    return " ".join(out)


# --- the chunking rules ----------------------------------------------------------------------


def test_short_text_is_one_chunk() -> None:
    assert split_text("One short paragraph.", 400, 50) == ["One short paragraph."]
    assert split_text("", 400, 50) == []


def test_whole_paragraphs_are_packed_up_to_the_limit() -> None:
    text = "\n".join([paragraph("a", 150), paragraph("b", 150), paragraph("c", 150)])
    chunks = split_text(text, 400, 0)
    assert len(chunks) == 2
    assert chunks[0].startswith("A1 ") and chunks[0].endswith("b150.")  # a and b fit together
    assert chunks[1].startswith("C1 ")  # c starts a new chunk, never cut mid-paragraph


def test_no_chunk_is_over_the_limit() -> None:
    text = "\n".join(
        paragraph(c, n) for c, n in zip("abcdefg", [120, 330, 90, 900, 30, 410, 60], strict=True)
    )
    for chunk in split_text(text, 400, 50):
        assert count_words(chunk) <= 400


def test_each_chunk_starts_with_the_end_of_the_previous_one() -> None:
    text = "\n".join([paragraph("a", 300), paragraph("b", 300)])
    first, second = split_text(text, 400, 50)
    assert first.endswith("a300.")  # paragraph b didn't fit, so the first chunk ends after a
    # The second starts with a's last whole sentences (10 words each here), at most 50 words.
    assert second.startswith("A251 a252")
    assert second.splitlines()[0].endswith("a300.")


def test_long_paragraphs_split_at_sentences_and_giant_sentences_by_words() -> None:
    long_paragraph = paragraph("a", 900)  # far over the limit: cut at sentence ends
    chunks = split_text(long_paragraph, 400, 0)
    assert all(chunk.split()[-1].endswith(".") for chunk in chunks)  # each ends on a sentence

    no_full_stops = " ".join(f"w{i}" for i in range(1000))  # one 1,000-word "sentence"
    sizes = [count_words(chunk) for chunk in split_text(no_full_stops, 400, 0)]
    assert sizes == [400, 400, 200]


def test_overlap_falls_back_to_last_words_when_a_sentence_is_too_long() -> None:
    assert overlap_tail("one two three four five six", 3) == "four five six"
    assert overlap_tail("First sentence here. Second one.", 3) == "Second one."


def test_overlap_must_be_smaller_than_the_chunk() -> None:
    with pytest.raises(ValueError, match="overlap must be smaller"):
        split_text("text", 50, 50)


# --- chunks of a filing ------------------------------------------------------------------------


FILING = LoadedFiling(
    ticker="NVDA",
    company="NVIDIA CORP",
    cik=1045810,
    form="10-Q",
    filed="2025-08-27",
    period="2025-07-27",
    url="https://www.sec.gov/Archives/edgar/data/1045810/x/nvda-20250727.htm",
    sections=[
        Section("I", "2", "Management's Discussion and Analysis", paragraph("m", 700)),
        Section("II", "1A", "Risk Factors", paragraph("r", 100)),
    ],
)


def test_chunks_never_cross_sections_and_carry_context() -> None:
    chunks = split_filing(FILING, 400, 50)
    assert [c.item for c in chunks] == ["2", "2", "1A"]
    assert [c.id for c in chunks] == [
        "NVDA_10-Q_2025-08-27_I-2_001",
        "NVDA_10-Q_2025-08-27_I-2_002",
        "NVDA_10-Q_2025-08-27_II-1A_001",
    ]
    risk = chunks[-1]
    assert risk.header == (
        "NVIDIA CORP (NVDA) 10-Q, period ending 2025-07-27 · Part II, Item 1A: Risk Factors"
    )
    assert risk.embedding_text() == f"{risk.header}\n{risk.text}"
    assert risk.words == 100


def test_chunk_ids_are_stable_across_runs() -> None:
    assert [c.id for c in split_filing(FILING)] == [c.id for c in split_filing(FILING)]


def test_chunks_round_trip_through_jsonl(tmp_path: Path) -> None:
    chunks = split_filing(FILING)
    path = save_chunks(chunks, FILING, tmp_path)
    assert path == tmp_path / "chunks" / "NVDA_10-Q_2025-08-27.jsonl"
    assert len(path.read_text().splitlines()) == len(chunks)  # one chunk per line
    assert read_chunks(path) == chunks


# --- the raw-HTML cache and the commands ---------------------------------------------------------


@pytest.fixture
def sec_up(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[httpx.Request]:
    sent: list[httpx.Request] = []
    routes = {
        "/files/company_tickers.json": SEC_TICKERS,
        "/submissions/CIK0001045810.json": SUBMISSIONS,
        DOC_PATH: SAMPLE_HTML,
    }
    monkeypatch.setattr(http, "transport", mock_transport(routes, sent))
    monkeypatch.setenv("SENTINEL_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    return sent


async def test_a_filing_is_downloaded_only_once(
    sec_up: list[httpx.Request], tmp_path: Path
) -> None:
    await load_filing("NVDA", "10-K", get_settings())
    await load_filing("NVDA", "10-K", get_settings())
    downloads = [r for r in sec_up if r.url.path == DOC_PATH]
    assert len(downloads) == 1
    assert (tmp_path / "raw" / "NVDA_10-K_2025-02-26.html").read_text() == SAMPLE_HTML


async def test_split_command_uses_the_saved_filing(
    sec_up: list[httpx.Request], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    save(await load_filing("NVDA", "10-K", get_settings()), tmp_path)
    assert main(["rag", "split", "nvda", "--words", "60", "--overlap", "10", "--show", "2"]) == 0
    out = capsys.readouterr().out
    assert "settings: 60 words per chunk, 10 words of overlap" in out
    assert "--- chunk 2 of" in out
    assert "NVIDIA CORP (NVDA) 10-K, period ending 2025-01-26 · Part I, Item 1: Business" in out
    assert (tmp_path / "chunks" / "NVDA_10-K_2025-02-26.jsonl").exists()


def test_split_command_asks_for_load_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SENTINEL_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    assert main(["rag", "split", "AMD"]) == 1
    assert "run `sentinel rag load AMD` first" in capsys.readouterr().out
