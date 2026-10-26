"""RAG step 3 (embed): the fake embedder, cosine similarity, batching, saved vectors, commands."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from langchain_core.embeddings import Embeddings

from fakes import mock_transport
from sentinel.cli import main
from sentinel.config import get_settings
from sentinel.data import http
from sentinel.rag import embed
from sentinel.rag.embed import (
    HashEmbeddings,
    SavedVectors,
    cosine_similarity,
    embed_chunks,
    most_similar,
    read_vectors,
    save_vectors,
)
from sentinel.rag.split import Chunk
from test_rag_load import DOC_PATH, SAMPLE_HTML, SEC_TICKERS, SUBMISSIONS


def chunk(n: int, text: str = "some text") -> Chunk:
    return Chunk(
        id=f"NVDA_10-K_2025-02-26_I-1_{n:03d}",
        ticker="NVDA",
        form="10-K",
        filed="2025-02-26",
        period="2025-01-26",
        part="I",
        item="1",
        title="Business",
        url="https://www.sec.gov/x",
        header="NVIDIA CORP (NVDA) 10-K · Part I, Item 1: Business",
        text=text,
        words=len(text.split()),
    )


# --- the fake embedder and the similarity arithmetic ---------------------------------------------


def test_hash_embeddings_are_stable_unit_vectors() -> None:
    model = HashEmbeddings(dimensions=64)
    a = model.embed_query("Export controls on chips")
    assert a == model.embed_query("Export controls on chips")  # same text, same vector
    assert len(a) == 64
    assert math.isclose(math.sqrt(sum(x * x for x in a)), 1.0)  # length 1


def test_shared_words_mean_higher_similarity() -> None:
    model = HashEmbeddings()
    question = model.embed_query("export controls")
    related = model.embed_query("New export controls limit chip sales to China.")
    unrelated = model.embed_query("Gaming revenue grew on strong holiday demand.")
    assert cosine_similarity(question, related) > cosine_similarity(question, unrelated)


def test_cosine_similarity() -> None:
    assert math.isclose(cosine_similarity([1.0, 2.0], [2.0, 4.0]), 1.0)  # same direction
    assert cosine_similarity([1.0, 0.0], [0.0, 3.0]) == 0.0  # perpendicular: unrelated
    assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0  # an empty vector matches nothing


def test_most_similar_ranks_best_first() -> None:
    vectors = [[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]]
    ranked = most_similar([0.0, 1.0], vectors, top=2)
    assert [i for i, _ in ranked] == [2, 1]
    assert math.isclose(ranked[0][1], 1.0) and math.isclose(ranked[1][1], 0.8)


# --- embedding chunks ----------------------------------------------------------------------------


class Recording(Embeddings):
    """Records each request's batch, so tests can see what was sent."""

    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(texts)
        return [[float(len(t))] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text))]


async def test_chunks_are_embedded_in_batches_with_their_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recording = Recording()
    monkeypatch.setattr(embed, "get_embedder", lambda model: recording)
    chunks = [chunk(n, f"text {n}") for n in range(130)]
    vectors = await embed_chunks(chunks, get_settings())
    assert [len(batch) for batch in recording.batches] == [64, 64, 2]
    assert len(vectors) == 130  # one vector per chunk, in order
    assert recording.batches[0][0] == f"{chunks[0].header}\ntext 0"  # header + text


def test_saved_vectors_round_trip(tmp_path: Path) -> None:
    chunks_path = tmp_path / "chunks" / "NVDA_10-K_2025-02-26.jsonl"
    saved = SavedVectors("fake:hash", ["a", "b"], [[0.1234567891, 0.5], [1.0, 0.0]])
    path = save_vectors(saved, chunks_path)
    assert path == tmp_path / "vectors" / "NVDA_10-K_2025-02-26.json"
    back = read_vectors(path)
    assert back.model == "fake:hash" and back.chunk_ids == ["a", "b"]
    assert back.vectors[0] == [0.123457, 0.5]  # rounded to 6 decimals


# --- the commands, end to end on the sample filing -----------------------------------------


@pytest.fixture
def indexed_sample(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> Path:
    """The sample 10-K loaded, split into small chunks and embedded with the fake model.
    (It takes `capsys` so the commands' output is captured for the tests that read it.)"""
    routes = {
        "/files/company_tickers.json": SEC_TICKERS,
        "/submissions/CIK0001045810.json": SUBMISSIONS,
        DOC_PATH: SAMPLE_HTML,
    }
    monkeypatch.setattr(http, "transport", mock_transport(routes))
    monkeypatch.setenv("SENTINEL_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    assert main(["rag", "load", "NVDA"]) == 0
    assert main(["rag", "split", "NVDA", "--words", "60", "--overlap", "10"]) == 0
    assert main(["rag", "embed", "NVDA"]) == 0
    return tmp_path


def test_embed_saves_one_vector_per_chunk(
    indexed_sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = capsys.readouterr().out
    assert "model:   fake:hash" in out and "sent in 1 request\n" in out
    assert "vectors: 1536 numbers each" in out
    saved = read_vectors(indexed_sample / "vectors" / "NVDA_10-K_2025-02-26.json")
    assert len(saved.vectors) == len(saved.chunk_ids) == 6


def test_similar_finds_the_right_section(
    indexed_sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    assert main(["rag", "similar", "NVDA", "export controls on advanced chips", "--top", "2"]) == 0
    out = capsys.readouterr().out
    first_result = out.split("rank  score  chunk\n")[1].splitlines()[0]
    assert "_I-1A_" in first_result and "Risk Factors" in first_result


def test_similar_refuses_vectors_from_another_model(
    indexed_sample: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SENTINEL_EMBEDDING_MODEL", "fake:other")
    get_settings.cache_clear()
    assert main(["rag", "similar", "NVDA", "export controls"]) == 1
    assert "Vectors from different models can't be compared" in capsys.readouterr().err


def test_similar_notices_re_split_chunks(
    indexed_sample: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["rag", "split", "NVDA", "--words", "40", "--overlap", "5"]) == 0
    capsys.readouterr()
    assert main(["rag", "similar", "NVDA", "export controls"]) == 1
    assert "chunks changed since they were embedded" in capsys.readouterr().out


def test_embed_reports_a_provider_failure(
    indexed_sample: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class Failing(Recording):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise RuntimeError("invalid API key")

    monkeypatch.setattr(embed, "get_embedder", lambda model: Failing())
    assert main(["rag", "embed", "NVDA"]) == 1
    assert "Embedding failed: RuntimeError: invalid API key" in capsys.readouterr().err
