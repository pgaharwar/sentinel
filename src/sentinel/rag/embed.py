"""RAG step 3, embed: turn each chunk into a vector, so that texts with similar meaning are
close together.

What an embedding is: a model reads a text and returns a fixed-length list of numbers (1,536
for OpenAI's text-embedding-3-small). Texts about the same thing get vectors that point in
nearly the same direction, even when they share no words ("export restrictions" and "licensing
requirements for shipments to China"). That is what makes search by meaning possible.

How "close" is measured: **cosine similarity**, the cosine of the angle between two vectors.
1.0 means the same direction (same meaning), around 0 means unrelated. It's a few lines of
arithmetic (`cosine_similarity` below); pgvector does the same thing inside Postgres in step 4.

Two rules that matter:
- The question must be embedded with the **same model** as the chunks. Vectors from different
  models live in different spaces and can't be compared, so saved vectors record their model.
- We embed `chunk.embedding_text()`, the context header plus the text, so "NVIDIA ... Item 1A
  Risk Factors" is part of what each vector means.

Alternatives: other hosted models (Cohere, Voyage, Google), open-source models run locally
(BGE, E5, nomic-embed via sentence-transformers or Ollama), and larger or smaller dimensions
(text-embedding-3 models can return shorter vectors). Step 8 (evaluation) is where we'll pick.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from langchain.embeddings import init_embeddings
from langchain_core.embeddings import Embeddings

from sentinel.config import Settings
from sentinel.rag.split import Chunk

BATCH_SIZE = 64  # chunks per API request: ~64 x 520 tokens, far under the request limit


class HashEmbeddings(Embeddings):
    """A fake embedding model for tests and offline runs: no network, no cost, deterministic.

    Each word is hashed into one of `dimensions` buckets and counted (the "hashing trick"),
    then the vector is scaled to length 1. 1,536 buckets by default: the same size as
    text-embedding-3-small, so fake vectors fit the same database column (step 4).
    Texts that share words get similar vectors, so similarity search behaves sensibly in
    tests. Unlike a real model it knows no meaning:
    "revenue" and "sales" are unrelated to it.
    """

    def __init__(self, dimensions: int = 1536) -> None:
        self.dimensions = dimensions

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            # md5, not hash(): Python's hash() changes between runs, and vectors must not.
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimensions  # noqa: S324
            vector[bucket] += 1.0
        return normalize(vector)


@lru_cache
def get_embedder(model: str) -> Embeddings:
    """The embedding model for a "<provider>:<model>" id, built once and reused."""
    if model.startswith("fake:"):
        return HashEmbeddings()
    return init_embeddings(model)  # "openai:text-embedding-3-small" -> OpenAIEmbeddings


async def embed_chunks(chunks: list[Chunk], settings: Settings) -> list[list[float]]:
    """One vector per chunk, in the same order. Sent in batches: one request per BATCH_SIZE."""
    embedder = get_embedder(settings.embedding_model)
    vectors: list[list[float]] = []
    for start in range(0, len(chunks), BATCH_SIZE):
        batch = [chunk.embedding_text() for chunk in chunks[start : start + BATCH_SIZE]]
        vectors.extend(await embedder.aembed_documents(batch))
    return vectors


async def embed_question(question: str, settings: Settings) -> list[float]:
    return await get_embedder(settings.embedding_model).aembed_query(question)


# --- similarity: the arithmetic behind vector search ---------------------------------------------


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """1.0 = same direction (same meaning), ~0 = unrelated."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    length_a = math.sqrt(sum(x * x for x in a))
    length_b = math.sqrt(sum(y * y for y in b))
    if not length_a or not length_b:
        return 0.0
    return dot / (length_a * length_b)


def normalize(vector: list[float]) -> list[float]:
    length = math.sqrt(sum(x * x for x in vector))
    return [x / length for x in vector] if length else vector


def most_similar(
    question: list[float], vectors: list[list[float]], top: int
) -> list[tuple[int, float]]:
    """(index, score) of the `top` closest vectors, best first. This compares against every
    vector (brute force); a vector index (HNSW, step 4) gets nearly the same answer much faster."""
    scores = [(i, cosine_similarity(question, vector)) for i, vector in enumerate(vectors)]
    return sorted(scores, key=lambda pair: pair[1], reverse=True)[:top]


# --- saving: vectors next to the chunks they belong to -------------------------------------------


@dataclass
class SavedVectors:
    model: str
    chunk_ids: list[str]
    vectors: list[list[float]]


def save_vectors(saved: SavedVectors, chunks_path: Path) -> Path:
    """`.data/vectors/<same name as the chunks file>.json`."""
    path = chunks_path.parent.parent / "vectors" / f"{chunks_path.stem}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    rounded = [[round(x, 6) for x in vector] for vector in saved.vectors]  # 3x smaller file
    data = {"model": saved.model, "chunk_ids": saved.chunk_ids, "vectors": rounded}
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def read_vectors(path: Path) -> SavedVectors:
    data = json.loads(path.read_text(encoding="utf-8"))
    return SavedVectors(data["model"], data["chunk_ids"], data["vectors"])
