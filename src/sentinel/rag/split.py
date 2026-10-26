"""RAG step 2, split: cut each section into overlapping chunks, each with a context header.

Why this step exists: search finds *passages*, not whole documents. A Risk Factors section can
be 80,000 characters; as one unit it would be far too big for a prompt, and its embedding would
average dozens of different topics into one blurry vector. So sections are cut into chunks of a
few hundred words, each about one thing.

How we cut, in order of preference:
1. Never across sections: a chunk always belongs to exactly one Item.
2. At paragraph boundaries: whole paragraphs are packed until the next one would go over the
   size limit.
3. A paragraph that is too long on its own is cut at sentence ends.
4. A "sentence" that is still too long (a huge table row, say) is cut every N words.

Overlap: each chunk starts with the last few paragraphs or sentences of the previous one (up to
`overlap_words`), so an idea that straddles a boundary is still found whole in one chunk.

Context header: a chunk alone ("Revenue grew 114%...") doesn't say whose revenue or when. Each
chunk gets a first line like "NVIDIA CORP (NVDA) 10-K, period ending 2025-01-26 · Item 7:
Management's Discussion...", and that header is embedded together with the text.

Sizes are counted in words, which are easy to see and check. Models count tokens: English is
roughly 1.3 tokens per word, so 400 words is about 520 tokens.

Alternatives: LangChain's `RecursiveCharacterTextSplitter` (the same idea with characters and
a list of separators), token-based splitters, and "semantic chunking", which cuts where the
embedding of consecutive sentences changes sharply. Step 8 (evaluation) is where we'll find out
whether a different size or method retrieves better.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from sentinel.rag.load import LoadedFiling, Section

CHUNK_WORDS = 400
OVERLAP_WORDS = 50

# A sentence ends with . ! or ? followed by a space and a capital letter, digit or quote.
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])")


@dataclass
class Chunk:
    id: str  # stable, e.g. "NVDA_10-K_2025-02-26_I-1A_003", so re-indexing replaces, not duplicates
    ticker: str
    form: str
    filed: str
    period: str | None
    part: str | None
    item: str
    title: str
    url: str
    header: str  # the context line
    text: str  # the passage itself
    words: int

    def embedding_text(self) -> str:
        """What gets embedded (step 3): the header plus the passage."""
        return f"{self.header}\n{self.text}"


def split_filing(
    filing: LoadedFiling, chunk_words: int = CHUNK_WORDS, overlap_words: int = OVERLAP_WORDS
) -> list[Chunk]:
    """Every section of a loaded filing, cut into chunks."""
    chunks = []
    for section in filing.sections:
        header = context_header(filing, section)
        for n, text in enumerate(split_text(section.text, chunk_words, overlap_words), start=1):
            part = f"{section.part}-" if section.part else ""
            chunks.append(
                Chunk(
                    id=f"{filing.ticker}_{filing.form}_{filing.filed}_{part}{section.item}_{n:03d}",
                    ticker=filing.ticker,
                    form=filing.form,
                    filed=filing.filed,
                    period=filing.period,
                    part=section.part,
                    item=section.item,
                    title=section.title,
                    url=filing.url,
                    header=header,
                    text=text,
                    words=count_words(text),
                )
            )
    return chunks


def context_header(filing: LoadedFiling, section: Section) -> str:
    where = f"Part {section.part}, Item {section.item}" if section.part else f"Item {section.item}"
    period = f", period ending {filing.period}" if filing.period else ""
    return f"{filing.company} ({filing.ticker}) {filing.form}{period} · {where}: {section.title}"


def split_text(text: str, chunk_words: int, overlap_words: int) -> list[str]:
    """Cut text into chunks of at most `chunk_words`, each starting with the end of the previous
    chunk (up to `overlap_words`)."""
    if overlap_words >= chunk_words:
        raise ValueError("overlap must be smaller than the chunk size")

    chunks: list[str] = []
    current: list[str] = []
    for piece in small_pieces(text, chunk_words):
        if current and count_words(*current, piece) > chunk_words:
            chunks.append("\n".join(current))
            tail = overlap_tail(chunks[-1], overlap_words)
            # Start the next chunk with the overlap, unless overlap and piece don't fit together.
            current = [tail] if count_words(tail, piece) <= chunk_words else []
        current.append(piece)
    if current:
        chunks.append("\n".join(current))
    return chunks


def small_pieces(text: str, max_words: int) -> list[str]:
    """Paragraphs, with any paragraph over `max_words` cut into sentences, and any sentence
    over `max_words` cut into runs of words. Every piece fits in one chunk."""
    pieces = []
    for paragraph in text.splitlines():
        if not paragraph.strip():
            continue
        if count_words(paragraph) <= max_words:
            pieces.append(paragraph)
            continue
        for sentence in SENTENCE_END.split(paragraph):
            words = sentence.split()
            for start in range(0, len(words), max_words):
                pieces.append(" ".join(words[start : start + max_words]))
    return pieces


def overlap_tail(chunk: str, overlap_words: int) -> str:
    """The end of a chunk, up to `overlap_words`: whole sentences when they fit, otherwise
    just the last words."""
    sentences = SENTENCE_END.split(" ".join(chunk.split()))
    tail: list[str] = []
    for sentence in reversed(sentences):
        if count_words(*tail, sentence) > overlap_words:
            break
        tail.insert(0, sentence)
    if tail:
        return " ".join(tail)
    return " ".join(chunk.split()[-overlap_words:])


def count_words(*texts: str) -> int:
    return sum(len(text.split()) for text in texts)


# --- saving: one chunk per line (JSON Lines), easy to open, grep and stream -------------------


def save_chunks(chunks: list[Chunk], filing: LoadedFiling, data_dir: Path) -> Path:
    path = data_dir / "chunks" / f"{filing.ticker}_{filing.form}_{filing.filed}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(asdict(chunk), ensure_ascii=False) for chunk in chunks]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def read_chunks(path: Path) -> list[Chunk]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Chunk(**json.loads(line)) for line in lines if line.strip()]
