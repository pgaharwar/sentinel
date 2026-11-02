-- RAG step 4: where chunks live. One row per chunk, with everything search needs:
-- the text, its metadata (for filtering and citing), its vector (for meaning) and a
-- full-text index (for exact words). Safe to run again: everything is "IF NOT EXISTS".

-- GAP G7: no migrations; changing this file means dropping the table (docs/GAPS.md).

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id        text PRIMARY KEY,  -- stable id from step 2, e.g. NVDA_10-K_2025-02-26_I-1A_003
    ticker    text NOT NULL,
    form      text NOT NULL,     -- 10-K or 10-Q
    filed     date NOT NULL,
    period    date,              -- the period the filing covers
    part      text,              -- I, II, ... (10-Qs reuse item numbers in each part)
    item      text NOT NULL,     -- 1A, 7, ...
    title     text NOT NULL,     -- Risk Factors, ...
    url       text NOT NULL,     -- the filing document, for citations
    header    text NOT NULL,     -- the context line embedded with the text
    text      text NOT NULL,
    words     integer NOT NULL,
    model     text NOT NULL,     -- which embedding model made `embedding`: only same-model vectors compare
    embedding vector(1536) NOT NULL,
    -- Keyword search (step 5): Postgres splits the text into normalised words ("controls" ->
    -- "control") once, on write. GENERATED keeps it in sync with header and text automatically.
    words_index tsvector GENERATED ALWAYS AS (to_tsvector('english', header || ' ' || text)) STORED
);

-- Nearest-neighbour search by cosine distance (the `<=>` operator). HNSW is an approximate
-- index: a graph of vectors that search walks through instead of comparing every row.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);

-- Keyword search over words_index.
CREATE INDEX IF NOT EXISTS chunks_words_gin ON chunks USING gin (words_index);

-- Filters: "only NVDA", "only this filing".
CREATE INDEX IF NOT EXISTS chunks_filing ON chunks (ticker, form, filed);
