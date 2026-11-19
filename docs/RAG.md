# RAG in Sentinel: concepts and what we build

A living guide to the retrieval pipeline. Every stage has the same four parts: **the concept**
(true for any RAG system), **what we do** in Sentinel and why, **run it** (a command whose output
you can open), and **alternatives**. A stage is written up in full when it is built; until then
it has a short outline of the plan.

| Step | Stage | Status | Code |
| --- | --- | --- | --- |
| 1 | Load | Built | `src/sentinel/rag/load.py` |
| 2 | Split | Built | `src/sentinel/rag/split.py` |
| 3 | Embed | Built | `src/sentinel/rag/embed.py` |
| 4 | Store | Built | `src/sentinel/rag/store.py`, `schema.sql` |
| 5 | Search | Built | `src/sentinel/rag/search.py` |
| 6 | Rerank | Built | `src/sentinel/rag/rerank.py` |
| 7 | Generate | Built | `src/sentinel/rag/retrieve.py`, `generate.py`; `search_filings` in `tools.py` |
| 8 | Evaluate | Retrieval built; answer quality next | `src/sentinel/rag/evaluate.py`, `golden/nvda_10k.json` |

## What RAG is, and what it's for here

**Retrieval-augmented generation**: before the model answers, find the few passages from your
documents that are relevant to the question, and put them in the prompt. The model then answers
from those passages and can cite them, instead of relying on what it remembers from training,
which is stale, vague about details, and can't be checked.

In Sentinel, RAG covers **text**. Numbers and fast-moving data already come from tools that
return exact values:

| Data | How the agent gets it | Why |
| --- | --- | --- |
| 10-K / 10-Q narrative (business, risk factors, MD&A) | **RAG** | Long text where meaning matters: "what does NVIDIA say about export controls?" |
| 8-K earnings releases, call transcripts | **RAG** (later) | Guidance and management commentary |
| News | **RAG** with dates (later) | Searched newest-first, old news down-weighted |
| Reported financials (XBRL) | `get_financials` tool | Exact numbers; table chunks lose rows and units |
| Prices and market data | `get_stock_quote` tool | Changes every second; a stored copy would be wrong |

The agent combines both: `get_financials` for the revenue figure, RAG search for management's
explanation of it, and it cites each.

## The pipeline

Two halves. **Indexing** runs ahead of time, once per filing. **Querying** runs on every
question.

```mermaid
flowchart LR
    subgraph I["Indexing (offline, per filing)"]
        L["1 Load<br/>HTML to sections"] --> S["2 Split<br/>sections to chunks"] --> E["3 Embed<br/>chunks to vectors"] --> ST["4 Store<br/>Postgres + pgvector"]
    end
    subgraph Q["Querying (per question)"]
        QQ["question"] --> SE["5 Search<br/>vector + keyword, RRF"] --> R["6 Rerank<br/>best few"] --> G["7 Generate<br/>answer with citations"]
    end
    ST --> SE
    G -.-> EV["8 Evaluate<br/>golden questions"]
```

Each step is its own module and its own `sentinel rag ...` command, and writes output you can
open in `.data/`, so you can see what every stage does to the data before adding the next.

## Step 1: Load

### The concept

A **loader** turns a source document into clean text plus **metadata** (where it came from,
when, what it is). It sounds trivial and is where most RAG quality is won or lost: anything the
loader keeps by mistake (navigation, hidden data, page headers) gets embedded and retrieved as
noise; anything it loses (table values, section names) can never be found.

Two things matter beyond "get the text out":

- **Cleaning:** drop what a human reader wouldn't see (scripts, styling, hidden elements) and
  normalise what would make matching fail (non-breaking spaces, curly quotes).
- **Structure:** keep the document's own sections. A chunk that knows it came from "Item 1A.
  Risk Factors" is far easier to find and to cite than one from "somewhere in the 10-K".

### What we do

`load_filing(ticker, form)` runs four small steps in order:

1. **`find_filing()`** asks the SEC submissions API for the latest **original** 10-K or 10-Q.
   Amendments (`10-K/A`) are skipped; they often contain only a few pages.
2. **`download_once()`** downloads the filing's main HTML document (with the SEC's required
   User-Agent, its rate limit, and retries) and keeps it in `.data/raw/`. A filed document never
   changes, so later runs read the saved copy and never ask the SEC again.
3. **`html_to_text()`** turns the HTML into readable text:
   - removes `<ix:header>`, the hidden copy of the XBRL data that inline-XBRL filings carry;
   - removes anything styled `display:none`, plus scripts and styles;
   - turns each table into one line per row, `label | value | value`, dropping the many empty
     spacer cells SEC tables use, so a number stays next to its label;
   - adds a line break after block elements only, so inline tags (like the XBRL tags wrapped
     around numbers) stay inside their sentence;
   - straightens curly quotes and collapses whitespace (`tidy()`);
   - removes the **page furniture** printed on every page: the page number ("16", "F-12") and
     the "Table of Contents" link back to the top (`drop_page_markers()`). These used to land in
     the middle of sentences ("...adopt our new / 16 / Table of Contents / products as fast...")
     and showed up in search results. When a page break cut a paragraph in two (the next line
     starts in lower case and the previous one didn't end a sentence), the halves are rejoined.

   Parsing a multi-megabyte page is about a second of CPU, so it runs in a thread
   (`asyncio.to_thread`) and doesn't block the event loop.
4. **`split_sections()`** cuts the text at the filing's **"Item" headings**:
   - a heading is a short line (at most `MAX_HEADING_CHARS` = 120) that starts with "Item 1A.",
     "ITEM 7 -", and so on; a long sentence that mentions "see Item 7" is not a heading;
   - "Part I / Part II" lines are tracked, because 10-Qs reuse item numbers in each part;
   - a heading split over two lines ("Item 1A." then "Risk Factors") still gets its title;
   - every heading appears twice, once in the table of contents and once above the real text,
     so for each (part, item) we keep the occurrence with the **most text** under it, and
     ignore anything shorter than `MIN_SECTION_CHARS` = 300;
   - if no headings are found at all, the whole text becomes one section, so nothing is lost.

The result is a `LoadedFiling`: ticker, company, CIK, form, filing date, period, source URL,
and a list of `Section(part, item, title, text)`.

### Run it

```bash
make rag-load T=NVDA                    # latest 10-K: one line per section
make rag-load T=NVDA SHOW=1A            # also print Item 1A (Risk Factors) in full
make rag-load T=AMD FORM=10-Q SHOW=2    # a 10-Q, and its MD&A
```

The output looks like this (illustrative: the real section sizes come from your run):

```text
NVIDIA CORP (NVDA) 10-K
filed:  2025-02-26, period ending 2025-01-26
source: https://www.sec.gov/Archives/edgar/data/1045810/.../nvda-20250126.htm
saved:  .data/filings/NVDA_10-K_2025-02-26.json

part  item    chars  title
I     1      ......  Business
I     1A     ......  Risk Factors
...
```

The saved JSON is what step 2 starts from. Open it to check the sections are right before going
further: a missed heading here means a whole section is mislabelled in every later step.

### Alternatives

- **LangChain document loaders** (`UnstructuredHTMLLoader`, `BSHTMLLoader`) give you text, but
  not the filing's Item structure.
- **SEC-specific libraries** (`edgartools`, `sec-parsers`) know filing layouts and can return
  sections directly. Good for production; doing it by hand shows what they do.
- **PDF and layout-aware parsers** (Unstructured, Docling, LlamaParse) matter for scanned or PDF
  sources; SEC filings are HTML, so we don't need them.

### Lessons from building it

- Tests with a deliberately messy sample filing (`tests/fixtures/sample_10k.html`) caught two
  real bugs: a split heading lost its title (there's a blank line between the two parts), and
  the "PART II" line leaked into the end of the previous section.
- Real filings are messier than any sample. Run it on each covered company and read the
  section list before trusting it.

### Where the files live, and why not S3 yet

Each step writes local files under `.data/` because you can open them. In production the
natural homes are different: the raw HTML goes to object storage (S3, or MinIO locally) once
more than one machine ingests filings; the cleaned sections need no storage at all (they rebuild
from the raw HTML in about a second); and chunks with their vectors live in Postgres (step 4),
which is what search queries. All file access sits in a few small functions
(`download_once()`, `save()`, `read_saved()`, `save_chunks()`), so moving to S3 changes only those.

## Step 2: Split

### The concept

Search finds **passages**, not whole documents. A Risk Factors section can run to 80,000
characters: as one unit it's far too big for a prompt, and its embedding would average dozens
of topics into one blurry vector that matches nothing well. So sections are cut into **chunks**
of a few hundred words, each ideally about one thing.

Three choices define a splitter:

- **Size.** Too small and a chunk loses the context that makes it meaningful ("it grew 114%":
  what did?). Too large and it mixes topics and wastes prompt space. A few hundred words is the
  usual starting point; the right size is found by evaluation (step 8), not by rule.
- **Where to cut.** At natural boundaries, preferring sections, then paragraphs, then sentences.
  Cutting mid-sentence splits a fact in two.
- **Overlap.** Each chunk repeats the end of the previous one, so an idea that straddles a
  boundary still appears whole in at least one chunk.

A fourth idea matters a lot for documents like filings: a **context header**. A chunk on its own
doesn't say whose filing or which period it's from. Prepending that context to every chunk
before embedding makes it both findable ("NVIDIA risk factors") and citable.

### What we do

`split_filing(filing, chunk_words=400, overlap_words=50)` works section by section, so **a chunk
never crosses an Item boundary**. For each section, `split_text()`:

1. **`small_pieces()`** breaks the text into pieces that each fit in one chunk: whole paragraphs;
   a paragraph over the limit is cut at sentence ends; a "sentence" still over the limit (a huge
   table row) is cut every N words.
2. **Packs** pieces into a chunk until the next one would go over `chunk_words`.
3. **Overlaps:** the next chunk starts with `overlap_tail()` of the previous one, its last
   **whole sentences** up to `overlap_words`. If even the last sentence is longer than that,
   it falls back to the last `overlap_words` words, so the chunk starts mid-sentence. That's
   rare at the default 50 words (filing sentences are typically 20 to 35 words), common if you
   set a small overlap.

Each `Chunk` keeps the passage `text`, its `header`, and the metadata later steps need for
filtering and citing: ticker, form, filing date, period, part, item, title and source URL. The
header looks like:

```text
NVIDIA CORP (NVDA) 10-K, period ending 2025-01-26 · Part I, Item 1A: Risk Factors
```

`chunk.embedding_text()` (header plus passage) is what step 3 will embed.

**Chunk ids are stable:** `NVDA_10-K_2025-02-26_I-1A_003` is built from the filing and the
position, not random. Re-running the pipeline produces the same ids, so storing chunks (step 4)
can replace old rows instead of duplicating them.

Sizes are in **words** because you can see and check them. Models count **tokens**: English is
about 1.3 tokens per word, so 400 words is roughly 520 tokens, well within any embedding model's
input limit.

### Run it

```bash
make rag-load T=NVDA                          # step 1 first (the raw HTML is reused after that)
make rag-split T=NVDA                         # 400-word chunks, 50 words of overlap
make rag-split T=NVDA SHOW=12                 # also print chunk 12 in full, header included
make rag-split T=NVDA WORDS=250 OVERLAP=30    # experiment: smaller chunks
# output: .data/chunks/NVDA_10-K_<filed>.jsonl, one chunk per line
```

On the sample filing used in the tests (small sizes, so it splits at all):

```text
NVIDIA CORP (NVDA) 10-K, filed 2025-02-26
settings: 60 words per chunk, 15 words of overlap

6 chunks; words per chunk: min 41, median 49, max 56

part  item  chunks  title
I     1          2  Business
I     1A         2  Risk Factors
II    7          2  Management's Discussion and Analysis of Financial Condition

--- chunk 2 of 6: NVDA_10-K_2025-02-26_I-1_002 (56 words) ---
NVIDIA CORP (NVDA) 10-K, period ending 2025-01-26 · Part I, Item 1: Business
driven by demand for data center systems used to train and run large AI models.
We sell through original equipment manufacturers, system builders and cloud service ...
```

The second chunk starts with the overlap: here the previous sentence was longer than the
15-word overlap, so it fell back to that sentence's last 15 words.

Things to look at in your own output: chunks in the sections you care about (1A, 7), whether
tables stay readable inside a chunk, and how the count changes with `WORDS`.

### Alternatives

- **LangChain's `RecursiveCharacterTextSplitter`**: the same idea, counted in characters, with a
  list of separators tried in order (`"\n\n"`, `"\n"`, `" "`).
- **Token-based splitters** (tiktoken): exact sizes in the model's own units.
- **Semantic chunking**: embed each sentence and cut where the meaning shifts sharply. Better
  topic boundaries, but an embedding call per sentence.
- **Parent-child (small-to-big) retrieval**: search small chunks for precision, then return the
  bigger chunk or whole section around the hit for context.
- **Contextual retrieval**: have a model write a short, chunk-specific context line instead of a
  fixed header. Better, at a model call per chunk.

## Step 3: Embed

### The concept

An **embedding model** reads a text and returns a fixed-length list of numbers, a **vector**
(1,536 numbers for OpenAI's `text-embedding-3-small`). The model is trained so that texts about
the same thing get vectors pointing in nearly the same direction, even when they share no words:
"export restrictions" and "licences required for shipments to China" end up close together.
That is what makes search by *meaning* possible, where keyword search only matches words.

**How "close" is measured: cosine similarity**, the cosine of the angle between two vectors.
1.0 means the same direction (same meaning); around 0 means unrelated. It's a few lines of
arithmetic:

```python
dot = sum(x * y for x, y in zip(a, b))
similarity = dot / (length(a) * length(b))
```

**Vector search** is then just: embed the question, compute its similarity to every chunk's
vector, and take the highest. Comparing against every vector is "brute force"; a vector
**index** (step 4) finds nearly the same answer without looking at everything.

Two rules that are easy to get wrong:

- **Same model on both sides.** The question must be embedded with the same model as the chunks.
  Vectors from different models live in different spaces; comparing them gives meaningless
  scores without any error.
- **Embed what you want to match.** We embed the context header plus the text, so "NVIDIA ...
  Item 1A: Risk Factors" is part of every chunk's meaning.

### What we do

- **The model is config**, like the chat tiers: `SENTINEL_EMBEDDING_MODEL`, default
  `openai:text-embedding-3-small` (OpenAI's cheapest current embedding model, about 62,500 pages
  per dollar). `get_embedder()` builds it once with LangChain's `init_embeddings`, so another
  provider is a config change. Note: if you switch the chat models to Anthropic, embeddings still
  need an OpenAI key (Anthropic has no embedding API) or another embedding provider.
- **`embed_chunks()`** sends `chunk.embedding_text()` in **batches of 64** (one API request per
  batch, about 33,000 tokens, far under the request limit) and returns one vector per chunk, in
  order.
- **`cosine_similarity()` and `most_similar()`** are written out by hand (brute force), so you can
  see exactly what vector search does before Postgres does it for us in step 4.
- **Saved vectors record their model and chunk ids** (`.data/vectors/*.json`). `similar` refuses
  to compare a question embedded with a different model, and notices when the chunks were re-split
  after embedding.
- **A fake embedder for tests**, `fake:hash` (`HashEmbeddings`): each word is hashed into one of
  256 buckets and counted, then the vector is scaled to length 1. Texts that share words get
  similar vectors, so search behaves sensibly in tests with no network or cost. It knows no
  meaning, which makes it a useful contrast with a real model.

### Run it

```bash
make rag-embed T=NVDA                            # embed the saved chunks (real API call)
make rag-similar T=NVDA Q="export controls"      # rank chunks against a question
make rag-similar T=NVDA Q="how do they make chips"
# output: .data/vectors/NVDA_10-K_<filed>.json
```

`embed` costs a fraction of a cent per filing; `similar` embeds only the question (a few tokens),
so try as many questions as you like.

On the sample filing with the fake embedder (real output):

```text
question: "export controls on advanced chips"  (fake:hash)

rank  score  chunk
   1  0.267  NVDA_10-K_2025-02-26_I-1A_001  (Risk Factors)
             Our business depends on a small number of customers, and the loss of any of them ...
   2  0.220  NVDA_10-K_2025-02-26_I-1_002  (Business)
             center systems used to train and run large AI models. We sell through original ...
   3  0.080  NVDA_10-K_2025-02-26_I-1A_002  (Risk Factors)
             restrictions could be imposed at any time with little notice. We depend on ...
```

The right chunk wins, but the Business chunk comes second only because it shares the words
"chips" and "advanced"; the fake matches words, not meaning. Try the same question with the real
model and compare: passages that say the same thing in other words now rank high. Scores from
different models aren't on the same scale, so compare the ranking, not the raw numbers. That
difference between matching words and matching meaning is the whole point of embeddings.

### Alternatives

- **Other hosted models:** OpenAI `text-embedding-3-large` (3,072 dimensions, better and
  pricier), Cohere, Voyage, Google.
- **Open-source models run locally** (BGE, E5, nomic-embed, via sentence-transformers or Ollama):
  no per-token cost or data leaving your machine, but you run the model.
- **Shorter vectors:** text-embedding-3 models can return fewer dimensions (for example 512),
  trading a little quality for storage and speed.
- **Which one?** Measured in step 8 on our own questions, not chosen by leaderboard.

## Step 4: Store

### The concept

Step 3 compared a question against every vector in a file. That's fine for one filing, but
search over thousands of chunks, across companies and years, needs four things a file can't
give:

1. **An index** that finds the nearest vectors without comparing every one. The common one is
   **HNSW** (Hierarchical Navigable Small World): a layered graph linking each vector to its near
   neighbours, which search walks through, jumping long distances at the top layer and refining
   at the bottom. It's *approximate*: very occasionally it misses a true nearest neighbour, in
   exchange for being dramatically faster than a full scan on large tables.
2. **Filters** next to similarity: "only NVDA", "only 10-Ks", "only the latest filing".
3. **Keyword search** next to vector search (step 5), which needs its own index.
4. **One shared place** that the API, the CLI and (later) background workers all read.

A **vector database** provides these. pgvector adds them to Postgres: a `vector(n)` column type,
distance operators (`<=>` is cosine distance, so `1 - (a <=> b)` is cosine similarity), and HNSW
and IVFFlat indexes. Everything else (filters, transactions, full-text search, backups) is plain
Postgres.

### What we do

The whole data model is **`src/sentinel/rag/schema.sql`**, plain SQL:

| Column | Holds | Used for |
| --- | --- | --- |
| `id` | the stable chunk id from step 2 | primary key |
| `ticker`, `form`, `filed`, `period`, `part`, `item`, `title`, `url` | metadata | filters and citations |
| `header`, `text`, `words` | the chunk | showing results, keyword search |
| `model` | which embedding model made the vector | never comparing vectors from different models |
| `embedding` | `vector(1536)` | vector search, with an **HNSW** index (`vector_cosine_ops`) |
| `words_index` | `tsvector`, **generated** from header + text | keyword search, with a **GIN** index |

`words_index` is computed by Postgres on write: it splits the text into normalised words
("controls" is stored as "control", and common words like "the" are dropped), so step 5 can
match word forms. Because it's a generated column, it can never drift out of sync with the text.

**`store.py`** writes one filing at a time with `replace_filing()`: inside **one transaction** it
deletes every chunk of that filing and inserts the new ones. Re-running after a re-split (into
fewer, bigger chunks, say) leaves no stale chunks behind, and a reader never sees a half-written
filing. Before writing, it checks there's one vector per chunk and that vectors have 1,536
numbers (the column size). Vectors travel as text (`'[0.1,0.2,...]'`) and Postgres casts them,
so there's no extra adapter library.

`create_schema()` runs on every `store`; everything in `schema.sql` is `IF NOT EXISTS`, so
that's safe.

**The proof that the index does what step 3 did by hand:** a test stores four chunks, asks
Postgres for `ORDER BY embedding <=> question`, and checks that it returns the **same order and
the same scores** (within 0.0001, since pgvector stores 32-bit floats) as `most_similar()`.

### Run it

```bash
make rag-store T=NVDA      # save NVDA's embedded chunks (steps 1 to 3 first)
make rag-db                # what's stored: one line per filing, plus the table size
make psql                  # a SQL prompt in the app database
```

Real output on the sample filing:

```text
stored:   6 chunks of NVDA 10-K filed 2025-02-26
replaced: 0 rows from an earlier run

ticker  form  filed       chunks     words  model
NVDA    10-K  2025-02-26       6       292  fake:hash

table size with indexes: 208 kB
```

Things to try at the `psql` prompt:

```sql
\d chunks                                              -- the table and its four indexes
SELECT item, title, count(*) FROM chunks WHERE ticker = 'NVDA' GROUP BY 1, 2;
SELECT id, left(text, 80) FROM chunks
 WHERE words_index @@ plainto_tsquery('english', 'export control');   -- keyword search
EXPLAIN SELECT id FROM chunks ORDER BY embedding <=> (SELECT embedding FROM chunks LIMIT 1) LIMIT 5;
```

The last one shows the plan Postgres picks. On a handful of rows it scans the table, which is
faster than using the index; once the table holds many thousands of chunks it switches to the
HNSW index.

### Tests that need Postgres

`tests/test_rag_store.py` runs against a real Postgres with pgvector when
`SENTINEL_TEST_DATABASE_URL` is set, and skips those tests otherwise. CI provides a pgvector
service, so they run on every pull request. To run them locally against the stack's database
server (they drop and recreate the `chunks` table, so they **refuse** any database whose name
doesn't end in `_test`):

```bash
docker compose exec db createdb -U sentinel sentinel_test       # once
SENTINEL_TEST_DATABASE_URL=postgresql://sentinel:<SENTINEL_DB_PASSWORD from .env>@localhost:5433/sentinel_test make test
```

### Alternatives

- **Dedicated vector databases** (Qdrant, Weaviate, Milvus, Pinecone): built for vectors at very
  large scale, with their own filtering and hybrid search; one more system to run.
- **Elasticsearch / OpenSearch:** strong keyword search with vector fields added.
- **LangChain's `PGVector` / `PGVectorStore`:** manages a table like ours for you; convenient,
  but the schema and queries are hidden.
- **Index choices:** IVFFlat (faster to build, needs data before building, less accurate) instead
  of HNSW; `halfvec` (16-bit) to halve storage, and to index vectors over 2,000 numbers such as
  text-embedding-3-large's 3,072, which a plain `vector` HNSW index can't take.

## Step 5: Search

### The concept

Two kinds of search, each good at what the other misses:

| | Vector search | Keyword search |
| --- | --- | --- |
| Matches | **meaning** | **words** |
| Finds | "we depend on outside foundries" for "who makes their chips?" | "H20", "Rule 10b5-1", "Blackwell", tickers |
| Misses | exact codes and names (they're just more tokens to an embedding) | the same idea in different words |
| In Postgres | `ORDER BY embedding <=> question` (HNSW index) | `WHERE words_index @@ query`, ranked by `ts_rank` (GIN index) |

**Hybrid search** runs both and merges the two rankings. The standard way to merge is
**Reciprocal Rank Fusion (RRF)**: each chunk scores

```text
RRF(chunk) = sum over the lists it appears in of  1 / (k + rank)        (k = 60)
```

So 1st place is worth 1/61, 2nd 1/62, and so on, and a chunk found by **both** searches adds two
such terms and beats a chunk found by only one. RRF uses only **positions**, never the raw
scores. That's the point: a cosine similarity (0.4) and a `ts_rank` (0.03) are on completely
different scales, and adding them would be meaningless. `k` damps the difference between
neighbouring ranks, so one search can't dominate just by putting something first.

### What we do

`search(question, ticker=None, form=None, top=5)` in `src/sentinel/rag/search.py`:

1. **Embeds the question** with the configured embedding model (step 3).
2. **`vector_search()`** returns the 20 nearest chunks by cosine distance, only among chunks
   embedded with the **same model** (`WHERE model = ...`), with optional `ticker` and `form`
   filters.
3. **`keyword_search()`** returns the 20 best keyword matches. The question goes through
   `plainto_tsquery` (the same normalisation as `words_index`), and then its words are **ORed**:
   `plainto_tsquery` alone ANDs them, and a natural question ("what does NVIDIA *say* about
   export controls?") almost never has every word in one chunk. With OR, chunks containing more
   of the words rank higher.
4. **`reciprocal_rank_fusion()`**, about 6 lines of Python, merges the two lists and keeps `top`.

Each result (`Hit`) carries what step 7 needs to cite it: ticker, form, filing date, item,
title, URL and text.

Two details worth knowing:

- **Filters and HNSW.** The index finds approximate nearest neighbours first (`ef_search`
  candidates, 40 by default) and then applies `WHERE`. A narrow filter ("only AMD" in a table of
  many companies) could leave fewer results than asked for, so `vector_search` raises
  `hnsw.ef_search` to 100. (pgvector 0.8 also has *iterative* index scans for this.)
- **Words in every chunk.** The context header puts the company name in every chunk, so "NVIDIA"
  in a question matches every NVIDIA chunk. `ts_rank` doesn't down-weight words that appear
  everywhere (BM25 does, through *inverse document frequency*), so the other words in the
  question decide the order. Filtering by `--ticker` removes the issue.

### Run it

```bash
make rag-search Q="export controls" T=NVDA
make rag-search Q="who manufactures their chips and what risk does that create?" T=NVDA
make rag-search Q="H20"                    # an exact product name: watch the keyword list
```

Real output on the sample filing (fake embedder, small chunks):

```text
question: "Who manufactures the chips and what risks does that create?"
model:    fake:hash   filters: ticker=NVDA

vector search (meaning, cosine similarity)
   1   0.232  NVDA_10-K_2025-02-26_I-1_002  (Business)
   2   0.154  NVDA_10-K_2025-02-26_I-1A_002  (Risk Factors)
   3   0.152  NVDA_10-K_2025-02-26_I-1_001  (Business)

keyword search (words, ts_rank)
   1   0.034  NVDA_10-K_2025-02-26_I-1A_002  (Risk Factors)
   2   0.034  NVDA_10-K_2025-02-26_I-1_002  (Business)
   3   0.030  NVDA_10-K_2025-02-26_I-1A_001  (Risk Factors)

fused with RRF (k=60): the result to use
rank     rrf  vector  words  chunk
   1  0.0325      #1     #2  NVDA_10-K_2025-02-26_I-1_002  (Business)
   2  0.0325      #2     #1  NVDA_10-K_2025-02-26_I-1A_002  (Risk Factors)
   3  0.0315      #3     #4  NVDA_10-K_2025-02-26_I-1_001  (Business)
```

Both chunks that answer the question ("we rely on third-party foundries to manufacture", "we
depend on third-party foundries") come out on top. Each is first in one list and second in the
other, so they tie at 1/61 + 1/62. The `vector` and `words` columns show where each fused result
came from; with a real embedding model you'll see the two lists disagree much more, and that's
where fusion earns its keep.

### Alternatives

- **Weighted score fusion:** normalise both scores to 0 to 1 and take `a * vector + (1 - a) *
  keyword` (what Weaviate's and Pinecone's `alpha` does). Needs tuning per dataset; RRF doesn't.
- **BM25** instead of `ts_rank` for the keyword side: ParadeDB `pg_search` in Postgres,
  Elasticsearch/OpenSearch, or sparse vectors in Chroma or Pinecone.
- **Learned sparse retrieval** (SPLADE): a model decides which words, and related words, matter.
- **Query rewriting:** have a model turn the question into better search terms, or into several
  queries ("multi-query"), before searching.
- **Vector search only:** simpler, and fine for many corpora; it misses exact terms.

## Step 6: Rerank

### The concept

Search never actually *reads* a passage. Vector search compares two vectors that were made
separately, one for the question and one for the chunk (a **bi-encoder**), and keyword search
counts shared words. That's why both are fast enough to scan every chunk, and also why they
can't tell "answers the question" from "is about the same topic". Step 5 showed it: for "H20",
the chunk that says "we generated approximately $60 million in H20 revenue" came 4th, behind
chunks that only mention H20.

A **reranker** looks at the question and one passage *together* and judges how well the passage
answers it. It's much slower per passage, so it only runs on search's best candidates:

```text
all chunks --(search: fast, rough, high recall)--> 20 candidates --(rerank: slow, careful)--> best 5
```

This **retrieve, then rerank** split is the standard shape of a search system: a cheap stage
that doesn't miss things, then an expensive stage that puts them in the right order.

### What we do

`rerank(question, hits, settings, top=5)` in `src/sentinel/rag/rerank.py`:

1. Search (step 5) returns its 20 best fused candidates (`CANDIDATES`).
2. For each one, `grade_passage()` sends the fast-tier model a prompt with the question and
   that passage, asking for one whole number: **10** = answers it directly, **5** = on the
   topic but doesn't answer it, **0** = unrelated. All 20 calls run at once (`asyncio.gather`).
3. `parse_grade()` takes the first number in the reply (capped at 10). A reply with no number
   grades 0, so one confused answer pushes that passage down instead of failing the search.
4. The hits are sorted by grade, best first, and the top 5 kept. Python's sort is stable, so
   passages with the same grade keep their search order, a sensible tie-breaker (whole-number
   grades tie often).

The grade replaces the score on each `Hit`, so step 7 receives the same objects as before, just
fewer and better ordered.

**Cost.** Reading means tokens: about 20 passages x 500 tokens = 10,000 input tokens and 20
calls per question, on the fast tier. The command prints how long it took. This is the trade
reranking always makes: better order for more time and money, which step 8 (evaluate) will
tell us is worth it or not.

### Run it

```bash
make rag-rerank Q="How much revenue did NVIDIA make from H20 under the licenses?" T=NVDA
make rag-rerank Q="export controls" T=NVDA
```

The output has one row per kept passage: its **grade**, where **search** had ranked it (`#4`
means 4th of the 20 fused candidates), and the chunk. Big jumps (a `#12` that's now first) are
the reranker earning its cost; when the search ranks are already 1 to 5, search did fine alone.

### Alternatives

- **Cross-encoder** (the usual reranker): a small model trained for exactly this, taking the
  question and passage together and returning a score. Hosted: Cohere Rerank, Voyage rerank.
  Open, run locally: bge-reranker, ms-marco-MiniLM (via sentence-transformers). Faster and
  cheaper per passage than a chat model, but another API key or a local model download. Same
  idea as ours, behind one function call.
- **Listwise LLM reranking:** one call that sees all 20 passages and returns them in order.
  Fewer calls, but a long prompt, and models favour passages near the start of it.
- **ColBERT** ("late interaction"): stores a vector per token, not per chunk; more precise than
  one vector per chunk, cheaper than a cross-encoder, more storage.
- **No reranker:** fine when search's top 5 are already right. Measure before paying for it.

## Step 7: Generate

### The concept

This is the "augmented generation" in RAG: put the retrieved passages in the prompt and have
the model answer **from them**. Three rules do most of the work:

1. **Answer only from the passages.** What the model remembers about a company is stale, vague
   on details and can't be checked; the passages are the filing itself.
2. **Cite every statement.** Passages are numbered [1], [2], ... and every sentence names the
   passage it came from, so a reader can check any claim against the filing.
3. **Say when the passages don't answer it.** "The filing doesn't say" is a correct answer;
   a confident guess isn't.

Retrieval quality caps answer quality: the model can only be as right as the passages it gets.
That's why steps 5 and 6 come first, and why step 8 measures retrieval and answers separately.

### What we do

Two small modules:

- **`rag/retrieve.py`**, `retrieve()`: the whole query side in one call. Search for 20
  candidates (step 5), rerank them, keep the best 5 (step 6). The "how many candidates" rule
  lives here, so every caller gets the same pipeline.
- **`rag/generate.py`**, `generate(question, passages, settings)`:
  - `format_passages()` numbers the passages and labels each with its source, as the model
    sees them: `[2] NVDA 10-K filed 2026-02-25, Item 7 (Management's Discussion...)`.
  - One fast-tier call with `SYSTEM_PROMPT` (the three rules above, plus "keep figures exactly
    as stated, with their period" and "keep the passage's hedges and scope") and the passages
    followed by the question. The hedging rule came from the evals: three runs in a row turned
    "repeated changes are likely to impose compliance burdens" into "rules create (or
    increase) compliance costs", which the faithfulness judge rightly marks unsupported.
  - `cited_numbers()` reads the citations back out of the answer (`[2]`, `[1][3]` and `[1, 3]`
    all count), so you can see which passages were used, and catch a citation to a passage
    that doesn't exist.
  - With no passages, it returns a fixed "found nothing" message without calling the model.

**Cost of one answer:** the embedding call, 20 reranker calls (about 10,000 tokens), and one
answer call (5 passages, about 3,000 tokens in). The reranker is most of it.

The question goes **last** in the prompt, after the passages: models attend best to the start
and end of a long prompt, and the end is what they answer.

### Run it

```bash
make rag-answer Q="How much revenue did NVIDIA make from H20?" T=NVDA
```

The output shows the answer, its token counts, and every passage with its reranker grade,
whether the answer cited it, and the filing link:

```text
sources
  [1] cited      grade 10  NVDA 10-K filed 2026-02-25, Item 7 (Management's Discussion and An...)
  [2] not cited  grade  5  ...
```

Things to look for: does every sentence carry a citation; do the cited passages actually say
what the sentence claims (open them with `make psql`); and does a question the filing can't
answer ("What will NVIDIA's revenue be in 2030?") get "the passages don't say" rather than a
guess.

### Agentic RAG: retrieval as a tool

`rag answer` is a fixed pipeline: every question is retrieved once, then answered. The research
agent works differently. It gets retrieval as one more tool, **`search_filings`** (in
`tools.py`), next to its number tools, and decides for itself:

- **whether** to search at all ("What's NVIDIA's stock price?" needs no filing text),
- **what** to search for (it writes the query, and can narrow it with `ticker` and `form`),
- **whether to search again**, with a better query, if the first passages don't answer it,
- and how to **combine** passages with exact figures from `get_financials`.

```text
question -> agent --search_filings(question, ticker, form)--> retrieve() -> 5 passages (JSON)
                 <------------------------------------------------------------------'
         -> agent writes the answer from them, citing source and link
```

The tool returns the passages, not an answer: the agent does the generating, under its system
prompt's rule to answer from the passages and cite each one's source (form, filing date, item)
and link. Like the other tools, failures come back as text for the model to read: "the filings
database is unreachable", or "no passages found: TSLA's filings may not be indexed yet", so
the agent says the text isn't available instead of answering from memory.

**Cost:** each `search_filings` call runs the reranker (20 model calls), and the agent may call
it more than once per question. The tool-round cap (`SENTINEL_MAX_TOOL_ROUNDS`) bounds that.
`usage` in the `/v1/ask` response includes those reranker calls, so you can see what a
filings question really costs (typically several times a price question).

**Try it** (the stack running, NVDA's 10-K stored):

```bash
curl -s localhost:8000/v1/ask -H 'content-type: application/json' \
  -d '{"question": "What does NVIDIA say about H20 export licenses, and how much was its revenue last year?"}' \
  | python3 -m json.tool
```

`tools_used` in the response should list `search_filings` (the H20 text) and `get_financials`
(the revenue figure). In Langfuse, the trace should show the `search_filings` call with the
passages it returned, and the reranker's model calls nested under it.

### Alternatives

- **A RAG subgraph:** instead of a single tool, a small LangGraph graph (retrieve, grade, rewrite
  the query, retry) that the agent calls; more control over the loop, more moving parts.
- **Structured citations:** ask for JSON (each claim with its passage ids) instead of inline
  [n] markers; easier to check by code, less natural to read.
- **Quote, then answer:** the model first copies the exact sentences it relies on, then
  answers from those quotes; fewer unsupported claims, longer replies.
- **Bigger context instead of retrieval:** put the whole filing (100,000+ tokens) in the prompt.
  Works for one document, costs far more per question, and doesn't scale to many filings.

## Step 8: Evaluate

Evaluation as a whole (kinds of evals, every metric with formulas, LLM judges, online evals,
frameworks) has its own guide: [`EVALS.md`](EVALS.md). This section covers what step 8 builds.

### The concept

Every step so far involved choices: 400-word chunks, 20 candidates, RRF, a reranker. One good
example ("the H20 answer moved from #18 to #4") doesn't tell you whether a choice helps in
general. **Evaluation** runs a fixed set of questions with known answers (a **golden set**)
through the pipeline and turns the results into numbers, so two versions can be compared on
the same questions.

Two halves, measured separately, because they fail separately:

- **Retrieval:** did the right passages come back, and how high? (hit rate, recall, MRR)
- **Generation:** does the answer stick to those passages (**faithfulness**) and actually
  answer the question (**answer relevance**)? These need a model as judge.

Retrieval comes first: if the right passage isn't retrieved, no prompt can produce a correct
answer from it.

### What we do

Retrieval evaluation, in `src/sentinel/rag/evaluate.py`:

- **The golden set** (`src/sentinel/rag/golden/nvda_10k.json`): 14 questions about NVIDIA's
  FY2026 10-K. Each one has **evidence**: a short phrase the answering passage contains, such
  as `"$60 million in H20 revenue"`. Two questions have no evidence ("revenue in 2030?"): the
  filing can't answer them.
- **Why evidence, not chunk ids:** ids change whenever the filing is re-split (different chunk
  size, the page-number fix). A phrase survives re-chunking, and it handles facts the filing
  repeats in several sections (H20 is in Business, Risk Factors and MD&A): any of them counts.
  Matching ignores case and spacing.
- **The questions are reworded**, not copied from the filing ("What import duty applies to
  H200 chips..." for "a 25% tariff upon importation"), so they test meaning, not just
  matching words.
- **`evaluate_case()`** runs search and reranks *all* 20 candidates, then marks which passages
  are relevant in each list: vector, keyword, fused and reranked.
- **`relevant_chunk_ids()`** finds every stored chunk containing the evidence (`rel` in the
  output), ranked or not. The H20 revenue sentence is in three sections, so its `rel` is 3.
  Recall and nDCG need this total; hit@5 and MRR don't.
- **The metrics** (formulas and worked examples in [`EVALS.md`](EVALS.md#5-retrieval-metrics)):
  - **hit@5:** the share of questions with a relevant passage in the top 5, which is what the
    answer model reads;
  - **MRR** (mean reciprocal rank): the average of 1/rank of the first relevant passage (1 for
    first place, 0.5 for second, 0 if missing), which rewards putting the answer *first*;
  - **recall@5:** the share of *all* relevant passages that made the top 5;
  - **precision@5:** the share of the top 5 that is relevant. With only one relevant passage
    the best possible is 20%, so read it next to `rel`;
  - **nDCG@5:** every relevant passage counts, each discounted by its rank (1 / log2(rank + 1)),
    divided by the score of the best possible order;
  - **found in 20:** whether search returned a relevant passage among the candidates at all.
    This is the reranker's ceiling: it can reorder candidates, never add one.
- **Which questions are scored:** those with evidence that at least one stored chunk contains.
  If no stored chunk contains a question's evidence, no search could ever find it: the phrase
  is wrong or the filing changed. Such a row is flagged `(! evidence is in no stored chunk)` and
  left out of the averages instead of counting as a retrieval miss.
- **Questions with no answer** report the reranker's best grade. A low best grade (5 or less)
  means the pipeline correctly found nothing; a 10 would mean it "found" an answer that isn't
  there.

### Run it

```bash
make rag-eval          # 14 questions: about 280 reranker calls, roughly a minute, a few cents
```

It first checks that every ticker in the golden set has chunks embedded with the configured
model, and stops with "store them first" if not. Otherwise an empty table would produce 14 rows
of `- - - -`, which reads like retrieval failing completely rather than a missing `rag-store`.

```text
rank of the first passage with the evidence (- = not among the 20 candidates);
rel = stored chunks that contain the evidence
vector  words  fused rerank grade rel  question
    #?     #?     #?     #?     ?   ?  How much revenue did NVIDIA make from H20 under the export...
    #?      -     #?     #?     ?   ?  What import duty applies to H200 chips shipped to China...
...
scored over ? questions (with evidence in a stored chunk)
stage     hit@5    MRR  recall@5  prec@5  nDCG@5  found in 20
vector      ...
keyword     ...
fused       ...
reranked    ...
```

The layout only: your run fills in the real ranks and scores. How to read it:

- **reranked vs fused**, in hit@5, MRR and nDCG: what the reranker buys for its 20 calls per
  question. nDCG separates "one copy first" from "all copies near the top".
- **recall@5 below hit@5:** the answer was found, but its other copies (`rel` > 1) weren't; that
  matters for questions whose answer needs several passages.
- **found in 20** below 100%: answers lost before reranking. Raise `CANDIDATES` or improve search.
- **vector vs keyword:** which questions each one finds alone; fused should be at least as good
  as the better of the two.
- After any change (chunk size, embedding model, the loader fix), re-index and run it again;
  only compare runs on the same golden set.

A 14-question set is a smoke test, not a benchmark: one question is 8% of hit@5. Add questions
as you find interesting ones (the evidence must be copied exactly from the filing), and keep
some that the filing can't answer.

### Part 2: evaluating the answers

`make rag-eval` measures retrieval. `make rag-eval-answers` runs the **whole pipeline** on every
golden question (`retrieve()`, then `generate()`) and scores what the model wrote. Code checks
what code can; specialized LLM judges check what needs reading:

| Column | Judged by | What it means |
| --- | --- | --- |
| `facts` | code | the question's key `facts` appear in the answer (`yes` / `NO`; `-` when it has none) |
| `faith` | judges | faithfulness: the share of the answer's claims a passage supports |
| `parts` | judges | completeness: the share of the question's parts the answer covers (partly = half) |
| `cites` | code | `relevant` (a cited passage holds the evidence), `other`, `none`, `INVALID` (cites a passage that doesn't exist) |
| `refused` | judges | the answer says the filings don't contain it: for every part (`yes`), some (`partly`) or none (`no`); `!` when a full refusal is wrong |

Under a row: each **unsupported claim**, and for multi-part questions each **part** with its
status, so you see *why* a score dropped.

**Key facts** live in the golden set next to the evidence: `"facts": ["71.1%", "75.0% | 75%"]`
(all must appear; ` | ` separates accepted spellings). Only exact facts get them (figures,
dates, names); explanation questions are judged on faithfulness and completeness. The set also
has a **two-part question** and a **half-answerable one** (H20 revenue, plus a forecast the
filing doesn't give), where the right answer is a partial refusal.

**The judges** (`rag/judges.py`): one criterion each, and a blind preparation step for each
pipeline, so no judge sets up the task it then grades:

| Pipeline | Round 1 (fast tier, blind) | Round 2 (strong tier) |
| --- | --- | --- |
| Faithfulness | `extract_claims()`: the claims in each code-numbered sentence, **without the passages** | `verify_claims()`: each claim against the passages |
| Completeness and refusal | the parts of the question, **without the answer**: from the golden set (`"parts": [...]`, required), or `split_question()` for live questions | `check_parts()`: each part answered, partly, ignored or "not in the filings" |

- **Why blind preparation:** a judge that picks the claims while reading the passages can draw
  claim boundaries around a problem; parts chosen after reading the answer can be bent to fit
  it. Fixing them first keeps the second step honest.
- **Why pinned parts:** a question has 1 to n parts, and a model may split it into 2 on one run
  and 3 on the next, which would move completeness with no change in the answer. In the eval,
  the parts come from the golden set, so every run judges the same parts.
- **Every golden question lists its parts**, one-part questions included; `rag eval-answers`
  refuses to run if any is missing. A missing list would otherwise silently mean "one part",
  and a multi-part question phrased without "and" would slip through. To add questions:

  ```bash
  make rag-golden-parts          # the same splitter drafts parts for questions without them
  git diff                       # review: fix any part that's wrong, then commit
  ```

  It runs on your machine, not in Docker, because it edits the golden set in `src/`. So the
  offline parts are the live splitter's output, checked by a person and frozen; every
  correction you make in review is an example of the splitter being wrong, useful for
  calibrating it (gap G19).
- **Code checks the judges' bookkeeping:** every sentence, claim and part must come back; what
  a judge leaves out is reported ("a judge skipped") and an unverified claim counts as
  unsupported.
- **Four calls per answer, in two parallel rounds.** The fast tier does the mechanical steps;
  the strong tier does the judging, because a judge must be at least as capable as the
  fast-tier model it grades.
- **Not calibrated yet** (gap G19): until their verdicts are compared with hand labels, read
  the scores as strong hints, and read the printed claims and parts yourself.

```bash
make rag-eval-answers   # per question: search, 20 reranker calls, the answer, 4 judge calls
```

**A second judge.** Each run is saved to `.data/evals/answers-<set>-<time>.json`. `make
rag-crosscheck` (run locally; DeepEval is a dev dependency) re-scores the saved answers with
DeepEval's faithfulness and answer relevancy, on the same strong-tier model, and lists the
questions where the two judges disagree: the ones to label by hand first. DeepEval makes about
seven strong-model calls per answer, so it checks four answers at a time and prints how long
it took. Why DeepEval and not
RAGAS, and what that costs: [`EVALS.md`](EVALS.md), section 12.

**Calibrating the judge with hand labels** (`rag/labels.py`). Two judges agreeing doesn't make
them right; a person's verdicts are the reference. Every saved run lists each answer's claims
with our verifier's verdict, and:

```bash
make rag-label        # shows each answer and its passages; y / n per claim, optional note
make rag-calibrate    # re-judges the labelled claims with the current verifier; agreement, kappa
```

- **Per claim, our verifier's unit.** Answers where our judge found an unsupported claim come
  first; `q` stops, and the next session continues with what's left.
- **Self-contained labels.** Each label is saved with its answer and passages in
  `src/sentinel/rag/golden/labels/<set>.json` (committed, unlike the runs in `.data/`), so
  `rag-calibrate` can re-test any new verifier prompt or model on them without regenerating
  answers.
- **Two kinds of mistake** are reported apart: **missed** (the judge let an unsupported claim
  through: the dangerous one) and **too strict** (it rejected a supported claim).
- Both run locally: labelling is interactive and writes into `src/`.

Concepts: [`EVALS.md`](EVALS.md), section 9 ("Trusting the judge: calibration").

The summary reports: correct (key facts), mean faithfulness and fully faithful answers, mean
completeness, valid citations, answers citing a relevant passage, **correct refusals** on the
questions with no answer, **false refusals** on the ones with an answer, and partial refusals.
The concepts are in [`EVALS.md`](EVALS.md), sections 6 and 9.

### Alternatives

- **Frameworks:** RAGAS, DeepEval and TruLens compute retrieval metrics plus LLM-judged ones
  (context precision and recall, faithfulness, answer relevance). Langfuse can hold the golden
  set as a dataset and store scores per run.
- **Labelled chunks or sections** instead of phrases: more precise, but tied to one chunking.
- **Model-generated golden sets:** have a model write questions from random chunks. Fast and
  large, but the questions tend to copy the chunk's wording, which flatters keyword search.
- **Graded relevance:** label passages 2 / 1 / 0 (answers, related, unrelated) instead of yes /
  no, so nDCG can also reward "related" passages; more labelling work.

## Glossary

Evaluation terms (recall@k, nDCG, faithfulness, LLM as judge, ...) are in the
[`EVALS.md` glossary](EVALS.md#14-glossary).

| Term | Meaning |
| --- | --- |
| Chunk | A passage of a few hundred words: the unit that is embedded, stored and retrieved |
| Embedding | A vector representing a text's meaning; similar texts have nearby vectors |
| Metadata | Facts stored with a chunk (ticker, form, period, item, URL) for filtering and citing |
| HNSW | Hierarchical Navigable Small World: the usual fast approximate nearest-neighbour index |
| Hybrid search | Vector search and keyword search together |
| RRF | Reciprocal Rank Fusion: merges ranked lists by summing `1 / (k + rank)` |
| Reranker | A model that scores (question, passage) pairs to reorder search results |
| Bi-encoder | Embeds question and passage separately, then compares vectors (fast; step 5) |
| Cross-encoder | Reads question and passage together and scores the pair (slow, precise; step 6) |
| Grounding | Making the answer depend only on the supplied passages, not the model's memory |
| Citation | A marker like [2] linking a sentence to the passage (and filing) it came from |
| Faithfulness | Whether every claim in an answer is supported by the retrieved passages |
