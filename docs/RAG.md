# RAG in Sentinel: concepts and what we build

A living guide to the retrieval pipeline. Every stage has the same four parts: **the concept**
(true for any RAG system), **what we do** in Sentinel and why, **run it** (a command whose output
you can open), and **alternatives**. A stage is written up in full when it is built; until then
it has a short outline of the plan.

| Step | Stage | Status | Code |
| --- | --- | --- | --- |
| 1 | Load | Built | `src/sentinel/rag/load.py` |
| 2 | Split | Next | `rag/split.py` |
| 3 | Embed | Planned | `rag/embed.py` |
| 4 | Store | Planned | `rag/store.py` |
| 5 | Search | Planned | `rag/search.py` |
| 6 | Rerank | Planned | `rag/rerank.py` |
| 7 | Generate | Planned | a `search_filings` tool for the agent |
| 8 | Evaluate | Planned | a golden set of questions |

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
2. **`edgar.fetch_document()`** downloads the filing's main HTML document (with the SEC's
   required User-Agent, its rate limit, and retries).
3. **`html_to_text()`** turns the HTML into readable text:
   - removes `<ix:header>`, the hidden copy of the XBRL data that inline-XBRL filings carry;
   - removes anything styled `display:none`, plus scripts and styles;
   - turns each table into one line per row, `label | value | value`, dropping the many empty
     spacer cells SEC tables use, so a number stays next to its label;
   - adds a line break after block elements only, so inline tags (like the XBRL tags wrapped
     around numbers) stay inside their sentence;
   - straightens curly quotes and collapses whitespace (`tidy()`).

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

## Step 2: Split (next)

**Concept:** embeddings work best on passages of a few hundred words, and a prompt can only hold
so much, so long sections are cut into **chunks**. The choices are the chunk size (too small loses
context, too large blurs meaning and wastes prompt space), the **overlap** between neighbours (so
a sentence cut at a boundary is still found), and where to cut (paragraph and sentence
boundaries, not mid-sentence).

**Plan:** split each section by paragraphs into chunks of roughly 300 to 500 words with a small
overlap, never across sections. Each chunk starts with a **context header** such as
`NVIDIA (NVDA) 10-K FY2025 · Item 1A Risk Factors`, so the chunk carries its context into
the embedding. `sentinel rag split` will show the chunk count, size distribution and samples.

## Step 3: Embed (planned)

**Concept:** an embedding model turns text into a vector (a list of numbers) so that passages
with similar meaning are close together. The question is embedded the same way at search time.
Choices: hosted models (OpenAI and others) or open-source models run locally; vector size;
cost per token.

**Plan:** a small `embed()` function behind config (like the chat model tiers), a fake embedder
for tests, and the model chosen by measuring retrieval quality in step 8, not by reputation.

## Step 4: Store (planned)

**Concept:** a vector store keeps each chunk's text, metadata and vector, and finds the nearest
vectors to a query vector quickly with an approximate index (HNSW is the common one).

**Plan:** one Postgres table with pgvector (already in our stack): chunk text, metadata (ticker,
form, period, item, URL), the vector with an HNSW index, and a full-text column (`tsvector`) for
keyword search. Written by hand in SQL, so the schema is visible.

## Step 5: Search (planned)

**Concept:** **vector search** finds passages with similar meaning even with different words;
**keyword search** finds exact terms (product names, "H20", "Rule 10b5-1") that vectors can miss.
**Hybrid search** runs both and merges the rankings, commonly with **Reciprocal Rank Fusion**:
each passage scores `sum(1 / (k + rank))` over the lists it appears in (k is usually 60).

**Plan:** both searches in Postgres, filters from the question (ticker, form, period), RRF in a
few lines of Python, and `sentinel rag search "..."` printing the vector, keyword and fused
rankings side by side.

## Step 6: Rerank (planned)

**Concept:** search is tuned for speed and recall; a **reranker** looks at each (question,
passage) pair together and reorders the top 20 to 50 by real relevance. Cross-encoder models do
this well; an LLM can too, at higher cost.

**Plan:** rerank the fused top results and keep the best few; show the order before and after.

## Step 7: Generate (planned)

**Concept:** put the retrieved passages in the prompt with their sources, and instruct the model
to answer only from them and cite each claim.

**Plan:** a `search_filings` tool for the existing agent, returning passages with their citation
(company, form, period, item, link). The agent decides when to search, alongside the number
tools.

## Step 8: Evaluate (planned)

**Concept:** measure, don't guess. **Retrieval** metrics check whether the right passages were
found (hit rate and recall at k, MRR); **generation** metrics check whether the answer is
supported by those passages (faithfulness) and answers the question (relevance).

**Plan:** a small golden set of questions per covered company, with the section that answers
each. Used to pick the chunk size, the embedding model and whether reranking helps.

## Glossary

| Term | Meaning |
| --- | --- |
| Chunk | A passage of a few hundred words: the unit that is embedded, stored and retrieved |
| Embedding | A vector representing a text's meaning; similar texts have nearby vectors |
| Metadata | Facts stored with a chunk (ticker, form, period, item, URL) for filtering and citing |
| HNSW | Hierarchical Navigable Small World: the usual fast approximate nearest-neighbour index |
| Hybrid search | Vector search and keyword search together |
| RRF | Reciprocal Rank Fusion: merges ranked lists by summing `1 / (k + rank)` |
| Reranker | A model that scores (question, passage) pairs to reorder search results |
| Faithfulness | Whether every claim in an answer is supported by the retrieved passages |
