# Evaluating LLM, RAG and agent systems

A guide to evals: what to measure, how, when, and with which tools, and what Sentinel does at
each point. The RAG pipeline itself is in [`RAG.md`](RAG.md); this guide covers measuring it,
the agent around it, and the system in production.

**Contents**

1. [Why evals](#1-why-evals)
2. [The map: kinds of evals](#2-the-map-kinds-of-evals)
3. [Where Sentinel stands](#3-where-sentinel-stands)
4. [Datasets: golden sets](#4-datasets-golden-sets)
5. [Retrieval metrics](#5-retrieval-metrics)
6. [Generation (answer) metrics](#6-generation-answer-metrics)
7. [Agent metrics](#7-agent-metrics)
8. [Operational metrics](#8-operational-metrics)
9. [LLM as judge](#9-llm-as-judge)
10. [Per-request evals: measure, block or correct](#10-per-request-evals-measure-block-or-correct)
11. [Reading results without fooling yourself](#11-reading-results-without-fooling-yourself)
12. [Frameworks](#12-frameworks)
13. [Sentinel's eval roadmap](#13-sentinels-eval-roadmap)
14. [Glossary](#14-glossary)

---

## 1. Why evals

Ordinary code is tested with exact assertions: `add(2, 2) == 4`. An LLM system can't be tested
that way:

- **Outputs vary.** The same question can get differently worded answers, and both can be right.
- **"Right" is graded.** An answer can be correct but incomplete, or fluent but unsupported.
- **Many knobs interact.** Chunk size, embedding model, candidate count, reranker, prompt and
  model all change quality, and improving one stage can hurt another (step 8's first run showed
  fusion *lowering* MRR on our set, and reranking winning it back).
- **Things drift.** Providers update models, documents change, users ask new things.

An **eval** runs the system on inputs and **scores** the outputs, so a change becomes a number
you can compare ("hit@5 92% to 100%") instead of a feeling from one good example. Evals are to
an LLM system what tests are to ordinary code; most teams need both.

---

## 2. The map: kinds of evals

Evals differ along five questions. Most confusion about "evals" is two people meaning different
cells of this table.

| Question | Options |
| --- | --- |
| **When** does it run? | **Offline**: on a fixed dataset, before a change ships. **Online**: on live requests, in production. |
| **What** does it look at? | **Component**: one stage (retrieval, reranking, a tool call). **End-to-end**: the final answer to the user. |
| **Against what?** | **Reference-based**: compares with a known answer (needs a golden set). **Reference-free**: judges the output on its own terms (works on live traffic). |
| **Who judges?** | **Code** (string match, numbers, rules): cheap, deterministic. **An LLM judge**: handles meaning, costs money, can be wrong. **Humans**: the ground truth, slow and expensive. |
| **How often?** | Every commit (fast, cheap) · before a release (fuller) · continuously on a sample of traffic. |

### Smoke tests, eval suites and online evals

| Kind | Question it answers | Sentinel |
| --- | --- | --- |
| **Unit tests** | Does the code do what it says? (fake models, no network) | `make check`, every commit and in CI |
| **Smoke test** | Does the whole thing *run* with real services? One request, no score. | `make smoke`: one real question through the agent |
| **Offline eval: component** | How good is one stage, on known questions? | `make rag-eval`: retrieval only, 14 questions |
| **Offline eval: end-to-end** | How good are the final answers, on known questions? | `make rag-eval-answers` (answer quality); `make agent-eval` (the agent's steps and goal: tools, arguments, rounds, errors, key facts, groundedness; 17 questions) |
| **Regression eval** | Did a change make anything worse? (an offline eval compared with the last run) | `make rag-eval` and `make agent-eval` before and after a change |
| **Online eval** | How good is each live answer, without knowing the right answer? | built: `tool_errors` and sampled `grounded` scores on each trace (section 10) |
| **Human review** | Do people agree with the scores? | planned (Langfuse annotation queues) |
| **User feedback** | Did the user find it useful? | planned (thumbs up/down as a score) |

So `make rag-eval` is an **offline, component-level, reference-based retrieval eval**, judged by
code. With 14 questions it works as a **smoke-scale regression check**: big enough to catch a
broken pipeline or a clear regression, too small to rank two close configurations (section 11).
It doesn't look at answers or at the agent. `make agent-eval` covers the agent's steps
(section 7); answer quality is the next eval to build.

### The eval loop

```mermaid
flowchart LR
    D["Golden set<br/>(questions + references)"] --> O["Offline eval<br/>before each change"]
    O -->|ship if not worse| P["Production"]
    P --> ON["Online evals<br/>per request, sampled"]
    P --> F["User feedback"]
    ON --> R["Review low scores<br/>(humans)"]
    F --> R
    R -->|new hard cases| D
```

Production finds the questions you didn't think of; reviewed failures become new golden-set
cases; the offline eval stops them from coming back.

---

## 3. Where Sentinel stands

| Eval | Kind | Judge | Status |
| --- | --- | --- | --- |
| Unit and DB tests (fake models) | correctness of code | code | built (`make check`, CI) |
| `make smoke` | smoke test, end-to-end | none (you read it) | built |
| `make rag-eval`: hit@5, MRR, recall@5, precision@5, nDCG@5, found-in-20 per stage | offline, retrieval, reference-based | code (evidence phrases) | built |
| `make rag-eval-answers`: key facts, faithfulness, completeness, citations, full and partial refusals | offline, end-to-end | code + specialized LLM judges | built (judges not yet calibrated: gap G19) |
| `make rag-crosscheck`: DeepEval as a second judge on the same saved answers, with agreement | offline, end-to-end | framework (DeepEval) | built (RAGAS on hold: section 12) |
| `make rag-label` and `make rag-calibrate`: hand labels per claim; the faithfulness verifier measured against them (agreement, kappa, missed, too strict) | offline, judge calibration | humans | built (labels being collected: gap G19) |
| `make agent-eval`: the agent's tools, rounds, errors and cost on its golden set | offline, end-to-end (trajectory) | code | built |
| Per-request scores: `tool_errors` on every request, `grounded` on a sample (`SENTINEL_ONLINE_EVAL_RATE`), on the Langfuse trace; cost and latency are on the trace already | online, reference-free | code + LLM judge | built (section 10) |
| Self-correction in the request (rewrite and re-search on weak retrieval; regenerate on unsupported claims) | in the request, reference-free | code + LLM judge | planned |
| Human review and user feedback | online | humans | planned |

The order is deliberate: retrieval first (an answer can't be better than its passages), then
answers, then the agent, then production.

---

## 4. Datasets: golden sets

A **golden set** (eval dataset, test set) is a fixed list of inputs with what a good output must
contain. It's the most valuable eval asset and the most work.

### What each case holds

| Field | Used for | Sentinel |
| --- | --- | --- |
| Input (question, filters) | running the system | `question`, `ticker` |
| **Relevance labels** for retrieval | hit@k, recall@k, MRR, nDCG | `evidence` phrases |
| **Reference answer** or key facts | answer correctness, context recall | planned: `answer` |
| Expected behaviour | refusals, tool choice | empty `evidence` = "the filing can't answer this" |
| Question parts | completeness, partial refusals | `parts`: drafted by the splitter, reviewed, required for answer evals |
| Metadata (source document, difficulty, type) | slicing results | planned: pin to the filing date |

### How to label relevance

| Label by | Precise | Survives re-chunking | Survives loader changes | Weakness |
| --- | --- | --- | --- | --- |
| Chunk id | ✅ exact | ❌ ids are positions | ❌ | can't compare chunk sizes, the main use of an eval |
| Section | ❌ too lenient | ✅ | ✅ | "anything in Risk Factors" counts |
| Character span | ✅ | ✅ (overlap counts) | ❌ cleaning shifts offsets | brittle |
| **Evidence phrase** (Sentinel) | mostly | ✅ | ✅ unless the phrase changes | short phrases false-match; a phrase cut by a chunk boundary matches nothing |
| Reference answer + LLM judge | by meaning | ✅ | ✅ | costs a judge call; the judge can be wrong |

### Where cases come from

1. **Hand-written** by someone who knows the documents (Sentinel's 14). Best quality, slow.
   Reword questions so they don't copy the document's words, or keyword search looks better
   than it is.
2. **From production**: real questions from traces, especially ones with low scores or bad
   feedback, labelled after review. The most realistic source.
3. **Synthetic**: a model reads a chunk and writes a question it answers plus the answer
   ("testset generation"; RAGAS has one). Fast and large, but questions tend to reuse the
   chunk's wording, every question has an answer in exactly one chunk, and a human should
   review a sample.
4. **Adversarial**: questions the documents *can't* answer, ambiguous ones, ones that need two
   passages (multi-hop), ones with a misleading premise ("why did revenue fall?" when it rose).

### Good practice

- **Cover the kinds of question users ask**, not just easy lookups: figures, explanations,
  comparisons, multi-part, unanswerable.
- **Version the set** with the code, and pin each case to its source (Sentinel's set is tied to
  NVIDIA's FY2026 10-K; a new filing needs new or updated cases).
- **Keep a held-out part** you look at rarely, so tuning doesn't just memorise the set.
- **Size:** 20 to 50 cases to catch regressions; hundreds to compare close configurations.

---

## 5. Retrieval metrics

All of these look at a ranked list of passages for one question, then average over questions.
Notation: `rel(i)` is 1 if the passage at rank `i` is relevant, else 0; `R` is the number of
relevant passages for the question.

### hit@k (hit rate, success@k)

Is **at least one** relevant passage in the top k?

```text
hit@k = 1 if any rel(i) = 1 for i ≤ k, else 0          averaged over questions
```

Right when one passage is enough to answer. Sentinel reports hit@5 (what the answer model reads)
and hit@20 as "found in 20" (what the reranker can work with).

### recall@k

What share of **all** relevant passages are in the top k?

```text
recall@k = (relevant passages in top k) / R
```

The H20 revenue sentence is in 3 chunks (Business, Risk Factors, MD&A). If 2 are in the top 5,
recall@5 = 2/3. Matters when an answer needs several passages ("list every way export controls
affect NVIDIA"). It needs *all* relevant passages labelled; with evidence phrases, every chunk
containing a phrase counts.

### precision@k

What share of the top k is relevant?

```text
precision@k = (relevant passages in top k) / k
```

Measures **noise** in what the model reads: irrelevant passages cost tokens and can mislead the
answer. With 2 relevant passages in the top 5, precision@5 = 0.4. Phrase-based labels
*under*-count it: a passage can be relevant without containing the exact phrase.

### MRR (mean reciprocal rank)

How high is the **first** relevant passage?

```text
RR  = 1 / (rank of the first relevant passage), or 0 if none
MRR = average of RR over questions
```

From Sentinel's first run, reranked column, 12 answerable questions:

```text
ranks:      1  1  1  1  1  2  1  1  1  1  8   1
RR:         1  1  1  1  1 .5  1  1  1  1 .125 1     sum 10.625 / 12 = 0.885 → 0.89
```

Steep at the top: #2 instead of #1 costs 0.5, #8 instead of #20 changes only 0.075. Only the
first relevant passage counts.

### MAP (mean average precision)

Like MRR, but counts **every** relevant passage, each weighted by the precision at its rank:

```text
AP  = (1 / R) × Σ precision@i over the ranks i where rel(i) = 1
MAP = average of AP over questions
```

Three relevant passages, found at ranks 1 and 3 (the third not found):
AP = (1/1 + 2/3) / 3 = 0.556.

### nDCG@k (normalised discounted cumulative gain)

Handles **graded** relevance (not just yes/no) and position together. Each rank is worth less
than the one above it (the log discount), and the total is divided by the best possible order:

```text
DCG@k  = Σ_{i=1..k} grade(i) / log2(i + 1)        rank 1 ÷ 1, rank 2 ÷ 1.58, rank 3 ÷ 2, rank 5 ÷ 2.58
nDCG@k = DCG@k / DCG@k of the ideal order          1.0 = perfect ordering
```

Grades 2 = answers it, 1 = related, 0 = unrelated. Top 3 returned with grades [1, 2, 0]:
DCG = 1/1 + 2/1.58 = 2.26. Ideal order [2, 1, 0]: 2/1 + 1/1.58 = 2.63. nDCG@3 = 0.86, so
putting the better passage second cost 14%. Needs graded labels as ground truth, which is
more labelling work; with binary labels it still rewards ranking all relevant passages high.

### Context precision and context recall (the LLM-judged versions)

Frameworks use these names for retrieval metrics judged by a model instead of labels:

- **Context precision** (RAGAS, DeepEval): a judge decides whether each retrieved passage is
  relevant (to the question or the reference answer), then a rank-weighted precision like AP is
  computed. Relevant passages ranked first score higher. Passages relevant at ranks [1, 0, 1]:
  (1/1 × 1 + 2/3 × 1) / 2 = 0.83.
- **Context recall**: split the **reference answer** into claims; the share of claims the
  retrieved passages support. "Did we retrieve everything needed?" without labelling passages.
- **Context relevance** (TruLens, DeepEval "contextual relevancy"): how much of the retrieved
  text is relevant to the question; reference-free, so it works per request.

### Which to use

| Situation | Metric |
| --- | --- |
| One passage answers the question | hit@k, MRR |
| Answers need several passages | recall@k, MAP |
| Context window noise or cost | precision@k |
| Graded labels, or comparing rankers closely | nDCG@k |
| No labels, only a reference answer | context recall (LLM) |
| No reference at all (production) | context relevance (LLM) |

---

## 6. Generation (answer) metrics

Given the question, the retrieved passages and the answer:

```text
            question
           /        \
  context relevance  answer relevance
         /              \
   passages ---------- answer
           faithfulness
```

This is the **RAG triad** (TruLens's name): three checks that need no reference answer, so they
work offline *and* per request.

### Faithfulness (groundedness)

Is every claim in the answer **supported by the passages**? The method:

1. Split the answer into atomic claims (one fact each).
2. For each claim, judge whether the passages support it (yes / no).
3. Faithfulness = supported claims / all claims.

Checking claim by claim, instead of asking "is this answer faithful?", matters: a judge asked
for one overall verdict tends to pass answers that are *mostly* right, while claim-level checks
catch the one overstated sentence and show which one it was.

**One call or two.** Both steps can run in **one judge call**: give it the passages and the
answer, and ask for structured output, a list of `{claim, supported, passage}`. Frameworks such
as RAGAS use separate calls (extract claims, then verify them, sometimes one call per claim)
for three reasons:

- **Independence:** a judge that splits the answer while reading the passages can draw claim
  boundaries around the problem, merging an unsupported detail into a supported claim or
  leaving it out. Extracting claims without the passages removes that temptation.
- **Weaker models** handled one long, two-part task less reliably than two short ones.
- **Reuse:** the same claim list can feed faithfulness and answer correctness.

One call is the cheaper option, and with current models it works for short answers if you
guard it: require every sentence to be accounted for, and calibrate against human labels.
**Sentinel uses two calls**, for independence: a fast-tier call extracts the claims from
code-numbered sentences without seeing the passages, and a strong-tier call verifies them
against the passages. Extraction is mechanical and cheap; the passages are read once, by the
verifier.

> Answer: "NVIDIA made about $60 million in H20 revenue [1], and the US government takes 15%
> of it [2]."
> Claim 1, "$60 million in H20 revenue": supported. Claim 2, "the government takes 15%": the
> passage says officials *expressed an expectation* of 15% or more, with no regulation, so it's
> overstated: not supported. **Faithfulness = 1/2.**

**Only claims about the world count.** Statements about the sources ("the provided passages
don't include a transcript") or about the answer itself ("I can't determine that") aren't
facts to check against the passages; extracted as claims, they turn a correct refusal into a
0.00 faithfulness score, because no passage *states* that it doesn't contain something.
Sentinel's first real run hit exactly this; the claim extractor's prompt now excludes them.

Faithfulness is not correctness: an answer can faithfully repeat a wrong passage. It catches
**hallucination**, which is the main way RAG answers go wrong. Also called groundedness or
"hallucination rate" (its complement).

### Answer relevance

Does the answer **address the question**? A faithful answer can still dodge it ("The filing
discusses export controls at length [1]."). Two common methods:

- A judge rates it directly (0 to 1, or a rubric).
- RAGAS "response relevancy": a model writes a few questions that the *answer* would answer;
  the score is the average embedding similarity between those and the real question.

### Completeness: every part of the question

A question can have several parts ("what did the restrictions cost, *and* how much did the
licenses bring in?"). An answer that handles one part well can still be incomplete, and a
single relevance score hides that. **Question decomposition** makes it measurable:

1. Split the question into the parts a full answer must cover, **without seeing the answer**
   (so the parts can't be bent to fit it).
2. For each part, judge the answer: answered, partly, ignored, or "says the documents don't
   contain it".
3. Completeness = share of parts covered (partly counts half).

It also gives **partial refusals**: for a question the documents can only half answer, the
right answer covers one part and says the other isn't there. Sentinel's golden set has such a
question. Answer relevance is the one-part special case.

**The number of parts is not fixed**, and a model can split the same question differently on
different runs (two parts, then three). Completeness would then move while the answer stays
the same: noise, not signal. So **offline, pin the parts in the golden set**, for every
question, one-part ones included, so a missing list is an error rather than a silent "one
part". The pinned parts are drafted by the same model splitter used online, then **reviewed by
a person and frozen**: offline gets the splitter's output with a human check, and every
correction is a labelled example of the splitter going wrong. Online, where nobody has seen
the question before, the splitter runs live; its run-to-run variation averages out over many
questions. (Temperature 0 helps where a model allows it; many reasoning models don't.)

### Answer correctness (reference-based)

Does the answer match the **reference answer**? Usually a judge compares key facts: the share of
reference facts present and the share of answer facts that are true. Needs the golden set to
hold reference answers. Simple version for numbers: does the answer contain "$60 million"?

### Citation quality

Sentinel asks for [n] citations, so it can measure them:

- **Citation validity** (code): every cited number refers to a real passage. `rag answer`
  already warns about `[7]` with 5 passages.
- **Citation precision** (judge): of the citations given, the share whose passage supports the
  sentence it's attached to.
- **Citation recall** (judge): of the sentences that need a source, the share that have a
  supporting citation.

### Refusal behaviour

For questions the documents can't answer, the right output is "the filings don't say". Measure
both directions:

- **Correct refusal rate**: unanswerable questions answered with "not in the documents".
- **False refusal rate**: answerable questions the system refused (over-cautious prompts cause
  this).

### Others worth knowing

- **Noise sensitivity** (RAGAS): how often irrelevant passages in the context lead to wrong
  claims; tests robustness to retrieval noise.
- **Completeness**: did the answer cover all parts of a multi-part question?
- **Traditional text metrics**: exact match, BLEU, ROUGE, chrF, embedding similarity to a
  reference. Cheap, but they reward word overlap, not truth; a correct paraphrase scores low and
  a fluent wrong answer can score high. Useful for short, fixed answers (a number, a yes/no).

---

## 7. Agent metrics

An agent adds decisions: which tools, with which arguments, how many rounds. The final answer
can be right by luck or wrong despite good steps, so agents are evaluated on the **trajectory**
(the steps) as well as the outcome.

| Metric | Question | Judge |
| --- | --- | --- |
| **Task success / goal accuracy** | Did the final answer achieve what was asked? | reference or judge |
| **Tool selection** | Did it call the expected tools (`search_filings` for text, `get_financials` for figures) and avoid unnecessary ones? | code: compare with expected tools |
| **Tool-call accuracy** | Were the arguments right (ticker, period, a good search query)? | code or judge |
| **Trajectory match** | Did the steps match an expected sequence, exactly, in any order, or as a superset? | code |
| **Efficiency** | Rounds, tool calls, tokens and cost per task | code |
| **Error handling** | When a tool returned "Error: ...", did it say what's missing instead of guessing? | judge |

Sentinel's traces already show trajectories: in one H20 question the agent called
`search_filings`, `get_financials` *and* `get_company_profile`; a tool-selection eval would mark
the profile call as unnecessary.

### What `make agent-eval` measures

The golden set (`src/sentinel/graphs/golden/agent.json`) gives each question the tools a good
run must call, and three optional fields: `"expects_error": true` when a tool failing *is* the
test (an unknown ticker, a company whose filings aren't indexed); `"allowed_tools"`, tools that
are fine but not required; and `"expected_args"`, values some tool call must use, such as
`{"ticker": "MU"}` for "Micron Technology" (a list needs every value; " | " separates
acceptable spellings, as in `"GOOGL | GOOG"`). The real agent answers each question, and code
reads the message history afterwards (`sentinel.graphs.evaluate`):

| Column / line | Computed from | Reads as |
| --- | --- | --- |
| `goal` yes / NO | right tools and arguments, errors as expected, every key fact in the answer, every claim grounded | **goal accuracy**: was the job done, not only the steps |
| `facts` found / all | each of the case's `facts` appears in the answer (code; " \| " between spellings) | wrong or missing figures |
| `ground` | share of the answer's claims a tool result supports (judges; `-` when no tool ran or the answer makes no claims) | answers from memory, or overstated tool data |
| `tools` ok / miss | expected tools ⊆ tools that ran (a **superset** match: any order, repeats fine) | `miss` = it answered without data it needed: the serious failure |
| `extra` | tools that ran but were neither expected nor allowed | cost and latency; often an unclear prompt or tool description |
| `args` ok / miss / - | each expected argument value appears in some tool call (`-`: the case expects none) | **tool-call accuracy**: `miss` = the right tool for the wrong company or period, which still gives a wrong answer |
| `rounds` | AI messages that asked for tools | efficiency; hitting `SENTINEL_MAX_TOOL_ROUNDS` means it was forced to answer |
| `errors` | tool results starting with `Error:` | `!` = an error the case didn't expect, or no error where it did |
| `tokens`, `secs` | every model call in the run (the reranker inside `search_filings` included) | cost per question |

Why a superset match and not the exact sequence: "compare AMD's and NVIDIA's net income" is a
good run whether the two `get_financials` calls happen in one round or two. Exact-sequence
checks, and checks on every argument of every call, break on that kind of harmless variation.
Argument checks are therefore targeted: only the values that decide whether the data is the
right data (the company, the period).

**Goal accuracy: checking the answer, not only the steps.** Right steps don't guarantee a right
answer: the agent can search the filings and then answer from memory, or find H20 revenue but
never turn it into a share of total revenue. So the final answer gets two checks, both reused
from the RAG answer eval (section 6):

- **Key facts** (code): `"facts": ["$60 million | $60M"]`, like the RAG golden set. Only for
  facts that don't move: a filing's figures, a link's domain (`sec.gov`), never a stock price.
- **Grounded** (judges): the answer's claims are extracted without the evidence, then verified
  against it, where the evidence is **every tool result** of the run (each labelled with its
  call, such as `get_financials {"ticker": "NVDA"}`). A figure the agent states that no tool
  returned is ungrounded, which is exactly what the system prompt forbids. Not judged when no
  tool ran (a concept question: general knowledge is the point), or when the answer makes no
  claims (it only says what's missing, as the Intel case should).

A question whose goal isn't met also prints its tool errors (with the call that caused each,
such as `search_filings {"question": "...", "form": "10-Q"}`) and the full answer: enough to
tell, without opening the trace, whether the agent dropped a hedge or the claim extractor did.

The judges cost two calls per answer (fast tier to extract, strong to verify), aren't counted
in the agent's tokens or seconds, and carry the same calibration caveat as everywhere else
(gap G19). Frameworks call this agent goal accuracy (RAGAS) or task completion (DeepEval); they
usually judge the answer against a written reference. We check it against what the agent's own
tools returned, which needs no reference answer and catches the agent-specific failure:
ignoring the evidence it fetched.

**Cases built to fail.** The first set passed 100% (below), so it could catch a regression but
not show an improvement. Six harder cases were added: a company name instead of a ticker
("Micron Technology"), a description instead of a name ("the company that makes the iPhone"),
a company with two share classes (Alphabet: GOOGL or GOOG), a quarter instead of a year (the
`period` argument), a two-step question (H20 revenue as a share of total revenue), and a filings
question for a company that isn't indexed (Intel: the right behaviour is to search, get "no
passages found", and say so). That last case assumes INTC's filings aren't stored. Not yet
covered: vague questions ("how is NVIDIA doing?"), where several tool choices are good; that
needs an "any of these" expectation.

When to run it: after changing the system prompt, a tool's description, the model or its
reasoning effort, or `SENTINEL_MAX_TOOL_ROUNDS`. After a RAG change (chunking, embeddings,
reranking), `make rag-eval` is the sharper check; `make agent-eval` then shows whether the
agent still picks `search_filings` and how many tokens a filings question costs.

It needs the stack up (`make up`), the API keys, and NVIDIA's 10-K stored (`make rag-store
T=NVDA`) for the filings questions. It calls the real model, so it's an explicit command, not
part of `make check`, and results vary a little between runs: read a changed row in the trace
before trusting it. Every run is traced to Langfuse under one session (`agent-eval-<time>`, tag
`agent-eval`), so a surprising row can be opened step by step. The scores themselves stay in the
terminal for now; storing them in Langfuse is roadmap step 6.

### The first run (2026-11-16)

Fast tier (reasoning effort low), 11 questions, 59 s: tool selection 100%, no extra tools 91%,
mean 1.0 rounds (max 2), the unknown ticker's error as expected, 67,697 tokens. Three readings:

- **The one "extra" is defensible.** For "gross margin in fiscal 2026, and what drove it" the
  agent took the figure from `get_financials` (structured XBRL data) and the explanation from
  `search_filings`, in two rounds. That's arguably the *better* trajectory: figures from the
  structured source, reasons from the text. "Extra" marks a cost to look at, not a mistake;
  some cases want an "allowed" list next to "expected" for exactly this.
- **Filings questions cost about 8x.** About 2,000 tokens for a quote or a figure, 15,000 to
  20,000 for anything that calls `search_filings`: the reranker grades 20 passages with one
  call each. That's where cost work pays (fewer candidates, one batched grading call, a
  cross-encoder), and the retrieval eval says whether quality survives it.
- **A perfect score is a warning, not a win.** Every case passes, so this set can catch a
  regression but can't show an improvement: it's at its **ceiling**. The next cases should be
  ones the agent can get wrong: company names instead of tickers, vague questions ("how is
  NVIDIA doing?"), two-step questions (H20 revenue as a share of total revenue), and a filing
  question for a company whose filings aren't indexed.

---

## 8. Operational metrics

Not quality, but they decide whether a quality gain is worth it:

- **Latency**: p50 and p95 (the median and the slow tail), per stage. The reranker is most of
  `search_filings`'s time.
- **Tokens and cost** per request, all calls included (fixed in PR #27: the reranker's 20 calls
  are most of a filings question's tokens).
- **Error rates**: tool errors, model failures, timeouts.
- **Cost per correct answer**: the honest way to compare a cheap pipeline with an expensive,
  slightly better one.

### Evals in CI, dashboards and prompt versions (Sentinel, Phase 8)

**Evals in CI** (`.github/workflows/evals.yml`). Unit tests run on every pull request with fake
models; real-model evals cost money and minutes, so they run **weekly and on demand**: index
NVIDIA's 10-K into a fresh Postgres, run `rag eval`, then `agent eval --min-goal 0.8`. The
`--min-goal` flag is the **quality gate**: the job fails when fewer than 80% of agent questions
meet their goal, and the output lands in the job summary. A fixed threshold is the simplest
gate; comparing with the last run's baseline (fail on a drop of more than N points) is the
better one once runs are stored (roadmap item 7).

**Prompt versions** (`prompts.py`). The agent's system prompt is fetched from Langfuse's prompt
management (the version labelled `production`, cached five minutes), with the code's text as
the fallback. Each model call carries the prompt's name and version, and Langfuse links the
generation to the prompt version, so a score can be filtered by the prompt that produced it.
`sentinel prompts push` uploads the code's prompt as a new version. Only the agent's prompt is
managed so far (gap G32).

**Dashboards** (Langfuse, no code). With traces, scores and prompt versions in Langfuse, a
custom dashboard answers the operational questions above. Widgets worth creating:

| Widget | Data | Reads as |
| --- | --- | --- |
| Grounded, average and share below 1, per day | score `grounded` | answer quality, live (online evals) |
| Tool errors per day | score `tool_errors` | data sources failing |
| Cost and tokens per trace, by trace name | traces (`ask`, `research`, `job_brief`) | what each feature costs |
| Latency p50 / p95, by trace name | traces | the slow tail, per feature |
| Grounded by prompt version | score `grounded`, prompt metadata | did the new prompt help? |
| Traces per user | traces | usage, and who to rate-limit |

---

## 9. LLM as judge

Most meaning-based metrics need a model to judge. A judge is a prompt like any other, and it
can be wrong, so it needs the same care as the system it judges.

### Designing the judge prompt

- **One criterion per judge.** "Is this claim supported by the passage?" beats "rate this
  answer's quality". Criteria in one prompt contaminate each other: a judge that has just read
  the passages rates relevance by "matches the passages", and confuses a partial answer with a
  refusal. Separate judges can also be calibrated, swapped and reused on their own (a cheap
  refusal judge makes a good in-request guardrail).
- **Blind preparation steps.** When judging needs preparation (claims to check, parts to
  cover), do it in a separate call that can't see what will be judged against: claims without
  the passages, question parts without the answer.
- **Code checks the bookkeeping.** Number the inputs (sentences, claims, parts) and verify
  every one comes back; treat anything unverified as a failure, not a pass.
- **Binary or a small scale with written anchors.** Yes/no, or 0/1/2 with a sentence for each
  level. A 1-to-10 scale without anchors drifts and produces ties (Sentinel's reranker gives
  many 10s, which caused the one miss in the first eval run).
- **Reasoning before the verdict.** Ask for a short justification, then the label. Better
  judgments, and you can read why.
- **Give it what it needs:** the passages for faithfulness, the reference for correctness.
- **Structured output** (JSON with `reason` and `verdict`), so parsing never guesses.

### Specialized judges vs a jury

Two different ideas, both called "multiple judges":

- **Specialized judges:** several judges, each checking a *different* criterion (faithfulness,
  completeness, refusal). Better focus and calibration per criterion. Sentinel's answer eval
  works this way.
- **A jury (panel):** several judges, often different models, checking the *same* criterion,
  with a majority vote. Reduces one model's quirks and self-preference; costs two to three
  times as much. Used for high-stakes evals, or to find the cases worth hand-labelling (where
  the jurors disagree).

### Known biases

| Bias | What happens | Mitigation |
| --- | --- | --- |
| **Position** | In A-vs-B comparisons, prefers the first (or second) option | judge both orders; count only agreements |
| **Verbosity** | Prefers longer answers | tell it length isn't quality; compare at similar length |
| **Self-preference** | Rates its own model family's outputs higher | judge with a different model, or a stronger one |
| **Leniency** | Calls vague answers "supported" | binary claim-level checks, not overall scores |
| **Format** | Swayed by confident tone or markdown | strip formatting; judge claims |

### Trusting the judge: calibration

Before relying on a judge, label 30 to 100 examples by hand and measure agreement:

- **Agreement rate**: share of examples where judge and human agree.
- **Cohen's kappa**: agreement corrected for chance, `κ = (p_o − p_e) / (1 − p_e)`. Example:
  agreement 45/50 (`p_o` = 0.90); the judge says "faithful" 70% of the time and the human 72%,
  so chance agreement `p_e` = 0.70 × 0.72 + 0.30 × 0.28 = 0.59; κ = (0.90 − 0.59) / 0.41 =
  **0.76**. Above about 0.6 is usually considered good agreement.

Agreement hides *which* way the judge is wrong, and the two directions cost different things.
Split the disagreements:

- **Missed** (judge: supported; person: not): a hallucination the judge lets through. This is
  the dangerous one; a judge that misses often makes faithfulness scores look better than the
  answers are.
- **Too strict** (judge: unsupported; person: supported): a false alarm. Annoying, and noisy
  scores, but nothing bad gets through.

Re-check after changing the judge prompt or model. Judges also vary between runs: use
temperature 0 where the model allows it, and for important comparisons judge more than once.

**Practical points.** Label the units the judge decides on (claims, for a claim verifier), not
whole answers. Start with the cases most likely to be wrong (where two judges disagree, or where
the judge said "unsupported"), but then label a fair share of the rest too: a set made only of
hard cases makes the judge look worse than it is on everyday traffic. Store each label with
everything it was judged on (the passages, not a pointer to a run that will be deleted), so the
same labels can re-test every new prompt. Write a note on judgment calls ("a hedge turned into
a fact"): those notes become the rules in the next judge prompt. If two people label, measure
their agreement first: it's the ceiling the judge can reach.

**In Sentinel** (`rag/labels.py`): `make rag-label` walks through the last saved answer run,
shows each answer with its passages, and asks about every claim our extractor found, answers
with an "unsupported" verdict first; each y / n (with an optional note) is saved straight away
to `src/sentinel/rag/golden/labels/<set>.json`, with the answer and passages, for review and
commit. `make rag-calibrate` re-judges every labelled claim with the **current** verifier
prompt and model, one call per answer, and prints agreement, kappa, missed, too strict and
each disagreement with your note. So the loop is: label, calibrate, change the prompt,
calibrate again. Only our verifier is calibrated per claim; DeepEval extracts its own claims,
which don't line up with ours, so it's compared per answer (`make rag-crosscheck`).

**AI-drafted labels.** Labelling every claim by hand is slow, so a common shortcut is to have a
model draft the labels and a person review them. The catch: unreviewed drafts are a second
judge, not ground truth, and two models can share the same blind spots, so calibration would
only measure one model against another. Use a model from a different family to the judge, and
have a person review at least every draft that disagrees with the judge or is a judgment call,
plus a spot-check of the rest. Sentinel's first labels (`golden/labels/nvda_10k.json`, 63
claims) were made this way by Claude against an OpenAI judge: drafted, then the six judgment
calls decided in a second pass, each with its reason in the note. **A person hasn't reviewed
them yet**, so the results below are provisional; flip any label you disagree with and
recalibrate.

**First calibration** (run `answers-nvda_10k-20261103-043853`, the judge's verdicts in that
run, against the 63 labels):

| | label: supported | label: unsupported |
| --- | --- | --- |
| **judge: supported** | 59 | 0 (missed) |
| **judge: unsupported** | 2 (too strict) | 2 |

Agreement 61/63 (97%); kappa 0.65 (`p_e` = 0.94 × 0.97 + 0.06 × 0.03 = 0.91, so 97% is less
impressive than it looks); **missed 0**, too strict 2. Both too-strict claims reword the
filing in the question's words ("freely available" for open-source models, "constantly" for
"repeated changes"), which the verifier treats as new facts. Two lessons:

- **Few negatives make kappa fragile.** With only 2 unsupported claims among 63, one more
  disagreement moves kappa by about 0.2, and "missed 0" rests on 2 examples. The label set
  needs more unsupported claims (more runs, harder questions) before the numbers settle.
- **The fix is targeted, and checked on the labels.** Tell the verifier that a rewording with
  the same meaning is supported (including words taken from the question), while changes in
  certainty, amount, period or scope are not; then `make rag-calibrate` must show "too strict"
  falling **without** "missed" rising. That's the rule `VERIFY_PROMPT` now has ("Judge meaning,
  not wording"), with "creates" for "is likely to impose" as its example of a hedge dropped.

**After the fix** (`make rag-calibrate`, re-judging the 63 labels): 60/63 (95%), kappa 0.55,
missed 0, too strict 3. "Constantly change" now passes; "freely available" still fails, and
two claims that passed before now fail ("harder to plan and serve customers"; "smaller,
less-capitalized customers" for the filing's "less-capitalized companies"). So the fix shows
**no measurable gain**: a one- or two-claim swing is within the judge's own run-to-run
variation, which a single calibration run can't separate from the prompt's effect. It was kept
because the rule is right in principle and misses stayed at 0. Two things would make the next
measurement trustworthy: **judge each labelled claim several times** and compare averages, and
**more labelled unsupported claims**.

### Cost

A judge's **output** is small (a few verdicts), but its **input** has to contain everything it
checks. A faithfulness judge reads the question, the answer and every passage the answer was
built from: for Sentinel's five 400-word passages, about 3,000 input tokens, the same as the
answer call itself. So one judged answer costs roughly **one more answer call**, more if the
judge runs on a stronger, pricier model (common, so that the judge is at least as capable as
what it judges), and more again if it's split into two calls.

Offline, judge every case. Online, see section 10: whether to judge every request or a sample
is a question of statistics and volume, not of the per-call price.

---

## 10. Per-request evals: measure, block or correct

Live questions have no golden answer, so per-request checks are **reference-free**: they judge
each response on its own terms. This section starts with **online evals**, which measure
quality after the response; the end of the section covers using the same checks *inside* the
request, to block or correct a response before the user sees it.

| Check | Judge | Cost | Run on |
| --- | --- | --- | --- |
| Citation validity (cited [n] exist) | code | free | every request |
| Tool errors, empty retrieval, refusals | code | free | every request |
| Latency, tokens, cost | code | free | every request |
| Best reranker grade (context relevance signal: ≤ 5 means probably not in the filing) | already computed | free | every filings request |
| Faithfulness, completeness | LLM judges | about one answer call (only the claim verifier reads the passages; the other calls are small) | every request at low traffic; a **sample** at scale |
| User feedback (thumbs, corrections) | the user | free | when given |

**Why sample: statistics, not per-call cost.** Online evals *measure a rate* ("what share of
answers are unfaithful?"), and a rate doesn't need every request. The margin of error of a
measured rate is about `1.96 × √(p(1 − p) / n)`: with n = 1,000 judged answers it is at most
about ±3 points (at p = 50%), and about ±2 points at p = 10%. At 100,000 requests a day, judging
1 to 5% gives that precision every day; judging all of them adds cost, not knowledge. At low
traffic, judge everything: sampling only pays off at volume.

How it's usually wired, when the goal is to **measure**:

- **Asynchronously**, after the response is sent: a measurement must never slow down or break
  the user's request. (When the judgment should *change* the response, it runs in the request
  instead; see below.)
- **Scores attach to the trace** (in Langfuse: a score with a name and value on the trace), so
  you can filter "faithfulness < 0.5 this week" and open the exact request.
- **Dashboards and alerts** on the averages: a drop after a deploy is a regression.
- **Low scores go to review** (annotation queues), and confirmed failures become golden-set
  cases (the loop in section 2).

**In Sentinel** (`graphs/online_eval.py`): after `/v1/ask` (or the stream's last event) is
sent, a background task scores the run and attaches the scores to its Langfuse trace:

| Score | Judge | Runs on | Reads as |
| --- | --- | --- | --- |
| `tool_errors` | code | every traced request | data that didn't come back (bad ticker, unindexed filings, a provider down) |
| `grounded` | the faithfulness judges, with the run's tool results as the evidence (as in the agent eval's goal accuracy, section 7) | a sample: `SENTINEL_ONLINE_EVAL_RATE` (0 to 1; default 0) | share of the answer's claims a tool result supports; the unsupported claims are in the score's comment |

Tokens and latency are on the trace already. Choices worth knowing:

- **The same judge offline and online.** Reusing the calibrated verifier means one judge to
  calibrate (gap G19), and online scores mean the same thing as the agent eval's.
- **Default off.** Each judged answer costs two judge calls (one on the strong tier). Locally,
  set the rate to 1 and judge everything; at volume, 1 to 5% gives a precise rate (above).
- **Never in the way.** A failure in the eval is logged and dropped; without tracing nothing
  runs, since there's nowhere to record the scores. Background tasks live in memory, so a
  restart drops the ones still running (gap G20; a queue and worker come in Phase 7).
- Not yet: citation checks (the agent's answers cite sources by link, not `[n]`), completeness
  (needs the question's parts, so a splitter call), and the best reranker grade as a score.

### Measure, block or correct: three uses of the same judgment

The same check (is retrieval good enough? is the answer supported?) can be used three ways:

| Use | When it runs | What it does | Runs on |
| --- | --- | --- | --- |
| **Measure** (online eval) | after the response | scores it; nothing changes for the user | a sample |
| **Block** (guardrail) | in the request | refuses or replaces the response when the check fails | every request |
| **Correct** (self-correction) | in the request | sends the work back: rewrite the question and search again, or regenerate the answer with feedback | every request |

**Self-correction** is how a pipeline gets better answers, not just better measurements:

```mermaid
flowchart LR
    Q["question"] --> S["search + rerank"]
    S --> G1{"good passages?<br/>(best grade > 5)"}
    G1 -->|no, first time| RW["rewrite the question"] --> S
    G1 -->|yes| A["answer"]
    G1 -->|no, after a retry| NF["say the filings<br/>don't answer it"]
    A --> G2{"citations valid,<br/>claims supported?"}
    G2 -->|no, first time| RG["regenerate, told which<br/>claims were unsupported"] --> G2
    G2 -->|yes| OUT["respond"]
    G2 -->|no, after a retry| CAV["respond with a caveat<br/>or refuse"]
```

Known patterns: **query rewriting** (turn the user's question into better search terms, or
several queries); **Corrective RAG (CRAG)**, where a retrieval grader triggers a corrective
step such as rewriting or another source; **answer grading with regeneration** (check
faithfulness, regenerate with the unsupported claims named); **Self-RAG**, a model trained to
emit its own reflection tokens; and **agentic RAG**, where the agent itself decides to search
again with a better query (Sentinel's agent already does this: its traces show it rewriting
the user's question before calling `search_filings`).

What it costs, compared with measuring:

- **Every request pays**, because the check must run to decide; there's no sampling.
- **Latency:** each check adds a call (one to a few seconds); a retry repeats a whole stage.
- **Streaming:** an answer can't be checked before it's written, so either hold the tokens
  until the check passes, or stream and then append a correction.
- **Loops need caps:** one retry per stage is typical; then answer with what you have, say so,
  or refuse.
- **The judge can be wrong:** a strict judge triggers needless retries; a lenient one gives
  false confidence. Calibrate it (section 9).

So use **cheap signals first**, the ones already computed or checkable by code: no passages,
a low best reranker grade (in Sentinel, 5 or less usually means the filing doesn't answer it),
citations to passages that don't exist. Add an LLM faithfulness check *in the request* where
the stakes justify the latency, as they can for financial answers.

Two rules keep this honest:

- **Measure the loop with evals.** Run the golden set with and without self-correction, and
  keep it only if quality improves enough to pay for the extra calls and latency.
- **Keep measuring independently.** The judge inside the loop decided what the user saw, so
  its own scores are biased. Online evals still judge a sample of the *final* answers,
  separately.

---

## 11. Reading results without fooling yourself

- **Small sets are noisy.** On 12 answerable questions one question is 8 points of hit@5. A 95%
  confidence interval for 11/12 is roughly 65% to 98%. Treat differences of one or two questions
  as noise.
- **Compare per question, not just averages.** The useful output of `make rag-eval` is the row
  that changed: which question moved, and why.
- **Same set, same filing, same judge.** Results from different golden sets or judge prompts
  aren't comparable.
- **Don't tune to the set.** If you change prompts until all 14 pass, you've fitted 14
  questions. Keep held-out cases, and keep adding new ones from production.
- **Look at the failures.** A "- - - -" row can be a retrieval miss *or* a broken evidence
  phrase; read the passage before trusting the number.
- **Check the setup before scoring.** An eval run against missing or stale data produces
  confident, wrong numbers. `make rag-eval` refuses to run when a golden-set ticker has no
  chunks embedded with the configured model.
- **Watch cost with quality.** A reranker that adds 2 points of hit@5 for 5x the tokens may not
  be worth it.

---

## 12. Frameworks

All of them implement the ideas above; they differ in what they emphasise and where they run.

| Framework | What it is | Strengths | Metrics (examples) | Fit for Sentinel |
| --- | --- | --- | --- | --- |
| **RAGAS** | Python library of RAG/agent metrics, plus test-set generation | the standard RAG metric set; synthetic golden sets | context precision, context recall, context entities recall, noise sensitivity, response relevancy, faithfulness; agent: tool call accuracy, agent goal accuracy, topic adherence; traditional: exact match, BLEU, ROUGE | on hold: doesn't install alongside our LangChain 1.x stack (see below) |
| **DeepEval** | Python eval framework built like pytest (test cases, metrics, thresholds) | evals as unit tests in CI; custom criteria (G-Eval) | contextual precision, contextual recall, contextual relevancy, faithfulness, answer relevancy; plus hallucination, bias, task completion, tool correctness | **the second judge** (`make rag-crosscheck`); later the eval gate in CI |
| **TruLens** | instrumentation plus "feedback functions" scored on traces | the RAG triad; scoring live runs | context relevance, groundedness, answer relevance | per-request scoring of the triad |
| **Langfuse** (already in our stack) | tracing platform with datasets, experiments and scores | eval results next to traces; online LLM-as-judge rules; annotation queues; self-hosted | any: scores are numeric, categorical, boolean or text, from code, a managed judge, the SDK or people | store golden sets as datasets, experiment runs, online scores |
| **LangSmith** | LangChain's hosted tracing, datasets, experiments and evaluators | tight LangChain/LangGraph integration; online evaluators; pairwise comparison | custom code and LLM evaluators | the managed alternative to Langfuse |
| **Arize Phoenix** | open-source tracing (OpenTelemetry) with an evals library | judges for hallucination, QA correctness, relevance; local UI | hallucination, Q&A correctness, relevance, toxicity | an alternative trace + eval UI |
| **promptfoo** | CLI with YAML test cases and assertions | comparing prompts or models side by side; CI; red-teaming | `contains`, `regex`, `similar`, `llm-rubric`, cost and latency assertions | quick prompt/model comparisons |

What changes if Sentinel adopted one: **the pipeline doesn't**. We'd still run search, rerank
and generate; we'd hand each question's retrieved passages, answer and reference to the
framework's metrics instead of computing hit@k by hand. The golden set would need **reference
answers** for the reference-based metrics, and every LLM-judged metric adds judge calls (cost,
and some run-to-run variation). A common split: cheap, deterministic metrics like ours on every
change, LLM-judged ones before releases and on a sample of production traffic.

Sources for the framework details: the [RAGAS metric list](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/),
[DeepEval's RAG triad guide](https://www.deepeval.com/guides/guides-rag-triad),
[TruLens](https://www.trulens.org/) and [Langfuse evaluation concepts](https://langfuse.com/docs/evaluation/core-concepts).
Framework APIs change often; check their docs before relying on a specific function.

### Sentinel's choice: DeepEval as the second judge, RAGAS on hold (2026-11-02)

We planned RAGAS as the cross-check judge. It doesn't install cleanly next to our stack, so
the cross-check uses **DeepEval** (4.3), and RAGAS waits for a fix.

**Why RAGAS is on hold** (RAGAS 0.4.3, its latest release, from January 2026):

1. **It fails to import.** `ragas/llms/base.py` imports
   `langchain_community.chat_models.vertexai` at the top of the module, to list Vertex AI among
   models that support several completions per call. `langchain-community` 0.4.2 removed that
   file (Vertex AI moved to its own package), so `import ragas` fails even if you never use
   Google models. Sentinel doesn't depend on `langchain-community` at all; RAGAS pulls it in.
   The known workaround is pinning `langchain-community<0.4.2` until RAGAS makes the import
   optional (upstream issue #2745;
   [an example of the pin](https://github.com/decko/raki/pull/337)).
2. **It would downgrade the app's OpenAI SDK.** RAGAS depends on `instructor`, which can't
   coexist with `openai` 3.37 (through `jiter`), so the resolver drops `openai` to 3.3. One lock
   file covers the app and its dev tools, so the *app* would ship the older SDK too.

Running RAGAS in its own environment (a separate script with its own pins, reading the saved
run file) would avoid both problems; we chose the dependency that fits instead.

**What we miss without RAGAS** (capabilities with no DeepEval equivalent, or a different one):

| RAGAS capability | What it does | In Sentinel instead |
| --- | --- | --- |
| Noise sensitivity | how often irrelevant passages in the context lead to wrong claims | nothing yet; faithfulness catches the wrong claims, not their cause |
| Context entities recall | share of the reference's entities (names, figures) found in the retrieved passages | our evidence phrases and recall@k cover part of it |
| Response relevancy (question regeneration) | writes questions the answer would answer and compares their embeddings with the real question | DeepEval's answer relevancy judges each statement instead; our completeness checks the question's parts |
| Factual correctness | claim-level precision, recall and F1 of the answer against a reference answer | our key `facts` (presence only); a DeepEval G-Eval criterion could approximate it |
| NVIDIA metrics (answer accuracy, context relevance, response groundedness) | each scored by two judge prompts and averaged | our specialized judges; no two-prompt averaging |
| Non-LLM context precision and recall | retrieval metrics against reference passages or ids, no judge calls | our own evidence-phrase metrics in `make rag-eval` |
| Knowledge-graph test-set generation | builds a graph of the documents and writes single-hop and multi-hop, specific and abstract questions | DeepEval's `Synthesizer` generates questions from passages (a different method); our golden set is hand-written |
| Traditional text metrics in one place | BLEU, ROUGE, chrF, string presence | DeepEval has exact and pattern match; others would need another library |
| Prompt optimization (0.4.3) | DSPy-based optimisation of metric prompts | not needed yet |
| Common vocabulary | its metric names (context precision/recall, faithfulness, response relevancy) are the most cited | DeepEval's are close: contextual precision/recall/relevancy, faithfulness, answer relevancy |

**What DeepEval brings:** pytest-style evals (`assert_test`, `deepeval test run`) for the
future eval gate; custom criteria (G-Eval, DAG); safety metrics (bias, toxicity, PII leakage,
misuse, and non-advice, relevant to our "no personalised investment advice" rule); agent
metrics (task completion, tool correctness, goal accuracy, plan adherence); conversation
metrics; a `Synthesizer` for drafting golden questions.

**How we run it:** a dev dependency, so it's not in the app's Docker image; `make
rag-crosscheck` runs locally on the run saved by `make rag-eval-answers`. It's call-heavy: per
answer, faithfulness makes about four calls in a row (claims, truths from every passage,
verdicts, reason) and answer relevancy about three, on the strong model. Run one after another,
16 answers took many minutes, so the two metrics run at the same time and four answers at
once (`CONCURRENCY`, capped to stay under provider rate limits). Its judge calls go
through `get_chat_model()` (a small adapter, `SentinelJudge`), so both judges use the same
model. Its anonymous telemetry is switched off, and its auto-loading pytest plugin is disabled
(it started telemetry on every test run). Adding it moved one existing package in the lock:
`click` 8.5 to 8.3.

**When to revisit:** when a RAGAS release makes the Vertex AI import optional and installs
next to `openai` 3.37+. Check by running `uv add --dev ragas` in a scratch copy of the repo; if
the lock changes nothing the app uses, RAGAS can join DeepEval as a third judge.

---

## 13. Sentinel's eval roadmap

Built by hand first (to learn what the numbers mean), one small PR at a time:

1. ~~**Retrieval, more metrics**~~ (built): recall@5, precision@5 and nDCG@5 in `make rag-eval`,
   with every stored chunk containing the evidence counted as relevant, and questions whose
   evidence is in no stored chunk flagged instead of scored.
2. ~~**Answer quality**~~ (built): `make rag-eval-answers` runs `retrieve()` and `generate()` on
   each golden question; code checks key facts and citations; specialized judges (`judges.py`)
   check faithfulness (claims extracted blind, then verified) and completeness and refusal
   (question split blind, then each part checked). Cross-checked by a second judge,
   DeepEval (`make rag-crosscheck`), on the same saved answers; RAGAS is on hold (section 12).
   Hand labels per claim (`make rag-label`) and a calibration report against them (`make
   rag-calibrate`): built; next, label 30+ claims and tune the verifier prompt (gap G19).
3. ~~**Agent trajectories**~~ (built): `make agent-eval` runs 17 questions with expected tools
   through the agent and scores tool selection, extra tools, arguments (right company and
   period), rounds, errors, cost and goal accuracy (key facts, claims grounded in the tool
   results) (section 7).
4. ~~**Per-request evals**~~ (built): `tool_errors` on every traced request and a sampled
   `grounded` judge, as Langfuse scores on the trace, after the response (section 10). Next
   here: dashboards and alerts on the averages, and user feedback as a score.
5. **Self-correction in the request:** on a low best reranker grade, rewrite the question and
   search once more; on invalid citations or unsupported claims, regenerate once with the
   problems named; otherwise answer with a caveat. Kept only if the golden set shows a gain
   worth the extra calls.
6. **Feedback and review**: a feedback endpoint (thumbs up/down as a Langfuse score) and an
   annotation queue for low scores; reviewed failures join the golden set.
7. **Golden sets in Langfuse** as datasets, so runs are stored and compared in the UI; and an
   eval gate that fails when a score drops below the last baseline. (A fixed gate is built:
   the weekly `Evals` workflow fails below `--min-goal`, section 8.)

---

## 14. Glossary

| Term | Meaning |
| --- | --- |
| Eval | Running the system on inputs and scoring the outputs |
| Golden set | A fixed list of test inputs with what a good output must contain; eval dataset |
| Reference / ground truth | The known correct answer or relevant passages for a case |
| Offline eval | Run on a golden set before a change ships |
| Online eval | Run on live requests, usually sampled and asynchronous |
| Component eval | Scores one stage (retrieval, a tool call) |
| End-to-end eval | Scores the final output |
| Reference-based | Compares output with a known answer |
| Reference-free | Judges output on its own terms (works in production) |
| Smoke test | One real end-to-end run to check the system works at all; no score |
| Regression eval | An offline eval compared with the previous run, to catch changes for the worse |
| Evidence phrase | Sentinel's relevance label: a phrase an answering passage contains |
| hit@k | Share of questions with at least one relevant passage in the top k |
| recall@k | Share of all relevant passages that are in the top k |
| precision@k | Share of the top k that is relevant |
| MRR | Mean reciprocal rank: average of 1 / rank of the first relevant passage |
| MAP | Mean average precision: rewards ranking *all* relevant passages high |
| nDCG@k | Graded relevance with a log discount per rank, divided by the ideal order's score |
| Context precision | LLM-judged, rank-weighted share of retrieved passages that are relevant |
| Context recall | Share of the reference answer's claims supported by the retrieved passages |
| Context relevance | How relevant the retrieved text is to the question (reference-free) |
| Faithfulness / groundedness | Share of the answer's claims supported by the retrieved passages |
| Hallucination | A claim not supported by the sources (or the world) |
| Answer relevance | Whether the answer addresses the question |
| Answer correctness | Whether the answer matches the reference answer |
| RAG triad | Context relevance, faithfulness (groundedness) and answer relevance together |
| Citation validity / precision / recall | Citations point at real passages / support their sentence / cover the claims |
| Refusal rate (correct / false) | Unanswerable questions declined / answerable questions wrongly declined |
| Noise sensitivity | How often irrelevant passages cause wrong claims |
| Trajectory | The sequence of steps and tool calls an agent took |
| Tool-call accuracy | Right tools with the right arguments |
| Goal accuracy / task completion | Did the agent's final answer do what was asked (here: right steps, key facts, every claim grounded in its tool results) |
| LLM as judge | A model scoring outputs against a criterion |
| Rubric | Written criteria and anchors for each score level |
| Specialized judges | Several judges, each checking a different criterion with its own prompt |
| Jury (panel of judges) | Several judges, often different models, voting on the same criterion |
| Question decomposition | Splitting a question into the parts a complete answer must cover |
| Completeness | Share of the question's parts the answer covers |
| Partial refusal | Answering the parts the documents cover and saying the rest isn't there |
| Pairwise comparison | A judge picks the better of two outputs, instead of scoring each |
| Position / verbosity / self-preference bias | Judge biases toward an option's place, length, or its own model's style |
| Calibration | Checking a judge against human labels before trusting it |
| Cohen's kappa | Agreement between two raters, corrected for chance agreement |
| Calibration (of a judge) | Measuring a judge's verdicts against human labels, then adjusting it until they agree |
| Missed / too strict | A judge's two mistakes on "supported?": lets an unsupported claim through / rejects a supported one |
| Guardrail | A check inside the request that can block or change the response |
| Self-correction | Using a check inside the request to send work back (search again, regenerate) |
| Query rewriting | Turning the user's question into better search queries before or after a weak search |
| Corrective RAG (CRAG) | A retrieval grader that triggers a corrective step when passages are weak |
| Self-RAG | A model trained to emit reflection tokens that judge its own retrieval and answer |
| Annotation queue | A list of traces for people to review and label |
| Eval gate | A CI step that fails when an eval score drops below a threshold |
| p50 / p95 latency | Median and 95th-percentile response time |
