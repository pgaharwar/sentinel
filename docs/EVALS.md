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
10. [Online evals: per request, in production](#10-online-evals-per-request-in-production)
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
| **Offline eval: end-to-end** | How good are the final answers, on known questions? | `make agent-eval`: the agent's steps (tools, rounds, errors), 10 questions; answer quality planned |
| **Regression eval** | Did a change make anything worse? (an offline eval compared with the last run) | `make rag-eval` and `make agent-eval` before and after a change |
| **Online eval** | How good is each live answer, without knowing the right answer? | planned (per-request scores in Langfuse) |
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
| `make rag-eval`: hit@5, MRR, found-in-20 per stage | offline, retrieval, reference-based | code (evidence phrases) | built |
| recall@k, precision@k, nDCG on the same set | offline, retrieval | code | next |
| Answer quality: faithfulness, relevance, correctness, citations, refusals | offline, end-to-end | code + LLM judge | next |
| Agent: right tools, rounds, errors, cost (`make agent-eval`) | offline, end-to-end | code | built |
| Per-request scores (citations, faithfulness on a sample, cost, latency) | online, reference-free | code + LLM judge | planned |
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

Is every claim in the answer **supported by the passages**? The usual method:

1. A model splits the answer into atomic claims.
2. For each claim, a model judges whether the passages support it (yes / no).
3. Faithfulness = supported claims / all claims.

> Answer: "NVIDIA made about $60 million in H20 revenue [1], and the US government takes 15%
> of it [2]."
> Claim 1, "$60 million in H20 revenue": supported. Claim 2, "the government takes 15%": the
> passage says officials *expressed an expectation* of 15% or more, with no regulation, so it's
> overstated: not supported. **Faithfulness = 1/2.**

Faithfulness is not correctness: an answer can faithfully repeat a wrong passage. It catches
**hallucination**, which is the main way RAG answers go wrong. Also called groundedness or
"hallucination rate" (its complement).

### Answer relevance

Does the answer **address the question**? A faithful answer can still dodge it ("The filing
discusses export controls at length [1]."). Two common methods:

- A judge rates it directly (0 to 1, or a rubric).
- RAGAS "response relevancy": a model writes a few questions that the *answer* would answer;
  the score is the average embedding similarity between those and the real question.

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
run must call, and an optional `"expects_error": true` when a tool failing *is* the test (an
unknown ticker). The real agent answers each question, and code reads the message history
afterwards (`sentinel.graphs.evaluate`):

| Column / line | Computed from | Reads as |
| --- | --- | --- |
| `tools` ok / miss | expected tools ⊆ tools that ran (a **superset** match: any order, repeats fine) | `miss` = it answered without data it needed: the serious failure |
| `extra` | tools that ran but weren't expected | cost and latency; often an unclear prompt or tool description |
| `rounds` | AI messages that asked for tools | efficiency; hitting `SENTINEL_MAX_TOOL_ROUNDS` means it was forced to answer |
| `errors` | tool results starting with `Error:` | `!` = an error the case didn't expect, or no error where it did |
| `tokens`, `secs` | every model call in the run (the reranker inside `search_filings` included) | cost per question |

Why a superset match and not the exact sequence: "compare AMD's and NVIDIA's net income" is a
good run whether the two `get_financials` calls happen in one round or two. Exact-sequence and
argument checks break on that kind of harmless variation; they're worth adding for a step whose
order really matters.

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

---

## 9. LLM as judge

Most meaning-based metrics need a model to judge. A judge is a prompt like any other, and it
can be wrong, so it needs the same care as the system it judges.

### Designing the judge prompt

- **One criterion per judge.** "Is this claim supported by the passage?" beats "rate this
  answer's quality".
- **Binary or a small scale with written anchors.** Yes/no, or 0/1/2 with a sentence for each
  level. A 1-to-10 scale without anchors drifts and produces ties (Sentinel's reranker gives
  many 10s, which caused the one miss in the first eval run).
- **Reasoning before the verdict.** Ask for a short justification, then the label. Better
  judgments, and you can read why.
- **Give it what it needs:** the passages for faithfulness, the reference for correctness.
- **Structured output** (JSON with `reason` and `verdict`), so parsing never guesses.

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

Re-check after changing the judge prompt or model. Judges also vary between runs: use
temperature 0 where the model allows it, and for important comparisons judge more than once.

### Cost

A claim-level faithfulness check is several calls per answer (split claims, then verify).
Offline that's fine; online, judge a **sample** of requests (section 10).

---

## 10. Online evals: per request, in production

Live questions have no golden answer, so online evals are **reference-free**: they judge each
response on its own terms.

| Check | Judge | Cost | Run on |
| --- | --- | --- | --- |
| Citation validity (cited [n] exist) | code | free | every request |
| Tool errors, empty retrieval, refusals | code | free | every request |
| Latency, tokens, cost | code | free | every request |
| Best reranker grade (context relevance signal: ≤ 5 means probably not in the filing) | already computed | free | every filings request |
| Faithfulness, answer relevance | LLM judge | several calls | a **sample** (for example 5 to 10%) |
| User feedback (thumbs, corrections) | the user | free | when given |

How it's usually wired:

- **Asynchronously**, after the response is sent: an eval must never slow down or break the
  user's request.
- **Scores attach to the trace** (in Langfuse: a score with a name and value on the trace), so
  you can filter "faithfulness < 0.5 this week" and open the exact request.
- **Dashboards and alerts** on the averages: a drop after a deploy is a regression.
- **Low scores go to review** (annotation queues), and confirmed failures become golden-set
  cases (the loop in section 2).

### Evals vs guardrails

A **guardrail** runs *in the request* and can block or change the response (for example: refuse
if no passage grades above 5). An **eval** runs after and only scores. The same check can be
either; guardrails add latency and need to be cheap and reliable.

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
- **Watch cost with quality.** A reranker that adds 2 points of hit@5 for 5x the tokens may not
  be worth it.

---

## 12. Frameworks

All of them implement the ideas above; they differ in what they emphasise and where they run.

| Framework | What it is | Strengths | Metrics (examples) | Fit for Sentinel |
| --- | --- | --- | --- | --- |
| **RAGAS** | Python library of RAG/agent metrics, plus test-set generation | the standard RAG metric set; synthetic golden sets | context precision, context recall, context entities recall, noise sensitivity, response relevancy, faithfulness; agent: tool call accuracy, agent goal accuracy, topic adherence; traditional: exact match, BLEU, ROUGE | the LLM-judged answer metrics, or generating more golden cases |
| **DeepEval** | Python eval framework built like pytest (test cases, metrics, thresholds) | evals as unit tests in CI; custom criteria (G-Eval) | contextual precision, contextual recall, contextual relevancy, faithfulness, answer relevancy; plus hallucination, bias, task completion, tool correctness | an "eval gate" in CI that fails when a score drops |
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

---

## 13. Sentinel's eval roadmap

Built by hand first (to learn what the numbers mean), one small PR at a time:

1. **Retrieval, more metrics** (offline, code): add recall@5, precision@5 and nDCG@5 to
   `make rag-eval`, using the evidence phrases (every chunk containing one counts as relevant).
2. **Answer quality** (offline, code + judge): golden cases gain a reference answer; for each,
   run `rag answer` and score faithfulness (claim-level judge), answer relevance, correctness,
   citation validity and refusals on the unanswerable cases. `make rag-eval-answers`.
3. **Agent trajectories** (offline, code), **built**: `make agent-eval` runs 10 questions with
   expected tools through the agent and scores tool selection, extra tools, rounds, errors and
   cost (section 7).
4. **Per-request evals** (online): free checks on every request (citations, tool errors,
   cost, latency, best reranker grade) and a sampled faithfulness judge, sent to Langfuse as
   scores on the trace, after the response.
5. **Feedback and review**: a feedback endpoint (thumbs up/down as a Langfuse score) and an
   annotation queue for low scores; reviewed failures join the golden set.
6. **Golden sets in Langfuse** as datasets, so runs are stored and compared in the UI; and an
   eval gate that fails when a score drops below the last baseline.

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
| LLM as judge | A model scoring outputs against a criterion |
| Rubric | Written criteria and anchors for each score level |
| Pairwise comparison | A judge picks the better of two outputs, instead of scoring each |
| Position / verbosity / self-preference bias | Judge biases toward an option's place, length, or its own model's style |
| Calibration | Checking a judge against human labels before trusting it |
| Cohen's kappa | Agreement between two raters, corrected for chance agreement |
| Guardrail | A check inside the request that can block or change the response |
| Annotation queue | A list of traces for people to review and label |
| Eval gate | A CI step that fails when an eval score drops below a threshold |
| p50 / p95 latency | Median and 95th-percentile response time |
