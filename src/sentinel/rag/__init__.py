"""Retrieval-augmented generation (RAG) over SEC filings, one module per step:

1. load.py     download a filing and turn its HTML into clean, sectioned text
2. split.py    cut sections into overlapping chunks with a context header
3. embed.py    turn chunks into vectors; cosine similarity by hand
4. store.py    save chunks and vectors in Postgres (pgvector); schema.sql is the data model
5. search.py   vector + keyword search, fused with RRF
6. rerank.py   a model reads each candidate with the question; keep the best
   retrieve.py search + rerank in one call: the query side of the pipeline
7. generate.py answer only from the passages, citing each as [1], [2]
8. evaluate.py score retrieval on a golden set (golden/): hit@5, MRR, recall, nDCG, per stage
   evaluate_answers.py  run the pipeline on the golden set and score the answers
   judges.py     specialized LLM judges: claims and their support; question parts covered
   crosscheck.py a second judge (DeepEval) on saved answer runs; dev-only, run locally

Each step can be run on its own from the command line (`sentinel rag ...`) and writes output
you can open, so you can see what every stage does to the data.

GAP G8: indexing runs only when someone runs these commands; no scheduled ingestion.
"""
