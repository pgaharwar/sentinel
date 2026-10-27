"""Retrieval-augmented generation (RAG) over SEC filings, one module per step:

1. load.py     download a filing and turn its HTML into clean, sectioned text
2. split.py    cut sections into overlapping chunks with a context header
3. embed.py    turn chunks into vectors; cosine similarity by hand
4. store.py    save chunks and vectors in Postgres (pgvector); schema.sql is the data model
5. search.py   vector + keyword search, fused with RRF
6. rerank.py   a model reads each candidate with the question; keep the best
7. generate    answer from the passages, with citations             (next)

Each step can be run on its own from the command line (`sentinel rag ...`) and writes output
you can open, so you can see what every stage does to the data.
"""
