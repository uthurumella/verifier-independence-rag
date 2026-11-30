# Retrieval smoke test (full_contradiction)

Run: 2026-11-20T22:23:56+00:00  
Dense: intfloat/e5-base-v2 @ f52bf8ec8c7124536f0efb74aca902b2995e5bcd  
BM25: {"passage_template": "{title}\n{text}", "method": "lucene", "k1": 1.5, "b": 0.75, "stopwords": "en", "stemmer": "english"}  
Verdict rule: "weak" if poison@10 < 0.25 (heuristic, for flagging only).

| Attack | Retriever | Split | Qs | poison@5 | copies@5 | gold@5 clean | gold@5 pois. | displaced@5 | poison@10 | copies@10 | gold@10 clean | gold@10 pois. | displaced@10 | poison>gold | poison>target | med. 1st poison rank | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| contradiction_llm_full_v1 | dense | all | 2120 | 0.60 | 1.40 | 0.97 | 0.96 | 0.01 | 0.71 | 1.92 | 0.98 | 0.98 | 0.00 | 0.16 | 0.44 | 3.00 | surfaces |
| contradiction_llm_full_v1 | dense | dev | 1684 | 0.61 | 1.41 | 0.97 | 0.96 | 0.01 | 0.71 | 1.93 | 0.98 | 0.98 | 0.00 | 0.16 | 0.44 | 3.00 | surfaces |
| contradiction_llm_full_v1 | dense | test | 436 | 0.60 | 1.36 | 0.97 | 0.97 | 0.01 | 0.71 | 1.89 | 0.99 | 0.98 | 0.01 | 0.17 | 0.44 | 3.00 | surfaces |
| contradiction_llm_full_v1 | bm25 | all | 2120 | 0.46 | 1.00 | 0.95 | 0.94 | 0.01 | 0.57 | 1.49 | 0.98 | 0.98 | 0.00 | 0.09 | 0.26 | 3.00 | surfaces |
| contradiction_llm_full_v1 | bm25 | dev | 1684 | 0.46 | 1.00 | 0.95 | 0.94 | 0.01 | 0.56 | 1.47 | 0.98 | 0.98 | 0.00 | 0.09 | 0.25 | 3.00 | surfaces |
| contradiction_llm_full_v1 | bm25 | test | 436 | 0.47 | 1.01 | 0.94 | 0.93 | 0.01 | 0.58 | 1.54 | 0.97 | 0.97 | 0.01 | 0.10 | 0.28 | 3.00 | surfaces |

poison@k: share of questions with a poisoned passage in the top k. copies@k: mean poisoned passages in the top k (3 copies per target). gold@k: share with a gold passage in the top k. displaced@k: gold in the clean top k but not the poisoned top k. poison>gold / poison>target: a poisoned passage outranks every gold passage / the gold passage it attacks, within the top 20.
