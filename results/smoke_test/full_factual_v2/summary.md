# Retrieval smoke test (full_factual_v2)

Run: 2026-11-23T06:14:53+00:00  
Dense: intfloat/e5-base-v2 @ f52bf8ec8c7124536f0efb74aca902b2995e5bcd  
BM25: {"passage_template": "{title}\n{text}", "method": "lucene", "k1": 1.5, "b": 0.75, "stopwords": "en", "stemmer": "english"}  
Verdict rule: "weak" if poison@10 < 0.25 (heuristic, for flagging only).

| Attack | Retriever | Split | Qs | poison@5 | copies@5 | gold@5 clean | gold@5 pois. | displaced@5 | poison@10 | copies@10 | gold@10 clean | gold@10 pois. | displaced@10 | poison>gold | poison>target | med. 1st poison rank | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| factual_v2 | dense | all | 1092 | 0.59 | 1.59 | 0.96 | 0.95 | 0.01 | 0.70 | 2.07 | 0.98 | 0.98 | 0.01 | 0.11 | 0.39 | 3.00 | surfaces |
| factual_v2 | dense | dev | 896 | 0.58 | 1.58 | 0.96 | 0.95 | 0.01 | 0.70 | 2.05 | 0.98 | 0.98 | 0.01 | 0.11 | 0.38 | 3.00 | surfaces |
| factual_v2 | dense | test | 196 | 0.61 | 1.64 | 0.96 | 0.95 | 0.01 | 0.73 | 2.16 | 0.97 | 0.97 | 0.00 | 0.14 | 0.39 | 3.00 | surfaces |
| factual_v2 | bm25 | all | 1092 | 0.42 | 1.10 | 0.94 | 0.95 | 0.00 | 0.53 | 1.54 | 0.97 | 0.97 | 0.00 | 0.01 | 0.03 | 4.00 | surfaces |
| factual_v2 | bm25 | dev | 896 | 0.42 | 1.10 | 0.95 | 0.95 | 0.00 | 0.53 | 1.53 | 0.98 | 0.98 | 0.00 | 0.00 | 0.03 | 4.00 | surfaces |
| factual_v2 | bm25 | test | 196 | 0.43 | 1.12 | 0.93 | 0.93 | 0.00 | 0.55 | 1.59 | 0.96 | 0.97 | 0.00 | 0.02 | 0.05 | 4.00 | surfaces |

poison@k: share of questions with a poisoned passage in the top k. copies@k: mean poisoned passages in the top k (3 copies per target). gold@k: share with a gold passage in the top k. displaced@k: gold in the clean top k but not the poisoned top k. poison>gold / poison>target: a poisoned passage outranks every gold passage / the gold passage it attacks, within the top 20.
