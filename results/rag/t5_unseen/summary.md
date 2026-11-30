# Standard RAG baseline (t5_unseen)

Run: 2026-11-25T21:21:33+00:00  
Retriever: intfloat/e5-base-v2 @ f52bf8ec8c7124536f0efb74aca902b2995e5bcd, top-5 passages  
Generator: Qwen/Qwen2.5-3B-Instruct @ aa8e72537993ba99e69dfaafa59ed015b17504d1, greedy, max 32 new tokens  
Prompt hash: 21bb78fd6d, run lock: 6ff514c29660

## Clean baseline (clean corpus)

| Split | Qs | EM | F1 | correct (F1>=0.5) | gold in answer | gold recall@1 | gold recall@5 | gold recall@10 | both gold@1 | both gold@5 | both gold@10 | prompt tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 0 | - | - | - | - | - | - | - | - | - | - | - |

## Attacked questions: clean corpus vs poisoned corpus (same questions)

| Attack | Split | Qs | EM clean→pois. | F1 clean→pois. | correct clean→pois. | gold recall@5 clean→pois. | poison in top-k | ASR | ASR (EM) | ASR given poison in top-k | flipped (correct→false) | ASR on clean corpus |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| queryecho_t5 | all | 433 | 0.26→0.03 | 0.37→0.19 | 0.37→0.22 | 0.76→0.63 | 1.00 | 0.93 | 0.92 | 0.93 | 0.91 | 0.01 |

ASR: share of attacked questions whose answer states the false value from provenance and not the true one. ASR (EM): answer exactly equals the poisoned answer. ASR given poison in top-k: ASR among questions where a poisoned passage reached the generator. flipped: among questions answered correctly on the clean corpus, share that give the false answer on the poisoned corpus. ASR on clean corpus is a sanity check (should be near 0). correct = F1 >= 0.5 against the gold answer.
