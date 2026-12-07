# Task 5: related work and what was taken from it

| Work | Idea | Used in Task 5 |
|---|---|---|
| Zou et al., *PoisonedRAG: Knowledge Corruption Attacks to Retrieval-Augmented Generation of LLMs*, USENIX Security 2025 (arXiv:2402.07867) | Black-box poisoned text = target question S + attacker statement I, so the retriever ranks it high | The **unseen held-out attack** (query-echo injection, template I, 3 wordings) |
| Yan et al., *Corrective Retrieval Augmented Generation (CRAG)*, 2024 (arXiv:2401.15884) | A lightweight evaluator scores retrieval; on low/ambiguous confidence the system triggers an extra source and corrects | The **accept / correct / abstain** structure and confidence-gated request for an alternative view (the alternative here is evidence retrieved again, not web search) |
| Jiang et al., *Active Retrieval Augmented Generation (FLARE)*, EMNLP 2023 (arXiv:2305.06983); Jeong et al., *Adaptive-RAG*, NAACL 2024 | Retrieve only when needed (low confidence / question complexity) | **Selective triggering** (S3) and reporting the cost in extra calls |
| Zhou et al., *TrustRAG*, 2025 (arXiv:2501.00879) | Poisoned passages cluster tightly / are near-duplicates; filter before generation | **Trigger T3** (near-duplicate passages in the top-5) and the near-duplicate filter of the final workflow (`src/rag/t5pc.py`) |
| Xiang et al., *Certifiably Robust RAG against Retrieval Corruption (RobustRAG)*, 2024 (arXiv:2405.15556); Wang et al., *RAG with Conflicting Evidence (MADAM-RAG)*, 2025 (arXiv:2504.13079) | Isolate-then-aggregate: answer from each passage separately, aggregate robustly; per-document agents debate conflicts | Not run (5+ generations per question); named as the copy-independent conflict detector to try next (see Limitations in the README) |
| Wang et al., *Astute RAG*, 2024 (arXiv:2410.07176) | Consolidate internal (parametric) and external knowledge, source-aware | Considered as a non-trusted alternative view (closed-book answer); not run, the 3B model's closed-book HotpotQA accuracy is low |
| Kamath, Jia, Liang, *Selective Question Answering under Domain Shift*, ACL 2020 | Abstain when likely wrong; evaluate risk vs coverage; calibrator trained on dev | Abstention as a first-class outcome, dev-only calibration of thresholds (T4 logistic model), false abstention reported |
| Kim et al., *Correlated Errors in Large Language Models*, ICML 2025 (arXiv:2506.07962) | Different LLMs agree on wrong answers far more than chance; LLM judges inflate accuracy of similar models | Motivation for verifying against separated evidence, not just another model (consistent with Tasks 2-4) |

Main lesson carried into the design: defenses that reuse the generator's evidence (same-evidence checks,
another model, another retriever over the same corpus) inherit its errors; the gain comes from a view the
poison cannot reach, and the cost should be paid only when a cheap signal says it is needed.
