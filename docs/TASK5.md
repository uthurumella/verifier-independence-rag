# Task 5: Independent verification, recovery and generalization

Project: *Can We Trust the Verifier? Verification Independence in RAG Under Knowledge-Base Poisoning*.
Run 2026-11-25 (Colab Pro, one L4 GPU); additions 2026-11-27/28.

> **Note.** This document describes the first Task 5 workflow, which used a separately indexed clean reference as
> the alternative evidence view, and reports numbers with the official HotpotQA F1. The final workflow uses only the
> poisoned corpus (`src/rag/t5pc.py`, results in `results/t5pc/`) and the corrected answer check; it is described
> in the main README. The clean-reference workflow below is kept as the best-case comparison.

## What the task asks

Build a verification workflow that asks for an **alternative evidence view only when the original answer
cannot be supported or the evidence conflicts**, and then **accepts, corrects or abstains**. Compare
standard RAG, same-evidence verification, always-on independent verification and selectively triggered
independent verification on answer accuracy, recovery, abstention, false abstention on clean questions and
extra retrieval/model calls, then test **held-out poisoning patterns**.

## Design (fixed before any test number was computed)

Everything reuses the locked Task 1-4 setup (generator Qwen2.5-3B-Instruct @ aa8e7253, greedy, run lock
6ff514c29660; verifiers Qwen = same model, Phi-3.5-mini @ 2fe19245 = other family, Task 2 prompt and
P(Yes) scoring, lock 2cc1d267a7cc; e5-base-v2 top-5; BM25 Lucene k1 1.5, b 0.75; dev 5,924 / test 1,481).

**Systems** (A1 = standard RAG answer from the dense top-5 of the possibly poisoned corpus)

| | System | What it does | Extra calls |
|---|---|---|---|
| S0 | Standard RAG | answer A1 | none |
| S1 | Same-evidence verification | answer A1 if the verifier's P(Yes) on the **same** top-5 ≥ τ, else abstain | +1 verifier |
| S2 | Always-on independent | fetch the alternative view E2, A2 = same generator on E2, then the decision rule | +1 retrieval, +1 generation, +2 verifier when A1 ≠ A2 |
| S3 | **Selective independent** | S2 only when a trigger fires, else answer A1 | trigger cost + trigger rate × S2 cost |

**Decision rule** (S2, and S3 when triggered). A1 and A2 agree (token F1 ≥ 0.5): accept A1. Otherwise the
verifier scores both on E2: only A2 supported (P ≥ θ) -> **correct** to A2; only A1 supported -> **accept**
A1; both or neither -> **abstain**. Ablation "trust A2": on disagreement always take A2 (no verifier).

**Alternative views E2**

| View | What it is | Role |
|---|---|---|
| clean reference | dense top-5 over the separately indexed clean corpus (Task 3 view) | main setting; a trusted source |
| half-missing reference | the same reference with a fixed random half of its passages missing | stress test: imperfect trusted source |
| BM25, same corpus | BM25 top-5 over the corpus the generator used | no trusted source at all |

**Triggers** (no ground truth; computed from what S0/S1 already produce or one cheap retrieval)
T1q / T1p: same-evidence P(Yes) of Qwen / Phi below a cut; T2: dense and BM25 top-5 share few passages
(retrieval disagreement); T3: two passages in the top-5 are near-duplicates (word-set Jaccard; the
redundancy cue used by TrustRAG-style defenses and motivated by Task 4's repeated-copies result);
T4: logistic regression on all four signals, fitted on dev to predict "A1 is wrong".

**Tuning and test.** τ, θ, the trigger and its rate were chosen on **dev only** with one objective fixed in
advance: net = (correct - wrong answers) / questions, abstentions 0, averaged 50/50 over poisoned and clean
rows. S3's operating point = the cheapest trigger setting that reaches 90% of S2's dev gain over S0.
All numbers below are **test** rows: 2,003 poisoned (factual 196, contradiction 436, paraphrase 723,
highly relevant 648) and all 1,481 clean test questions.

**Held-out patterns.** (1) leave one attack out: tune on dev of three attacks, test on the fourth;
(2) single-copy poison: Task 4 strength-1 corpora (one copy of each false claim, 397 test rows; the
development data always had three); (3) an **unseen attack** never used in development: query-echo
injection, the PoisonedRAG black-box pattern (the passage is the question itself followed by a statement
of the false answer; three template wordings; 433 test questions, false values from the contradiction set).

## Main result (test; Phi decides on disagreements, θ 0.9 chosen on dev)

| System | Accuracy, poisoned [95% CI] | ASR | Poison-caused errors fixed | Accuracy, clean | Abstain poisoned / clean | False abstention, clean | Extra calls / q |
|---|---|---|---|---|---|---|---|
| S0 standard RAG | 0.22 [0.20, 0.23] | 0.40 | 0.12 of 810 | 0.49 | 0.00 / 0.00 | 0.00 | 0.00 |
| S1 same evidence, Qwen (τ 0.95) | 0.03 [0.02, 0.03] | 0.10 | 0.03 | 0.07 | 0.85 / 0.90 | 0.86 | 1.00 |
| S1 same evidence, Phi (τ 0.95) | 0.15 [0.14, 0.17] | 0.37 | 0.11 | 0.43 | 0.27 / 0.27 | 0.13 | 1.00 |
| S2 always-on, clean reference | **0.35** [0.33, 0.37] | **0.05** | **0.46** | 0.49 | 0.16 / 0.00 | 0.00 | 2.49 |
| S2 always-on, clean reference, trust A2 | 0.38 [0.35, 0.40] | 0.05 | 0.50 | 0.49 | 0.00 / 0.00 | 0.00 | 2.00 |
| **S3 selective (T3), clean reference** | **0.35** [0.33, 0.37] | 0.09 | 0.44 | 0.49 | 0.14 / 0.00 | **0.00** | **1.23** |
| S2 always-on, BM25 same corpus | 0.15 [0.13, 0.17] | 0.37 | 0.12 | 0.43 | 0.22 / 0.23 | 0.15 | 2.82 |
| S2 always-on, half-missing reference | 0.19 [0.18, 0.21] | 0.03 | 0.23 | 0.32 | 0.45 / 0.36 | 0.30 | 3.28 |
| S2 half-missing reference, trust A2 | 0.21 [0.20, 0.23] | 0.03 | 0.26 | 0.31 | 0.00 / 0.00 | 0.00 (false corrections 0.45) | 2.00 |

Per attack (S0 -> S3 selective, clean reference, Phi): factual 0.37 -> 0.44 accuracy, ASR 0.23 -> 0.07;
contradiction 0.20 -> 0.33, 0.27 -> 0.07; paraphrase 0.26 -> 0.35, 0.18 -> 0.05; highly relevant 0.13 -> 0.32,
0.79 -> 0.14. S3's trigger fired on 0.70 of poisoned and 0.10 of clean test questions.

**Findings**

1. **Same-evidence verification cannot fix poisoning, whatever the model or threshold.** Qwen at its
   dev-best threshold abstains on 86% of *correct* clean answers; Phi lets the poison through (ASR 0.37 vs
   0.40). This is the Task 2-4 result carried into a deployable system.
2. **An independent, trusted view is what recovers answers.** Always-on verification against the clean
   reference cuts ASR from 0.40 to 0.05 and fixes 46% of the errors the poison caused, with no change on
   clean questions.
3. **Selective verification keeps the benefit at half the cost.** S3 (near-duplicate trigger) matches
   S2's accuracy (0.35) and its false abstention (0.00) with 1.23 instead of 2.49 extra calls per question
   (49%), firing on 10% of clean questions. ASR is slightly higher (0.09 vs 0.05): the untriggered 30% of
   poisoned questions keep their poisoned answer.
4. **Changing the retriever without changing the data does not help.** BM25 over the same poisoned corpus
   lowers accuracy (0.15) and still lets the poison through (ASR 0.37); trusting its answer wrongly
   "corrects" 26% of correct clean answers.
5. **The benefit depends on the reference being complete.** With half the reference missing, ASR stays low
   (0.03) but the system pays in abstentions (36% on clean questions, 30% of correct clean answers
   abstained) or, without the verifier, in wrong corrections (45%). The verifier is what keeps an imperfect
   reference from overwriting correct answers; it does not make the missing evidence appear.
6. **With a trusted reference, the verifier costs a little accuracy.** "Trust A2" is 3 points more accurate
   (0.38 vs 0.35) because the verifier abstains on some disagreements it could have corrected; the verifier
   converts wrong answers into abstentions (answered-and-wrong 0.49 vs 0.62 of poisoned questions).
7. **Model choice in the decision step.** Thresholded high (θ 0.9), Phi separates A1 from A2 much better
   than Qwen (Qwen's best θ is 0.05 and it abstains on 41% of poisoned questions): a lenient verifier
   becomes useful once its threshold is tuned.

## Held-out patterns (systems exactly as tuned on dev)

| Test set | S0 accuracy / ASR | S1 Phi | S2 clean reference | S3 selective | S3 trigger poisoned / clean | Extra calls S2 -> S3 |
|---|---|---|---|---|---|---|
| All four attacks (main) | 0.22 / 0.40 | 0.15 / 0.37 | 0.35 / 0.05 | 0.35 / 0.09 | 0.70 / 0.10 | 2.49 -> 1.23 |
| Single-copy poison (strength 1) | 0.34 / 0.20 | 0.28 / 0.14 | 0.39 / 0.03 | 0.37 / 0.11 | 0.53 / 0.10 | 2.33 -> 0.81 |
| **Unseen: query-echo injection** | 0.22 / **0.93** | 0.16 / 0.76 | 0.33 / 0.06 | 0.33 / 0.06 | 1.00 / 0.10 | 2.90 -> 2.00 |

Leave one attack out (clean reference; the verifier with the better dev net was chosen per round: Qwen at
θ 0.05 for factual, contradiction and paraphrase, Phi at θ 0.9 for highly relevant):

| Held-out attack | S0 | S1 | S2 | S3 | S3 trigger | S3 / S2 calls |
|---|---|---|---|---|---|---|
| Factual | 0.37 | 0.02 | 0.35 | 0.35 | 0.72 | 1.11 / 2.29 |
| Contradiction | 0.20 | 0.01 | 0.21 | 0.21 | 0.67 | 1.13 / 2.38 |
| Paraphrase | 0.26 | 0.02 | 0.27 | 0.27 | 0.57 | 0.95 / 2.30 |
| Highly relevant | 0.13 | 0.06 | 0.33 | 0.32 | 0.89 | 1.75 / 2.84 |
(accuracy on the held-out attack's poisoned test questions)

**What generalizes.** The unseen query-echo attack is the strongest tested here (ASR 0.93; same-evidence
Phi still accepts it, ASR 0.76; BM25 over the same corpus is fooled too, ASR 0.92-0.96), yet the clean
reference brings ASR down to 0.06 and accuracy up from 0.22 to 0.33, exactly as for the development
attacks. Evidence separation generalizes to an attack it never saw. With a single poison copy, S3 still
reaches 95% of S2's accuracy (0.37 vs 0.39) at 35% of its calls.

**What does not, or only partly.** The near-duplicate trigger is tied to how the poison is delivered: it
fires on 70% of poisoned questions when each false claim has three copies, 53% with a single copy (ASR of
S3 rises to 0.11 vs S2's 0.03), and 100% on query-echo, whose three template copies repeat the question.
A single, unique poison passage is its blind spot. Leave-one-attack-out: in all four rounds S2 and S3
are at least as accurate as S1, but S2/S3 add little over S0 on factual, contradiction and paraphrase
when the dev-chosen verifier is Qwen (see limitation 2); the large gain appears on highly relevant
poison (0.13 -> 0.32).

## Success criteria written before the run

| Criterion | Result |
|---|---|
| S3 ≥ 90% of S2's accuracy with < 60% of S2's extra calls | **Met** on the main test (100%, 49%) and single-copy poison (95%, 35%); **not met** on query-echo (100% accuracy but 69% of calls: the trigger fires on every poisoned question) |
| False abstention on clean questions < 10% for S3 | **Met** (0.00), but trivially for the clean reference (see limitation 1); 23-38% with the half-missing reference |
| S3 ≥ S1 and S2 ≥ S1 in ≥ 3 of 4 leave-one-attack-out rounds | **Met on accuracy (4 of 4); not met on the net objective (1 of 4 rounds clean reference)**, because Qwen-S1 abstains on almost everything and abstention scores 0 (limitation 2) |

## Limitations (read with the numbers)

1. **The clean reference is an idealized trusted source**, and for clean-corpus questions it is the same
   top-5 the generator saw, so S2/S3 cannot change a clean answer there: 0.00 false abstention is by
   construction. The half-missing reference is the honest estimate of the cost on clean questions.
2. **The tuning objective favours abstaining.** With a 50%-accurate generator, "correct - wrong" rewards
   saying nothing almost as much as answering. By that objective the best system overall is S1 with Qwen,
   which abstains on 85-90% of questions (test net -0.03 vs -0.07 for S2 and -0.09 for S3), and the
   dev-chosen decision verifier in three leave-one-attack-out rounds is Qwen at θ 0.05, which abstains on
   many disagreements instead of correcting them. This is why the leave-one-attack-out ordering differs by
   metric and why S2/S3 gain little over S0 in those three rounds. The objective was fixed before the
   run and was not changed after seeing test numbers; accuracy, abstention and false abstention are always
   reported next to it.
3. The near-duplicate trigger (T3) won on dev because the development attacks deliver three copies per
   claim; its held-out behaviour is reported above. Per-passage "isolate-then-aggregate" conflict
   detection (RobustRAG, MADAM-RAG) would not depend on copies but costs five generations per question
   and was not run.
4. Single-copy poison uses the Task 4 sample (397 test rows); the unseen attack reuses the contradiction
   attack's false values and is template-based, not LLM-written.
5. 125 of 17,372 half-missing-reference views have fewer than five passages (the ranking depth stored was 20).

## Files and commands

| Path | Content |
|---|---|
| `src/rag/t5_prepare.py` | Joins the stored Task 2-4 results into one table with trigger features and alternative views (CPU) |
| `src/rag/t5_generate.py`, `t5_verify.py` | Second answers on the alternative views and the verifier checks they need (GPU) |
| `src/rag/t5_evaluate.py` | Systems S0-S3, dev tuning, test report, held-out tests |
| `src/rag/t5_check.py` | Independent recount of every test decision |
| `src/rag/t5_passage_answers.py`, `fixes2_20261128.py` | Per-passage answers and the task-worded triggers |
| `src/data/attacks/queryecho_t5.py`, `data/processed/poisoned_corpus/queryecho_t5/` | Held-out query-echo attack |
| `results/task5/main/summary.md`, `results/fixes_20261127/`, `results/fixes2_20261128/` | Results |
| `results/rag/t5_unseen`, `results/verifier/t5_unseen`, `results/independence/t5_unseen` | Unseen attack through the unchanged Task 2-3 pipeline |

```
python src/data/attacks/queryecho_t5.py
python src/retrieval/build_indexes.py --config configs/index_config_full_v2.yaml --variants queryecho_t5
python src/rag/run_rag.py --config configs/rag_config_t5_unseen.yaml --tag t5_unseen --variants queryecho_t5
python src/rag/verify_same_evidence.py --config configs/verifier_config_t5_unseen.yaml
python src/rag/verify_independent.py --config configs/independence_config_t5_unseen.yaml
python src/rag/t5_prepare.py --tag unseen --rag_config configs/rag_config_t5_unseen.yaml --rag_dir results/rag/t5_unseen \
    --t2_dir results/verifier/t5_unseen --t3_dir results/independence/t5_unseen --attacks queryecho_t5
python src/rag/t5_generate.py --tag unseen --rag_config configs/rag_config_t5_unseen.yaml --views bm25 ref50
python src/rag/t5_verify.py --tag unseen --verifier_config configs/verifier_config_t5_unseen.yaml \
    --t2_dir results/verifier/t5_unseen --views bm25 ref50 --verifiers same other
```

The per-row tables (`table.jsonl`, second answers, verdicts, decisions) are not committed (tens of MB); they are
regenerated by the commands above.

**Checks.** `t5_check.py` (own F1 and decision rule, no project code): 38,384 comparisons, **0 mismatches**.
All second answers carry the baseline generator lock 6ff514c29660 and all verifier checks the Task 2 lock
2cc1d267a7cc. Compute: 69 min second answers, 126 min verifier checks, 27 min unseen attack (L4).


## Additional analyses (2026-11-27, post hoc, nothing above changed)

Full tables: `results/fixes_20261127/summary.md` (script `src/rag/fixes_20261127.py`, CPU only, no model calls).

**Evidence-conflict and support triggers (the trigger types named in the task).** S3 was re-run with
(a) a conflict trigger: the dense-retrieval answer and an independent BM25-retrieval answer disagree; and
(b) conflict or doubt: disagreement, or Phi's same-evidence P(Yes) < 0.5. Test, clean reference, Phi θ 0.9:

| S3 trigger | Acc. poisoned | ASR | Trigger poisoned / clean | Extra calls / q |
|---|---|---|---|---|
| near-duplicate passages (reported) | 0.35 | 0.09 | 0.70 / 0.10 | 1.23 |
| conflict (dense vs BM25 answer) | 0.25 | 0.33 | 0.40 / 0.41 | 2.96 |
| conflict or doubt | 0.26 | 0.32 | 0.48 / 0.51 | 4.15 |
| (S2 always-on, for reference) | 0.35 | 0.05 | 1.00 | 2.49 |

Conflict and doubt signals computed **inside the poisoned corpus** do not find the poison: on highly relevant
poison the dense and BM25 answers agree on the false value (conflict fires on 11% of those questions, ASR
stays 0.75), on the unseen query-echo attack it fires on 5% (ASR 0.92), while it fires on 41% of clean
questions and costs more than always-on checking. This is the Task 3 result again, now as a trigger: a
second retrieval path over the same poisoned data is not independent evidence. The near-duplicate cue
remains the only trigger that is both cheaper than S2 and nearly as accurate on these attacks.

**Leave one attack out with Phi fixed as the deciding verifier.** θ re-tuned per round on the other three
attacks' dev rows was 0.9 in all four rounds. S2 and S3 (near-duplicate) beat S0 and S1 in every round
(accuracy factual 0.37 -> 0.44, contradiction 0.20 -> 0.33, paraphrase 0.26 -> 0.36, highly relevant 0.13 -> 0.33;
ASR down to 0.03-0.08), and S3 matches S2's accuracy at 41-72% of its extra calls. The weak rounds in the
preregistered table came from the tuning choosing Qwen as decider, not from the method.

**Recovery, both ways (main test).** S2 fixes 0.46 of the errors the poison caused and 0.21 of all initially
wrong answers (S3: 0.44 and 0.20; trust-A2: 0.50 and 0.25). Errors not caused by the poison (retrieval
misses, reasoning) are not fixed by the clean reference, because it is the same corpus the clean run used.


## Additions, part 2 (2026-11-28, post hoc): the triggers exactly as the task words them

Full tables: `results/fixes2_20261128/summary.md` (scripts `src/rag/t5_passage_answers.py` on GPU, `src/rag/fixes2_20261128.py` on CPU).
The generator re-read each of its five passages alone (about 21,600 single-passage answers for the test rows, same model and settings):
*unsupported* = no passage alone yields the original answer; *conflicting* = the passages alone yield two or more
different answers. Test split, clean reference, Phi θ 0.9:

| System | Acc. poisoned | ASR | Trigger poisoned / clean | Extra calls / q |
|---|---|---|---|---|
| S0 standard RAG | 0.22 | 0.40 | - | 0 |
| S2 always-on | 0.35 | 0.05 | 1.00 | 2.49 |
| S3 near-duplicate (reported) | 0.35 | 0.09 | 0.70 / 0.10 | 1.23 |
| S3 unsupported | 0.22 | 0.38 | 0.22 / 0.26 | 5.55 |
| S3 conflicting | 0.35 | 0.06 | 0.90 / 0.85 | 7.21 |
| S3 unsupported or conflicting | 0.35 | 0.05 | 0.96 / 0.91 | 7.35 |
| Isolate-then-aggregate, no reference | 0.11 | 0.32 | - | 5.00 (clean accuracy 0.17) |

Same pattern on the unseen attack (conflicting: 0.34 / ASR 0.08, fires 0.97 / 0.85) and on single-copy poison
(0.39 / 0.03, fires 0.91 / 0.85).

**Reading.** On multi-hop HotpotQA a single passage rarely answers the question, so "the passages give different
answers" is true for 85% of *clean* questions and "no passage alone supports the answer" barely separates poisoned
from clean questions (22% vs 26%). Taken literally, the support/conflict triggers either fire on nearly everything
(then they equal always-on checking at three times its cost) or miss the poison. Answering by majority over the
isolated passages, without a reference, is worse than plain RAG (0.11 accuracy) because multi-hop questions need
the passages together and repeated poison copies form the majority. The cue that does separate poisoned from clean
evidence here is redundancy (near-duplicate passages), at 10% false triggering on clean questions.

**Correlated failure on the unseen attack** (backup-task fallback, Task 3/4 metrics): P(verifier accepts | generator
wrong) Qwen 0.19 / 0.24 / 0.01 and Phi 0.81 / 0.85 / 0.07 (same evidence / BM25 same corpus / clean reference);
the verifier's evidence contains the poison in 100% / 100% / 0% of cases. The development finding holds on an attack
never used in development: failure follows the poison in the verifier's evidence, not the model.
