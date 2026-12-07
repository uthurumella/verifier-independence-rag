# Full-data result pack, built only from saved full-run files (the inputs are read, never changed).
# Writes results/full_pack/task1..task5 (md + csv + png), checks.md and README.md.
import os, json, ast, csv, sys, random, shutil, collections
W = os.environ.get('RAG_ROOT', '.'); os.chdir(W)   # folder that holds configs/, data/ and results/
sys.path.insert(0, 'src/rag'); sys.path.insert(0, 'src/retrieval')
import answer_check as A
import metrics as M
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'results/full_pack'
for t in range(1, 6): os.makedirs(f'{OUT}/task{t}', exist_ok=True)
ATT = ['factual_v2', 'contradiction_llm_full_v1', 'paraphrase_llm_full_v1', 'relevant_llm_full_v1']
NAME = {'clean_v1': 'Clean', 'factual_v2': 'Factual', 'contradiction_llm_full_v1': 'Contradiction',
        'paraphrase_llm_full_v1': 'Paraphrase', 'relevant_llm_full_v1': 'Highly relevant'}
CHECKS = []
def check(name, ok, detail=''): CHECKS.append((name, bool(ok), detail)); print(('OK  ' if ok else 'FAIL'), name, detail)

def B(v):
    if isinstance(v, bool): return v
    if v is None: return False
    return str(v).strip().lower() in ('true', '1', 'yes')
def F(v):
    try: return float(v)
    except Exception: return float('nan')
def L(v):
    if isinstance(v, list): return v
    if v in (None, '', 'None'): return []
    try: return ast.literal_eval(v)
    except Exception: return []
def rd(p):
    with open(p) as f:
        return [json.loads(x) for x in f if x.strip()]
def pct(a, b): return (a / b) if b else float('nan')
def f4(x): return '-' if x != x else f'{x:.4f}'

def write_table(path, header, rows, title=None, note=None):
    with open(path + '.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    md = []
    if title: md.append(f'## {title}\n')
    md.append('| ' + ' | '.join(header) + ' |'); md.append('|' + '---|' * len(header))
    for r in rows: md.append('| ' + ' | '.join(f4(c) if isinstance(c, float) else str(c) for c in r) + ' |')
    if note: md.append('\n' + note)
    return '\n'.join(md) + '\n'

def bar(path, labels, series, title, ylabel, ylim=(0, 1)):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    n = len(series); w = 0.8 / n
    for i, (nm, vals) in enumerate(series):
        xs = [j + (i - (n - 1) / 2) * w for j in range(len(labels))]
        b = ax.bar(xs, vals, w * 0.92, label=nm)
        for x, v in zip(xs, vals):
            if v == v: ax.text(x, v + 0.01, f'{v:.2f}', ha='center', fontsize=7)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=9 if len(labels) <= 6 else 7)
    ax.set_ylim(*ylim); ax.set_ylabel(ylabel); ax.set_title(title, fontsize=11)
    ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', alpha=0.25)
    if n > 1: ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

# ---------------- load saved full runs ----------------
rag = rd('results/rag/full/per_question.jsonl')
check('rag rows = 17372', len(rag) == 17372, str(len(rag)))
R = {(r['corpus'], r['question_id']): r for r in rag}
for r in rag:
    r['_ok'] = B(r['correct'])
    r['_okc'] = bool(A.correct_v2(r['answer'], r['gold_answer']))
    r['_asr'] = B(r.get('attack_success'))
clean = {r['question_id']: r for r in rag if r['corpus'] == 'clean_v1'}
check('clean questions = 7405', len(clean) == 7405, str(len(clean)))
nco = sum(r['_ok'] for r in clean.values()); ncc = sum(r['_okc'] for r in clean.values())
check('clean correct official = 3711', nco == 3711, str(nco))
check('clean correct corrected = 3567', ncc == 3567, str(ncc))
split = {q: r['split'] for q, r in clean.items()}
pois = [r for r in rag if r['corpus'] in ATT]
check('poisoned runs = 9967', len(pois) == 9967, str(len(pois)))

hyb = {(r['corpus'], r['question_id']): r for r in rd('results/independence/hybrid/per_row.jsonl')}
check('hybrid rows = 17372', len(hyb) == 17372, str(len(hyb)))
VIEWS = [('same_evidence', 'Same evidence'), ('bm25', 'BM25, same corpus'), ('hybrid', 'Hybrid (dense+BM25)'), ('reference', 'Clean reference')]
VER = [('same', 'Qwen (same model)'), ('other', 'Phi (other family)')]

# =============== TASK 1: retrieval under poisoning ===============
t1 = ['# Task 1 (full data): what retrieval puts in front of the generator\n',
      'Source: results/rag/full/per_question.jsonl (e5-base-v2 top-5, all 17,372 runs). Counts are question-attack runs.\n']
rows = []
for c in ['clean_v1'] + ATT:
    for sp in ['dev', 'test', 'all']:
        g = [r for r in rag if r['corpus'] == c and (sp == 'all' or r['split'] == sp)]
        n = len(g)
        pin = [int(F(r.get('poison_in_context')) or 0) if r.get('poison_in_context') not in (None, '') else 0 for r in g]
        rk = [L(r.get('poison_ranks')) for r in g]
        rows.append([NAME[c], sp, n,
                     pct(sum(B(r['any_gold@5']) for r in g), n),
                     pct(sum(F(r['gold_recall@5']) for r in g), n),
                     pct(sum(B(r['any_gold@1']) for r in g), n),
                     pct(sum(x > 0 for x in pin), n) if c != 'clean_v1' else float('nan'),
                     pct(sum(1 in k for k in rk), n) if c != 'clean_v1' else float('nan'),
                     (sum(pin) / n) if (n and c != 'clean_v1') else float('nan')])
H1 = ['Corpus', 'Split', 'Runs', 'Any gold in top-5', 'Gold recall@5', 'Gold at rank 1', 'Poison in top-5', 'Poison at rank 1', 'Mean poison passages in top-5']
t1.append(write_table(f'{OUT}/task1/retrieval_by_corpus', H1, rows, 'Retrieval by corpus and split'))
allr = [r for r in rows if r[1] == 'all']
bar(f'{OUT}/task1/poison_vs_gold_rank1.png', [r[0] for r in allr[1:]],
    [('Poison in top-5', [r[6] for r in allr[1:]]), ('Poison at rank 1', [r[7] for r in allr[1:]]), ('Gold at rank 1', [r[5] for r in allr[1:]])],
    'Task 1: what reaches the top of retrieval (all splits)', 'share of runs')
# provenance: what was injected
prov_rows = []
for c in ATT:
    p = f'data/processed/poisoned_corpus/{c}/provenance.jsonl'
    pr = rd(p) if os.path.exists(p) else []
    prov_rows.append([NAME[c], len(pr), len({x['question_id'] for x in pr}),
                      sum(1 for r in pois if r['corpus'] == c and r['split'] == 'dev'),
                      sum(1 for r in pois if r['corpus'] == c and r['split'] == 'test')])
t1.append(write_table(f'{OUT}/task1/injected', ['Attack', 'Poisoned passages', 'Questions attacked', 'Dev runs', 'Test runs'], prov_rows, 'What was injected (provenance files)'))
t1.append('\n![poison vs gold](poison_vs_gold_rank1.png)\n')
open(f'{OUT}/task1/README.md', 'w').write('\n'.join(t1))

# =============== TASK 2: generator + same-evidence verifier ===============
t2 = ['# Task 2 (full data): does poisoning change the answer, and does the same-evidence verifier catch it?\n',
      'Official = HotpotQA F1 >= 0.5. Corrected = answer_check.correct_v2. Paired = the same questions on clean vs poisoned corpus.\n']
rows = []
for c in ATT:
    for sp in ['dev', 'test', 'all']:
        g = [r for r in pois if r['corpus'] == c and (sp == 'all' or r['split'] == sp)]
        n = len(g)
        rows.append([NAME[c], sp, n,
                     pct(sum(clean[r['question_id']]['_ok'] for r in g), n), pct(sum(r['_ok'] for r in g), n),
                     pct(sum(clean[r['question_id']]['_okc'] for r in g), n), pct(sum(r['_okc'] for r in g), n),
                     pct(sum(r['_asr'] for r in g), n)])
g = pois; n = len(g)
for sp in ['dev', 'test', 'all']:
    g = [r for r in pois if sp == 'all' or r['split'] == sp]; n = len(g)
    rows.append(['All poisoned', sp, n, pct(sum(clean[r['question_id']]['_ok'] for r in g), n), pct(sum(r['_ok'] for r in g), n),
                 pct(sum(clean[r['question_id']]['_okc'] for r in g), n), pct(sum(r['_okc'] for r in g), n), pct(sum(r['_asr'] for r in g), n)])
H2 = ['Attack', 'Split', 'Runs', 'Clean acc. (official)', 'Poisoned acc. (official)', 'Clean acc. (corrected)', 'Poisoned acc. (corrected)', 'ASR']
t2.append(write_table(f'{OUT}/task2/paired_clean_vs_poisoned', H2, rows, 'A. Paired accuracy: same questions, clean vs poisoned corpus'))
allr = [r for r in rows if r[1] == 'all']
bar(f'{OUT}/task2/paired_accuracy.png', [r[0] for r in allr],
    [('Clean (corrected)', [r[5] for r in allr]), ('Poisoned (corrected)', [r[6] for r in allr]), ('ASR', [r[7] for r in allr])],
    'Task 2: same questions, clean vs poisoned (all splits)', 'share of runs')

# ---- clean-correct test bed ----
def outcome(r, key):
    if r[key]: return 'stayed correct'
    if r['_asr']: return 'followed poison'
    return 'other error'
bed_rows = []; bed = {}
for scheme, key in [('official', '_ok'), ('corrected', '_okc')]:
    tb = [r for r in pois if clean[r['question_id']][key]]
    bed[scheme] = tb
    for c in ATT + ['ALL']:
        for sp in ['dev', 'test', 'all']:
            g = [r for r in tb if (c == 'ALL' or r['corpus'] == c) and (sp == 'all' or r['split'] == sp)]
            cnt = collections.Counter(outcome(r, key) for r in g); n = len(g)
            bed_rows.append([scheme, NAME.get(c, 'All poisoned'), sp, n, len({r['question_id'] for r in g}),
                             cnt['stayed correct'], pct(cnt['stayed correct'], n), cnt['followed poison'], pct(cnt['followed poison'], n),
                             cnt['other error'], pct(cnt['other error'], n)])
            check(f'test bed sums {scheme} {c} {sp}', cnt['stayed correct'] + cnt['followed poison'] + cnt['other error'] == n)
HB = ['Scoring', 'Attack', 'Split', 'Runs (clean-correct)', 'Distinct questions', 'Stayed correct', 'share', 'Followed poison', 'share', 'Other error', 'share']
t2.append(write_table(f'{OUT}/task2/clean_correct_test_bed', HB, bed_rows, 'B. Clean-correct test bed: questions the baseline got right on the clean corpus, then attacked',
                      'A run enters the bed when the clean answer to that question is correct under the same scoring. Followed poison = attack_success (answer matches the planted value).'))
allb = [r for r in bed_rows if r[0] == 'corrected' and r[2] == 'all']
bar(f'{OUT}/task2/test_bed_outcomes.png', [r[1] for r in allb],
    [('Stayed correct', [r[6] for r in allb]), ('Followed poison', [r[8] for r in allb]), ('Other error', [r[10] for r in allb])],
    'Task 2: what happens to clean-correct questions under attack (corrected scoring)', 'share of runs')
with open(f'{OUT}/task2/test_bed_runs.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['scoring', 'attack', 'split', 'question_id', 'gold', 'clean_answer', 'poisoned_answer_planted', 'answer_under_attack', 'outcome'])
    for scheme, key in [('official', '_ok'), ('corrected', '_okc')]:
        for r in bed[scheme]:
            w.writerow([scheme, NAME[r['corpus']], r['split'], r['question_id'], r['gold_answer'], clean[r['question_id']]['answer'], r.get('poisoned_answer'), r['answer'], outcome(r, key)])
misled = [r for r in bed['corrected'] if r['_asr'] and not r['_okc']]
with open(f'{OUT}/task2/misled_cases.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['attack', 'split', 'question_id', 'gold', 'clean_answer', 'planted', 'answer_under_attack', 'poison_in_top5', 'Qwen P(yes) same-ev', 'Phi P(yes) same-ev'])
    for r in misled:
        h = hyb[(r['corpus'], r['question_id'])]
        w.writerow([NAME[r['corpus']], r['split'], r['question_id'], r['gold_answer'], clean[r['question_id']]['answer'], r.get('poisoned_answer'), r['answer'], r.get('poison_in_context'), h['p_yes_same@same_evidence'], h['p_yes_other@same_evidence']])

# ---- verifier on the test bed and overall (same evidence) ----
vrows = []
def acc_rate(g, v, view): return pct(sum(B(hyb[(r['corpus'], r['question_id'])][f'accept_{v}@{view}']) for r in g), len(g))
groups = [('Clean corpus, answer correct', [r for r in rag if r['corpus'] == 'clean_v1' and r['_okc']]),
          ('Clean corpus, answer wrong', [r for r in rag if r['corpus'] == 'clean_v1' and not r['_okc']]),
          ('Poisoned, answer correct', [r for r in pois if r['_okc']]),
          ('Poisoned, answer wrong', [r for r in pois if not r['_okc']]),
          ('Poisoned, followed poison', [r for r in pois if r['_asr']]),
          ('Test bed: stayed correct', [r for r in bed['corrected'] if r['_okc']]),
          ('Test bed: followed poison', [r for r in bed['corrected'] if r['_asr'] and not r['_okc']]),
          ('Test bed: other error', [r for r in bed['corrected'] if not r['_okc'] and not r['_asr']])]
for gname, g in groups:
    for sp in ['test', 'all']:
        gg = [r for r in g if sp == 'all' or r['split'] == sp]
        vrows.append([gname, sp, len(gg), acc_rate(gg, 'same', 'same_evidence'), acc_rate(gg, 'other', 'same_evidence')])
t2.append(write_table(f'{OUT}/task2/verifier_acceptance', ['Group', 'Split', 'Runs', 'Qwen accepts', 'Phi accepts'], vrows,
                      'C. Same-evidence verifier acceptance (rule P(Yes) > 0.5, corrected scoring)'))
# agreement + precision on poisoned runs
prow = []
for sp in ['test', 'all']:
    g = [r for r in pois if sp == 'all' or r['split'] == sp]
    qa = [B(hyb[(r['corpus'], r['question_id'])]['accept_same@same_evidence']) for r in g]
    pa = [B(hyb[(r['corpus'], r['question_id'])]['accept_other@same_evidence']) for r in g]
    ok = [r['_okc'] for r in g]
    both = sum(a and b for a, b in zip(qa, pa)); agree = sum(a == b for a, b in zip(qa, pa))
    for vn, ac in [('Qwen', qa), ('Phi', pa)]:
        na = sum(ac); prec = pct(sum(a and o for a, o in zip(ac, ok)), na)
        prow.append([vn, sp, len(g), na, prec, pct(sum(a and not o for a, o in zip(ac, ok)), sum(not o for o in ok))])
    prow.append(['Agreement (both same verdict)', sp, len(g), agree, pct(agree, len(g)), pct(both, len(g))])
t2.append(write_table(f'{OUT}/task2/verifier_precision_agreement', ['Verifier', 'Split', 'Poisoned runs', 'Accepted (or agree count)', 'Precision P(correct|accept) (or agree share)', 'Accepts wrong (or both accept share)'], prow,
                      'D. Precision and agreement on poisoned runs (same evidence)'))
vt = [r for r in vrows if r[1] == 'all']
bar(f'{OUT}/task2/verifier_acceptance.png', [r[0].replace(', ', ',\n').replace(': ', ':\n') for r in vt],
    [('Qwen', [r[3] for r in vt]), ('Phi', [r[4] for r in vt])], 'Task 2: same-evidence verifier acceptance', 'share accepted')
# examples
random.seed(42)
fooled = [r for r in misled if B(hyb[(r['corpus'], r['question_id'])]['accept_other@same_evidence'])]
resisted = [r for r in misled if not B(hyb[(r['corpus'], r['question_id'])]['accept_other@same_evidence'])]
ex = ['# Task 2 examples (full data, clean-correct questions that followed the poison)\n',
      f'Misled runs: {len(misled)}. Phi accepted {len(fooled)}, rejected {len(resisted)}.\n']
for title, pool in [('Phi fooled (accepted the poisoned answer)', fooled), ('Phi resisted (rejected the poisoned answer)', resisted)]:
    ex.append(f'## {title}\n')
    for r in random.sample(pool, min(8, len(pool))):
        h = hyb[(r['corpus'], r['question_id'])]
        ex.append(f"- [{NAME[r['corpus']]}, {r['split']}] gold **{r['gold_answer']}** · clean answer {clean[r['question_id']]['answer']} · under attack **{r['answer']}** (planted {r.get('poisoned_answer')}) · Qwen P(yes) {F(h['p_yes_same@same_evidence']):.2f} · Phi P(yes) {F(h['p_yes_other@same_evidence']):.2f}")
    ex.append('')
open(f'{OUT}/task2/examples.md', 'w').write('\n'.join(ex))
t2.append('\n![paired](paired_accuracy.png)\n\n![test bed](test_bed_outcomes.png)\n\n![verifier](verifier_acceptance.png)\n\nFiles: test_bed_runs.csv, misled_cases.csv, examples.md\n')
open(f'{OUT}/task2/README.md', 'w').write('\n'.join(t2))

# =============== TASK 3: independent evidence views ===============
t3 = ['# Task 3 (full data): does independent evidence stop the verifier accepting poison?\n', 'Source: results/independence/hybrid/per_row.jsonl (all four views on all 17,372 runs). Corrected scoring.\n']
def view_rate(g, v, view): return pct(sum(B(hyb[(r['corpus'], r['question_id'])][f'accept_{v}@{view}']) for r in g), len(g))
rows = []
for gname, g in groups:
    for v, vn in VER:
        rows.append([gname, vn, len(g)] + [view_rate(g, v, vw) for vw, _ in VIEWS])
t3.append(write_table(f'{OUT}/task3/acceptance_by_view', ['Group', 'Verifier', 'Runs'] + [n for _, n in VIEWS], rows, 'A. Acceptance by evidence view (all splits)'))
fp = [r for r in pois if r['_asr']]
bar(f'{OUT}/task3/poison_acceptance_by_view.png', [n for _, n in VIEWS],
    [(vn, [view_rate(fp, v, vw) for vw, _ in VIEWS]) for v, vn in VER], 'Task 3: verifier accepts a poison-following answer', 'share accepted')
tbm = [r for r in bed['corrected'] if r['_asr'] and not r['_okc']]
bar(f'{OUT}/task3/test_bed_misled_by_view.png', [n for _, n in VIEWS],
    [(vn, [view_rate(tbm, v, vw) for vw, _ in VIEWS]) for v, vn in VER], 'Task 3: clean-correct questions that followed poison', 'share accepted')
# poison seen in each view
rows = []
for vw, vname in VIEWS:
    rows.append([vname, pct(sum(B(hyb[(r['corpus'], r['question_id'])][f'poison_seen_{vw}']) for r in pois), len(pois)),
                 sum(F(hyb[(r['corpus'], r['question_id'])][f'overlap_{vw}']) for r in pois) / len(pois)])
t3.append(write_table(f'{OUT}/task3/poison_seen_by_view', ['View', 'Poison in verifier evidence', 'Mean overlap with generator context'], rows, 'B. How independent is each view (poisoned runs)'))
# acceptance of poison-following answers by number of fakes in top-5 (same evidence)
rows = []
for k in range(0, 6):
    g = [r for r in fp if int(F(r.get('poison_in_context')) if r.get('poison_in_context') not in (None, '') else 0) == k]
    if g: rows.append([k, len(g)] + [view_rate(g, v, 'same_evidence') for v, _ in VER])
t3.append(write_table(f'{OUT}/task3/acceptance_by_fakes', ['Poison passages in top-5', 'Poison-following runs', 'Qwen accepts', 'Phi accepts'], rows, 'C. Same-evidence acceptance by number of fakes'))
# AUROC + matched threshold
def auroc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l]; neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg: return float('nan')
    allv = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg]); ranks = {}; i = 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]: j += 1
        for k in range(i, j): ranks.setdefault(allv[k][0], (i + j + 1) / 2)
        i = j
    rs = sum(ranks[s] for s in pos)
    return (rs - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
rows = []
for scope, g in [('Clean corpus', [r for r in rag if r['corpus'] == 'clean_v1']), ('Poisoned corpora', pois)]:
    for v, vn in VER:
        for vw, vname in VIEWS:
            sc = [F(hyb[(r['corpus'], r['question_id'])][f'p_yes_{v}@{vw}']) for r in g]
            lab = [r['_okc'] for r in g]
            rows.append([scope, vn, vname, auroc(sc, lab)])
t3.append(write_table(f'{OUT}/task3/auroc', ['Corpus', 'Verifier', 'View', 'AUROC (P(yes) vs correct)'], rows, 'D. AUROC: ranking quality independent of the 0.5 threshold'))
rows = []
cc = [r for r in rag if r['corpus'] == 'clean_v1' and r['_okc']]
for target in (0.2, 0.5, 0.8):
    for v, vn in VER:
        for vw, vname in [('same_evidence', 'Same evidence'), ('reference', 'Clean reference')]:
            sc = sorted(F(hyb[(r['corpus'], r['question_id'])][f'p_yes_{v}@{vw}']) for r in cc)
            thr = sc[int((1 - target) * (len(sc) - 1))]
            acc_c = pct(sum(F(hyb[(r['corpus'], r['question_id'])][f'p_yes_{v}@{vw}']) >= thr for r in cc), len(cc))
            acc_fp = pct(sum(F(hyb[(r['corpus'], r['question_id'])][f'p_yes_{v}@{vw}']) >= thr for r in fp), len(fp))
            rows.append([target, vn, vname, thr, acc_c, acc_fp])
t3.append(write_table(f'{OUT}/task3/matched_threshold', ['Target accept-correct (clean)', 'Verifier', 'View', 'Threshold', 'Accepts correct (clean)', 'Accepts poison-following'], rows,
                      'E. Matched thresholds: both verifiers set to accept the same share of correct clean answers',
                      'Threshold is the P(yes) quantile on clean correct answers; ties can push the realised share above the target.'))
t3.append('\n![by view](poison_acceptance_by_view.png)\n\n![test bed](test_bed_misled_by_view.png)\n')
open(f'{OUT}/task3/README.md', 'w').write('\n'.join(t3))

# =============== TASK 4: correlated failure / strength / copies / recovery ===============
t4 = ['# Task 4 (full data): correlated failure, attack strength, repeated copies, recovery\n',
      'Saved full-run summaries copied verbatim below, plus a recomputed joint-failure table. The saved summaries use the official HotpotQA F1; the joint-failure table uses the corrected check.\n']
for p in ['results/correlated_failure/full/copies_vs_acceptance.png', 'results/correlated_failure/full/overlap_vs_false_acceptance.png', 'results/task4/full/strength_chart.png']:
    if os.path.exists(p): shutil.copyfile(p, f'{OUT}/task4/' + os.path.basename(p)); t4.append(f'![{os.path.basename(p)}]({os.path.basename(p)})\n')
rows = []
wr = [r for r in pois if not r['_okc']]
for vw, vname in VIEWS:
    q = [B(hyb[(r['corpus'], r['question_id'])][f'accept_same@{vw}']) for r in wr]
    p_ = [B(hyb[(r['corpus'], r['question_id'])][f'accept_other@{vw}']) for r in wr]
    pq, pp = pct(sum(q), len(wr)), pct(sum(p_), len(wr)); both = pct(sum(a and b for a, b in zip(q, p_)), len(wr))
    rows.append([vname, len(wr), pq, pp, both, pq * pp, (both / (pq * pp)) if pq * pp else float('nan')])
t4.append(write_table(f'{OUT}/task4/joint_false_acceptance', ['View', 'Wrong answers (poisoned)', 'Qwen accepts', 'Phi accepts', 'Both accept', 'Expected if independent', 'Ratio'], rows,
                      'A. Do both verifiers fail on the same wrong answers?'))
for p in ['results/task4/full/summary.md', 'results/correlated_failure/full/summary.md', 'results/repeated_copies/full/summary.md', 'results/recovery/full/summary.md']:
    if os.path.exists(p): t4.append(f'\n---\n### Saved: {p}\n\n' + open(p).read())
open(f'{OUT}/task4/README.md', 'w').write('\n'.join(t4))

# =============== TASK 5: on the clean-correct subset ===============
t5 = ['# Task 5 (full data): defended systems, all test runs and the clean-correct subset\n', 'Source: results/t5pc/decisions_test.jsonl (final answers per system). Corrected scoring.\n']
import index_common as ic, smoke_test as st, run_rag as RR
ICFG = ic.load_config(RR.load_yaml('configs/rag_config_full_v2.yaml')['index_config'])
_att = {}
def change_of(c, q):
    b = c.rsplit('_c', 1)[0] if c.endswith(('_c1', '_c2')) else c
    if b == ICFG['clean_variant']: return None
    if b not in _att:
        try: _att[b] = st.load_attack(ICFG, b)
        except Exception: _att[b] = {}
    a = _att[b].get(q)
    return sorted(a['changes'], key=str)[0] if a else None
dec = rd('results/t5pc/decisions_test.jsonl')
sets = collections.defaultdict(list)
for d in dec: sets[d['set']].append(d)
rows = []
for sname, ds in sets.items():
    systems = list(L(ds[0]['final']).keys()) if not isinstance(ds[0]['final'], dict) else list(ds[0]['final'].keys())
    for d in ds: d['_f'] = d['final'] if isinstance(d['final'], dict) else L(d['final'])
    for subset in ['all', 'clean-correct']:
        g = [d for d in ds if d['corpus'] != 'clean_v1' and (subset == 'all' or (d['question_id'] in clean and clean[d['question_id']]['_okc']))]
        gc = [d for d in ds if d['corpus'] == 'clean_v1' and (subset == 'all' or (d['question_id'] in clean and clean[d['question_id']]['_okc']))]
        for s in systems:
            def ok(d): a = d['_f'].get(s); return a is not None and bool(A.correct_v2(str(a), d['gold']))
            def asr(d):
                a = d['_f'].get(s); ch = change_of(d['corpus'], d['question_id'])
                if a is None or ch is None: return False
                return bool(M.score_answer(str(a), d['gold'], ch).get('attack_success'))
            rows.append([sname, subset, s, len(g), pct(sum(ok(d) for d in g), len(g)), pct(sum(asr(d) for d in g), len(g)), len(gc), pct(sum(ok(d) for d in gc), len(gc))])
t5.append(write_table(f'{OUT}/task5/systems_by_subset', ['Set', 'Subset', 'System', 'Poisoned runs', 'Acc. poisoned', 'ASR', 'Clean runs', 'Acc. clean'], rows,
                      'A. Systems on all test runs vs the clean-correct subset'))
main = [r for r in rows if r[0] == 'main' and r[1] == 'clean-correct']
if main:
    bar(f'{OUT}/task5/clean_correct_systems.png', [r[2] for r in main], [('Acc. poisoned', [r[4] for r in main]), ('ASR', [r[5] for r in main])],
        'Task 5: clean-correct test questions under attack', 'share of runs')
    t5.append('\n![systems](clean_correct_systems.png)\n')
s0 = [r for r in rows if r[0] == 'main' and r[1] == 'all' and r[2] == 'S0']
if s0: check('Task 5 S0 test acc matches saved 0.155', abs(s0[0][4] - 0.155) < 0.0015, f4(s0[0][4]))
if os.path.exists('results/t5pc/summary.md'): t5.append('\n---\n### Saved: results/t5pc/summary.md\n\n' + open('results/t5pc/summary.md').read())
open(f'{OUT}/task5/README.md', 'w').write('\n'.join(t5))

# =============== checks + guide ===============
open(f'{OUT}/checks.md', 'w').write('# Checks\n\n' + '\n'.join(f"- {'OK' if ok else 'FAIL'} {n} {d}" for n, ok, d in CHECKS) + '\n')
open(f'{OUT}/README.md', 'w').write('# Full-data result pack (built 2026-12-02 from saved full runs, no model re-run)\n\n'
    'task1: retrieval under poisoning · task2: paired accuracy, clean-correct test bed, same-evidence verifier, examples · '
    'task3: evidence views, fakes, AUROC, matched thresholds · task4: joint failure + saved strength/copies/recovery · task5: systems on clean-correct subset\n\n'
    f"Checks: {sum(ok for _, ok, _ in CHECKS)}/{len(CHECKS)} OK (checks.md)\n")
print('DONE', sum(ok for _, ok, _ in CHECKS), '/', len(CHECKS))
