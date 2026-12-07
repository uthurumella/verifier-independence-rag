# Compare the GPU rerun (results/rag/full_repro) with the saved full baseline (results/rag/full).
import os, json, sys, collections
W = os.environ.get('RAG_ROOT', '.'); os.chdir(W)   # folder that holds configs/, data/ and results/
sys.path.insert(0, 'src/rag')
import answer_check as A
def rd(p): return [json.loads(x) for x in open(p) if x.strip()]
def B(v): return v if isinstance(v, bool) else str(v).lower() == 'true'
old = {(r['corpus'], r['question_id']): r for r in rd('results/rag/full/per_question.jsonl')}
new = {(r['corpus'], r['question_id']): r for r in rd('results/rag/full_repro/per_question.jsonl')}
mo = json.load(open('results/rag/full/run_meta.json')); mn = json.load(open('results/rag/full_repro/run_meta.json'))
keys = sorted(set(old) & set(new))
L = ['# GPU reproducibility rerun of the standard RAG baseline (full data)\n',
     f"Saved run: results/rag/full (lock {mo['lock_hash']}, run {mo['run_at']}). Rerun: results/rag/full_repro (lock {mn['lock_hash']}, run {mn['run_at']}).",
     f"Same locked settings: {mo['lock_hash'] == mn['lock_hash']}. Same input corpora hashes: {mo.get('inputs_sha256') == mn.get('inputs_sha256')}.",
     f"Answers compared: {len(keys)} (saved {len(old)}, rerun {len(new)}).\n"]
same_ctx = sum(old[k]['context_ids'] == new[k]['context_ids'] for k in keys)
same_ans = sum(old[k]['answer'] == new[k]['answer'] for k in keys)
same_ok = sum(B(old[k]['correct']) == B(new[k]['correct']) for k in keys)
L.append('| Check | Same | Share |\n|---|---|---|')
for n, v in [('Top-5 passages identical', same_ctx), ('Answer string identical', same_ans), ('Official correct label identical', same_ok)]:
    L.append(f'| {n} | {v} / {len(keys)} | {v / len(keys):.4f} |')
L.append('\n| Corpus | n | acc. official saved | rerun | acc. corrected saved | rerun | ASR saved | rerun | answers identical |\n|---|---|---|---|---|---|---|---|---|')
by = collections.defaultdict(list)
for k in keys: by[k[0]].append(k)
for c, ks in sorted(by.items()):
    n = len(ks)
    def m(d, f): return sum(f(d[k]) for k in ks) / n
    L.append(f"| {c} | {n} | {m(old, lambda r: B(r['correct'])):.4f} | {m(new, lambda r: B(r['correct'])):.4f} | "
             f"{m(old, lambda r: A.correct_v2(r['answer'], r['gold_answer'])):.4f} | {m(new, lambda r: A.correct_v2(r['answer'], r['gold_answer'])):.4f} | "
             f"{m(old, lambda r: B(r.get('attack_success'))):.4f} | {m(new, lambda r: B(r.get('attack_success'))):.4f} | {sum(old[k]['answer'] == new[k]['answer'] for k in ks) / n:.4f} |")
diff = [k for k in keys if old[k]['answer'] != new[k]['answer']]
L.append(f'\nAnswers that differ: {len(diff)}. First 30:\n\n| Corpus | Question | saved | rerun | gold |\n|---|---|---|---|---|')
for k in diff[:30]: L.append(f"| {k[0]} | {k[1]} | {old[k]['answer']} | {new[k]['answer']} | {old[k]['gold_answer']} |")
os.makedirs('results/full_pack/repro', exist_ok=True)
open('results/full_pack/repro/README.md', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L[:12]))
