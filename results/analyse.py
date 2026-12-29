import json,sys,collections,re
sys.path.insert(0,'.')
from evaluate import normalize_answer as N, extract_answer as X
D=sys.argv[1]
L={r['id']:r for r in map(json.loads,open('data/eval.jsonl'))}
G=[json.loads(l) for l in open(D+'/generations.jsonl')]
c=collections.defaultdict(collections.Counter); wrong=collections.defaultdict(list)
for g in G:
    r=L[g['id']]; a=X(g['text']); t=r['answer_type']; ok=N(a,t)!='' and N(a,t)==N(r['answer'],t)
    lines=[l.strip() for l in g['text'].splitlines() if len(l.strip())>=20]
    loop=lines and max(collections.Counter(lines).values())>=4
    k='correct' if ok else 'hit 1024 cap' if g['n_tokens']>=1024 else 'loop' if loop else 'no ANSWER line' if not a else 'bad format' if not N(a,t) else 'wrong answer'
    c[r['split']][k]+=1; c['all'][k]+=1
    if not ok: wrong[r['family']].append((k,g['n_tokens'],r['question'],r['answer'],a,g['text']))
for s,v in c.items(): print(s,dict(v))
for f,n in (('h_coding',1),('coding',1),('x_lamps',1),('x_analogy',2),('x_team',1),('seating',1),('h_direction',1),('x_calories',1)):
    for k,t,q,a,p,x in wrong[f][:n]: print(f'\n## {f} [{k}, {t} tok] gold={a} pred={p}\nQ: {q[:600]}\nM: {x[:900]}')
