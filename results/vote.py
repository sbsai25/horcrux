import json,csv,os,sys,itertools
sys.path.insert(0,'.')
from evaluate import score, normalize_answer as N
E='results/'
L=[json.loads(l) for l in open('data/eval.jsonl')]; ty={r['id']:r['answer_type'] for r in L}
names=[n for n in (sys.argv[1:] or ['untrained','mac_0.25','mixed_100']) if os.path.exists(E+n+'/predictions.csv')]
P={n:{r['id']:r['answer'] for r in csv.DictReader(open(E+n+'/predictions.csv'))} for n in names}
G={n:{g['id']:g for g in map(json.loads,open(E+n+'/generations.jsonl'))} for n in names}
S=[r for r in L if all(r['id'] in P[n] for n in names)]
def show(n,p): o,s,_=score(p,S); print(f'{n:44s} {o:.3f}',{k:round(v,3) for k,v in s.items()})
print('puzzles',len(S)); [show(n,P[n]) for n in names]
def vote(ns,w=None):
    out={}
    for r in S:
        i=r['id']; t={}
        for k,n in enumerate(ns):
            a=N(P[n][i],ty[i])
            if a: t.setdefault(a,[0,-k,P[n][i]])[0]+=(w or [1]*len(ns))[k]
        out[i]=max(t.values(),key=lambda v:(v[0],v[1]))[2] if t else ''
    return out
for k in (2,3,4,5):
    for ns in itertools.combinations(names,k): show('vote '+'+'.join(ns),vote(ns))
b,m=names[0],'mixed_100'
q={n:{r['id']:N(P[n][r['id']],ty[r['id']])!='' and N(P[n][r['id']],ty[r['id']])==N(r['answer'],ty[r['id']]) for r in S} for n in names}
for f in sorted({r['split'] for r in S}):
    ids=[r['id'] for r in S if r['split']==f]
    print(f,'both',sum(q[b][i] and q[m][i] for i in ids),'only untrained',sum(q[b][i] and not q[m][i] for i in ids),'only ours',sum(q[m][i] and not q[b][i] for i in ids),'neither',sum(not q[m][i] and not q[b][i] for i in ids))
