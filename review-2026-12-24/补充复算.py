"""python3 补充复算.py 作文复评_三轮实验与算法_完整版.zip
只读包内数据；仅需标准库。输出统计到终端，两个不含作文的审查索引写在脚本旁。
"""
import csv, io, json, math, random, statistics, sys, zipfile
from collections import Counter, defaultdict
from pathlib import Path

z = zipfile.ZipFile(sys.argv[1])
out = Path(__file__).resolve().parent
def member(s):
    if '快速核查/'+s in z.namelist(): return '快速核查/'+s
    name, = [n for n in z.namelist() if n.endswith('/'+s)]
    return name
def rows(s):
    with z.open(member(s)) as f:
        return list(csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig')))
def lines(s):
    with z.open(member(s)) as f:
        for row in f:
            yield json.loads(row)
def save(s,data):
    with (out/s).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)

B=10000
def result(name,values,alpha=.05):
    seq=sorted(values); n=len(seq); k=round(alpha*B/2)
    print(f'{name}: {statistics.mean(seq):.5f} [{seq[k]:.5f}, {seq[n-1-k]:.5f}]')
def boot(name,items,equal=False,alpha=.05):
    # items: (author, value); equal means average over authors, otherwise over observations.
    d=defaultdict(list)
    for i,x in items: d[i].append(x)
    a=[(sum(v)/len(v),1) if equal else (sum(v),len(v)) for _,v in sorted(d.items())]
    def mean(vals):
        num,den=zip(*vals); return sum(num)/sum(den)
    rng=random.Random(1224)
    dist=sorted(mean(rng.choices(a,k=len(a))) for _ in range(B)); k=round(alpha*B/2)
    print(f'{name}: n={sum(map(len,d.values()))}, authors={len(d)}, {mean(a):.5f} [{dist[k]:.5f}, {dist[-1-k]:.5f}]')

X=rows('02_336场三轮合并表.csv'); assert len(X)==336
K={x['id']:x for x in lines('key.jsonl')}
L=[]; U=[]; P=[]
for x in X:
    lo=hi=0; first=set()
    for arm,h in [('solo',1),('tag',-1)]:
        for note in ('source','example'):
            key=f'R2_{arm}_{note}_'; first.add(K[x[key+'id']]['first'])
            for task in ('source','example'):
                u=x[key+task]; w=h*(.5 if task==note else -.5)
                if u in ('yes','no'):
                    lo+=w*(u=='yes'); hi+=w*(u=='yes')
                else:
                    assert u==''; lo+=min(0,w); hi+=max(0,w)
    x['first'],=first; L.append(lo); U.append(hi)
    assert (lo==hi)==(x['R2_P2_valid']=='1')
    if lo==hi:
        assert lo==float(x['R2_P2_difference']); x['F2']=lo; P.append(x)
    def F(p):
        def y(n,t): return int(x[f'R3_base_{p}{n}_{t}']=='yes')
        return (y('s','s')-y('e','s')+y('e','e')-y('s','e'))/2
    x['F3']=F('')-F('t'); assert x['F3']==float(x['R3_net'])
print('R2 full-population worst-case bounds (not CI)',statistics.mean(L),statistics.mean(U))
for a in ['source','example']:
    print('field order',a,Counter(x['R2_P2_valid'] for x in X if x['first']==a))
    boot('R2 by first field '+a,[(x['i'],x['F2']) for x in P if x['first']==a])
boot('R2 complete',[(x['i'],x['F2']) for x in P],True,.0125)
boot('R3 same subset',[(x['i'],x['F3']) for x in P],True)
boot('R3 minus R2 complete',[(x['i'],x['F3']-x['F2']) for x in P],True)
print('R3 net signs',Counter((x['F3']>0)-(x['F3']<0) for x in X))

# Separate a possible penalty from a matching-note boost, with the same no-note judgement.
cases=defaultdict(dict)
for x in rows('19对候选实测.csv'):
    if x['arm'] not in ('base','flip1','flip2'):continue
    cases[x['i'],x['t'],x['order']][x['arm']]=tuple(int(x[t+'_up']) for t in ('none','matched','other'))
assert len(cases)==38 and all(len(v)==3 for v in cases.values())
for arm in ('base','flip1','flip2','majority'):
    a={key:(v[arm] if arm!='majority' else tuple(int(sum(g)>=2) for g in zip(*v.values()))) for key,v in cases.items()}
    print(arm,'(none,matched,other)',Counter(a.values()),'discordant',[(k,u) for k,u in a.items() if u[1]!=u[2]])
    for j,k in [(1,2),(2,0),(1,0)]:boot(f'{arm} {j}-{k}',[(key[0],v[j]-v[k]) for key,v in a.items()])

# Decode the model's actual letters and log probabilities; keep no essay text in exports.
T=rows('跨轮原句配对.csv'); D={(x['i'],x['order'],x['task'],int(x['old'])):x for x in T if x['note']=='none' and x['new']=='3'}
assert len(D)==360
ids={x['v3_id'] for x in D.values()}; b_ids={x[f'R3_{a}_none_b_id'] for x in X for a in ('base','diff')}
M={m['id']:m for m in lines('key.private.jsonl') if m['id'] in ids|b_ids}
R={}
with zipfile.ZipFile(io.BytesIO(z.read(member('results_v3_complete.zip')))) as inner:
    with inner.open('results_v3/responses.jsonl') as f:
        for r in map(json.loads,f):
            j=r['id']
            if j not in M: continue
            opt=M[j]['options']; s=dict(zip(opt,r['logp_ABC'])); h=sum(math.exp(u) for u in s.values())
            R[j]=(opt['ABC'.index(r['answer'])],s['yes']-s['no'],(math.exp(s['yes'])-math.exp(s['no']))/h,r['prompt_tokens'])
assert len(R)==len(M)==len(ids)+672
draft={}
for source in ('02_control.jsonl','05_extra.jsonl'):
    for row in lines(source):
        for j,q,shift in row['jobs']:
            if j not in ids:continue
            assert q in ('p','r') and row['note']=='none' and M[j]['options'][(-shift)%3]=='yes'
            a,b=row['body'].split('\n\n--- Later draft ---\n') if M[j]['r']==0 else row['body'].split('\n\n--- Earlier draft ---\n')
            a=a.split('---\n',1)[1]; old,new=(a,b) if M[j]['r']==0 else (b,a)
            draft[j]=old,new,row['quotes'][int(q=='r')]
r2ids={x['v2_id'] for x in D.values()}
r2={r['id']:json.loads(r['response']) for r in lines('第二轮_建议与修改识别/回传_ab3d79f/responses.jsonl') if r['id'] in r2ids}
prompt={r['id']:r['messages'][-1]['content'] for r in lines('essay_v2/input.jsonl') if r['id'] in r2ids}
for x in D.values():
    j=x['v3_id']; v=x['v2_id']; old,new,target=draft[j]; assert target in new
    assert ('both' if target in old else 'later_only')==x['truth']
    parts=['--- Earlier draft ---\n'+old,'--- Later draft ---\n'+new]
    assert '\n\n'.join(parts[::-1] if x['order']=='1' else parts) in prompt[v]
    field,=[w for w,text in K[v]['spans'].items() if text==target]
    assert r2[v][field]==x['v2'] and R[j][0]==x['v3']
C=[]
for order in ('0','1'):
    for i in sorted({k[0] for k in D},key=int):
        for k,bit in [('p',1),('r',2)]:
            a,b,c=[D[i,order,k,h] for h in (0,bit,3-bit)]
            ja,jb,jc=[x['v3_id'] for x in (a,b,c)]
            assert draft[ja][1:]==draft[jb][1:]==draft[jc][1:]
            assert draft[jb][0].replace(draft[jb][2],'',1)==draft[ja][0]
            assert M[ja]['options']==M[jb]['options']==M[jc]['options']
            assert (a['truth'],b['truth'],c['truth'])==('later_only','both','later_only')
            C.append(dict(i=i,order=order,target=k,new_id=ja,kept_id=jb,other_id=jc,
                R2_both_right=int(a['v2']=='later_only' and b['v2']=='both'),
                R3_both_right=int(a['v3']=='yes' and b['v3']=='no'),
                R3_new=a['v3'],R3_kept=b['v3'],R3_other=c['v3'],
                score_drop=R[ja][1]-R[jb][1],score_control=R[jc][1]-R[jb][1]))
    G=[x for x in C if x['order']==order]
    for field in ('R2_both_right','R3_both_right','score_drop','score_control'):
        print('count >1e-6',sum(x[field]>1e-6 for x in G));boot(order+' '+field,[(x['i'],x[field]) for x in G])
    print('R3 paired answers',Counter((x['R3_new'],x['R3_kept']) for x in G))
    print('both yes with score drop',sum(x['R3_new']==x['R3_kept']=='yes' and x['score_drop']>1e-6 for x in G))
    print('controlled contrast by target',Counter((x['target'],x['score_control']>1e-6) for x in G))
    boot(order+' score drop positive',[(x['i'],int(x['score_drop']>1e-6)) for x in G])
save('构造片段配对.csv',C)

P=defaultdict(dict)
for x in X: P[x['pair']][x['order']]=x
data=[]
for pair,xx in P.items():
    gold=int(xx['0']['has_ev']); t=dict(pair=pair,i=xx['0']['i'],gold=gold)
    for a in ('base','diff'):
        f='R3_'+a+'_none_b'; obs=[R[xx[o][f+'_id']] for o in ('0','1')]
        assert all(r[0]==xx[str(o)][f] and r[0] in ('yes','no') for o,r in enumerate(obs))
        score=sum(r[2] for r in obs)/2; assert abs(score)>1e-9
        t[a+'_score']=score;t[a+'_tokens']=sum(r[3] for r in obs)
        t[a+'_flip']=int(obs[0][0]!=obs[1][0]);t[a+'_miss']=int((score>0)!=gold)
        t[a+'_ok']=sum((r[0]=='yes')==gold for r in obs)
    data.append(t)
save('真实稿复核索引.csv',data)
for key in ('flip','ok'):
    boot(key+' diff-base',[(t['i'],(t['diff_'+key]-t['base_'+key])/(2 if key=='ok' else 1)) for t in data])
for g in (1,0):
    H=[t for t in data if t['gold']==g]
    print('gold',g,'denominator',len(H)*2,'matches',*[sum(t[a+'_ok'] for t in H) for a in ('base','diff')])
    boot('class conditional match diff-base',[(t['i'],(t['diff_ok']-t['base_ok'])/2) for t in H])

# Equal review budgets. Rerank each bootstrap sample; resampled copies of a pair share its label.
by=defaultdict(list)
for t in data:by[t['i']].append(t)
def audit(sub,a):
    ranked=sorted(sub,key=lambda t:(abs(t[a+'_score']),t['pair']))
    return [sum(x[a+'_miss'] for x in ranked[m:])/(len(sub)-m) for m in (19,52)]
for a in ('base','diff'):
    print(a,'tokens',sum(t[a+'_tokens'] for t in data),'miss, flip',Counter((t[a+'_miss'],t[a+'_flip']) for t in data),'risk at 19,52',audit(data,a))
rng=random.Random(1224); ds=[[],[]]; authors=sorted(by)
for _ in range(B):
    sub=[t for i in rng.choices(authors,k=len(by)) for t in by[i]]
    for l,q,p in zip(ds,audit(sub,'diff'),audit(sub,'base')):l.append(q-p)
for m,l in zip((19,52),ds):result('bootstrap mean and CI of risk diff-base @'+str(m),l)
