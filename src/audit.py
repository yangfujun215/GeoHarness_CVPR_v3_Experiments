from eval import *
from geometry import ground
from search import indexed
from linear import replay,F
from control import short
from context import request
from choice_check import decode_choice
from perception import instruction
from collections import defaultdict
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def check_hashes():
    for f in ('preflight','policy_lock'):
        for s in open('results/'+f+'.sha256'):
            h,p=s.split()
            if f=='preflight':p=p.replace('PLAN.md','PLAN.preflight.md')
            assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    assert Path('refine-logs/EXPERIMENT_PLAN.md').read_bytes().startswith(Path('refine-logs/EXPERIMENT_PLAN.preflight.md').read_bytes())
def intervals(rows):
    comparisons=[('canonical','features1'),('canonical','basic'),('canon_adaptive+long','adaptive+long'),('features1+direct','base+direct'),('features1+long','base+long'),('features1','base'),('features1','heuristic'),('features1','basic'),('features1','zero1'),('features1','features0'),('features1+direct','basic+direct'),('adaptive','union'),('adaptive+long','long'),('adaptive+long','counts_adaptive+long'),('adaptive+long','union+long'),('adaptive+long','features1+long')]
    groups=sorted({d['group'] for d in rows.values()})
    idx={g:k for k,g in enumerate(groups)}
    g=np.zeros((len(idx),len(comparisons)+1),dtype=np.int32)
    for i,d in rows.items():
        p=d['prediction'];g[idx[d['group']]]+=[1]+[int(ok(i,p[a]))-int(ok(i,p[b])) for a,b in comparisons]
    rng=np.random.default_rng(930);z=[]
    for _ in range(50):
        m=g[rng.integers(len(idx),size=(100,len(idx)))].sum(1)
        z.append(100*m[:,1:]/m[:,:1])
    ci=np.percentile(np.vstack(z),[2.5,97.5],axis=0)
    return {a+' vs '+b:[round(x,3) for x in [100*g[:,j+1].sum()/len(rows),*ci[:,j]]] for j,(a,b) in enumerate(comparisons)}
def main():
    check_hashes()
    ds={d['id']:d for d in dataset()}
    dev={i for i,d in ds.items() if d['split']=='dev'};test=ds.keys()-dev
    groups=lambda ids:{ds[i]['group'] for i in ids}
    assert not groups(dev)&groups(test)
    tr=json.load(open('results/training.json'))['ids']
    assert tr==json.load(open('results/canonical_training.json'))['ids']
    assert set(tr)=={i for i,r in load_rows('arms-dev').items() if any(a['answer'] for a in r['actions'][:4])}<=dev
    r=load_rows('arms-test');pred=load_rows('predictions')
    assert r.keys()==test==pred.keys()
    s=dict(n_train=len(tr),groups=[len(groups(dev)),len(groups(test))],ci=intervals(pred),source=dict(Counter(ds[i]['source'] for i in test)),rotations=[],tokens={})
    for name,fn in [('direct-*',direct),('number-*',short),('extended-*',direct)]:
        z=load_rows(name)
        assert all(sha(fn(ds[i]))==v['prompt_hash'] for i,v in z.items())
        s['tokens'][name]=sum(v['tokens'] for i,v in z.items() if i in test)
    task={i for i,x in r.items() if x['actions']}
    choices=[]
    for shift in range(4):
        z=load_rows('choice'+str(shift));assert z.keys()==task
        for i,v in z.items():
            lines=request(ds[i]).splitlines();a=lines[1:5]
            lines[1:5]=[chr(65+j)+a[(j+shift)%4][1:] for j in range(4)]
            assert sha('\n'.join(lines))==v['prompt_hash']
            assert v['action']==(ord(decode_choice(v['raw']))-65+shift)%4
        choices.append({i:x['action'] for i,x in z.items()})
        s['rotations'].append(dict(chosen=dict(Counter(v['action'] for v in z.values())),correct=sum(ok(i,x['base']['answer'] if i not in task else x['actions'][z[i]['action']]['answer']) for i,x in r.items())))
    s['invariant']=sum(len({c[i] for c in choices})==1 for i in task)
    total=0;wrong=[];costs=defaultdict(list)
    for i,x in r.items():
        for j,a in enumerate([x['base']]+x['actions']):
            if a['answer'] is None:continue
            q,u,v=ground(ds[i],([] if j==0 else [TOOLS[j-1]] if j<=4 else TOOLS))
            rows=indexed(u,v);proof={int(k):F(c) for k,c in a['proof'].items()}
            assert replay(rows,q,F(a['answer']),proof)
            assert not replay(rows,q,F(a['answer'])+1,proof)
            total+=1
        p=pred[i];k=p['chosen']
        if p['prediction']['adaptive']!=None and not ok(i,p['prediction']['adaptive']):wrong.append([i,p['prediction']['adaptive'],gold[i]])
        for mode in ('base','features1','adaptive','union'):
            use=[x['base']]
            if i in task and mode!='base':
                use.append(x['actions'][4 if mode=='union' else k])
                if mode=='adaptive' and not use[-1]['answer']:use.append(x['actions'][4])
            assert use[-1]['answer']==p['prediction'][mode]
            costs[mode].append([len(use),sum(y['n'] for y in use),sum(y['time_us'] for y in use)])
    s['checked']=s['reject_plus_one']=total;s['wrong_adaptive']=wrong
    s['mean_calls_action_rows_elimination_us']={k:np.mean(x,axis=0).round(2).tolist() for k,x in costs.items()}
    s['vision']={}
    raw=json.load(open('data/vision.json'))
    assert list(map(int,raw))==sorted(test,key=lambda i:hashlib.sha256(f'vision{i}'.encode()).digest())[:128]
    for name in ('parse','reparse'):
        z=load_rows(name)
        v=json.load(open('results/'+name+'_scored.json'))
        assert [x['id'] for x in v]==list(map(int,raw))
        if name=='reparse':assert all(sha(instruction(raw[str(i)]))==x['prompt_hash'] for i,x in z.items())
        s['vision'][name]={k:[sum(ok(x['id'],x[k]) for x in v),sum(x[k]!=None for x in v)] for k in ('formal','direct','parsed','cascade')}
        s['vision'][name].update(match=sum(x['match'] for x in v),copied=sum('Collinear(ADB)' in x['raw'] and 'Cocircular(O,ABCD)' in x['raw'] and 'Shape(AB,BC,CA)' in x['raw'] for x in z.values()),errors=sum('parse_error' in x for x in v))
    print(json.dumps(s,ensure_ascii=False))
    Path('results/audit.json').write_text(json.dumps(s,indent=1))
if __name__=='__main__':main()
