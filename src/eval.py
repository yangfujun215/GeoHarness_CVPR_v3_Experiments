import csv,math,numpy as np
from head import project,basic
from qwen import *
from context import TOOLS
from score import ok,gold,Counter
from candidates import certify
def load_rows(prefix):
    ds={}
    for p in sorted(Path('results').glob(prefix+'.jsonl')):
        for x in map(json.loads,p.open()):
            assert x['id'] not in ds
            ds[x['id']]=x
    return ds

from parsing import extract,normalize
def ranks(ds):
    rank={};raw={}
    for h in ['features1','features0','basic','canonical']:
        if h=='basic':
            ids=[d['id'] for d in ds];x=np.array([basic(d) for d in ds])
        else:
            a=np.load('results/'+h+'.npz');ids=a['ids'].tolist();x=a['h']
            if h!='canonical':rank['zero'+h[-1]]=dict(zip(ids,a['logits'].argmax(1).tolist()))
        zs=[]
        for seed in [11,23,37]:
            with np.load(f'weights/{h}-{seed}.npz') as w:z=project(x,w)
            rank[h+str(seed)]=dict(zip(ids,z.argmax(1).tolist()))
            zs.append(z)
        rank[h]=dict(zip(ids,np.mean(zs,axis=0).argmax(1).tolist()))
    return rank
def solve_all():
    ds=[d for d in dataset() if d['split']=='test']
    ranks_by=ranks(ds);base=load_rows('arms-test');direct=load_rows('direct-*')
    assert len(base)==len(ds)==2410 and len(direct)==3004
    extras=load_rows('extended-*'); nums=load_rows('number-*')
    n_cut=sum(direct[d['id']]['finish']=='length' for d in ds)
    ext_ok=len(extras)==n_cut
    out=[]
    for d in ds:
        i=d['id'];r=base[i];b=r['base']['answer']
        pred={'base':b}
        picks={'heuristic':r['heuristic'],'union':4,**{t:j for j,t in enumerate(TOOLS)}}
        if b==None:picks.update({m:w[i] for m,w in ranks_by.items()})
        for name in [*dict.fromkeys([*picks,*ranks_by])]:
            pred[name]=b if b!=None else r['actions'][picks[name]]['answer']
        for model,name in [('features1','adaptive'),('basic','counts_adaptive'),('canonical','canon_adaptive')]:
            pred[name]=pred[model] if pred[model]!=None else pred['union']
        pred['oracle']=b if b!=None else next((x['answer'] for x in r['actions'][:4] if ok(i,x['answer'])),None)
        numeric={'direct':extract(direct[i]['raw'])}
        if len(nums)==2410:numeric['number']=extract(nums[i]['raw'])
        if ext_ok:
            assert (direct[i]['finish']=='length')==(i in extras)
            numeric['long']=extract(extras.get(i,direct[i])['raw'])
        joint={m+'+'+k:(v if v!=None else f) for m,v in pred.items() for k,f in numeric.items() if m in ['canon_adaptive','canonical','adaptive','counts_adaptive','base','features1','basic','union','zero1','heuristic','features0']}
        out.append(dict(id=i,group=d['group'],source=d['source'],prediction={**pred,**numeric,**joint},normalized=picks.get('canonical'),chosen=picks.get('features1'),cut=direct[i]['finish']=='length'))
    Path('results/predictions.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in out))
    keys=list(out[0]['prediction'])
    with open('results/scores.csv','w') as f:
        w=csv.writer(f);w.writerow(['id','group','source','gold','tool','normalized_tool']+keys)
        for x in out:
            i=x['id'];w.writerow([i,x['group'],x['source'],gold[i],TOOLS[x['chosen']] if x['chosen']!=None else 'base',TOOLS[x['normalized']] if x['normalized']!=None else 'base']+[int(ok(i,x['prediction'][m])) for m in keys])
    def metrics(xs,k):
        return [sum(ok(x['id'],x['prediction'][k]) for x in xs),sum(x['prediction'][k]!=None for x in xs)]
    s={'test':len(ds),'cut':n_cut,'retested':len(extras),'modes':{k:metrics(out,k) for k in keys}}
    s['chosen']=dict(Counter(TOOLS[x['chosen']] for x in out if x['chosen']!=None))
    s['source']={t:{m:metrics([x for x in out if x['source']==t],m)for m in keys}for t in ['GeoQA','Geometry3k']}
    if ext_ok:s['cut_long']=sum(x['finish']=='length' for x in extras.values())
    print(s['modes'],s['chosen'],n_cut,len(extras))
    Path('results/metrics.json').write_text(json.dumps(s,indent=1))
def vision(parser):
    ps=load_rows(parser);vs=load_rows('image')
    tasks={x['id']:x for x in dataset()}
    assert len(ps)==len(vs)==128
    out=[]
    for i,p in ps.items():
        d=tasks[i];a=extract(vs[i]['raw']);r=dict(id=i,direct=a,formal=certify(d,TOOLS)['answer'],parsed=None,match=False)
        try:
            h=normalize(p['raw'])
            r['match']=h['q'] in (d['q'],d['q'][::-1])
            r['parsed']=certify(h,TOOLS)['answer']
        except Exception as e:r['parse_error']=type(e).__name__
        r['cascade']=r['parsed'] if r['parsed']!=None else a
        out.append(r)
    Path('results/'+parser+'_scored.json').write_text(json.dumps(out))
    for xs in [out[:24],out]:
        print('vision',len(xs),sum(x['match'] for x in xs),[(k,sum(ok(x['id'],x[k]) for x in xs),sum(x[k]!=None for x in xs)) for k in ['direct','formal','parsed','cascade']])
if __name__=='__main__':solve_all();vision('parse');vision('reparse')
