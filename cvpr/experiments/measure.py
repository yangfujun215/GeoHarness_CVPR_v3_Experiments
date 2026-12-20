import json,csv,hashlib,sys,collections
from pathlib import Path
import numpy as np
from integrity import violations
from grounding import visual,goal,solve_checked
from visual import prompt,work
from parsing import extract
from score import ok,gold
from qwen import dataset
from multiprocessing import Pool
def read(src):
    return list(map(json.loads,open(src)))
D={d['id']:d for d in dataset() if d['split']=='test'}
M={r['id']:r for r in json.load(open(work/'manifest.json'))}
P={r['id']:r['prediction'] for r in read('results/predictions.jsonl')}
O=json.load(open(work/'overlap.json'))
def summarize(ids,v):return [sum(ok(i,v[i]) for i in ids),sum(v[i]!=None for i in ids)]
def process(row):
    i,m,outputs=row
    y={k:extract(x['raw']) for k,x in outputs.items() if k!='parse'}
    d,st,record=visual(outputs['parse']['raw'],m['text'])
    record['violations']=violations(d)
    for k in ('stable','parsed'):
        st['screen_'+k]=None if record['violations'] else st.get(k)
    for k in ('parsed','query','stable','strong','screen_parsed','screen_stable'):
        y[k]=st.get(k);y[k+'+image']=y[k] if y[k] is not None else y['image']
    f=D[i]
    # Isolating each input block at the common annotated goal. On malformed parses both blocks are empty.
    c=(d or {}).get('C',[]);t=(d or {}).get('T',[])
    for name,C,T in [('pp',c,t),('pa',c,f['T']+f['I']),('ap',f['C'],t),('aa',f['C'],f['T']+f['I'])]:
        y[name]=solve_checked(dict(q=f['q'],C=C,T=T,I=[]))[0]
    y.update({key:P[i][key] for key in ['features1','base','basic','canonical','features0','union','features1+direct','base+direct','adaptive','adaptive+long','long']})
    return dict(id=i,values=y,detail=record,normalized=d)
def boot(ids,values,pairs,iterations=5000):
    h={k:j for j,k in enumerate(sorted(set(M[i]['hash'] for i in ids)))}
    a=np.zeros((len(h),1+len(pairs)),dtype='int32')
    for i in ids:
        a[h[M[i]['hash']]]+=[1]+[int(ok(i,values[x][i]))-int(ok(i,values[y][i])) for x,y in pairs]
    rng=np.random.default_rng(930);out=[]
    for _ in range(iterations//50):
        u=a[rng.integers(len(h),size=(50,len(h)))].sum(1);out.append(100*u[:,1:]/u[:,:1])
    z=np.percentile(np.vstack(out),[2.5,97.5],axis=0)
    return {x+' vs '+y:[round(float(v),4) for v in [100*a[:,j+1].sum()/len(ids),*z[:,j]]] for j,(x,y) in enumerate(pairs)}
def check_files(modes):
    A={}
    for k in modes:
        items=[d for p in sorted((work/'raw').glob(k+'*.jsonl')) for d in read(p)]
        assert len(items)==len(D)==2410,(k,len(items))
        A[k]={d['id']:d for d in items}
        assert set(A[k])==set(D)
        for i,x in A[k].items():
            assert x['image']==(None if k=='text' else M[i]['other'] if k=='swap' else i)
            assert hashlib.sha256(prompt(M[i],k).encode()).hexdigest()==x['prompt_hash']
    return A
def main():
    for line in (work/'protocol.sha256').read_text().splitlines():
        digest,path=line.split();assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    for i,m in M.items():
        other=M[m['other']];assert m['source']==other['source'] and m['hash']!=other['hash']
        assert hashlib.sha256((work/'images'/f'{i}.png').read_bytes()).hexdigest()==m['hash']
    assert set(m['other'] for m in M.values())==set(D)
    sets={'all':list(D),'clean':[i for i in D if i not in O['dev_overlap']],'new':[i for i in D if str(i) not in json.load(open('data/vision.json'))]}
    for k in ('GeoQA','Geometry3k'):sets[k]=[i for i in D if D[i]['source']==k]
    A=check_files(['image','text','swap','parse'])
    with Pool(12) as pool:
        data=list(pool.imap(process,[(i,M[i],{k:a[i] for k,a in A.items()}) for i in D],chunksize=4))
    (work/'per_item.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in data))
    V={k:{r['id']:r['values'][k] for r in data} for k in data[0]['values']}
    V['atom']={int(d['id']):d['answer'] or None for d in csv.DictReader(open(work/'atom.csv'))}
    with (work/'visual_scores.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['id','source','image_match_dev','gold']+list(V))
        for i in D:w.writerow([i,D[i]['source'],int(i in O['dev_overlap']),gold[i]]+[int(ok(i,v[i])) for v in V.values()])
    pairs=[('features1','atom'),('screen_stable+image','image'),('screen_stable+image','parsed+image'),('image','text'),('image','swap'),('parsed+image','image'),('stable+image','image'),('stable+image','parsed+image'),('ap','pp'),('pa','pp'),('aa','ap'),('aa','pa'),('features1','basic'),('features1','features0'),('features1+direct','base+direct')]
    s={'counts':{k:{'n':len(ids),**{z:summarize(ids,v) for z,v in V.items()}} for k,ids in sets.items()},'ci':boot(sets['all'],V,pairs)}
    s['checks']={k:sum(x['finish']=='length' for x in a.values()) for k,a in A.items()}
    s['status']=collections.Counter(x['detail']['problem'] for x in data)
    s['text_goal']=sum(goal(m['text'])==D[i]['q'] for i,m in M.items())
    s['pred_goal']=sum(x['normalized'] is not None and x['normalized']['q']==D[x['id']]['q'] for x in data)
    s['normalized']=sum(x['normalized'] is not None for x in data)
    s['transitions']={}
    for k in ('parsed','stable','strong','query','screen_parsed','screen_stable','text','swap'):
        s['transitions'][k]=collections.Counter(str(int(ok(i,V['image'][i])))+str(int(ok(i,V[k][i]))) for i in D if k in ('text','swap') or V[k][i] is not None)
    (work/'metrics.json').write_text(json.dumps(s,indent=2));print(json.dumps(s['counts']['all']));print(s['ci']);print(s['transitions'])
if __name__=='__main__':main()
