from eval import *
from geometry import ground
from search import indexed
from linear import replay,F
from collections import Counter
def run():
    s=load_rows('subsets');p=load_rows('predictions');r=load_rows('arms-test')
    ids=sorted(s);assert set(s)=={i for i,x in r.items() if x['actions']}
    ds={x['id']:x for x in dataset()}
    out={};checked=0
    for i in ids:
        a=s[i]['subsets']
        assert len(a)==10
        for key,x in a.items():
            if x['answer'] is not None:
                q,u,v=ground(ds[i],[TOOLS[int(j)] for j in key])
                proof={int(k):F(z) for k,z in x['proof'].items()}
                assert replay(indexed(u,v),q,x['answer'],proof)
                assert not replay(indexed(u,v),q,F(x['answer'])+1,proof)
                checked+=1
        a.update(dict(zip(['0','1','2','3','0123'],r[i]['actions'])))
    out['checked']=checked
    for key in s[ids[0]]['subsets']:
        out['only_'+key]=sum(ok(i,r[i]['base']['answer'] if i not in s else s[i]['subsets'][key]['answer']) for i in p)
    out['minimum_needed']=dict(Counter(min([len(k) for k,x in s[i]['subsets'].items() if ok(i,x['answer'])] or [0]) for i in ids))
    out['disagreements']=sum(len({F(x['answer']) for x in s[i]['subsets'].values() if x['answer']})>1 for i in ids)
    for mode in ('features1','features0','basic'):
        if mode=='basic':x=np.array([basic(ds[i]) for i in ids])
        else:
            a=np.load('results/'+mode+'.npz');lookup={i:j for j,i in enumerate(a['ids'])};x=a['h'][[lookup[i] for i in ids]]
        z=[]
        for seed in (11,23,37):
            with np.load(f'weights/{mode}-{seed}.npz') as w:z.append(project(x,w))
        order=dict(zip(ids,np.argsort(-np.mean(z,axis=0),axis=1)))
        for k in range(1,5):
            def choose(i):
                if i not in s:return r[i]['base']['answer']
                return s[i]['subsets'][''.join(map(str,sorted(order[i][:k])))]['answer']
            a={i:choose(i) for i in p}
            if k==1:assert all(a[i]==p[i]['prediction'][mode] for i in p)
            out[f'{mode}-top{k}']=[sum(ok(i,v) for i,v in a.items()),sum(v!=None for v in a.values())]
    print(out);Path('results/budget.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':run()
