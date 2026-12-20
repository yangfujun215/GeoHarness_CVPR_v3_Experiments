"""Exploratory normalization and complete 2^3 mixture of construction sources."""
from measure import *
from itertools import permutations
import re
keys=('Shape','Collinear','Cocircular')
def expand(a):
    m=re.fullmatch(r'Shape\(([A-Z]{3})\)',a)
    if m and len(set(m[1]))==3:
        x,y,z=m[1]
        return f'Shape({x}{y},{y}{z},{z}{x})'
    return a
def score(x):
    i=x['id'];d=x['normalized'] or dict(C=[],T=[]); orig=d['C'];ref=D[i]['C']
    assert all(any(a.startswith(k+'(') for k in keys) for a in ref)
    def v(c,ff=None):return solve_checked(dict(q=D[i]['q'],C=c,T=d['T'] if ff is None else ff,I=[]))[0]
    changed=[expand(a) for a in orig]
    alternatives={str(j):v([a for l,k in enumerate(keys) for a in (ref if j&(1<<l) else orig) if a.startswith(k+'(')]) for j in range(8)}
    assert alternatives['0']==x['values']['pp'] and alternatives['7']==x['values']['ap']
    alternatives['expand']=v(changed);alternatives['expand_f']=v(changed,D[i]['T']+D[i]['I'])
    return dict(id=i,conversions=sum(a!=b for a,b in zip(orig,changed)),values=alternatives)
def main():
    with Pool(12) as pool:
        scores=list(pool.imap(score,read(work/'per_item.jsonl'),chunksize=5))
    (work/'layout_items.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in scores))
    V={k:{r['id']:r['values'][k] for r in scores} for k in scores[0]['values']}
    result={k:summarize(D,z) for k,z in V.items()}
    a=np.zeros((len(scores),3));idx={i:j for j,i in enumerate(D)}
    for i in D:
        for order in permutations(range(3)):
            u=0
            for j in order:
                b=u|1<<j
                a[idx[i],j]+=(int(ok(i,V[str(b)][i]))-int(ok(i,V[str(u)][i])))/6
                u=b
    assert abs(a.sum()-(result['7'][0]-result['0'][0]))<1e-6
    h={k:j for j,k in enumerate(sorted({m['hash'] for m in M.values()}))}
    g=np.zeros((len(h),4))
    for i in D:g[h[M[i]['hash']]]+=np.r_[1,a[idx[i]]]
    rng=np.random.default_rng(930);b=[]
    for _ in range(100):
        s=g[rng.integers(len(h),size=(50,len(h)))].sum(axis=1)
        b.append(100*s[:,1:]/s[:,:1])
    r=np.percentile(np.vstack(b),[2.5,97.5],axis=0)
    result['contributions']={k:[round(t,3) for t in (100*a[:,j].mean(),*r[:,j])] for j,k in enumerate(keys)}
    result['converted_fields']=sum(y['conversions'] for y in scores)
    result['affected']=sum(y['conversions']>0 for y in scores)
    print(result);(work/'layout.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
