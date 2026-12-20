from eval import *
from rename import rename
from canonical import canonical
def run():
    d=dataset();a=load_rows('arms-test');d={x['id']:x for x in d if x['split']=='test'}
    f=np.load('results/renamed.npz');ids=f['ids'].tolist();old=ranks(list(d.values()))
    assert set(ids)=={i for i,r in a.items() if r['actions']}
    assert all(canonical(d[i])==canonical(rename(d[i])) for i in d)
    out={'canonical':dict(switches=0,identical_inputs=len(d),correct=sum(ok(i,r['base']['answer'] if not r['actions'] else r['actions'][int(old['canonical'][i])]['answer']) for i,r in a.items()))}
    for name in ['features1','basic']:
        z=[]
        x=f['h'] if name=='features1' else np.array([basic(rename(d[i])) for i in ids])
        for seed in (11,23,37):
            with np.load(f'weights/{name}-{seed}.npz') as w:z.append(project(x,w))
        y=dict(zip(ids,np.argmax(np.mean(z,axis=0),axis=1)))
        out[name]=dict(switches=sum(y[i]!=old[name][i] for i in ids),correct=sum(ok(i,r['base']['answer'] if not r['actions'] else r['actions'][int(y[i])]['answer']) for i,r in a.items()))
    Path('results/stability.json').write_text(json.dumps(out,indent=1,default=int));print(out)
if __name__=='__main__':run()
