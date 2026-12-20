from qwen import *
import sys
def short(d):
    return direct(d).replace('Give a short derivation under 100 words. End with FINAL: followed by just a number in degrees.', 'Output only a single number in degrees. No explanation.')
if __name__=='__main__':
    i=int(sys.argv[1]); n=4
    ds=[d for d in dataset() if d['split']=='test'][i::n]
    old={x['id']:x for j in range(n) for x in map(json.loads,open(f'results/direct-{j}.jsonl'))}
    assert len(old)==3004
    llm=load()
    for name,prompt,limit,batchsize,subset in [('number',short,24,96,ds),('extended',direct,1024,48,[d for d in ds if old[d['id']]['finish']=='length'])]:
        p=Path(f'results/{name}-{i}.jsonl')
        seen={x['id']for x in map(json.loads,p.open())} if p.exists() else set()
        subset=[x for x in subset if x['id'] not in seen]
        t=time.time()
        with p.open('a') as f:
            for j in range(0,len(subset),batchsize):
                sub=subset[j:j+batchsize]
                for d,r in zip(sub,query(llm,[prompt(d) for d in sub],limit)):print(json.dumps(dict(id=d['id'],**r),ensure_ascii=False),file=f)
                f.flush();print(name,j+len(sub),len(subset),'seconds',round(time.time()-t,2),flush=True)
