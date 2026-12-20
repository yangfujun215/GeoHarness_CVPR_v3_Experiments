"""Counterfactual tool imitation. No answer files, test rollouts or reference traces."""
from context import *
import numpy as np, torch
from torch import nn
def basic(d):
    from collections import Counter
    fields=d['C']+list(dict.fromkeys(d['T']+d['I']))
    c=Counter(s.split('(')[0] for s in fields)
    names='Cocircular Shape Collinear Equal IsCentreOfCircle IsDiameterOfCircle ParallelBetweenLine PerpendicularBetweenLine IsBisectorOfAngle IsMidpointOfLine IsTangentOfCircle Parallelogram Rhombus Rectangle RightTriangle MirrorCongruentBetweenTriangle CongruentBetweenTriangle IsIncenterOfTriangle'.split()
    return [c[k] for k in names]+[sum(x in s for s in fields) for x in d['q']]+[sum(d['q'][1] in s for s in d['C'] if s.startswith('Collinear'))]
def fit(x,y,seed):
    torch.manual_seed(seed)
    m=x.mean(0);std=x.std(0).clamp(min=1e-5)
    x=((x-m)/std).clamp(-5,5)
    net=nn.Linear(x.shape[-1],4).cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=0.002 if x.shape[-1]>100 else 0.035,weight_decay=0.05)
    losses=[]
    for epoch in range(20):
        for ids in torch.randperm(len(y),device='cuda').split(32):
            loss=-(y[ids]*net(x[ids]).log_softmax(-1)).sum(1).mean()
            optimizer.zero_grad();loss.backward();optimizer.step()
        with torch.no_grad():losses.append(float(-(y*net(x).log_softmax(-1)).sum(1).mean()))
    return {k:v.detach().cpu().numpy() for k,v in dict(mean=m,sd=std,W=net.weight,b=net.bias).items()},losses
def project(x,w):
    return np.clip((x-w['mean'])/w['sd'],-5,5)@w['W'].T+w['b']
def fit_all():
    st=time.time()
    dev={r['id']:r for r in map(json.loads,open('results/arms-dev.jsonl')) if r['actions']}
    y={i:[int(t['answer'] is not None) for t in r['actions'][:4]] for i,r in dev.items()}
    train=sorted(i for i,v in y.items() if sum(v)>0)
    d={x['id']:x for x in dataset() if x['split']=='dev'}
    assert set(train)<=d.keys()
    target=torch.tensor([y[i] for i in train],dtype=torch.float32,device='cuda')
    target=target/target.sum(1,keepdim=True)
    Path('weights').mkdir(exist_ok=True)
    stats={'ids':train,'gpu':torch.cuda.get_device_name(),'n':len(train),'runs':{}}
    for mode in ['basic','features0','features1']:
        if mode=='basic':x=np.array([basic(d[i]) for i in train],dtype='float32')
        else:
            f=np.load('results/'+mode+'.npz');ids=f['ids'].tolist()
            x=f['h'][[ids.index(i) for i in train]]
        for seed in (11,23,37):
            w,losses=fit(torch.tensor(x,device='cuda'),target,seed)
            k=mode+'-'+str(seed)
            np.savez('weights/'+k+'.npz',**w)
            stats['runs'][k]=dict(losses=losses,n_parameters=int(w['W'].size+4))
            print(k,'loss',losses[0],losses[-1],flush=True)
    stats['elapsed']=time.time()-st;stats['memory_mb']=torch.cuda.max_memory_allocated()/2**20
    Path('results/training.json').write_text(json.dumps(stats,indent=1))
if __name__=='__main__':fit_all()
