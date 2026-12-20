from qwen import *
from geometry import ground
from linear import Basis,expr,K,variables
from search import solve
TOOLS=['circle','triangle','angle','transfer']
def state(d):
    q,u,a=ground(d)
    b=Basis(q)
    for j,(_,r) in enumerate(u+a):b.insert(r,j)
    g=b.residual()
    exposed=set(variables(g))|{q}
    relevant=[expr(v[0]) for k,v in b.pivots.items() if k in exposed or variables(v[0])&exposed]
    return q,g,len(b.pivots),relevant,b.conflict
def request(d,feedback=True):
    q,g,n,rel,bad=state(d)
    extra=''
    if feedback:
        extra=f'\nSolver rank {n}. Goal after elimination: {expr(g)}. Related rows equal to zero: '+', '.join(rel[:8])
    return ('Choose one geometry tool to recover the missing equations after initial linear elimination. Answer only a single uppercase letter.\n'
            'A: circle arcs, inscribed angles and central angles.\nB: complete triangles and split sides at collinear points.\nC: add adjacent angles around vertices and sum face angles.\nD: transfer angles by parallel and perpendicular lines, equal segments or congruence.\n'
            +'Construction: '+';'.join(d['C'])+'\nGivens: '+';'.join(dict.fromkeys(d['T']+d.get('I',[])))+'\nFind angle '+d['q']+extra+'\nBest tool:')
def encode(model,tk,texts):
    import torch
    batch=tk([tk.apply_chat_template([{'role':'user','content':x}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for x in texts],padding=True,return_tensors='pt').to('cuda')
    with torch.inference_mode():
        h=model.model.language_model(input_ids=batch['input_ids'],attention_mask=batch['attention_mask'],use_cache=False,return_dict=True).last_hidden_state[:,-1,:].contiguous()
        ids=[tk.encode(k,add_special_tokens=False)[0] for k in 'ABCD']
        logits=h @ model.lm_head.weight[ids].T
    return h.float().cpu(),logits.float().cpu()
def loader():
    import torch
    from transformers import AutoTokenizer,Qwen3_5ForConditionalGeneration
    tk=AutoTokenizer.from_pretrained(model_path(),local_files_only=True,padding_side='left')
    assert all(len(tk.encode(k,add_special_tokens=False))==1 for k in 'ABCD')
    m=Qwen3_5ForConditionalGeneration.from_pretrained(model_path(),dtype=torch.bfloat16,device_map='cuda:0',local_files_only=True).eval()
    print('Qwen parameters',sum(p.numel() for p in m.parameters()),flush=True)
    return m,tk
if __name__=='__main__':
    import torch,sys,numpy as np
    t=time.time();feedback=bool(int(sys.argv[1]));m,tk=loader()
    ds=[d for d in dataset() if solve(ground(d),'closure')['answer'] is None]
    pairs=sorted([(request(d,feedback),d['id']) for d in ds],key=lambda x:len(x[0]))
    arr=[];answers=[]
    for j in range(0,len(pairs),16):
        sub=pairs[j:j+16]
        h,z=encode(m,tk,[p[0] for p in sub])
        assert torch.isfinite(h).all()
        arr.append(h);answers.append(z)
        if j%128==0:print('encoded',j+len(sub),len(pairs),time.time()-t,flush=True)
    np.savez_compressed('results/features'+str(int(feedback))+'.npz',ids=[p[1] for p in pairs],h=torch.cat(arr).numpy(),logits=torch.cat(answers).numpy())
    print('finished',len(pairs),time.time()-t)
