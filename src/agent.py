"""Local Qwen and exact row witnesses. This module never reads the answer key."""
import argparse,contextlib,sys
from context import *
import numpy as np
from head import project
from canonical import canonical
from linear import replay
from search import indexed
from parsing import extract,normalize

def get_model():
    with contextlib.redirect_stdout(sys.stderr):return loader()
def run(d,strategy='adaptive',explain=False,proof_only=False,normalize_names=False):
    m=tk=None
    def generate(prompt,n):
        nonlocal m,tk
        import torch
        if m is None:m,tk=get_model()
        text=tk.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inputs=tk(text,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            answer=m.generate(**inputs,do_sample=False,max_new_tokens=n)
        return tk.decode(answer[0,inputs.input_ids.shape[1]:],skip_special_tokens=True).strip()
    result={'model':'Qwen/Qwen3.5-4B','goal':d['q'],'history':[]}
    def attempt(tools):
        p=ground(d,tools);q,u,a=p
        answer=solve(p,'closure')
        result['history'].append(dict(tools=tools,status=answer['status'],rows=len(u)+len(a)))
        if answer['answer'] is None:return False
        proof=answer['proof']
        if not replay(indexed(u,a),q,answer['answer'],proof):raise RuntimeError('invalid certificate')
        records=[]
        for j,w in proof.items():
            name,r=u[-1-j] if j<0 else a[j]
            records.append(dict(index=j,rule=name,eq=expr(r)+'=0',multiplier=w))
        result.update(status='conditional_algebra_witness',canonical=q,answer=answer['answer'],trace=records)
        return True
    done=attempt([])
    if not done and strategy!='union':
        m,tk=get_model()
        policy_d=canonical(d) if normalize_names else d
        policy='canonical' if normalize_names else 'features1'
        result['selector']=policy
        h,_=encode(m,tk,[request(policy_d)])
        def read_head(seed):
            with np.load('weights/'+policy+'-'+str(seed)+'.npz') as w:return project(h.numpy(),w)[0]
        z=np.mean([read_head(s) for s in [11,23,37]],axis=0)
        result.update(residual=expr(state(d)[1]),scores=dict(zip(TOOLS,z.tolist())))
        done=attempt([TOOLS[int(z.argmax())]])
    if not done and strategy!='one':done=attempt(TOOLS)
    if not done:
        result.update(status='abstain',answer=None)
        if not proof_only:
            raw=generate(direct(d),1024)
            result.update(status='unverified',answer=extract(raw),raw=raw)
    elif explain:
        rows='\n'.join(f"{x['rule']} {x['eq']} 乘 {x['multiplier']}" for x in result['trace'])
        result['explanation']='将以下等式分别乘括号中的系数后相加。'+ '，'.join(f"（{x['multiplier']}）{x['eq']}" for x in result['trace']) + f"。其余变量抵消，得到 ∠{result['canonical']} = {result['answer']}°。"
        result['model_comment_unverified']=generate(f"用不超过 60 字的中文概述这条几何证明的思路。只说使用哪些规则，不复述系数或数字。\n"+rows,128)
    return result
def image_run(img,text):
    from PIL import Image
    from perception import instruction
    llm=load(True);im=Image.open(img).convert('RGB')
    raw=query(llm,[instruction(text)],512,[im])[0]['raw']
    direct_out=query(llm,['解这道几何题，简短推导不超过120字，最后一行必须只写 FINAL: 数字，单位为度。\n'+text],256,[im])[0]['raw']
    res=dict(status='unverified_image',raw_parse=raw,raw_direct=direct_out,answer=extract(direct_out))
    try:
        d=normalize(raw);res['candidate']=run(d,'union',proof_only=True)
    except Exception as e:res['parse_error']=type(e).__name__
    return res
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input',nargs='?',default='data/example.json',help='Formal JSON file or benchmark ID')
    p.add_argument('--strategy',choices=['adaptive','one','union'],default='adaptive')
    p.add_argument('--canonical',action='store_true',help='use the refitted point-name invariant policy')
    p.add_argument('--proof-only',action='store_true')
    p.add_argument('--explain',action='store_true')
    p.add_argument('--image');p.add_argument('--text')
    a=p.parse_args()
    if a.image:
        if not a.text or a.proof_only:p.error('image mode requires --text and gives unverified candidates only')
        result=image_run(a.image,a.text)
    else:
        d=next(d for d in dataset() if d['id']==int(a.input)) if a.input.isdecimal() else json.load(open(a.input))
        result=run(d,a.strategy,a.explain,a.proof_only,a.canonical)
    print(json.dumps(result,ensure_ascii=False,indent=2))
