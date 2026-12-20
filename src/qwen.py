"""Offline Qwen3.5-4B. No network provider, API key or fallback."""
import os,json,time,re,hashlib
from pathlib import Path
def dataset():return list(map(json.loads,open('data/instances.jsonl')))
def direct(d):
    return ("Solve the geometry problem. Shape lists successive edges. Collinear lists points in order. Cocircular(O,ABCD) lists points in cyclic order on circle O. ParallelBetweenLine uses equally oriented rays. Angles are in degrees. Give a short derivation under 100 words. End with FINAL: followed by just a number in degrees.\nDiagram: "+'; '.join(d['C'])+"\nFacts: "+'; '.join(dict.fromkeys(d['T']+d.get('I',[])))+"\nFind angle "+d['q']+".")
def model_path():
    p=Path(os.environ.get('QWEN_PATH','/root/llm_deployment/models/qwen3.5-4b'))
    c=json.loads((p/'config.json').read_text())
    assert c['model_type']=='qwen3_5' and c['text_config']['hidden_size']==2560 and c['text_config']['num_hidden_layers']==32
    return str(p)
def load(vision=False):
    from vllm import LLM
    return LLM(model=model_path(),dtype='bfloat16',max_model_len=4096,max_num_seqs=48 if not vision else 16,
        gpu_memory_utilization=0.78,enforce_eager=True,limit_mm_per_prompt={'image':int(vision),'video':0},seed=159,enable_prefix_caching=False,disable_log_stats=True)
def query(llm,prompts,limit,imgs=None,think=False):
    from vllm import SamplingParams
    tk=llm.get_tokenizer()
    items=[]
    for j,prompt in enumerate(prompts):
        if imgs is not None:prompt='<|vision_start|><|image_pad|><|vision_end|>\n'+prompt
        s=tk.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=think)
        items.append(dict(prompt=s,multi_modal_data={'image':imgs[j]}) if imgs is not None else s)
    out=llm.generate(items,SamplingParams(temperature=0,max_tokens=limit,seed=159),use_tqdm=False)
    return [dict(raw=o.outputs[0].text,finish=o.outputs[0].finish_reason,prompt_n=len(o.prompt_token_ids),tokens=len(o.outputs[0].token_ids),prompt_hash=hashlib.sha256(p.encode()).hexdigest()) for p,o in zip(prompts,out)]
def run(shard,n):
    ds=dataset()[shard::n]
    f=Path(f'results/direct-{shard}.jsonl')
    done={x['id'] for x in map(json.loads,f.open())} if f.exists() else set()
    ds=[d for d in ds if d['id'] not in done]
    if not ds:return
    t=time.time();llm=load()
    with f.open('a') as w:
        for j in range(0,len(ds),96):
            batch=ds[j:j+96]
            out=query(llm,[direct(d) for d in batch],256)
            for d,r in zip(batch,out):print(json.dumps(dict(id=d['id'],**r),ensure_ascii=False),file=w)
            w.flush()
            print('complete',j+len(batch),len(ds),'seconds',round(time.time()-t,2),flush=True)
if __name__=='__main__':
    import sys
    run(int(sys.argv[1]),int(sys.argv[2]))
