from context import *
def decode_choice(s):
    s=s.strip()
    m=re.search(r'(?<![a-zA-Z])([ABCD])(?![a-zA-Z])',s)
    return m[1] if m else None
if __name__=='__main__':
    from vllm import SamplingParams
    llm=load();tk=llm.get_tokenizer()
    ds=[d for d in dataset() if d['split']=='test' and solve(ground(d),'closure')['answer'] is None]
    for shift in range(4):
        f=Path(f'results/choice{shift}.jsonl')
        with f.open('w') as w:
            for j in range(0,len(ds),128):
                batch=ds[j:j+128];prompts=[]
                for d in batch:
                    lines=request(d).splitlines()
                    items=lines[1:5]
                    lines[1:5]=[chr(65+k)+items[(k+shift)%4][1:] for k in range(4)]
                    prompts.append('\n'.join(lines))
                outputs=query(llm,prompts,8)
                for d,r in zip(batch,outputs):
                    c=decode_choice(r['raw'])
                    print(json.dumps(dict(id=d['id'],action=(ord(c)-65+shift)%4 if c else None,**r)),file=w)
                w.flush();print(shift,j+len(batch),flush=True)
