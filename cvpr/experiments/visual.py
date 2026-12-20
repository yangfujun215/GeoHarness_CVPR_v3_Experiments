"""Run from project root, before scoring. No labels, IDs or formal facts in prompts."""
import sys,hashlib,json,os
from pathlib import Path
sys.path.insert(0,'src')
from qwen import load,query,dataset
from perception import instruction
work=Path('cvpr/experiments')
def prepare():
    import pyarrow.parquet as pq
    f=Path(os.environ.get('FORMALGEO','../GeoHarness/data/formalgeo.parquet'))
    assert hashlib.sha256(f.read_bytes()).hexdigest()=='e6c90dddc1822e54396d07616e3bb7cab805f46924ee53e79704711f4d460dcc'
    ds={d['id']:d['source'] for d in dataset() if d['split']=='test'}
    texts={};digest={}
    for x in pq.read_table(f,columns=['id','image','problem_text_cn']).to_pylist():
        i=x['id']
        if i not in ds:continue
        b=x['image']['bytes'];digest[i]=hashlib.sha256(b).hexdigest()
        (work/'images'/f'{i}.png').write_bytes(b);texts[i]=x['problem_text_cn']
    assert len(texts)==2410
    other={}
    for s in sorted(set(ds.values())):
        ids=sorted([i for i in ds if ds[i]==s],key=lambda i:hashlib.sha256(f'distractor{i}'.encode()).digest())
        k=next(k for k in range(1,len(ids)) if all(digest[i]!=digest[ids[(j+k)%len(ids)]] for j,i in enumerate(ids)))
        print(s,'shift',k)
        other.update(zip(ids,ids[k:]+ids[:k]))
    rows=[dict(id=i,source=ds[i],other=other[i],hash=digest[i],text=texts[i]) for i in ds]
    (work/'manifest.json').write_text(json.dumps(rows,ensure_ascii=False))
def prompt(x,kind):
    return instruction(x['text']) if kind=='parse' else '解这道几何题，简短推导不超过120字，最后一行必须只写 FINAL: 数字，单位为度。\n'+x['text']
def run(shard):
    from PIL import Image
    ds=json.loads((work/'manifest.json').read_text())[shard::8]
    llm=load(True)
    for kind in ['image','text','swap','parse']:
        out=work/'raw'/f'{kind}{shard}.jsonl'
        ids=set(x['id'] for x in map(json.loads,out.open())) if out.exists() else set()
        sub=[x for x in ds if x['id'] not in ids]
        with out.open('a') as f:
            for j in range(0,len(sub),16):
                b=sub[j:j+16]
                pics=[x['other' if kind=='swap' else 'id'] for x in b]
                imgs=None if kind=='text' else [Image.open(work/'images'/f'{i}.png').convert('RGB') for i in pics]
                ans=query(llm,[prompt(x,kind) for x in b],512 if kind=='parse' else 256,imgs)
                for x,i,a in zip(b,pics,ans): print(json.dumps(dict(id=x['id'],image=None if kind=='text' else i,**a),ensure_ascii=False),file=f)
                f.flush();print(kind,min(j+16,len(sub)),len(sub),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:run(int(sys.argv[1]))
