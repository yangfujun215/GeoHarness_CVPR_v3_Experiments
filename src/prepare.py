import re,json,hashlib
from pathlib import Path
import pyarrow.parquet as pq
p=Path('data/formalgeo.parquet')
assert hashlib.sha256(p.read_bytes()).hexdigest()=='e6c90dddc1822e54396d07616e3bb7cab805f46924ee53e79704711f4d460dcc'
columns=['id','construction_cdl','text_cdl','image_cdl','goal_cdl','source','problem_answer']
rows=pq.read_table(p,columns=columns).to_pylist()
with open('data/instances.jsonl','w') as f, open('data/labels.json','w') as g:
    gold={}
    for x in rows:
        m=re.fullmatch(r'Value\(MeasureOfAngle\(([A-Z]{3})\)\)',x['goal_cdl'])
        if not m: continue
        num=x['id']
        gold[num]=x.pop('problem_answer')
        names={}
        def rename(m):
            return ''.join(names.setdefault(s,chr(65+len(names))) for s in m[1])
        fields=[x[k] for k in columns[1:5]]
        z=re.sub(r'(?<![a-zA-Z])([A-Z]+)(?![a-zA-Z])',rename,json.dumps(fields))
        code=hashlib.sha256(z.encode()).hexdigest()
        d=dict(id=num,group=code[:16],split='dev' if int(code,16)%5==0 else 'test',source=x['source'].split('-')[0],C=fields[0],T=fields[1],I=fields[2],q=m[1])
        print(json.dumps(d),file=f)
    json.dump(gold,g)
