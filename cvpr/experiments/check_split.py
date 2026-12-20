import pyarrow.parquet as pq,hashlib,json,os
from pathlib import Path
p=Path(os.environ.get('FORMALGEO','../GeoHarness/data/formalgeo.parquet'))
d={d['id']:d for d in map(json.loads,open('data/instances.jsonl'))}
img={r['id']:hashlib.sha256(r['image']['bytes']).hexdigest() for r in pq.read_table(p,columns=['id','image']).to_pylist() if r['id'] in d}
dev={img[i] for i in d if d[i]['split']=='dev'}
train={img[i] for i in json.load(open('results/training.json'))['ids']}
te=[i for i in d if d[i]['split']=='test']
out=dict(dev_overlap=[i for i in te if img[i] in dev],fit_overlap=[i for i in te if img[i] in train])
print({k:len(v) for k,v in out.items()})
Path('cvpr/experiments/overlap.json').write_text(json.dumps(out))
