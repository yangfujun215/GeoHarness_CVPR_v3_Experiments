from qwen import *
def prepare():
    import pyarrow.parquet as pq
    ids=sorted([d['id'] for d in dataset() if d['split']=='test'],key=lambda i:hashlib.sha256(f'vision{i}'.encode()).digest())[:128]
    p=Path('data/formalgeo.parquet')
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='e6c90dddc1822e54396d07616e3bb7cab805f46924ee53e79704711f4d460dcc'
    rows={r['id']:r for r in pq.read_table(p,columns=['id','image','problem_text_cn']).to_pylist() if r['id'] in ids}
    Path('data/images').mkdir(exist_ok=True)
    for i in ids:Path(f'data/images/{i}.png').write_bytes(rows[i]['image']['bytes'])
    Path('data/vision.json').write_text(json.dumps({i:rows[i]['problem_text_cn'] for i in ids},ensure_ascii=False))
def ask_vision():
    from PIL import Image
    d=json.load(open('data/vision.json'))
    llm=load(True);ids=list(d)
    for mode,inst,limit in [
        ('image','解这道几何题，简短推导不超过120字，最后一行必须只写 FINAL: 数字，单位为度。\n',256),
        ('parse','''Convert the image and Chinese problem into JSON. Output ONLY {"q":"ABC","C":["Shape(AB,BC,CA)","Collinear(ADB)","Cocircular(O,ABCD)"],"T":["Equal(MeasureOfAngle(ABC),35)"]}. q is queried angle. C lists actual drawn faces as Shape with successive edges, ordered collinear sets and cyclic points in boundary order. T contains ONLY the stated facts or marks, not inferred answers. Use the original letters. Other allowed predicates: IsCentreOfCircle(O,O), IsDiameterOfCircle(AB,O), IsTangentOfCircle(AB,O), ParallelBetweenLine(AB,CD) with equally oriented rays, PerpendicularBetweenLine(AB,BC), IsBisectorOfAngle(BD,ABC), Equal(LengthOfLine(AB),LengthOfLine(AC)), Parallelogram(ABCD). Omit irrelevant elements, do not copy sample values.\n''',512)]:
        with open(f'results/{mode}.jsonl','w') as w:
            for j in range(0,len(ids),16):
                batch=ids[j:j+16]
                imgs=[Image.open(f'data/images/{i}.png').convert('RGB') for i in batch]
                outputs=query(llm,[inst+d[i] for i in batch],limit,imgs)
                for i,r in zip(batch,outputs):print(json.dumps(dict(id=int(i),**r),ensure_ascii=False),file=w)
                w.flush();print(mode,j+len(batch),flush=True)
if __name__=='__main__':
    import sys
    if 'prepare' in sys.argv:prepare()
    else:ask_vision()
