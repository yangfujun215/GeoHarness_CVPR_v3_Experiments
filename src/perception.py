from qwen import *
def instruction(text):
    return '''阅读图和题干。你只负责转写已知关系，禁止解题、计算或猜答案。输出纯 JSON，三个键 q、C、T。q 是所求角的三个大写字母（顶点在中间）。C 为字符串列表，写出图中存在的三角形、共线点和圆。T 为字符串列表，只录入题中明确给出的事实。看不清时留空列表。
语法说明，小写字母是占位符，替换成原题标记的点，大写保留。Shape(xy,yz,zx) 表示一个三角形。Collinear(xyz) 表示 y 在 x 与 z 间。Cocircular(o,xyzw) 是从图上沿顺时针依次读出的圆周点，o 为圆名，圆心不在圆周上。Equal(MeasureOfAngle(xyz),n) 只适用于题干给出的角度 n。其它事实使用 IsCentreOfCircle(o,o), IsDiameterOfCircle(xy,o), IsTangentOfCircle(xy,o), ParallelBetweenLine(xy,zw), PerpendicularBetweenLine(xy,yz), IsBisectorOfAngle(yw,xyz), Equal(LengthOfLine(xy),LengthOfLine(yz)), Parallelogram(xyzw)。
题干如下
'''+text
if __name__=='__main__':
    from PIL import Image
    data=json.load(open('data/vision.json'));ids=list(data);llm=load(True)
    with open('results/reparse.jsonl','w') as w:
        for j in range(0,len(ids),16):
            sub=ids[j:j+16]
            out=query(llm,[instruction(data[i]) for i in sub],512,[Image.open(f'data/images/{i}.png').convert('RGB') for i in sub])
            for i,r in zip(sub,out):print(json.dumps(dict(id=int(i),**r),ensure_ascii=False),file=w)
            w.flush();print(j+len(sub),flush=True)
