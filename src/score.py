import json,ast,math,operator as op
from collections import Counter
from fractions import Fraction
def number(s):
    def parse(n):
        if isinstance(n,ast.Constant) and isinstance(n.value,(int,float)):return n.value
        if isinstance(n,ast.Name) and n.id=='pi':return math.pi
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub):return -parse(n.operand)
        if isinstance(n,ast.BinOp):
            return {ast.Add:op.add,ast.Sub:op.sub,ast.Mult:op.mul,ast.Div:op.truediv,ast.Pow:math.pow}[type(n.op)](parse(n.left),parse(n.right))
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in ('sqrt','sin','cos','tan','asin','acos','atan'):
            return getattr(math,n.func.id)(parse(n.args[0]))
        raise ValueError(s)
    return float(parse(ast.parse(str(s),mode='eval').body))
gold={int(k):number(x) for k,x in json.load(open('data/labels.json')).items()}
def ok(i,a):
    try:return a is not None and abs(float(Fraction(str(a)))-gold[i])<=0.01+1e-10
    except (ValueError,ZeroDivisionError):return False
def hit(d,m,b=4):
    a=d['runs'][m]
    return int(a['steps']<=b and ok(d['id'],a['answer']))
if __name__=='__main__':
    import sys
    data=list(map(json.loads,open('results/'+sys.argv[1]+'.jsonl')))
    for m in list(data[0]['runs'])[:8]:
        print(m,[sum(hit(d,m,b) for d in data) for b in [0,1,2,4,8,16,1000]],Counter(d['runs'][m]['status'] for d in data),[d['id'] for d in data if d['runs'][m]['answer'] and not hit(d,m,1000)][:18])
