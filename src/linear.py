"""Sparse exact linear facts in the form sum(c_i*x_i) + c_# = 0."""
from fractions import Fraction as F
K='#'
def add(a,b,f=1):
    z=dict(a)
    for x,v in b.items():
        t=z.get(x,0)+f*v
        if t: z[x]=t
        else: z.pop(x,None)
    return z
def scale(a,k):return {x:c*k for x,c in a.items() if c*k}
def variables(a):return set(a)-{K}
def expr(row):
    s=''
    for x in sorted(row, key=lambda x:(x==K,x)):
        v=row[x]
        if not v:continue
        s+='-' if v<0 else ('+' if s else '')
        if x==K:s+=str(abs(v))
        else:s+=('' if abs(v)==1 else str(abs(v))+'*')+x
    return s or '0'

class Basis:
    def __init__(self,goal):
        self.pivots={}
        self.goal=goal
        self.conflict=False
    def reduce(self,row,proof=None):
        r=dict(row)
        for k in list(r):
            if k in self.pivots and k in r:
                v=r[k];a,p=self.pivots[k]
                r=add(r,a,-v)
                if proof is not None:proof=add(proof,p,-v)
        return r,proof
    def insert(self,row,idx):
        r,p=self.reduce(row,{idx:F(1)})
        if not variables(r):
            if r.get(K):self.conflict=True
            return False
        k=min(variables(r), key=lambda x:(x!=self.goal,x))
        f=F(1)/r[k];r=scale(r,f);p=scale(p,f)
        for x,(a,q) in list(self.pivots.items()):
            if k in a:self.pivots[x]=(add(a,r,-a[k]),add(q,p,-a[k]))
        self.pivots[k]=(r,p)
        return True
    def residual(self):return self.reduce({self.goal:F(1)}, {})[0]
    def answer(self):
        r,p=self.reduce({self.goal:F(1)}, {})
        if self.conflict or variables(r):return None,{}
        return r.get(K,F(0)),scale(p,-1)
def replay(rows,goal,value,weights):
    # This checker has no dependency on Basis or the search policy.
    calc={}
    for i,c in weights.items():
        if i not in rows:return False
        for x,v in rows[i].items():calc[x]=calc.get(x,0)+F(c)*F(v)
    return calc.get(K,0)==-F(value) and calc.get(goal)==1 and all(v==0 for x,v in calc.items() if x not in [K,goal])
