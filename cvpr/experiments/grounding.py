"""Small literal matching grammar. This path has no access to reference labels or formal inputs."""
import re,sys
from fractions import Fraction
sys.path.insert(0,'src')
from parsing import normalize
from candidates import certify
from context import TOOLS
def goal(text):
    m=re.search('求∠([A-Z]{3})',text)
    return m[1] if m else None
def anchor(text):
    out=set()
    for a,b in re.findall(r'∠([A-Z]{3})=([0-9]+(?:\.[0-9]+)?)°',text):
        out.add(f'Equal(MeasureOfAngle({a}),{b})');out.add(f'Equal(MeasureOfAngle({a[::-1]}),{b})')
    for a,b in re.findall(r'∠([A-Z]{3})=∠([A-Z]{3})',text):
        for l,r in [(a,b),(b,a)]:out.add(f'Equal(MeasureOfAngle({l}),MeasureOfAngle({r}))')
    for a,b in re.findall(r'(?<![A-Z])([A-Z]{2})=([A-Z]{2})(?![A-Z])',text):
        for x in (a,a[::-1]):
            for y in (b,b[::-1]):
                for l,r in [(x,y),(y,x)]:out.add(f'Equal(LengthOfLine({l}),LengthOfLine({r}))')
    for a,t,b in re.findall(r'([A-Z]{2})(平行于|垂直于|∥|⊥)([A-Z]{2})',text):
        p='ParallelBetweenLine' if t in ('平行于','∥') else 'PerpendicularBetweenLine'
        for l,r in [(a,b),(b,a),(a[::-1],b[::-1]),(b[::-1],a[::-1])]:out.add(f'{p}({l},{r})')
    for a,b in re.findall(r'([A-Z]{2})平分∠([A-Z]{3})',text)+re.findall(r'([A-Z]{2})是∠([A-Z]{3})的角平分线',text):out.add(f'IsBisectorOfAngle({a},{b})')
    for c,m in re.findall(r'[圆⊙]([A-Z])的圆心为([A-Z])',text):out.add(f'IsCentreOfCircle({m},{c})')
    for m,c in re.findall(r'([A-Z])是[圆⊙]([A-Z])的圆心',text):out.add(f'IsCentreOfCircle({m},{c})')
    for typ,rule in [('直径','IsDiameterOfCircle'),('切线','IsTangentOfCircle')]:
        given=re.findall('([A-Z]{2})是[圆⊙]([A-Z])的'+typ,text)+[(a,c) for c,a in re.findall('[圆⊙]([A-Z])的'+typ+'为([A-Z]{2})',text)]
        for a,c in given:
            for line in (a,a[::-1]):out.add(f'{rule}({line},{c})')
    for v in re.findall(r'(?:▱|平行四边形)([A-Z]{4})',text):out.add(f'Parallelogram({v})')
    return out
def solve_checked(d):
    try:
        x=certify(d,TOOLS)
        return x['answer'],x['status'],x['proof']
    except (ValueError,TypeError,AssertionError,IndexError,KeyError,ZeroDivisionError,StopIteration,SyntaxError,AttributeError,RecursionError,OverflowError) as ex:
        return None,type(ex).__name__,{}
def visual(raw,text):
    try:
        d=normalize(raw)
    except (KeyError,ValueError,TypeError,AttributeError,IndexError):
        d=None
    if d is None:return None,{},dict(problem='parse_failure')
    v,status,proof=solve_checked(d)
    exact=goal(text)==d['q']
    a=anchor(text)
    kept=[t for t in d['T'] if t in a]
    filtered={**d,'T':kept}
    w,st,p=solve_checked(filtered) if v and exact else (None,'skip',{})
    stable=w if v and w and Fraction(v)==Fraction(w) else None
    z=solve_checked({**filtered,'C':[]})[0] if stable else None
    strong=z if z and Fraction(z)==Fraction(stable) else None
    return d,dict(parsed=v,query=v if exact else None,stable=stable,strong=strong),dict(problem=status,proof=proof,grounded=kept,second=st,replay=p,query_match=exact)
