"""Necessary, incomplete screens for a non-degenerate undirected angle scene."""
import sys
sys.path.insert(0,'src')
from geometry import split,ground
from context import TOOLS
def violations(d):
    if not d:return []
    flags=set();lines=[];circles=[]
    for s in d['C']:
        k,a=split(s)
        if k not in ('Collinear','Cocircular'):continue
        if k=='Cocircular' and len(a)!=2:
            flags.add('malformed');continue
        seq=a[-1]
        if len(seq)!=len(set(seq)):flags.add('repeated')
        (lines if k=='Collinear' else circles).append(set(seq))
    if any(len(c&l)>2 for c in circles for l in lines):flags.add('line_circle')
    if any(set(d['q'])<=l for l in lines):flags.add('flat_goal')
    try:
        q=ground(d,TOOLS)[0]
        if len(set(q))!=3:flags.add('collapsed_goal')
    except Exception:
        flags.add('malformed')
    return sorted(flags)
