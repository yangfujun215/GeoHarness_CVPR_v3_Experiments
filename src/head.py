import numpy as np
def basic(d):
    from collections import Counter
    fields=d['C']+list(dict.fromkeys(d['T']+d['I']))
    c=Counter(s.split('(')[0] for s in fields)
    names='Cocircular Shape Collinear Equal IsCentreOfCircle IsDiameterOfCircle ParallelBetweenLine PerpendicularBetweenLine IsBisectorOfAngle IsMidpointOfLine IsTangentOfCircle Parallelogram Rhombus Rectangle RightTriangle MirrorCongruentBetweenTriangle CongruentBetweenTriangle IsIncenterOfTriangle'.split()
    return [c[k] for k in names]+[sum(x in s for s in fields) for x in d['q']]+[sum(d['q'][1] in s for s in d['C'] if s.startswith('Collinear'))]
def project(x,w):
    return np.clip((x-w['mean'])/w['sd'],-5,5)@w['W'].T+w['b']
