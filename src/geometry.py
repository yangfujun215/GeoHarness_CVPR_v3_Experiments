"""Ground a conservative subset of FormalGeo angle rules. Never sees benchmark answers."""
import re,itertools,ast
from collections import defaultdict
from linear import F,K,scale,add,variables,expr
from itertools import combinations as pairs
def split(s):
    name,_,v=s.partition('(')
    depth=0;args=['']
    for ch in v[:-1]:
        if ch==',' and not depth:args.append('');continue
        depth+=(ch=='(')-(ch==')');args[-1]+=ch
    return name,args

def affine(s,ang):
    if s.startswith('MeasureOfAngle('):return {ang(s[15:-1]):F(1)}
    if s.startswith(('Add(','Sub(','Mul(','Div(')):
        op,vs=split(s); a,b=[affine(v,ang) for v in vs]
        if op in ('Add','Sub'):return add(a,b,1 if op=='Add' else -1)
        if not variables(b):return scale(a,b[K] if op=='Mul' else 1/b[K])
        if op=='Mul' and not variables(a):return scale(b,a[K])
        raise ValueError
    def visit(x):
        if isinstance(x,ast.Constant) and type(x.value) in (int,float):return {K:F(str(x.value))}
        if isinstance(x,ast.Name) and re.fullmatch('[a-z]',x.id):return {x.id:F(1)}
        if isinstance(x,ast.UnaryOp) and isinstance(x.op,ast.USub):return scale(visit(x.operand),-1)
        if isinstance(x,ast.BinOp):
            l,r=visit(x.left),visit(x.right)
            if isinstance(x.op,(ast.Add,ast.Sub)):return add(l,r,1 if isinstance(x.op,ast.Add) else -1)
            if isinstance(x.op,ast.Mult):
                if not variables(l):return scale(r,l.get(K,0))
                if not variables(r):return scale(l,r.get(K,0))
            if isinstance(x.op,ast.Div) and not variables(r):return scale(l,1/r[K])
        raise ValueError
    return visit(ast.parse(s,mode='eval').body)

def ground(d,tools=()):
    lines=[];edges=set();circles={};centers={};para=[];perp=[];isos=[];diam=[];tang=[];tris=set()
    def edge(a,b):
        if a!=b:edges.add(''.join(sorted(a+b)))
    for s in d['C']:
        t,v=split(s)
        if t=='Collinear':lines.append(v[0])
        if t=='Cocircular' and len(v)==2:circles[v[0]]=v[1]
        if t=='Shape':
            for e in v:
                if len(e)==2:edge(*e)
            if len(v)==3 and all(len(e)==2 for e in v) and len(set(''.join(v)))==3:
                tris.add(''.join(sorted(set(''.join(v)))))
    facts=sorted(set(s for s in d['T']+d.get('I',[]) if s.count('(')==s.count(')')))
    for s in facts:
        t,v=split(s)
        if t=='IsCentreOfCircle':centers[v[1]]=v[0]
        if t=='IsDiameterOfCircle':diam.append(v)
        if t=='IsTangentOfCircle':tang.append(v)
        if t=='IsMidpointOfLine':lines.append(v[1][0]+v[0]+v[1][1])
        if t=='IsPerpendicularBisectorOfLine':
            lines.append(v[1][0]+v[0][-1]+v[1][1]);perp.append(v);isos.append(v[0][0]+v[1])
        if t=='PerpendicularBetweenLine':perp.append(v)
        if t=='ParallelBetweenLine':para.append(v)
        if t in ['PerpendicularBetweenLine','ParallelBetweenLine']:
            for e in v:edge(*e)
        if t=='IsoscelesTriangle':isos.append(v[0])
        if t=='Equal' and len(v)==2 and all(re.fullmatch(r'LengthOfLine\([A-Z]{2}\)',a) for a in v):
            a,b=[set(z[-3:-1]) for z in v]
            if len(a&b)==1:isos.append(next(iter(a&b))+''.join(sorted(a^b)))
    for ab,c in diam:
        if c in centers:lines.append(ab[0]+centers[c]+ab[1])
    lines=sorted(set(l for l in lines if len(l)==len(set(l)) and len(l)>=3))
    rays=defaultdict(set);between=[];straight=set()
    for l in lines:
        for a,b in pairs(l,2):edge(a,b)
        for a,b,c in pairs(l,3):
            between.append((a,b,c));straight.add(''.join(sorted(a+b+c)))
            rays[a,b].add(c);rays[a,c].add(b);rays[c,a].add(b);rays[c,b].add(a)
    def ray(o,p):return min(rays.get((o,p),set())|{p})
    def A(s):
        a,o,b=s
        return min(ray(o,a),ray(o,b))+o+max(ray(o,a),ray(o,b))
    def linked(a,b):return ''.join(sorted(a+b)) in edges
    def col(a,b,c):return ''.join(sorted(a+b+c)) in straight
    def span(e):
        return set(e).union(*(set(l) for l in lines if set(e)<=set(l)))
    def corners(s):return [A(s[i-1]+x+s[(i+1)%len(s)]) for i,x in enumerate(s)]
    init=[];actions=[];seen=set()
    def emit(label,row,given=False):
        row={x:F(v) for x,v in row.items() if v}
        if not variables(row):return
        z=tuple(sorted(scale(row,1/row[min(variables(row))]).items()))
        if z in seen:return
        seen.add(z);(init if given else actions).append((label,row))
    def eq(label,positive,negative=(),rhs=0):
        row={K:-rhs}
        for x in positive:row[x]=row.get(x,0)+1
        for x in negative:row[x]=row.get(x,0)-1
        emit(label,row)
    for s in facts:
        t,v=split(s)
        if t=='Equal' and len(v)==2 and 'MeasureOfAngle' in s:
            try:emit('given',add(affine(v[0],A),affine(v[1],A),-1),True)
            except (ValueError,SyntaxError,ZeroDivisionError,KeyError):pass
    for t in sorted(tris):
        if t not in straight:eq('triangle',corners(t),rhs=180)
    points=sorted(set(''.join(edges)))
    for a,b,c in sorted(set(between)):
        for o in points:
            if o in (a,b,c) or not linked(b,o) or col(a,b,o):continue
            eq('supplement',[A(a+b+o),A(o+b+c)],rhs=180)
            if linked(a,o) and linked(c,o):
                eq('split',[A(a+o+c)],[A(a+o+b),A(b+o+c)])
                eq('outer_triangle',corners(a+o+c),rhs=180)
    for (a,o,b),(c,p,e) in pairs(sorted(set(between)),2):
        if o==p and len({a,b,c,e})==4 and not col(a,o,c):
            eq('vertical',[A(a+o+c)],[A(b+o+e)]);eq('vertical',[A(a+o+e)],[A(b+o+c)])
    for l,m in perp:
        for o in sorted(span(l)&span(m)):
            for a in sorted(set(l)-{o}):
                for b in sorted(set(m)-{o}):
                    if a!=b:eq('right',[A(a+o+b)],rhs=90)
    def direction(l,o,a):
        if o in l:return 1 if o==l[0] else -1
        u=next(x for x in lines if set(l+o)<=set(x))
        return 1 if (u.index(a)-u.index(o))*(u.index(l[1])-u.index(l[0]))>0 else -1
    for l,m in para:
        for o,p in itertools.product(sorted(span(l)),sorted(span(m))):
            if o==p or not linked(o,p):continue
            for a,b in itertools.product(sorted(set(l)-{o}),sorted(set(m)-{p})):
                if len(set(a+o+p+b))<4:continue
                x,y=A(a+o+p),A(o+p+b)
                if direction(l,o,a)==direction(m,p,b):eq('parallel',[x,y],rhs=180)
                else:eq('parallel',[x],[y])
    for c,vs in sorted(circles.items()):
        for a,b in pairs(vs,2):
            if c in centers:
                o=centers[c]
                if not col(a,o,b) and o not in [a,b] and linked(a,b):
                    isos.append(o+a+b);eq('radius_triangle',corners(o+a+b),rhs=180)
            others=[x for x in vs if x!=a and x!=b and linked(a,x) and linked(b,x)]
            for x,y in pairs(others,2):
                first,second=A(a+x+b),A(a+y+b)
                if (vs.index(a)<vs.index(x)<vs.index(b))==(vs.index(a)<vs.index(y)<vs.index(b)):
                    eq('same_chord',[first],[second])
                else:eq('cyclic',[first,second],rhs=180)
        for ab,n in diam:
            if c==n:
                for x in vs:
                    if x not in ab:eq('diameter',[A(ab[0]+x+ab[1])],rhs=90)
        for ab,n in tang:
            if c==n and c in centers:
                for x in set(ab)&set(vs):
                    eq('tangent',[A(centers[c]+x+ab.replace(x,''))],rhs=90)
    for t in sorted(set(isos)):
        if len(set(t))==3 and not col(*t):
            x,y,z=corners(t);eq('isosceles',[y],[z]);eq('iso_sum',[x,y,z],rhs=180)
    def bisect(o,t):
        a,b,c=t; u,v=A(a+b+o),A(o+b+c)
        eq('bisector',[u],[v]);eq('bisect_sum',[A(t)],[u,v])
    for s in facts:
        t,v=split(s);q=v[0]
        if t=='IsBisectorOfAngle':bisect(q[-1],v[1])
        if t=='IsIncenterOfTriangle':
            z=v[1]
            for i in range(3):bisect(q,z[i-1]+z[i]+z[(i+1)%3])
        if t in ('RightTriangle','IsoscelesRightTriangle'):eq('right',[A(q)],rhs=90)
        if t=='EquilateralTriangle':
            for x in corners(q):eq('equilateral',[x],rhs=60)
        if t in ('Parallelogram','Rhombus','Square','Rectangle'):
            u=corners(q)
            for i in range(4):
                eq('opposite',[u[i]],[u[(i+2)%4]])
                eq('adjacent',[u[i],u[i-1]],rhs=180)
                if t in ('Square','Rectangle'):eq('right',[u[i]],rhs=90)
                if t in ('Rhombus','Square') and linked(q[i],q[(i+2)%4]):bisect(q[(i+2)%4],q[i-1]+q[i]+q[(i+1)%4])
        if t in ('CongruentBetweenTriangle','SimilarBetweenTriangle'):
            for x,y in zip(corners(q),corners(v[1])):eq('match',[x],[y])
    if tools:
        # Retain the original kernel for baseline calls. Each added row has a unique source.
        oriented=set()
        def orient(s):
            if len(set(s))==3 and not col(*s):
                a,o,b=s; oriented.add(ray(o,a)+o+ray(o,b))
        orient(d['q'])
        for s in facts:
            for a in re.findall(r'MeasureOfAngle\(([A-Z]{3})\)',s):orient(a)
        faces=[]
        for st in d['C']:
            t,v=split(st)
            if t!='Shape':continue
            for x,y in zip(v,v[1:]+v[:1]):
                if len(x)==len(y)==2 and x[1]==y[0] and len(v)<=3:orient(x+y[-1])
            if 4<=len(v)<=8 and all(len(x)==2 and x[1]==v[(j+1)%len(v)][0] for j,x in enumerate(v)):
                f=''.join(e[0] for e in v)
                if len(set(f))==len(f):faces.append(f)
        if 'circle' in tools:
            for c,pts in sorted(circles.items()):
                if len(pts)<2 or len(set(pts))!=len(pts):continue
                arcs=['@'+c+x+pts[(j+1)%len(pts)] for j,x in enumerate(pts)]
                def path(x,y):
                    n,m=pts.index(x),pts.index(y)
                    return arcs[n:m] if n<m else arcs[n:]+arcs[:m]
                eq('arc_period',arcs,rhs=360)
                for ab,c0 in diam:
                    if c0==c and set(ab)<=set(pts):eq('semicircle',path(*ab),rhs=180)
                for st in facts:
                    z=re.fullmatch(r'Equal\(MeasureOfArc\(([A-Z])([A-Z])([A-Z])\),([0-9./]+)\)',st)
                    if z and z[1]==c and z[2] in pts and z[3] in pts:
                        try:eq('arc_datum',path(z[2],z[3]),rhs=F(z[4]))
                        except (ValueError,ZeroDivisionError):pass
                    t,v=split(st)
                    if t=='IsMidpointOfArc' and len(v[1])==3 and v[1][0]==c and set(v[0]+v[1][1:])<=set(pts):
                        eq('arc_midpoint',path(v[1][1],v[0]),path(v[0],v[1][2]))
                for x,y in pairs(pts,2):
                    for z in pts:
                        if z in (x,y):continue
                        if linked(x,z) and linked(y,z) or A(x+z+y)==A(d['q']):
                            arc=path(y,x) if pts.index(x)<pts.index(z)<pts.index(y) else path(x,y)
                            eq('inscribed',[A(x+z+y)]*2,arc)
                    if c in centers:
                        o=centers[c]
                        if o in (x,y) or col(x,o,y):continue
                        for l,r in ((x,y),(y,x)):
                            if ray(o,l)+o+ray(o,r) in oriented and ray(o,r)+o+ray(o,l) not in oriented:
                                eq('oriented_center',[A(l+o+r)],path(r,l))
        if 'triangle' in tools:
            for tri in pairs(points,3):
                if col(*tri) or not all(linked(x,y) for x,y in pairs(tri,2)):continue
                eq('triangle_completion',corners(''.join(tri)),rhs=180)
            for a,b,c in sorted(set(between)):
                for o in points:
                    if o in (a,b,c) or col(a,b,o):continue
                    if linked(o,a) and linked(o,c):
                        # Introduce an auxiliary cevian even if it is not a drawn edge.
                        eq('cevian_add',[A(a+o+c)],[A(a+o+b),A(b+o+c)])
                        eq('cevian_left',corners(a+o+b),rhs=180)
                        eq('cevian_right',corners(b+o+c),rhs=180)
        if 'angle' in tools:
            for f in faces:
                if all(ray(x,f[j-1])+x+ray(x,f[(j+1)%len(f)]) in oriented for j,x in enumerate(f)) and not any(col(f[j-1],x,f[(j+1)%len(f)]) for j,x in enumerate(f)):
                    eq('face_sum',corners(f),rhs=180*(len(f)-2))
            for a,o,b in sorted(oriented):
                for c in points:
                    if c in (a,o,b):continue
                    if a+o+c in oriented and c+o+b in oriented:
                        eq('wedge_chain',[A(a+o+b)],[A(a+o+c),A(c+o+b)])
            for o in points:
                seq=sorted({x[0] for x in oriented if x[1]==o}|{x[2] for x in oriented if x[1]==o})
                for a,b,c in pairs(seq,3):
                    if (a+o+b in oriented and b+o+c in oriented and c+o+a in oriented) or (b+o+a in oriented and c+o+b in oriented and a+o+c in oriented):
                        eq('full_turn',[A(a+o+b),A(b+o+c),A(c+o+a)],rhs=360)
        if 'transfer' in tools:
            # Signed ray components. Reversing only one arm takes the supplement.
            adj=defaultdict(list)
            def link(x,y,s=1):adj[x].append((y,s));adj[y].append((x,s))
            for e in sorted(edges):link(e,e[::-1],-1)
            for l in lines:
                for x,y in pairs(l,2):link(l[:2],x+y)
            for x,y in para:link(x,y)
            for st in facts:
                t,v=split(st)
                if t in ('Parallelogram','Rhombus','Square','Rectangle'):
                    a,b,c,e=v[0];link(a+b,e+c);link(b+c,a+e)
                if t in ('MirrorCongruentBetweenTriangle','MirrorSimilarBetweenTriangle'):
                    for x,y in zip(corners(v[0]),corners(v[1][0]+v[1][:0:-1])):eq('mirror',[x],[y])
            ids={};broken=set()
            for orig in sorted(adj):
                if orig in ids:continue
                todo=[(orig,1)]
                while todo:
                    x,sign=todo.pop()
                    if x in ids:
                        if ids[x]!=(orig,sign):broken.add(orig)
                        continue
                    ids[x]=orig,sign
                    todo.extend((y,sign*k) for y,k in adj[x])
            base={}
            for o in points:
                for a,b in pairs([x for x in points if o+x in ids],2):
                    (m,s),(n,t)=ids[o+a],ids[o+b]
                    if m==n or m in broken or n in broken:continue
                    key=tuple(sorted((m,n)));x=A(a+o+b)
                    if key in base:
                        y,sign=base[key]
                        if s*t==sign:eq('direction_transfer',[x],[y])
                        else:eq('direction_flip',[x,y],rhs=180)
                    else:base[key]=(x,s*t)
    actions.sort(key=lambda a:(a[0],expr(a[1])))
    return A(d['q']),init,actions
