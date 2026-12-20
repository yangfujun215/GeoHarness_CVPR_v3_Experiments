"""Produce self-contained tables and check the joint policies against item-level evidence."""
from measure import *
from collections import Counter
from fractions import Fraction
def percent(n,total=2410):return f'{100*n/total:.2f}'
def interval(c):return '$%.2f$ pp $[%.2f,%.2f]$'%tuple(c)
def main():
    m=json.load(open(work/'metrics.json'));z=m['counts']['all']
    direct=json.load(open(work/'direct.json'))
    rows=read(work/'per_item.jsonl')
    assert len(rows)==len(D)==2410
    V={x['id']:x['values'] for x in rows}
    assert all(set(s)<=set(D) for s in O.values())
    for k in ['text','image','swap']:assert z[k]==direct['modes'][k]['ordinary']
    for k in ('parsed','query','stable','strong','screen_parsed','screen_stable'):
        for i,v in V.items():
            assert v[k+'+image']==(v[k] if v[k]!=None else v['image'])
            if v[k]!=None:assert Fraction(v[k])==Fraction(v['parsed'])
        t=m['transitions'][k]
        assert z[k+'+image'][0]==1519+t.get('01',0)-t.get('10',0)
    r=[int(x['id']) for x in rows if x['detail'].get('violations') and x['values']['parsed']]
    violation=Counter(e for x in rows if x['id'] in r for e in x['detail']['violations'])
    report=dict(flagged=len(r),flagged_wrong=sum(not ok(i,V[i]['parsed']) for i in r),violations=violation)
    report['examples']={k:[i for i,v in V.items() if v['screen_stable'] and ok(i,v['image'])==a and ok(i,v['screen_stable'])==b] for k,a,b in [('wins',False,True),('losses',True,False)]}
    report['interaction']=sum((z['aa'][0],z['pp'][0],-z['ap'][0],-z['pa'][0]))/24.1
    (work/'diagnostic.json').write_text(json.dumps(report,indent=2))
    table=work.parent/'tables'
    lines=[]
    for k,name in [('parsed','Replay only'),('screen_parsed','Screen only$^*$'),('query','Goal check'),('stable','Second solve'),('screen_stable','Screen + second'),('strong','Remove layout$^\\dagger$')]:
        hit,n=z[k];t=m['transitions'][k];a=t.get('01',0);b=t.get('10',0)
        lines.append(f"{name} & {n} & {100*hit/n:.1f} & {a} & {b} & {percent(z[k+'+image'][0])}"+r'\\')
    (table/'override.tex').write_text('\n'.join(lines)+'\n')
    c=m['ci']['features1 vs atom']
    statement='Relative to the token-count policy, the image-clustered difference for Qwen is '+interval(c)+'.'
    abstract='Without the image or with an unrelated one, accuracy falls to 41.87\\% or 36.02\\%, respectively.'
    (table/'numbers.tex').write_text('\\newcommand{\\TokenCI}{'+statement+'}\n\\newcommand{\\AbstractVisual}{'+abstract+'}\n')
    print(lines);print(report['flagged'],report['flagged_wrong'],report['violations'],report['interaction'])
if __name__=='__main__':main()
