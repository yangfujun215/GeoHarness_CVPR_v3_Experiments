from measure import *
from parsing import extract
import re
def explicit(text):
    m=re.search(r'(?im)^\s*FINAL\s*[:：]\s*([+-]?[0-9]+(?:\.[0-9]+)?(?:/\d+)?)\s*(?:°|度)?[.。]?\s*\Z',text)
    return m[1] if m else None
def run(kinds):
    a=check_files(kinds)
    val={k:{i:extract(x['raw']) for i,x in z.items()} for k,z in a.items()}
    v={k:{i:explicit(x['raw']) for i,x in z.items()} for k,z in a.items()}
    s={'modes':{},'subgroup':{}}
    for k in kinds:
        s['modes'][k]={'ordinary':summarize(D,val[k]),'strict':summarize(D,v[k]),'generated':sum(z['tokens'] for z in a[k].values())}
    for code,ids in [('all',list(D)),('GeoQA',[i for i in D if D[i]['source']=='GeoQA']),('Geometry3k',[i for i in D if D[i]['source']=='Geometry3k']),('clean',[i for i in D if i not in O['dev_overlap']])]:
        z={}
        for k in kinds[1:]:
            shared=[i for i in ids if val[k][i]!=None and val['image'][i]!=None]
            z[k]=dict(n=len(shared),orig=summarize(shared,val['image'])[0],alt=summarize(shared,val[k])[0],cells=collections.Counter(str(int(ok(i,val[k][i])))+str(int(ok(i,val['image'][i]))) for i in ids))
        z['ci']=boot(ids,val,[('image',k) for k in kinds[1:]])
        s['subgroup'][code]=z
    s['cases']={}
    if 'swap' in a:
        for i in D:
            flag=''.join(str(int(ok(i,val[k][i]))) for k in kinds)
            if all(v[k][i]!=None for k in kinds) and len(M[i]['text'])<60:s['cases'].setdefault(flag,[]).append(i)
    (work/'direct.json').write_text(json.dumps(s,indent=1))
    print(s['modes'],s['subgroup']['all'])
if __name__=='__main__':run(['image','text'] if len(sys.argv)>1 else ['image','text','swap'])
