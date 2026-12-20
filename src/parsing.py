import re,json
def extract(raw):
    s=raw.replace('$','').replace('**','').replace('\\(','').replace('\\)','')
    s=re.sub(r'\\(?:d?frac)\{(-?\d+)\}\{(\d+)\}',r'\1/\2',s)
    pat=r'([-+]?\d+(?:\.\d+)?(?:/\d+)?)'
    final=re.findall(r'(?i)\bfinal(?: answer)?\s*[:：]\s*(?:\\boxed\{)?\s*'+pat,s)
    boxes=re.findall(r'\\boxed\{\s*'+pat+r'(?:\^?\\circ|°)?\s*\}',s)
    num=re.fullmatch(r'\s*'+pat+r'\s*(?:°|degrees?|度|\^?\\circ)?[.。]?\s*',s)
    return final[-1] if final else boxes[-1] if boxes else num[1] if num else None
def normalize(raw):
    x=json.loads(raw[raw.index('{'):raw.rindex('}')+1])
    d={'q':re.sub('[^A-Z]','',x['q']),'C':[],'T':[],'I':[]}
    if len(d['q'])!=3 or len(set(d['q']))!=3:raise ValueError('target')
    for a in x['C']+x.get('T',[]):
        s=a.replace(' ','')
        if len(s)>160 or not re.fullmatch(r'[a-zA-Z0-9_(),.*/+\-]+',s):continue
        if s.startswith('Collinear('):s=s.replace(',','')
        if s.startswith('Cocircular('):s=s[:13]+s[13:].replace(',','')
        if s.startswith(('Collinear(','Cocircular(','Shape(')):d['C'].append(s)
        else:d['T'].append(s)
    return d
