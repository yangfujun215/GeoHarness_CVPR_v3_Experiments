"""Visual controls, paired examples and scene interventions."""
import figures as f
from figures import *
from matplotlib.path import Path as Curve
from matplotlib.patches import PathPatch
def effects():
    s=read(exp/'direct.json')['subgroup']
    data=list(csv.DictReader(open(exp/'visual_scores.csv')))
    canvas(496,163)
    panel(0,6,'(a)  Paired correctness across image conditions')
    panel(264,6,'(b)  Accuracy gain with the original image')
    line(254,0,254,163,rule,.65)
    for x,lab,c in [(2,'Both right',blue),(69,'Both wrong',gray),(140,'Gain',teal),(194,'Loss',red)]:
        sq(x,19,9,6,c);t(x+13,22,lab,7.3,muted)
    total=2410; scale=90/total
    assert len(data)==total
    xs=[22,123,224];modes=['text','image','swap']
    pos={}
    for x,k,name in zip(xs,modes,['Text','Original','Other']):
        n=sum(int(r[k]) for r in data)
        pos[k]={1:48,0:58+n*scale}
        mid(x,36,name,7.8,ink,True)
        for val,h,c in [(1,n,blue),(0,total-n,muted)]:
            y=pos[k][val]
            sq(x-3,y,6,h*scale,c)
            mid(x,y-5 if val else 155,f'{h:,}',7.6,c,True)
    for j,k in enumerate(['text','swap']):
        cells=s['all'][k]['cells']
        for a,b in [(1,1),(0,0),(1,0),(0,1)]:
            value=cells[str(a)+str(b)]
            assert value==sum(int(r[k])==a and int(r['image'])==b for r in data)
            l,r=(a,b) if j==0 else (b,a)
            x1,x2=xs[j]+3,xs[j+1]-3
            v,u=modes[j:j+2]
            y1=pos[v][l]+(cells[str(a)+'1'] if j==0 else cells['1'+str(b)])*scale*(1-r)
            y2=pos[u][r]+(cells['1'+str(b)] if j==0 else cells[str(a)+'1'])*scale*(1-l)
            h=value*scale
            c={(1,1):blue,(0,0):gray,(0,1):teal,(1,0):red}[a,b]
            knots=[(x1,y1),(x1+45,y1),(x2-45,y2),(x2,y2),(x2,y2+h),(x2-45,y2+h),(x1+45,y1+h),(x1,y1+h),(x1,y1)]
            f.ax.add_patch(PathPatch(Curve(knots,[1,4,4,4,2,4,4,4,79]),facecolor=c,edgecolor=c,lw=.5,alpha=.37 if a!=b else .19,zorder=1))
            q=.5 if a==b else (.16 if j==0 else .84)
            w=3*q*(1-q)
            x=(1-q)**3*x1+q**3*x2+w*((1-q)*(x1+45)+q*(x2-45))
            y=y1+(y2-y1)*(q*q*(3-2*q))+h/2
            label=('+' if a<b else '−' if a>b else '')+str(value)
            mid(x,y-7 if a>b else y,label,7.35,c if a!=b else ink,True)
    for x,c,m,name in [(268,blue,'o','vs. text only'),(360,purple,'s','vs. other image')]:
        marker(x,22,c,m,4.5,m=='o');t(x+7,22,name,7.6,c)
    x=lambda n:320+4*n
    for n in (0,10,20,30):
        line(x(n),32,x(n),133,rule,.6,':');mid(x(n),141,str(n),7.2,muted)
    for j,(key,name) in enumerate([('all','All'),('clean','Dev-disjoint'),('GeoQA','GeoQA'),('Geometry3k','Geometry3K')]):
        y=39+26*j
        t(264,y+4,name,7.5,ink,j==0)
        for b,k,c,m in [(0,'text',blue,'o'),(1,'swap',purple,'s')]:
            a,l,r=s[key]['ci']['image vs '+k];h=y+b*9
            line(x(l),h,x(r),h,c,1.1)
            for v in [l,r]:line(x(v),h-2,x(v),h+2,c,.8)
            marker(x(a),h,c,m,4.2,not b)
            end(494,h,f'{a:+.2f}',7.4,c,j==0)
    mid(387,155,'Paired difference (percentage points)',7.7,muted)
    save('effects')
def picture(i,x,y,w,h):
    im=Image.open(exp/'images'/f'{i}.png')
    scale=min(w/im.width,h/im.height)/2
    a,b=im.width*scale,im.height*scale
    f.ax.imshow(im,extent=(x-a,x+a,y+b,y-b),aspect='auto',interpolation='none')
def examples():
    canvas(496,172)
    z=records(exp/'per_item.jsonl')
    src={r['id']:r for r in read(exp/'manifest.json')}
    ref={int(i['id']):int(float(i['gold'])) for i in csv.DictReader(open(exp/'visual_scores.csv'))}
    for j,(i,title,q,sol) in enumerate([(3021,'Image corrects the answer',r'$\angle ABC=70^\circ,\quad \angle CDA=?$',r'$180^\circ-70^\circ=110^\circ$'),(3849,'Image introduces an error',r'$\angle BOD=44^\circ,\quad \angle BCD=?$',r'$44^\circ/2=22^\circ$'),(2925,'All answers agree',r'$\angle BCD=80^\circ,\quad \angle DAB=?$',r'$180^\circ-80^\circ=100^\circ$')]):
        x=169*j
        if j:line(x-6,1,x-6,170,rule,.65)
        panel(x,6,'('+chr(97+j)+')  '+title)
        mid(x+78,22,q,9.7)
        other=src[i]['other']
        for a,k,tag in [(38,i,'Original'),(120,other,'Other')]:
            picture(k,x+a,65,73,64)
            mid(x+a,105,tag+'  '+str(k),7.5,muted)
        arrow(x+75,66,x+83,66,gray,.65)
        line(x+1,114,x+155,114,rule,.5)
        for col,(k,label) in enumerate([('text','Text'),('image','Original'),('swap','Other')]):
            v=int(z[i]['values'][k]);good=v==ref[i];u=x+26+col*52
            mid(u,124,label,7.55,muted)
            mid(u-3,138,str(v)+'°',9.1,teal if good else red,True)
            if good:seg([(u+11,138),(u+13,140),(u+17,135)],teal,1.15)
            else:
                line(u+11,136,u+16,141,red,1.1);line(u+11,141,u+16,136,red,1.1)
        line(x+1,149,x+155,149,rule,.5)
        t(x+9,161,'Reference',7.55,muted,True);mid(x+102,161,sol,9.6)
    save('examples')
def repair():
    z=read(exp/'metrics.json')['counts']['all']
    l=read(exp/'layout.json')
    canvas(240,158)
    panel(0,6,'(a)  Fact effects');panel(98,6,'(b)  Layout replacements')
    line(92,0,92,157,rule,.6)
    t(0,21,'Correct answers (%)',7.5,muted)
    for v in (0,20,40,60,80):
        y=119-v
        line(15,y,86,y,rule,.5,':');end(12,y,str(v),7,muted)
    for j,k,c,m,name in [(0,'p',blue,'o','Parsed layout'),(1,'a',teal,'s','Gold layout')]:
        vs=[z[k+b][0]/24.1 for b in 'pa']
        ys=[119-v for v in vs]
        line(30,ys[0],73,ys[1],c,1.5)
        for x,v,y in zip([30,73],vs,ys):marker(x,y,c,m,4.7,j==0);mid(x,y-8,f'{v:.1f}',7.3,c,True)
        mid(51,ys[0]+9,name,7.35,c)
    mid(30,139,'Parsed',7.3,muted);mid(73,139,'Gold',7.3,muted);mid(51,151,'Source of facts',7.5,ink)
    # Horizontal subset matrix with correct counts and exact denominators.
    for x,name in [(106,'F'),(119,'L'),(132,'C')]:mid(x,22,name,7.6,ink,True)
    end(239,22,'Correct / returned',7.5,muted)
    for j,mask in enumerate([0,1,2,4,3,5,6,7]):
        y=35+j*14.8; a,n=l[str(mask)]
        col=teal if mask==7 else blue if mask else gray
        ids=[i for i in range(3) if mask&(1<<i)]
        if ids:line(106+13*min(ids),y,106+13*max(ids),y,col,1.25)
        for k in range(3):dot(106+13*k,y,2.5 if k in ids else 1.7,col if k in ids else '#cbd6e0')
        sq(142,y-3.4,n*.031,6.8,faint);sq(142,y-3.4,a*.031,6.8,col)
        end(239,y,f'{a}/{n}',7.4,col,mask in (0,7))
    save('repair')
if __name__=='__main__':
    effects();examples();repair()
