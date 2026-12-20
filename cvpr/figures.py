"""Original vector illustrations and annotated-track results. Run from project root."""
from pathlib import Path
import sys,json,csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Polygon, FancyArrowPatch
from PIL import Image
from itertools import combinations
p=Path(__file__).resolve().parent
exp=p/'experiments'
dest=p/'figures'
dest.mkdir(exist_ok=True)
sys.path.insert(0,str(p.parent/'src'))
mpl.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none','font.family':'DejaVu Sans',
'mathtext.fontset':'stix','lines.solid_capstyle':'round','svg.hashsalt':'geometry'})
ink='#152640'; muted='#435873'; gray='#738198'; rule='#b6c5d3'; faint='#e1e8ed'; white='white'
blue='#2053a5'; red='#b13a21'; teal='#007469'; gold='#b57313'; purple='#73468f'
def read(f):return json.loads(Path(f).read_text())
def records(f):return {i['id']:i for i in map(json.loads,open(f))}
def canvas(w,h):
    global fig,ax
    fig=plt.figure(figsize=(w/72,h/72))
    ax=fig.add_axes([0,0,1,1],xlim=(0,w),ylim=(h,0));ax.axis('off')
def save(name):
    for ext in ['pdf','svg','png']:
        fig.savefig(dest/(name+'.'+ext),dpi=432,facecolor=white)
    plt.close(fig)
def t(x,y,s,z=8,c=ink,b=False,a='left',rot=0):
    return ax.text(x,y,s,color=c,weight='bold' if b else 'normal',ha=a,va='center',fontsize=z,zorder=12,rotation=rot)
def mid(x,y,s,*a):t(x,y,s,*a,a='center')
def end(x,y,s,*a):t(x,y,s,*a,a='right')
def seg(points,c=ink,l=.85,sty='-',layer=3):
    ax.plot(*np.asarray(points).T,color=c,lw=l,ls=sty,zorder=layer)
def line(x,y,u,v,*args):seg([(x,y),(u,v)],*args)
def sq(x,y,w,h,c,edge='none',lw=.5):
    ax.add_patch(Rectangle((x,y),w,h,fc=c,ec=edge,lw=lw,zorder=2))
def dot(x,y,r=1.5,c=ink,e='none',l=.8,z=6):
    ax.add_patch(Circle((x,y),r,facecolor=c,edgecolor=e,lw=l,zorder=z))
def marker(x,y,c,m='o',r=5,fill=True):
    ax.plot(x,y,marker=m,ms=r,mec=c,mew=.95,mfc=c if fill else white,zorder=8)
def arrow(x,y,u,v,c=muted,l=.85):
    ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',color=c,lw=l,mutation_scale=7.5,shrinkA=0,shrinkB=0,zorder=5))
def polar(o,r,a):
    a=np.deg2rad(a)
    return np.array(o)+r*np.array([np.cos(a),-np.sin(a)])
def arc(o,r,a,b,c,l=1.2,fill=False):
    xy=[polar(o,r,j) for j in np.linspace(a,b,101)]
    if fill:ax.add_patch(Polygon([o,*xy],fc=c,ec='none',alpha=.15,zorder=1))
    seg(xy,c,l)
def sector(o,r,p,q,c,label='',dr=8,sz=8):
    a,b=[np.rad2deg(np.arctan2(o[1]-m[1],m[0]-o[0])) for m in (p,q)]
    b=a+(b-a+180)%360-180
    arc(o,r,a,b,c,1.1,True)
    if label:mid(*polar(o,r+dr,(a+b)/2),label,sz,c,True)
def right(o,p,q,r=5,c=muted):
    u,v=[(m-o)*r/np.linalg.norm(m-o) for m in (p,q)]
    seg([o+u,o+u+v,o+v],c,.75)
def pt(o,name,dx,dy,c=ink):
    dot(*o,1.25,c);mid(o[0]+dx,o[1]+dy,'$'+name+'$',9.6,c)
def panel(x,y,s):t(x,y,s,9,ink,True)
def matrix_columns(xs,ys,subsets,colors):
    for y in ys:line(xs[0]-5,y,xs[-1]+5,y,faint,.5)
    for x,subset,c in zip(xs,subsets,colors):
        if subset:line(x,ys[min(subset)],x,ys[max(subset)],c,1.3)
        for j,y in enumerate(ys):dot(x,y,2.55 if j in subset else 1.75,c if j in subset else '#cbd6e0')
def motivation():
    canvas(240,148)
    panel(0,6,'(a)  Construction'); panel(124,6,'(b)  Parsed incidence')
    line(117,1,117,146,rule,.55)
    o=np.array([55.,71.]); r=44
    A,B,C,D=[polar(o,r,a) for a in (180,0,234,96)]
    dot(*o,r,'none',ink,1,2)
    seg([C,A,D,C]);seg([A,B]);seg([C,B],muted,.8,'--')
    arc(o,r,0,96,teal,2.2)
    right(C,A,B,6)
    sector(C,15,A,D,blue,'42°',10)
    sector(A,15,D,B,teal,'48°',10)
    for v,n,i,j in [(A,'A',-7,1),(B,'B',7,1),(C,'C',-5,6),(D,'D',0,-7),(o,'O',1,7)]:pt(v,n,i,j)
    mid(55,130,r'$\angle ACB=90^\circ$',9.7)
    mid(55,141,r'$\angle DAB=90^\circ-42^\circ=48^\circ$',9.4,teal)
    mid(181,21,r'$\mathrm{Collinear}(ADB)$',9.5,red)
    for x,n in zip((139,181,223),'ADB'):
        line(x,40,x,63,red if n=='D' else rule,.85,'--')
        mid(x,33,'$'+n+'$',9,red if n=='D' else ink)
    line(128,40,234,40,red,1.2)
    arc((181,142),90,60,120,blue,1.3)
    for x in (139,181,223):
        y=142-np.sqrt(90**2-(x-181)**2)
        dot(x,40,2.2,red);dot(x,y,2.2,blue)
    mid(181,73,r'$\mathrm{Cocircular}(O,ABCD)$',9.2,blue)
    mid(181,87,'3 shared points (max. 2)',7.6,red,True)
    line(125,96,237,96,rule,.55)
    mid(181,106,'After merging equal rays',7.6,muted)
    mid(181,119,r'$\angle DAB\ \mapsto\ \angle BAB$',10.3)
    mid(181,138,'Replay accepts 90°',9,red,True)
    save('motivation')
def diagram3849():
    o=np.array([43.,57.]);r=31
    A,B,C,D=[polar(o,r,a) for a in (180,0,64,-44)]
    dot(*o,r,'none',ink,.9,2)
    seg([A,B,C,D,o]);arc(o,r,-44,0,teal,2)
    sector(o,9,B,D,blue);mid(40,73,'44°',7.5,blue,True);seg([(43,67),(49,60)],blue,.65)
    sector(C,13,B,D,teal)
    for v,n,i,j in [(A,'A',-6,1),(B,'B',6,0),(C,'C',2,-6),(D,'D',4,5),(o,'O',-3,-6)]:pt(v,n,i,j)
def diagram41():
    L=np.array([43.,148.]); N=L+[0.,66.]
    M,P=[polar(L,66*np.cos(np.deg2rad(25)),ang) for ang in (-115,-65)]
    seg([L,M,N,P,L,N])
    for v in [M,P]:right(v,L,N,4);sector(L,14,N,v,blue);sector(N,11,L,v,teal)
    arc(L,17,-115,-90,blue,.7)
    for v,n,i,j in [(L,'L',0,-6),(M,'M',-7,0),(N,'N',0,7),(P,'P',7,0)]:pt(v,n,i,j)
    t(61,161,'25°',7.8,blue,True);line(58,161,50,164,blue,.55)
    mid(43,232,r'$\angle MLN=\angle NLP$',8.7)
def pipeline():
    d=read('results/demo41.json')
    a=records(exp/'per_item.jsonl')[3849]
    assert a['values']['image']=='158' and a['values']['screen_stable']=='22'
    assert a['normalized']['C']==['Shape(BCD)','Shape(OBD)','Collinear(AOB)','Cocircular(O,ABCD)']
    assert d['answer']=='130' and len(d['trace'])==7
    canvas(496,241)
    panel(0,6,'(a)  Visual input');t(87,6,'FG-3849',7.6,muted,True)
    t(149,6,'Frozen Qwen3.5-4B',8.7,blue,True)
    arrow(124,6,143,6);arrow(247,6,254,6)
    t(262,6,'Joint closure',8.7,ink,True)
    arrow(332,6,381,6)
    t(390,6,'Override decision',8.7,teal,True)
    line(0,15,495,15,ink,.75)
    diagram3849()
    mid(44,101,r'Find $\angle BCD$',8.6)
    arrow(85,58,98,58)
    t(105,26,'Direct answer',7.8,muted,True)
    t(172,26,r'$d=158^\circ$',10,red)
    line(105,37,225,37,rule,.5)
    t(105,48,'Scene parser',7.8,muted,True)
    t(105,61,r'$\hat C\quad A,O,B$  collinear',8.2)
    t(119,74,r'$A,B,C,D$  on circle $O$',8.2)
    t(105,87,r'$\hat F\quad O$  center,  $\angle BOD=44^\circ$',8.2,blue)
    t(105,101,r'$\hat q\quad \angle BCD$',8.6)
    line(208,26,449,26,gray,.8,'--');arrow(449,26,449,39,gray)
    end(438,21,'fallback',7.2,muted)
    line(228,68,238,68,ink);line(238,49,238,90,ink)
    for y,lab,eq in [(49,'All givens',r'$V(\hat C,\hat F,\hat q)=22^\circ$'),(90,'Text-supported givens',r'$V(\hat C,\hat F_t,\hat q)=22^\circ$')]:
        arrow(238,y,249,y,ink)
        t(256,y-7,lab,7.6,muted,True);t(256,y+6,eq,10,teal)
        line(343,y,353,y,ink)
    line(353,49,353,90,ink);arrow(353,68,365,68,ink)
    for j,s in enumerate(['Screen passes','Matching query','Equal finite values']):
        y=47+13*j
        seg([(372,y),(374,y+2),(378,y-3)],teal,1.35);t(384,y,s,8.1)
    line(369,83,491,83,rule,.6)
    t(371,96,'Use witness',8,teal,True);end(487,95,r'$22^\circ$',13,teal,True)
    line(0,113,495,113,ink,1.15)
    panel(0,125,'(b)  Annotations');t(102,125,'FG-41',7.6,muted,True)
    arrow(134,125,150,125);t(157,125,'Rank four families',8.7,blue,True)
    arrow(249,125,262,125);t(268,125,'Add an equation',8.7,ink,True)
    arrow(354,125,381,125);t(390,125,'Replay the proof',8.7,teal,True)
    line(0,135,495,135,ink,.75)
    diagram41()
    arrow(79,186,91,186)
    t(95,151,'Base solver',7.8,muted,True)
    t(95,166,'6 equations',7.9)
    t(95,181,r'$\angle LNM=65^\circ$',8.6)
    t(95,194,r'$\angle LNP=65^\circ$',8.6)
    t(95,210,r'$\angle MNP$ free',8.3,red)
    arrow(149,186,159,186)
    t(165,150,'Policy logits',7.8,muted,True)
    line(231,158,231,217,gray,.65)
    for j,(name,v) in enumerate(d['scores'].items()):
        y=165+15*j;c=blue if j==2 else gray
        t(165,y,name.capitalize(),7.8,c if j==2 else ink,j==2)
        sq(231+min(v*2.65,0),y-3.4,abs(v)*2.65,6.8,c)
        end(285,y,f'{v:.1f}',7.6,c if j==2 else muted,j==2)
    arrow(290,195,300,195,blue)
    t(305,150,'Adjacent wedges',7.8,muted,True)
    n=np.array([341.,190.])
    for a0 in (25,90,155):seg([n,polar(n,32,a0)],ink)
    for a0,c,label in [(25,teal,'y'),(90,blue,'x')]:
        arc(n,16,a0,a0+65,c,1,True);mid(*polar(n,24,a0+32.5),'$'+label+'$',10,c)
    mid(341,204,r'$\angle MNP=x+y$',9.4,blue)
    arrow(375,182,389,182)
    # Columns in order MNP, LNM, LNP, LMN, MLN, NLP, LPN.
    R=np.array([[1,-1,-1,0,0,0,0],[0,1,0,1,1,0,0],[0,0,0,0,1,-1,0],
                [0,0,0,0,0,1,0],[0,0,0,1,0,0,0],[0,0,1,0,0,1,1],[0,0,0,0,0,0,1]])
    w=np.array([int(i['multiplier']) for i in d['trace']])
    b=np.array([0,-180,0,-25,-90,-180,-90])
    assert d['trace'][0]['eq']=='-LNM-LNP+MNP=0'
    assert list(w@R)==[1,0,0,0,0,0,0] and w@b==-130
    mid(402,147,'$w$',9);mid(441,147,'Rows',7.6,muted,True);mid(482,147,'$b$',9)
    for i,row in enumerate(R):
        y=158+8*i
        end(408,y,str(w[i]).replace('-','−'),7.2,ink)
        for j,v in enumerate(row):
            x=417+j*8
            sq(x-3.6,y-3.6,7.2,7.2,[faint,blue,red][v])
            if v:mid(x,y,'+' if v==1 else '−',6.9,white,True)
        end(491,y,str(b[i]).replace('-','−'),7.2,ink)
    mid(444,222,r'$w^\top R=(e_q^\top,-130)$',9.1,teal)
    mid(444,234,r'$\angle MNP=130^\circ$',10.2,teal)
    line(95,222,375,222,rule,.5)
    t(95,232,'If replay fails, the adaptive policy retries all four families together.',7.65,muted)
    save('pipeline')
def budget():
    d=read('results/budget.json'); canvas(496,168)
    panel(0,6,'(a)  Joint solve with the top k tools')
    panel(193,6,'(b)  All 15 fixed subsets')
    end(495,6,'Additional correct answers above base',7.4,muted)
    line(182,1,182,167,rule,.6)
    y=lambda n:135-(n-1750)*.56
    xs=[44,85,126,167]
    for n in [1750,1800,1850,1900]:
        line(30,y(n),172,y(n),rule,.55,':');end(24,y(n),str(n),7.2,muted)
    for j,(name,c,m,label,sty) in enumerate([('features1',blue,'o','Qwen','-'),('features0',purple,'^','No residual',':'),('basic',teal,'s','Counts','--')]):
        vals=[d[name+'-top'+str(k)][0] for k in range(1,5)]
        ys=[y(i) for i in vals]
        x=[1,52,127][j]
        line(x,24,x+12,24,c,1.3,sty);marker(x+6,24,c,m,4,j==0);t(x+16,24,label,7.25,c)
        seg(list(zip(xs,ys)),c,1.4,sty)
        for i,(x,v,h) in enumerate(zip(xs,vals,ys)):
            marker(x,h,c,m,5-j*.45,j==0)
            if j!=1 and (j==0 or i<3):mid(x+(8 if i<3 and j==0 else -5 if i==0 else 0),h+(10 if j==0 and i<3 else -9),str(v),7.3,c,True)
    for j,x in enumerate(xs):mid(x,146,str(j+1),7.6)
    mid(96,160,'Number of selected families, $k$',7.6,muted)
    sub=[s for k in range(1,5) for s in combinations(range(4),k)]
    gains=[d['only_'+''.join(map(str,s))]-1149 for s in sub]
    assert len(gains)==15 and gains[-1]==758
    xs=np.linspace(242,486,15)
    colors=[blue if 0 in s else gray for s in sub]; colors[-1]=teal
    for i in (4,10,14):
        x=(xs[i-1]+xs[i])/2;line(x,16,x,165,rule,.6,'--')
    for i,j in [(0,3),(4,9),(10,13),(14,14)]:
        mid((xs[i]+xs[j])/2,21,'$k='+str(len(sub[i]))+'$',8.4,ink)
    for n in [0,250,500,750]:
        y=113-n*.094
        line(233,y,495,y,rule,.5,':' if n else '-');end(229,y,str(n),7.1,muted)
    for x,g,c in zip(xs,gains,colors):
        h=.094*g
        sq(x-5.6,113-h,11.2,h,c);mid(x,107-h,str(g),7.1,c,True)
    ys=[124,136,148,160]
    for y,s in zip(ys,['Circle','Triangle','Angle','Transfer']):t(193,y,s,7.5)
    matrix_columns(xs,ys,sub,colors)
    save('budget')
def transitions():
    if (p/"transitions.json").is_file():
        return np.asarray(read(p/"transitions.json"))
    from head import project
    f=np.load('results/renamed.npz')
    ids=f['ids'].tolist()
    pred=records('results/predictions.jsonl')
    old=[pred[i]['chosen'] for i in ids]
    new=np.mean([project(f['h'],np.load(f'weights/features1-{j}.npz')) for j in (11,23,37)],axis=0).argmax(1)
    tr=np.zeros((4,4),int);np.add.at(tr,(old,new),1)
    return tr
def renaming():
    tr=transitions()
    assert tr.sum()==1256 and tr.sum()-tr.trace()==645
    s=read('results/stability.json'); canvas(240,132)
    panel(0,6,'(a)  Qwen actions');panel(133,6,'(b)  Correct answers')
    line(126,1,126,131,rule,.6)
    mid(77,20,'After renaming',7.5,muted)
    for i,name in enumerate(['Circle','Triangle','Angle','Transfer']):
        end(34,45+i*20,name,7.35);mid(47+i*20,30,['Cir.','Tri.','Ang.','Tr.'][i],7.25)
        for j,n in enumerate(tr[i]):
            base=blue if i==j else red
            v=(n/tr.max())**.55
            rgb=1-(1-np.array(mpl.colors.to_rgb(base)))*v
            sq(37.5+20*j,35.5+i*20,19,19,rgb if n else '#f4f6f8')
            mid(47+j*20,45+i*20,str(n),8,white if v>.62 else ink,True)
    mid(61,126,'645 of 1,256 actions changed',7.3,red,True)
    mid(153,20,'Original',7.4,muted);mid(214,20,'Renamed',7.4,muted)
    for j,(k,n,c,v) in enumerate([('features1','Qwen',blue,1770),('basic','Counts',teal,1783),('canonical','Canonical',purple,1742)]):
        r=s[k]['correct'];y=44+j*34
        mid(185,y-11,n,7.6,c,True)
        end(161,y,f'{v:,}',7.6);t(209,y,f'{r:,}',7.6)
        arrow(165,y,205,y,c,.95)
        mid(185,y+8,('−'+str(v-r)) if v!=r else '0',7.4,muted)
    save('renaming')
if __name__=='__main__':
    assert next(r for r in read('results/parse_scored.json') if r['id']==6744)['parsed']=='90'
    motivation();pipeline();budget();renaming()
