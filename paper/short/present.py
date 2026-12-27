"""Render both texts' tables and vector figures from small, checked CSV files."""
from pathlib import Path
import csv
import os
import numpy as np

P = Path(__file__).resolve().parent
D = P/'data'
OUT = P/'figures'
os.environ.setdefault('SOURCE_DATE_EPOCH','1798387200')
os.environ.setdefault('MPLCONFIGDIR',str(P.parent.parent/'.work'/'short_mpl'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, patches, text

ink='#142D43'
gray='#496074'
teal='#006E6C'
rust='#B9451B'
blue='#315994'
wash='#E6F5F1'
pale='#FBECE4'
grid='#CED9DF'


def read(name, **conditions):
    with (D/f'{name}.csv').open(newline='') as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k,v in conditions.items())]


def v(rows,key):
    return np.array([float(r[key]) for r in rows])


def panel():
    return [('tinyone',read('tiny',split='books',layer=1)),
            ('tinyfour',read('tiny',split='books',layer=4)),
            ('extra',read('tiny',split='match')),
            ('deep',read('olmoe',model='0924-GPU')),
            ('sept',read('olmoe',model='0924-CPU')),
            ('jan',read('olmoe',model='0125-CPU')),
            ('grid',read('grid'))]


def exact():
    data = {}
    for key,rows in panel():
        a,g,m = [v(rows,k) for k in ('floor','gap','lost')]
        assert len(set((r['book'],r.get('layer'),r.get('batch')) for r in rows)) == len(rows)
        assert (m == a+g).all() and (v(rows,'swaps') == g).all()
        assert len(rows) == dict(tinyone=512,tinyfour=512,extra=704,deep=704,
                                 sept=44,jan=44,grid=704)[key]
        if key != 'grid':
            assert v(rows,'fixed').min() == 1
            viable = v(rows,'unique') == 1
            data[key+'common'] = str(viable.sum())
            data[key+'commonpos'] = str((viable & (g>0)).sum())
            data[key+'strictmean'] = f'{g[viable].mean():.2f}'
            data[key+'strictfloor'] = f'{a[viable].mean():.2f}'
            data[key+'strictlost'] = f'{m[viable].mean():.2f}'
        data[key+'n'] = str(len(rows))
        data[key+'positive'] = str((g>0).sum())
        data[key+'free'] = str((a == 0).sum())
        data[key+'freepos'] = str(((a == 0)&(g > 0)).sum())
        data[key+'floor'] = f'{a.mean():,.2f}'
        data[key+'mean'] = f'{g.mean():.2f}'
        data[key+'lost'] = f'{m.mean():,.2f}'
    for d in (8,36,72):
        rows = read(f'trials_{d}')
        assert len(rows)==704 and {(int(x['book']),int(x['batch'])) for x in rows} == set(
            (j,t) for j in range(44) for t in range(16))
        assert all(int(x['slack'])==d and int(x['rounds'])==24 for x in rows)
        base,full = v(rows,'bound'),v(rows,'tightened')
        assert (full>=base).all() and (base>=0).all()
        assert len({x['book'] for x in rows if int(x['tightened'])>0})==44
        data[f'cap{d}floor'] = f"{v(rows,'floor').mean():.2f}"
        data[f'cap{d}base'] = str((base>0).sum())
        data[f'cap{d}full'] = str((full>0).sum())
        data[f'cap{d}mean'] = f'{full.mean():.2f}'
    for split in ('match','books'):
        for row in read('quality_summary',split=split):
            for kind in ('point','lo','hi','lower'):
                x = float(row[kind])
                data[split+row['metric']+kind] = f'{x:.6f}'
                if row['metric'].startswith('diff'):
                    data[split+row['metric']+kind+'micro'] = f'{x*1e6:+.2f}'
    assert data['deepfree']=='425' and data['deepfreepos']=='422'
    assert data['extracommon']=='697' and data['extracommonpos']=='697'
    assert data['cap72full']=='613' and data['cap36full']=='685'
    assert data['matchdiffpoint']=='0.000326'
    with (D/'results.tex').open('w') as f:
        print('% Generated from the paired evidence CSV files by present.py.',file=f)
        for k,s in data.items():
            print(r'\expandafter\def\csname val.'+k+r'\endcsname{'+s+'}',file=f)


def style(zh):
    plt.rcdefaults()
    cjk = 'WenQuanYi Micro Hei' if Path('/usr/share/fonts/truetype/wqy/wqy-microhei.ttc').exists() else 'Noto Sans CJK SC'
    plt.rcParams.update({'font.family':cjk if zh else 'DejaVu Sans',
        'font.size':8.25,'text.color':ink,'axes.labelcolor':ink,'axes.linewidth':.6,'axes.axisbelow':True,
        'xtick.color':gray,'ytick.color':gray,'axes.edgecolor':grid,'axes.spines.top':False,
        'axes.spines.right':False,'xtick.major.size':0,'ytick.major.size':0,'xtick.major.pad':3,
        'ytick.major.pad':3,'axes.titlesize':8.8,'axes.titleweight':'bold','axes.titlecolor':ink,
        'legend.frameon':False,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
    return lambda en,cn:cn if zh else en


def save(fig, base, zh):
    if zh and 'WenQuanYi Micro Hei' in plt.rcParams['font.family']:
        for obj in fig.findobj(text.Text):
            if any(ord(s) > 0x3000 for s in obj.get_text()):
                obj.set_weight('normal')
            elif obj.get_weight() in ('bold','semibold',700):
                obj.set_family('DejaVu Sans')
    name = base+('_zh' if zh else '')
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT/(name+'.pdf'), bbox_inches='tight', pad_inches=.024,metadata={'Creator':'Matplotlib'})
    plt.close(fig)


def example(zh):
    s = style(zh)
    fig=plt.figure(figsize=(3.24,1.64))
    a=fig.add_axes([0,0,1,1])
    a.set(xlim=(0,240),ylim=(0,120))
    a.axis('off')
    p = np.array([[30,29,31,10],[10,14,36,40]])
    assert (p.sum(1) == 100).all()
    assert np.array_equal(np.sort(np.argsort(p+[3,3,0,0])[:,-2:]),[[0,1],[2,3]])
    def label(x,y,t,col=ink,sz=8.5,b=False,ha='center'):
        a.text(x,y,t,color=col,va='center',ha=ha,fontsize=sz,weight='bold' if b else 'normal')
    a.plot([1,239],[102,102],color=grid,lw=.6)
    a.plot([1,239],[65,65],color=grid,lw=.6)
    label(23,112,s('Token','词元'),gray,8)
    for i,h in enumerate('ABCD'):
        label(71+47*i,112,h,gray,8.5,True)
    for r,y in enumerate([92,75]):
        label(23,y,str(r+1),ink,8.5,True)
        for j,q in enumerate(p[r]):
            win = j == p[r].argmax()
            x=71+47*j
            if win:
                a.add_patch(patches.FancyBboxPatch((x-17,y-7),34,14,boxstyle='round,pad=.0,rounding_size=2',
                                                    fc=wash,ec='none'))
            label(x,y,f'{q/100:.2f}',teal if win else ink,8.5,win)
    label(51,54,s('Shared bias','共享偏置'),ink,8.6,True)
    label(189,54,s('One swap','交换一次'),ink,8.6,True)
    for r,y in enumerate([33,11]):
        for h,seq in enumerate([['AB','CD'][r],['AC','BD'][r]]):
            base=h*138
            label(base+13,y,str(r+1),gray,8.3)
            for j,c in enumerate(seq):
                cx=base+44+32*j
                moved = j!=r
                win = c=='CD'[r]
                col=teal if win else (rust if not h and moved else ink)
                fill=wash if win else (pale if not h and moved else '#F1F4F6')
                a.add_patch(patches.FancyBboxPatch((cx-14,y-8.7),28,17.4,boxstyle='round,pad=0,rounding_size=2',
                                                    fc=fill,ec=col if moved else 'none',lw=.8))
                label(cx,y,c,col,9.3,True)
    a.annotate('',xy=(138,22),xytext=(102,22),
               arrowprops=dict(arrowstyle='-|>',mutation_scale=12,lw=1.2,color=gray))
    label(120,34,'B ↔ C',gray,7.35,True)
    save(fig,'swap',zh)
def evidence(zh):
    s=style(zh)
    fig,(a,b)=plt.subplots(1,2,figsize=(6.64,2.22),gridspec_kw={'width_ratios':[1,1.44],'wspace':.34})
    tiny=read('tiny',split='match')
    x,y=v(tiny,'floor'),v(tiny,'lost')
    mx=50*np.ceil(max(y)/50)
    a.set(xlim=(-12,mx+3),ylim=(-5,mx+3),xlabel=s('Unrestricted minimum','自由分派最少丢失数'),
          ylabel=s('Misses with a bias','共享偏置丢失数'))
    step=100 if mx>350 else 75
    a.set_xticks(np.arange(0,mx+1,step))
    a.set_yticks(np.arange(0,mx+1,step))
    a.plot([0,mx],[0,mx],ls=(0,(3,2)),lw=.84,c=gray)
    a.scatter(x,y,s=6,color=teal,alpha=.38,linewidths=0)
    a.text(.96,.09,s('Equal misses','丢失数相同'),transform=a.transAxes,ha='right',fontsize=7.8,color=gray)
    a.annotate('',xy=(.65*mx,.65*mx-2),xytext=(.73*mx,.20*mx),
               arrowprops=dict(arrowstyle='->',lw=.65,color=gray))
    a.set_title(s('A   TinyMoE, layer 4','A   TinyMoE 第 4 层'),loc='left',pad=7)
    b.set_title(s('B   OLMoE, all 16 layers','B   OLMoE 全部 16 层'),loc='left',pad=7)
    rows = read('olmoe',model='0924-GPU')
    deep=np.array([[int(r['gap']) for r in rows if int(r['layer']) == z] for z in range(1,17)])
    assert deep.shape == (16,44)
    # Deterministic horizontal spreading for repeated values. Y is never jittered.
    for j,yy in enumerate(deep,1):
        dx=np.zeros(44)
        bins=yy//6
        for q in np.unique(bins):
            loc=np.flatnonzero(bins==q)
            dx[loc]=np.linspace(-.23,.23,len(loc)) if len(loc)>1 else 0
        b.scatter(j+dx,yy,s=5.8,c=blue,alpha=.30,linewidths=0,label=s('Book','单本') if j==1 else None)
    b.scatter(np.arange(1,17),deep.mean(1),s=20,c=rust,marker='D',label=s('Mean','均值'),
              edgecolor='white',linewidth=.5,zorder=4)
    b.set(xlabel=s('Layer','层号'),ylabel=s('Excess misses','额外丢失数'),xticks=np.arange(1,17),
          xlim=(.4,16.6),ylim=(-6,280),yticks=[0,50,100,150,200,250])
    b.tick_params(axis='x',labelsize=7.65)
    b.legend(loc='upper left',ncol=1,handletextpad=.15,handlelength=1.3,borderaxespad=.2,fontsize=7.8)
    for ax in (a,b):
        ax.grid(axis='y',color=grid,lw=.45)
    save(fig,'records',zh)


def forest(zh):
    s=style(zh)
    fig,ax=plt.subplots(figsize=(3.14,1.52))
    rows=[('match','diff',s('44 books','追加 44 本')),('match','restricted',s('Unique only','仅唯一解')),
          ('books','diff',s('32 books','原 32 本')),('match','last',s('Last token','段末位置'))]
    ax.axvline(0,color=gray,lw=.8,ls=(0,(3,2)))
    for i,(split,metric,lab) in enumerate(rows):
        row,=read('quality_summary',split=split,metric=metric)
        pt,lo,hi=[float(row[k])*1000 for k in ('point','lo','hi')]
        ax.errorbar(pt,3-i,xerr=[[pt-lo],[hi-pt]],fmt='D' if i==0 else 'o',
                    markersize=4.8,color=teal if i<2 else blue,lw=1.15,capsize=2.5,
                    markeredgecolor='white',markeredgewidth=.55)
    ax.set(yticks=[3,2,1,0],yticklabels=[r[2] for r in rows],ylim=(-.55,3.52),
           xlim=(-1.1,1.28),xticks=[-1,-.5,0,.5,1])
    ax.grid(axis='y',color=grid,lw=.4)
    ax.set_xlabel(s(r'Score minus First ($10^{-3}$ nats/token)',r'Score 减 First（每词元 $10^{-3}$ 纳特）'))
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='x',labelsize=7.9)
    save(fig,'nll',zh)


if __name__=='__main__':
    exact()
    for edition in (False,True):
        example(edition)
        evidence(edition)
        forest(edition)
