"""Build the technical appendix from existing tables and the two archived examples."""
from hashlib import sha256
import csv
import numpy as np

from balance import degrees, dyadic, require, slack
from check_bounds import confirm
from present import P, D, read, v, panel, style, save, plt, teal, rust, blue, ink, gray, grid

TABLES=P.parent.parent/'tables'
UPSTREAM = ('past_depth','past_slot_summary','past_slot_paired','past_slot_diagnostics',
            'past_ep_full_summary','past_books_l3_locked_summary','past_anchor_quality_books',
            'past_price_real_summary','past_price_holdout_summary','past_slack_summary',
            'past_slot_books','past_ep_full_batches','past_books_l3_locked_streams','past_ep_summary')
data={}


def older(name, **kwargs):
    assert 'past_'+name in UPSTREAM
    with (TABLES/f'past_{name}.csv').open(newline='') as src:
        return [r for r in csv.DictReader(src) if all(r[k]==str(y) for k,y in kwargs.items())]


def bi(en,zh):
    return r'\bi{'+en+'}{'+zh+'}'


def line(*cells):
    return ' & '.join(str(a) for a in cells)+r'\\'+'\n'


def math(s):
    return '$'+str(s)+'$'


def case():
    with np.load(D/'example.npz') as z:
        p,f,x,b,denied = z['p'],z['first'],z['x'],z['b'],z['denied']
    q,bits=dyadic(p)
    c,n,u=degrees(x,f)
    confirm(q,f,792,b,denied,read('trials_72')[0])
    require(bits==33,'scale')
    fields = (c,n,u,c-u,n-u,(c-n).clip(0),np.minimum(c,n)-u)
    data['Ledger']=''.join(line(i,*(int(t[i]) for t in fields)) for i in range(8))
    data['Totals']=line(bi('Total','合计'),*(f'{int(t.sum()):,}' for t in fields))
    require(slack(c,720,u,8)==0,'count example')
    require(sorted((np.minimum(c,728)-u).tolist())==[0,0,0,0,0,9,24,54],'deficit example')
    a=1405
    i=int(f[a])
    require(i==7 and denied[a] and not x[a,i],'target')
    data['Raw']=line(bi('Expert','专家'),*list(range(8)))+r'\midrule'+'\n'
    data['Raw']+=line(bi('Score','分数'),*(f'{v:.6f}' for v in p[a]))
    data['Raw']+=line('$U_{7j}$',*(f'{v/(1<<bits):.6f}' for v in b[i]))
    failed=[]
    for j in range(7):
        start=q[a,i]-q[a]
        start[j]=b[i,j]
        z=(start[:,None]+b).min(0)
        if j==4:
            require(z[4]==1548649856,'relative closure')
        t=0
        while z[i]>=0 and t<24:
            s=q+z
            r=np.sort(s,axis=1)
            limits=np.where(s>=r[:,6,None],r[:,5,None],r[:,6,None])-q
            step=np.minimum(z,np.sort(limits,axis=0)[792])
            z=(step[:,None]+b).min(0)
            t+=1
        require(z[i]<0,'branch')
        failed.append((t,int(z[i])))
    data['Branch']=line(bi('Exception','例外专家'),*list(range(7)))+r'\midrule'+'\n'
    data['Branch']+=line(bi('Rounds','轮数'),*(r[0] for r in failed))
    data['Branch']+=line(r'$2^{33}z_7$',*(math(r[1]) for r in failed))
    require([k for k,_ in failed]==[1,2,2,2,5,1,1],'example rounds')
    direct=(q-b[:,f].T>q[np.arange(len(f)),f,None]).sum(1)>=2
    require(np.bincount(f[direct],minlength=8).tolist()==[0,0,0,0,0,0,6,0],'low rivals')
    require(np.bincount(f[denied],minlength=8).tolist()==[1,0,0,0,0,0,48,4],'R')
    must=[int(((f!=j)&((q+b[j]>=q[:,j,None]).sum(1)<=2)).sum()) for j in range(8)]
    require(must==[0,113,43,111,124,2,0,0],'P')


def degeneracy():
    names = ['Tiny L1 (32)','Tiny L4 (32)','Tiny L4 (44)','OLMoE 0924 GPU','0924 CPU L1','0125 CPU L1']
    s=''
    for (_,rows),name in zip(panel()[:-1],names,strict=True):
        unique=v(rows,'unique')>0
        excess=v(rows,'gap')>0
        s+=line(name,len(rows),int(unique.sum()),int(v(rows,'mask_fixed').sum()),int(v(rows,'fixed').sum()),
                int((unique & excess).sum()),int(excess.sum()))
    data['Degenerate']=s
    s=''
    g=[*older('price_real_summary',panel='all'),*older('price_holdout_summary',panel='all')]
    for name,r in zip(names[:3],g,strict=True):
        s+=line(name,*(r[k] for k in ['n','grid16','grid20','grid24','grid40','real']))
    data['GridFeasible']=s


def count_bound():
    s=''
    rows=read('tiny',split='match')
    for d,total in [(8,273),(36,6320),(72,18608)]:
        require(v(read(f'trials_{d}'),'newly').sum()==total,'new exclusions')
    keep=v(rows,'unique')==1
    assert keep.sum()==697
    for r in older('slack_summary',real=1):
        d=int(r['slack'])
        k= 'gap' if d==0 else f'd{d}'
        if d<=16:
            b=v(rows,k)[keep]
            assert abs(b.mean()-float(r['mean']))<1e-6 and (b>0).sum()==int(r['positive'])
        if d not in (8,36,72):
            simple=strong='--'
        else:
            trials=read(f'trials_{d}')
            assert all((a['book'],a['batch'])==(b['book'],b['batch']) for a,b in zip(trials,rows,strict=True))
            simple=int((v(trials,'bound')[keep]>0).sum())
            strong=int((v(trials,'tightened')[keep]>0).sum())
        s+=line(d,d+720,r['positive'],r['books'],f"{float(r['mean']):.2f}",
                f"{float(r['median']):.0f}",simple,strong)
    data['Slacks']=s


def brackets():
    s=''
    for cap in (728,756,792):
        rows=read('brackets',cap=cap)
        earlier=read(f'trials_{cap-720}')
        assert len(rows)==704 and all((a['book'],a['batch'],a['floor'],a['lower'])==
               (b['book'],b['batch'],b['floor'],b['tightened']) for a,b in zip(rows,earlier,strict=True))
        lo,hi=v(rows,'lower'),v(rows,'upper')
        floor=v(rows,'floor')
        require(np.array_equal(v(rows,'missed')-floor,hi) and (hi>=lo).all(),'cap interval')
        require((hi>lo).all() and (hi>0).all(),'open interval')
        if cap==792:
            require((floor[0],lo[0],hi[0])==(59,5,81),'batch bracket')
        s+=line(cap,f'{floor.mean():.2f}',f'{lo.mean():.2f}',f'{hi.mean():.2f}',
                f'{(hi-lo).mean():.2f}',f'{np.median(hi-lo):.0f}',int((hi-lo).min()),int((hi-lo).max()))
    data['Brackets']=s


def layers():
    s=''
    for j in range(1,17):
        rows=read('olmoe',model='0924-GPU',layer=j)
        gridrows=read('grid',layer=j)
        assert len(rows)==len(gridrows)==44 and [r['doc'] for r in rows]==[r['doc'] for r in gridrows]
        forced=v(rows,'floor')
        lost=v(rows,'lost')
        free=forced==0
        gap=v(rows,'gap')
        gridgap=v(gridrows,'gap')
        assert (gap>=0).all() and np.array_equal(lost-forced,gap)
        s+=line(j,f'{forced.mean():,.2f}', f'{lost.mean():,.2f}', f'{gap.mean():.2f}',
                f'{int(gap.min())}--{int(gap.max())}',int((gap>0).sum()),int(v(rows,'unique').sum()),
                f'{(free&(gap>0)).sum()}/{int(free.sum())}' if free.any() else '--',
                f'{gridgap.mean():.2f}',int((gridgap>0).sum()))
    records=read('olmoe',model='0924-GPU')
    require(tuple(int(v(records,k).sum()) for k in ('lost','floor','gap'))==(175471,120760,54711),
            'OLMoE decomposition')
    data['Layers']=s
def one(items):
    require(len(items)==1,'non-singleton')
    return items[0]


def outcomes():
    s=''
    deltas=[]
    docs=[]
    for panel_name,n in [('books',32),('match',44)]:
        pair=[older('anchor_quality_books',split=panel_name,plan=p) for p in ('score','first')]
        for rows in pair:
            require([int(r['j']) for r in rows]==list(range(n)),'book IDs')
        ids=[r['doc'] for r in pair[0]]
        require(ids==[r['doc'] for r in pair[1]],'paired books')
        docs.extend(ids)
        data['Ids'+panel_name.title()]=', '.join(ids)
        for rows,expect in zip(pair,([30,31] if n==32 else [39,41])):
            passed=(v(rows,'delta_acc')>=-.01)&(v(rows,'delta_nll')<=.005)
            require(np.array_equal(passed,v(rows,'eligible')) and passed.sum()==expect,'quality screen')
        raw=read('quality',split=panel_name)
        diff=v(raw,'diff').reshape(n,16).mean(1)
        require(np.allclose(diff,v(pair[0],'nll')-v(pair[1],'nll'),rtol=0,atol=1e-12),'NLL pairs')
        deltas.append(diff*1000)
    require(len(set(docs))==76 and sorted(docs,key=lambda x:sha256(('past-v1/'+x).encode()).hexdigest())==docs,
            'document order')
    for metric,en,zh in [('diff','All positions','全部位置'),('restricted','Unique optima','唯一解子集'),
                         ('early','Positions 1--48','位置 1--48'),('late','Positions 49--96','位置 49--96'),
                         ('last','Position 96','位置 96')]:
        cells=[]
        for split in ('books','match'):
            row=one(read('quality_summary',metric=metric,split=split))
            val=lambda k:f"{float(row[k])*1000:.3f}"
            cells.extend([math(val('point')),math('['+val('lo')+', '+val('hi')+']'),row['positive']])
        s+=line(bi(en,zh),*cells)
    data['Outcomes']=s
    return deltas


def controls():
    s=''
    paired=[]
    for layer in (1,4):
        diag=one(older('slot_diagnostics',layer=layer))
        require((int(diag['edited']),int(diag['double']))==
                {1:(974239,10315),4:(340147,854)}[layer],'control edits')
        values=[]
        for plan,label in [('carry-7','Carry'),('keep_H',bi('Keep first','保留首选')),
                           ('keep_L',bi('Keep second','保留次选'))]:
            r=one(older('slot_summary',layer=layer,plan=plan))
            books=older('slot_books',layer=layer,plan=plan)
            require(np.array_equal(v(books,'j'),np.arange(32)),'control books')
            require(v(books,'edits').sum()==int(diag['edited']),'editing set')
            for key in ('delta_nll','delta_acc','mean_peak','all_peak','set_change','mass'):
                require(abs(v(books,key).mean()-float(r[key]))<1e-10,'excerpt '+key)
            s+=line(layer,label,f"{float(r['set_change'])*100:.2f}",f"{float(r['mass']):.4f}",
                    f"{float(r['mean_peak']):,.1f}",f"{float(r['all_peak']):,.1f}",
                    f"{float(r['delta_nll']):.6f}",math(f"{100*float(r['delta_acc']):+.4f}"))
            if plan!='carry-7':
                values.append(v(books,'delta_nll'))
        if layer==1:
            s+=r'\midrule'+'\n'
        r=one(older('slot_paired',layer=layer,metric='L_minus_H'))
        delta=values[1]-values[0]
        require((delta>0).all() and abs(delta.mean()-float(r['mean']))<1e-12,'control sign')
        idx=np.random.Generator(np.random.PCG64(27122026)).integers(0,32,(20000,32))
        lo,hi=np.quantile(delta[idx].mean(1),[.025,.975])
        require(abs(lo-float(r['lo']))<1e-12 and abs(hi-float(r['hi']))<1e-12,'slot interval')
        printed=[f'{w:.6f}' for w in (delta.mean(),lo,hi)]
        expected={1:['0.972831','0.939207','1.007666'],4:['0.020306','0.018787','0.021813']}
        require(printed==expected[layer],'slot intervals in text')
        paired.append(np.array(values))
    data['Controls']=s
    loss=[]
    for plan in ('carry-7','qb-5'):
        r=one(older('books_l3_locked_summary',plan=plan))
        rows=older('books_l3_locked_streams',plan=plan)
        require(np.array_equal(v(rows,'s'),np.arange(32)) and abs(v(rows,'a16').mean()-float(r['a16']))<1e-10,
                'controller comparison')
        loss.append(v(rows,'a16'))
    require((loss[0]>loss[1]).sum()==31,'peak comparison')
    return paired


def hardware():
    s=''
    perbook=[]
    for k,name in [('padded',bi('Padded','填充')),('ragged',bi('Ragged','变长'))]:
        series=[]
        for plan in ('native','reset','carry','once'):
            r=one(older('ep_full_summary',kernel=k,plan=plan))
            batches=older('ep_full_batches',kernel=k,plan=plan)
            require(len(batches)==128 and [(int(x['j']),int(x['t'])) for x in batches]==
                    [(j,t) for j in range(8) for t in range(16)],'timing panel')
            for f,g in [('net_ms','net_ms'),('total_ms','total_ms'),('overhead_ms','feedback_ms'),
                        ('peak','peak'),('all_peak','all_peak'),('delta_nll','delta_nll')]:
                require(abs(v(batches,f).mean()-float(r[g]))<1e-9,'timing '+g)
            require(abs(np.quantile(v(batches,'total_ms'),.95)-float(r['p95']))<1e-9,'p95')
            s+=line(name,plan.title(),*(f"{float(r[t]):.2f}" for t in ('net_ms','feedback_ms','total_ms','p95')),
                    *(f"{float(r[t]):,.1f}" for t in ('peak','all_peak')),f"{float(r['delta_nll']):.5f}")
            series.append(v(batches,'total_ms').reshape(8,16).mean(1))
        if k=='padded':
            s+=r'\midrule'+'\n'
        perbook.append(np.array(series[1:])-series[0])
    replay=[]
    for k in ('padded','ragged'):
        for plan in ('native','carry'):
            r=one(older('ep_summary',layout='contiguous',kernel=k,plan=plan))
            replay.append((round(float(r['rank'])),round(float(r['remote'])),round(float(r['ms']),2)))
    require(replay==[(13096,11517,20.62),(11839,11513,16.13),(13096,11517,22.35),
                     (11839,11513,22.22)],'layer replay')
    data['Hardware']=s
    return perbook
def book_plots(deltas,paired,perbook,zh):
    t=style(zh)
    fig,axes=plt.subplots(1,2,figsize=(6.18,1.55),sharey=True,gridspec_kw={'wspace':.12,'width_ratios':[32,44]})
    for ax,vals,tag in zip(axes,deltas,[t('Initial','原组'),t('Additional','追加组')]):
        vs=np.sort(vals)
        n=len(vs)
        ax.set_title(f'{tag}    {(vs>0).sum()}/{n}  '+t('favor First','支持保留首选'),loc='left',pad=4)
        ax.set_ylim(-4,1.85)
        ax.set_yticks([-4,-3,-2,-1,0,1])
        ax.grid(axis='y',lw=.38,color=grid)
        ax.bar(np.arange(n),vs,color=np.where(vs>0,teal,rust),width=.81,lw=0)
        ax.hlines(vs.mean(),-.5,n-.5,ls='--',lw=1,color=ink)
        ax.axhline(0,lw=.65,color=ink)
        ax.set_xlim(-.57,n-.43)
        ax.set_xticks([])
        ax.spines['bottom'].set_visible(False)
        ax.text(.98,.07,t('Mean ','均值 ')+f'{vs.mean():+.3f}',transform=ax.transAxes,
                ha='right',color=ink,fontsize=8.1)
    axes[0].set_ylabel(t('NLL gap × 1,000','NLL 差 × 1,000'))
    save(fig,'books',zh)

    fig,axes=plt.subplots(1,2,figsize=(6.15,1.33),gridspec_kw={'wspace':.32})
    for ax,pair,level in zip(axes,paired,(1,4)):
        ax.set_title(t('Layer '+str(level),'第 '+str(level)+' 层'),loc='left',pad=4)
        ax.grid(axis='y',lw=.42,color=grid)
        ax.set_xlim(-.22,1.21)
        ax.set_xticks([0,1],[t('Keep first','保留首选'),t('Keep second','保留次选')])
        ax.set_yticks([0,.4,.8,1.2] if level==1 else [0,.01,.02,.03])
        ax.set_ylim((-.06,1.29) if level==1 else (-.0035,.0335))
        ax.plot([0,1],pair,color=blue,alpha=.32,lw=.57,zorder=1)
        ax.plot([0,1],pair.mean(1),color=ink,lw=1.5,zorder=2)
        ax.scatter([0,1],pair.mean(1),s=23,color=[teal,rust],marker='D',edgecolor='white',lw=.7,zorder=3)
    axes[0].set_ylabel(t('NLL increase','NLL 增量'))
    save(fig,'pairs',zh)

    fig,axes=plt.subplots(1,2,figsize=(6.15,1.16),sharex=True,sharey=True,gridspec_kw={'wspace':.16})
    for ax,delta,name in zip(axes,perbook,[t('Padded','填充'),t('Ragged','变长')]):
        ax.set_xlim(-7.5,20)
        ax.set_ylim(-.52,2.52)
        ax.set_title(name+t('   /   time change (ms)','   /   耗时变化（毫秒）'),loc='left',pad=3)
        ax.set_xticks([-5,0,5,10,15,20])
        ax.set_yticks([2,1,0],['Reset','Carry','Once'])
        ax.grid(axis='x',lw=.4,color=grid)
        ax.axvline(0,color=ink,lw=.8)
        for y,vs in zip((2,1,0),delta):
            ax.plot([vs.min(),vs.max()],[y,y],color=gray,lw=.62)
            ax.scatter(vs,np.full(8,y),s=13,facecolor='white',edgecolor=blue,linewidths=.64,zorder=3)
            ax.scatter(vs.mean(),y,marker='D',s=23,color=rust if vs.mean()>0 else teal,
                       edgecolor='white',linewidths=.55,zorder=4)
    save(fig,'timing',zh)


def generate():
    case()
    degeneracy()
    count_bound()
    brackets()
    layers()
    deltas=outcomes()
    pairs=controls()
    timing=hardware()
    for zh in (False,True):
        book_plots(deltas,pairs,timing,zh)
    with (D/'appendix.tex').open('w') as out:
        print('% Generated by supplement.py from the archived tables and example.npz.',file=out)
        for key,s in data.items():
            require(key.isalpha(),'TeX command name')
            print(r'\newcommand{\app'+key+'}{%',file=out)
            print(s.rstrip()+"%\n}",file=out)
    print('Verified',len(UPSTREAM),'upstream tables. Wrote',len(data),'macros and 6 figures.')


if __name__=='__main__':
    generate()
