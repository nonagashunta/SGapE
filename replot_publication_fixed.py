from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
plt.rcParams['font.family'] = 'DejaVu Serif'
plt.rcParams.update({'mathtext.fontset':'dejavuserif','pdf.fonttype':42,'ps.fonttype':42,'font.size':11})
ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'results'  
OUT=ROOT/'figures'
C=2_000_000
DELTA=.05

def read(name):
    if RESULTS.is_dir():
        return pd.read_csv(RESULTS/f'{name}.csv')
    with zipfile.ZipFile(ROOT/'results(2).zip') as z:
        return pd.read_csv(z.open(f'results/{name}.csv'))

def save(fig,name):
    # plt.title('')
    OUT.mkdir(exist_ok=True)
    for ext in ('pdf','png'):
        fig.savefig(OUT/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    print(name)

def main():
    d=read('trial'); a=read('arms'); tr=read('trace')
    main=d[d.group=='main']; f=d[d.group=='frequency']; keys=['family','scale','seed']
    assert len(main)==900 and len(f)==3000
    assert not main.duplicated(keys+['method']).any() and not f.duplicated(keys+['method']).any()
    assert main.groupby('method').completed.sum().reindex(list('ABCDEF')).tolist()==[60,60,130,130,145,150]
    assert set(main.seed)==set(range(100,110)) and set(f.seed)==set(range(1000,1100))
    assert (f.loc[f.completed==0,'pulls']==C).all() and (f.loc[f.completed==1,'correct']==1).all()
    q=f.pivot(index=keys,columns='method',values=['pulls','completed'])
    ok=q.completed.E.eq(1); assert len(q)==1500 and ok.sum()==1380 and q.completed.F.eq(1).all()
    assert (q.pulls.E>=q.pulls.F).all() and (q.pulls.E==q.pulls.F).sum()==1332
    print('Ratio mean, sample SD:',(q.pulls.E/q.pulls.F).mean(),(q.pulls.E/q.pulls.F).std())
    # Fig. 1: identical curves deliberately grouped, not hidden by overplotting.
    fig,ax=plt.subplots(figsize=(6.2,3.8))
    for methods,style in [('AB','-'),('CD','--'),('E','-.'),('F',':')]:
        b=main[main.method==methods[0]]
        if len(methods)==2:
            other=main[main.method==methods[1]]
            assert b.set_index(keys)[['pulls','completed']].sort_index().equals(other.set_index(keys)[['pulls','completed']].sort_index())
        x=np.sort(b.loc[b.completed==1,'pulls']); y=np.arange(1,len(x)+1)/len(b)
        ax.step(np.r_[main.pulls.min()*.8,x,C],np.r_[0,y,y[-1]],where='post',ls=style,lw=1.8,label=', '.join(methods))
    ax.set(xscale='log',xlabel='Total pulls',ylabel='Fraction stopped',ylim=(0,1.04));ax.legend(loc='upper left');save(fig,'fig1_ablation')
    # Fig. 2
    fig,ax=plt.subplots(figsize=(5,4.7)); lo=q.pulls.F.min()*.85
    ax.plot([lo,C],[lo,C],'--',color='gray',lw=1)
    ax.scatter(q.pulls.E[ok],q.pulls.F[ok],s=9,alpha=.35,label='Both stopped')
    ax.scatter(q.pulls.E[~ok],q.pulls.F[~ok],s=24,marker='>',alpha=.55,label='RAMGapEc right-censored')
    ax.set(xscale='log',yscale='log',xlim=(lo,C*1.2),ylim=(lo,C*1.2),xlabel='RAMGapEc pulls',ylabel='SGapE pulls');ax.set_aspect('equal');ax.legend(fontsize=9);save(fig,'fig2_paired')
    # Fig. 3
    e=f[f.method=='E']; assert (e.groupby(['family','scale']).size()==100).all()
    rates=1-e.groupby(['family','scale']).completed.mean().unstack(); order=['balanced','single_bottleneck','heterogeneous','crowded_frontier','multiple_dominators'];rates=rates.loc[order]
    assert np.allclose(rates.to_numpy(),[[.27,.29,0],[.31,.33,0],[0,0,0],[0,0,0],[0,0,0]])
    fig,ax=plt.subplots(figsize=(7.2,3.8));x=np.arange(5)
    for k,s in enumerate([.5,.75,1.]):
        bars=ax.bar(x+(k-1)*.24,rates[s],width=.23,label=f'{s:g}');ax.bar_label(bars,labels=[f'{v:.0%}' if v else '' for v in rates[s]],fontsize=9,padding=2)
    ax.set_xticks(x,['Balanced','Single\nbottleneck','Heterogeneous','Crowded\nfrontier','Multiple\ndominators']);ax.tick_params(axis='x',labelsize=9);ax.set(ylabel='Fraction right-censored',ylim=(0,.42));ax.legend(title='Scale',ncol=3);save(fig,'figS_frequency')
    def case(df):return df[(df.group=='mechanism')&(df.family=='single_bottleneck')&(df.scale==.5)&(df.seed==101)]
    # A1 is the unchanged RAMGapEc rule; its trace is stored in the partner group.
    a=case(a[a.group=='mechanism']);
    raw_a=read('arms'); raw_a=raw_a[(raw_a.group=='partner')&(raw_a.method=='A1')].assign(group='mechanism',method='E');a=pd.concat([a,case(raw_a)])
    raw_tr=tr[(tr.group=='partner')&(tr.method=='A1')].assign(group='mechanism',method='E');tr=pd.concat([case(tr),case(raw_tr)]);  labels=['RAMGapEc','SGapE']; methods=['E','F']; counts=[[3475,982908,982908,30709],[42738,146888,42738,146888]]
    for m,n in zip(methods,counts):
        b=a[a.method==m].sort_values('arm'); assert b.pulls.tolist()==n
        assert np.allclose(b.beta,np.sqrt(np.log(8*b.pulls.astype(float)**2/DELTA)/(2*b.pulls)))
        t=tr[tr.method==m];assert np.allclose(t[['N1','N2','N3','N4']].sum(axis=1),t.t)
    # Fig. 4
    fig,axs=plt.subplots(1,2,figsize=(7.2,3.5),sharex=True,sharey=True,layout='constrained')
    for ax,m,label in zip(axs,methods,labels):
        for r in a[a.method==m].itertuples():
            color='tab:red' if r.truth else 'tab:blue'; b=r.beta
            ax.add_patch(Rectangle((r.mean-b,r.risk-b),2*b,2*b,facecolor=color,alpha=.2,edgecolor=color))
            ax.scatter(r.mean,r.risk,c=color,s=22);ax.annotate(str(r.arm),(r.mean,r.risk),xytext=(5,5),textcoords='offset points')
        ax.set(xlabel='Mean');ax.text(.03,.96,label,transform=ax.transAxes,va='top');ax.autoscale_view()
    axs[0].set_ylabel('Variance');save(fig,'fig3_rectangles')
    # Fig. 5: endpoint counts from arms.csv; no invented endpoint pair.
    fig,axs=plt.subplots(2,2,figsize=(7.2,5.2),sharex=True,sharey='row',layout='constrained')
    for k,(m,label) in enumerate(zip(methods,labels)):
        t=tr[tr.method==m].sort_values('t');b=a[a.method==m].sort_values('arm');end=b.pulls.sum()
        for i in range(1,5):
            xx=t.t.to_numpy();yy=t[f'N{i}'].to_numpy();
            if xx[-1]<end:xx=np.r_[xx,end];yy=np.r_[yy,b.pulls.iloc[i-1]]
            axs[0,k].plot(xx,yy,label=f'Arm {i}',ls=['-','--','-.',':'][i-1])
        axs[0,k].set(yscale='log');axs[0,k].text(.03,.96,label,transform=axs[0,k].transAxes,va='top');axs[0,k].legend(fontsize=8,loc='lower right')
        h=t[t.m==3];axs[1,k].scatter(h.t,h.p,s=5);axs[1,k].set(xscale='log',xlabel='Total pulls',yticks=[1,2,3,4],ylim=(.8,4.2),xlim=(8,C*1.1))
    axs[0,0].set_ylabel('Arm pulls');axs[1,0].set_ylabel(r'$p_t$ when $m_t=3$');save(fig,'fig4_trajectory')
    # Fig. 6: stored full pairwise bounds include both radii; no recomputation from incomplete traces.
    fig,axs=plt.subplots(1,2,figsize=(7.2,3.5),sharex=True,sharey=True,layout='constrained')
    for ax,m,label in zip(axs,methods,labels):
        h=tr[(tr.method==m)&(tr.m==3)].sort_values('t')
        for col,ls in zip(['L31','L32','U31','U32'],['-','--','-.',':']):ax.plot(h.t,h[col],ls=ls,label=f'${col[0]}_{{{col[1:]}}}$',lw=1.2)
        ax.axhline(0,color='gray',lw=.7);ax.set(xscale='log',xlabel='Total pulls');ax.set_title(label,pad=8);ax.legend(fontsize=8,loc='lower right')
    axs[0].set_ylabel('Pairwise bound');save(fig,'fig4b_bounds')
    # Fig. 7
    z=[f[f.method==m].max_Z for m in methods];print('Max Z:',[v.max() for v in z]);assert np.allclose([v.max() for v in z],[3.739926,.586586],atol=5e-7)
    fig,ax=plt.subplots(figsize=(5,3.8));ax.boxplot(z,labels=labels,flierprops={'markersize':3,'alpha':.4});ax.axhline(1,ls='--',color='gray');ax.set_ylabel(r'$\max_t\ Z(t)$');save(fig,'fig5_gap_ratio')
    # Fig. 8
    b=f[f.method=='F'];x=b.H0*np.log(b.H0/DELTA);print('Log correlation:',np.corrcoef(np.log(x),np.log(b.pulls))[0,1]);fig,ax=plt.subplots(figsize=(5,3.8));ax.scatter(x,b.pulls,s=10,alpha=.3);ax.set(xscale='log',yscale='log',xlabel=r'$H_0\log(H_0/\delta)$',ylabel='SGapE stopping time');save(fig,'fig6_complexity')

if __name__=='__main__':main()
