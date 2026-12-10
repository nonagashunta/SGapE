import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import config as c
plt.rcParams['font.family'] = 'DejaVu Serif'
plt.rcParams['mathtext.fontset'] = 'dejavuserif'
plt.rcParams['font.size'] = 15
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

def save(fig,name):
    out=c.OUT/'figures'; out.mkdir(parents=True,exist_ok=True)
    for ext in ['png','pdf']: fig.savefig(out/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)

def plot_all():
    df=pd.read_csv(c.OUT/'trial.csv'); arms=pd.read_csv(c.OUT/'arms.csv'); main=df[df.group=='main']; raw=main[main.method.isin(['E','F'])]
    if len(main):
        fig,ax=plt.subplots(figsize=(8,5)); names=list('ABCDEF'); data=[main[(main.method==n)&(main.completed==1)].pulls for n in names]; ax.boxplot(data,labels=names)
        for i,n in enumerate(names,1):
            a=main[(main.method==n)&(main.completed==0)]; ax.scatter(np.full(len(a),i),a.pulls,marker='^',color='tab:red',alpha=.5)
        ax.set(xlabel='Method',ylabel='Total pulls',yscale='log'); # ax.set_title('Ablation')
        save(fig,'fig1_ablation')
        fig,ax=plt.subplots(figsize=(6,5)); p=raw.pivot(index=['family','scale','seed'],columns='method',values=['pulls','completed']).dropna();
        for e,f,marker,label in [(1,1,'o','Both stopped'),(0,1,'>','RAMGapEc censored'),(1,0,'^','SGapE censored'),(0,0,'x','Both censored')]:
            a=p[(p.completed.E==e)&(p.completed.F==f)]; ax.scatter(a.pulls.E,a.pulls.F,marker=marker,label=label,alpha=.65)
        lo=min(raw.pulls); hi=max(raw.pulls); ax.plot([lo,hi],[lo,hi],'--',color='gray'); ax.set(xscale='log',yscale='log',xlabel='RAMGapEc pulls',ylabel='SGapE pulls'); ax.legend(fontsize=9); save(fig,'fig2_paired')
        fig,ax=plt.subplots(figsize=(6,4)); ax.boxplot([raw[raw.method==n].max_Z for n in ['E','F']],labels=['RAMGapEc','SGapE']); ax.axhline(1,ls='--',color='gray'); ax.set_ylabel(r'$\max_t Z(t)$'); save(fig,'fig5_gap_ratio')
        fig,ax=plt.subplots(figsize=(7,5));
        for n,label in [('E','RAMGapEc'),('F','SGapE')]:
            for done,marker in [(1,'o'),(0,'^')]:
                a=raw[(raw.method==n)&(raw.completed==done)]; ax.scatter(a.H0*np.log(a.H0/c.DELTA),a.pulls,marker=marker,alpha=.6,label=label+(' (censored)' if not done else ''))
        ax.set(xscale='log',yscale='log',xlabel=r'$H_0\log(H_0/\delta)$',ylabel='Total pulls'); ax.legend(fontsize=9); save(fig,'fig6_complexity')
    sel=arms[(arms.family=='single_bottleneck')&(arms.scale==.5)&(arms.seed==101)&(((arms.group=='partner')&(arms.method=='A1'))|((arms.group=='mechanism')&(arms.method=='F')))]
    if len(sel):
        fig,axs=plt.subplots(1,2,figsize=(10,4),sharex=True,sharey=True)
        for ax,(n,label) in zip(axs,[('A1','RAMGapEc'),('F','SGapE')]):
            for r in sel[sel.method==n].itertuples():
                color='tab:red' if r.truth else 'tab:blue'; ax.add_patch(Rectangle((r.mean-r.beta,r.risk-r.beta),2*r.beta,2*r.beta,facecolor=color,edgecolor=color,alpha=.2)); ax.plot(r.mean,r.risk,'o',color=color); ax.plot(r.truth_mean,r.truth_risk,'kx'); ax.annotate(str(r.arm),(r.mean,r.risk),xytext=(5,5),textcoords='offset points')
            ax.autoscale(); ax.set_xlabel('Mean'); ax.text(.03,.97,label,transform=ax.transAxes,va='top',fontsize=11); # ax.set_title(label)
        axs[0].set_ylabel('Variance'); save(fig,'fig3_rectangles')
    if (c.OUT/'trace.csv').exists():
        tr=pd.read_csv(c.OUT/'trace.csv'); tr=tr[(tr.family=='single_bottleneck')&(tr.scale==.5)&(tr.seed==101)&(((tr.group=='partner')&(tr.method=='A1'))|((tr.group=='mechanism')&(tr.method=='F')))]
        if len(tr):
            fig,axs=plt.subplots(2,2,figsize=(11,7));
            for col,(n,label) in enumerate([('A1','RAMGapEc'),('F','SGapE')]):
                a=tr[tr.method==n]; ax=axs[0,col]
                for i in range(1,5): ax.plot(a.t,a[f'N{i}'],label=f'Arm {i}')
                ax.set(xscale='log',yscale='log',ylabel='Arm pulls'); ax.legend(fontsize=9); ax.text(.03,.97,label,transform=ax.transAxes,va='top',fontsize=10)
                ax=axs[1,col]; a=a[a.m==3]; ax.scatter(a.t,a.p,s=6); ax.set(xscale='log',xlabel='Total pulls',ylabel=r'$p_t$ when $m_t=3$',yticks=[1,2,3,4])
            fig.tight_layout(); save(fig,'fig4_trajectory')
            fig,axs=plt.subplots(1,2,figsize=(10,4));
            for ax,n in zip(axs,['A1','F']):
                a=tr[(tr.method==n)&(tr.m==3)]
                for key in ['L31','L32','U31','U32']: ax.plot(a.t,a[key],label=key)
                ax.set(xscale='log',xlabel='Total pulls',ylabel='Pairwise bound'); ax.legend(fontsize=9)
            save(fig,'fig4b_bounds')
    for group in ['original','frequency','partner','uncapped']:
        a=df[df.group==group]
        if len(a): a.to_csv(c.OUT/f'{group}_summary.csv',index=False)
    a=df[df.group=='original']
    if len(a):
        fig,ax=plt.subplots(figsize=(7,5)); labels=[]; data=[]
        for (f,n),g in a.groupby(['family','method']): labels.append(f'{f}\n{n}'); data.append(g[g.completed==1].pulls)
        ax.boxplot(data,labels=labels); ax.set_yscale('log'); ax.set_ylabel('Total pulls'); ax.tick_params(axis='x',labelsize=10); save(fig,'figS_original')
    a=df[df.group=='frequency']
    if len(a):
        fig,ax=plt.subplots(figsize=(7,4)); rates=a.groupby(['family','method']).completed.mean().unstack(); rates.plot.bar(ax=ax); ax.set(ylabel='Fraction stopped by cap',xlabel='Instance family',ylim=(0,1.05)); ax.tick_params(axis='x',labelsize=9,rotation=20); save(fig,'figS_frequency')
if __name__=='__main__': plot_all()
