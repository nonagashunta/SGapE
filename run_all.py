import numpy as np
import pandas as pd
from pathlib import Path
import config as c
from engine import simulate
from replot import plot_all
FAMILIES={'balanced':([.25,.60,.18,.40],[.005,.12,.13,.20]),'single_bottleneck':([.25,.60,.18,.40],[.005,.12,.13,.16]),'heterogeneous':([.30,.65,.20,.45],[.015,.10,.12,.20]),'crowded_frontier':([.30,.40,.60,.20],[.015,.05,.12,.14]),'multiple_dominators':([.35,.60,.20,.45],[.025,.10,.14,.18])}
PATTERNS={'pattern10':[(.2050,.1366),(.3156,.2306),(.8969,.7175),(.1304,.1141),(1.2305,1.1770),(3.4377,3.5940),(.5385,.6154),(10.5295,13.1619),(1.5501,2.1213),(.3024,.4537)],'pattern46':[(.1200,.0800),(13.5171,9.8779),(3.8536,3.0829),(.8722,.7631),(.2983,.2854),(1.8504,1.9345),(.5385,.6154),(.1690,.2113),(.3314,.4536),(.9091,1.3636)]}
CASES=[('balanced',.5,101),('balanced',.5,102),('single_bottleneck',.5,101),('single_bottleneck',.5,102),('single_bottleneck',.75,106)]
METHODS={'A':(True,3.,0,False,False),'B':(True,3.,1,True,True),'C':(False,3.,0,False,False),'D':(False,3.,1,True,True),'E':(False,1.,0,False,False),'F':(False,1.,1,True,True)}
def params(f,d):
    if f in PATTERNS: return np.array(PATTERNS[f]).T
    m,v=map(np.array,FAMILIES[f]); m=.4+d*(m-.4); v=.08+d*(v-.08); z=m*(1-m)/v-1; return m*z,(1-m)*z

def job(group,f,d,seed,name,setting,cap,trace=False,rho=0.):
    folder=c.OUT/'runs'/group/f'{f}_{d}_{seed}_{name}'; folder.mkdir(parents=True,exist_ok=True)
    if (folder/'trial.csv').exists(): return
    a,b=params(f,d); ram,scale,target,upper,allarms=setting
    r=simulate(a,b,seed,ram,scale,rho,target,upper,allarms,cap,c.CHUNK,c.TRACE_EVERY,trace,c.DELTA)
    key=dict(group=group,family=f,scale=d,seed=seed,method=name)
    row=dict(**key,pulls=int(r['n'].sum()),completed=int(r['done']),correct=int(r['done'] and np.array_equal(r['label'],r['truth'])),H0=4*np.sum(r['d']**-2),max_Z=r['stats'][0],violations=int(r['stats'][1]),moment_ok=int(r['stats'][2]),final_score=r['score'],rho=rho,coordinate_scale=scale,ram_radius=int(ram),cap=cap)
    pd.DataFrame([dict(**key,arm=i+1,a=a[i],b=b[i],pulls=r['n'][i],mean=r['mu'][i],risk=r['v'][i],beta=r['b'][i],truth_mean=r['tm'][i],truth_risk=r['tv'][i],truth=int(r['truth'][i]),label=int(r['label'][i]),gap=r['d'][i]) for i in range(len(a))]).to_csv(folder/'arms.csv',index=False)
    pd.DataFrame([dict(**key,m=i+1,p=j+1,steps=r['pairs'][i,j]) for i in range(len(a)) for j in range(len(a))]).to_csv(folder/'pairs.csv',index=False)
    if trace:
        tr=pd.DataFrame(r['trace'],columns=['t','m','p','I','L31','L32','U31','U32','Z']+[f'N{i+1}' for i in range(len(a))]);
        for k,v in key.items(): tr[k]=v
        tr.to_csv(folder/'trace.csv',index=False)
    tmp=folder/'trial.tmp'; pd.DataFrame([row]).to_csv(tmp,index=False); tmp.replace(folder/'trial.csv'); print(row,flush=True)

def collect():
    for name in ['trial','arms','pairs','trace']:
        files=[p for p in (c.OUT/'runs').rglob(name+'.csv') if (p.parent/'trial.csv').exists()]
        if files: pd.concat([pd.read_csv(p) for p in files],ignore_index=True).to_csv(c.OUT/(name+'.csv'),index=False)

def main():
    for f in FAMILIES:
        for d in [1.,.75,.5]:
            for seed in c.SEEDS:
                for name,setting in METHODS.items(): job('main',f,d,seed,name,setting,c.CAP)
    for f,d,seed in CASES:
        for j,(u,all_) in enumerate([(False,False),(True,False),(False,True),(True,True)],1): job('partner',f,d,seed,f'A{j}',(False,1.,0,u,all_),c.CAP,True)
        job('mechanism',f,d,seed,'F',METHODS['F'],c.CAP,True)
    collect(); plot_all()
    for f in PATTERNS:
        for seed in c.SEEDS:
            for name,target in [('RAMGapEc',0),('SGapE',1)]: job('original',f,1.,seed,name,(True,3.01,target,bool(target),bool(target)),None,rho=.01)
    if c.RUN_FREQUENCY:
        for f in FAMILIES:
            for d in [1.,.75,.5]:
                for seed in c.FREQUENCY_SEEDS:
                    for name in ['E','F']: job('frequency',f,d,seed,name,METHODS[name],c.CAP)
    collect(); plot_all()
    if c.RUN_UNCAPPED:
        for f,d,seed in CASES: job('uncapped',f,d,seed,'E',METHODS['E'],None)
        collect(); plot_all()
if __name__=='__main__': main()
