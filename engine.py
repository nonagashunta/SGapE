import numpy as np
from numba import njit

@njit
def radius(n,k,delta,ram):
    if ram: return np.sqrt(4/n*np.log(8*k*np.log2(n)**2/delta))
    return np.sqrt(.5/n*np.log(2*k*float(n)**2/delta))

def gaps(mu,v):
    g=np.minimum(mu[None,:]-mu[:,None],v[:,None]-v[None,:]); np.fill_diagonal(g,-np.inf)
    P=~(g>0).any(axis=1); d=np.zeros(len(mu))
    for i in np.where(~P)[0]: d[i]=g[i,P].max()
    for i in np.where(P)[0]:
        d[i]=min([min(-g[i,j],-g[j,i]) for j in np.where(P)[0] if j!=i]+[max(-g[j,i],0)+d[j] for j in np.where(~P)[0]])
    assert np.all(d>0)
    return P,d

@njit
def advance(buf,offset,n,s,ss,b,mu,v,truth_mu,truth_v,gaps_,delta,ram,scale,rho,target,upper,allarms,limit,every,trace_on,stats,pairs):
    k=len(n); t=n.sum(); P=np.empty(k,np.bool_); label=P.copy(); U=np.empty((k,k)); L=U.copy(); R=np.empty(k); S=R.copy(); trace=np.empty((limit//every+3 if trace_on else 1, 9+k)); q=0
    for step in range(limit+1):
        for i in range(k):
            P[i]=True
            if abs(mu[i]-truth_mu[i])>b[i]+1e-12 or abs(v[i]-truth_v[i])>b[i]+1e-12: stats[2]=0
            for j in range(k):
                if mu[j]>mu[i] and v[j]<v[i]: P[i]=False
        for i in range(k):
            u=-np.inf; l=-np.inf; r=-np.inf
            for j in range(k):
                U[i,j]=-np.inf; L[i,j]=-np.inf
                if i==j: continue
                g=min(mu[j]-mu[i],v[i]-v[j]); U[i,j]=g+b[i]+b[j]; L[i,j]=g-b[i]-b[j]
                u=max(u,U[i,j]); l=max(l,L[i,j])
                if P[j] and g>0: r=max(r,L[i,j])
            R[i]=u if P[i] else -r; S[i]=min(max(0.,u),max(0.,-l)); label[i]=max(0.,u)<=max(0.,-l)
        assert (np.max(R)<=0)==(np.max(S)<=0)
        scores=R if target==0 else S; m=np.argmax(scores); done=scores[m]<=0
        if done or step==limit: break
        p=-1; best=-np.inf
        for j in range(k):
            if j==m: continue
            if not P[m] and not allarms and not (P[j] and mu[j]>mu[m] and v[j]<v[m]): continue
            z=U[m,j] if P[m] or upper else L[m,j]
            if z>best: best=z; p=j
        assert p>=0
        i=m if n[m]<n[p] or (n[m]==n[p] and m<p) else p
        idx=n[i]-offset[i]
        if idx>=buf.shape[1]: break
        assert idx>=0
        z=gaps_[i]/(4*b[i]); stats[0]=max(stats[0],z); stats[1]+=z>1+1e-12; pairs[m,p]+=1
        if trace_on and (t%every==0 or t==2*k):
            trace[q,0]=t; trace[q,1]=m+1; trace[q,2]=p+1; trace[q,3]=i+1; trace[q,4]=L[2,0]; trace[q,5]=L[2,1]; trace[q,6]=U[2,0]; trace[q,7]=U[2,1]; trace[q,8]=z; trace[q,9:]=n; q+=1
        x=buf[i,idx]; n[i]+=1; s[i]+=x; ss[i]+=x*x; mu[i]=s[i]/n[i]; v[i]=(max(0.,ss[i]/n[i]-mu[i]**2)-rho*mu[i])/scale; b[i]=radius(n[i],k,delta,ram); t+=1
    return done,P if target==0 else label,scores[m],trace[:q]

def simulate(a,beta,seed,ram,scale,rho,target,upper,allarms,cap,chunk,every,trace_on,delta):
    k=len(a); tm=a/(a+beta); tv=(tm*(1-tm)/(a+beta+1)-rho*tm)/scale; truth,d=gaps(tm,tv)
    rng=[np.random.default_rng(np.random.SeedSequence([seed,i])) for i in range(k)]
    buf=np.array([r.beta(a[i],beta[i],size=chunk) for i,r in enumerate(rng)]); offset=np.zeros(k,np.int64)
    n=np.full(k,2,np.int64); s=buf[:,0]+buf[:,1]; ss=buf[:,0]**2+buf[:,1]**2; mu=s/2; v=(np.maximum(0,ss/2-mu**2)-rho*mu)/scale; b=np.full(k,radius(2,k,delta,ram)); stats=np.array([0.,0.,1.]); pairs=np.zeros((k,k),np.int64); traces=[]
    while True:
        limit=chunk if cap is None else min(chunk,cap-int(n.sum()))
        done,label,score,tr=advance(buf,offset,n,s,ss,b,mu,v,tm,tv,d,delta,ram,scale,rho,target,upper,allarms,limit,every,trace_on,stats,pairs)
        if len(tr): traces.append(tr)
        if done or (cap is not None and n.sum()>=cap): break
        for i in range(k):
            if n[i]-offset[i]==chunk:
                offset[i]+=chunk; buf[i]=rng[i].beta(a[i],beta[i],size=chunk)
    return dict(n=n,mu=mu,v=v,b=b,label=label,truth=truth,tm=tm,tv=tv,d=d,done=done,score=score,stats=stats,pairs=pairs,trace=np.concatenate(traces) if traces else np.empty((0,9+k)))
