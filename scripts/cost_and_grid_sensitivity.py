import numpy as np, pandas as pd, time, scipy.sparse as sp, json
from scipy.sparse.linalg import spsolve
def X1(x,e): return x-(np.exp(-(1-x)/e)-np.exp(-1/e))/(1-np.exp(-1/e))
def line(m,n,e):
    if m=='u': return np.linspace(0,1,n+2)[1:-1]
    tau=min(.5,2*e*np.log(n)); h=n//2
    return np.r_[np.linspace(0,1-tau,h+1)[1:],np.linspace(1-tau,1,n-h+2)[1:-1]]
def op(e,n,m):
    X=np.r_[0,line(m,n,e),1]; h=np.diff(X);hl,hr=h[:-1],h[1:];hb=(hl+hr)/2
    return X, sp.diags([(-e/hl/hb-1/hl)[1:],e*(1/hl+1/hr)/hb+1/hl,(-e/hr/hb)[:-1]],[-1,0,1]).tocsc()
for d,n in [(1,200),(2,40)]:
    for e in [1e-1,1e-2,1e-3]:
        t=time.perf_counter()
        for i in range(30):
            X,A=op(e,n,'s')
            if d==1: spsolve(A,np.ones(n))
            else:
                I=sp.identity(n); q=X1(X[1:-1],e); spsolve((sp.kron(A,I)+sp.kron(I,A)).tocsc(),(q[:,None]+q[None,:]).ravel())
        print('FD',d,'D eps',e,'ms',round((time.perf_counter()-t)/30*1000,2))
# indicator sensitivity to evaluation-grid coarsening
m=pd.read_csv('results/linear_1d/runs.csv'); g=m.max_error.values<.01
from scipy.stats import mannwhitneyu
for k in [1,2,4,8,16]:
    o=[]
    for r in m.itertuples():
        z=np.load(f'results/linear_1d/{r.method}_{r.eps:g}_{r.seed}.npz'); x,u=z['x'],z['u']
        keep=np.r_[True,np.diff(x)>1e-9]; x,u=x[keep][::k],u[keep][::k]
        R=-r.eps*np.diff(u)/np.diff(x)+(u[1:]+u[:-1])/2-(x[1:]+x[:-1])/2; o.append(R.max()-R.min())
    o=np.array(o); 
    if k==1: base=o
    print('coarsen',k,'AUC',round(mannwhitneyu(o[~g],o[g]).statistic/(g.sum()*(~g).sum()),4),'accepted',(o<.01).sum(),'bad',((o<.01)&~g).sum(),'viol',(m.max_error.values>o*1.001).sum(),'max rel change (good)',round(float(np.max(np.abs(o-base)[g]/base[g])),3),'median',float(np.median(np.abs(o-base)/base)))
