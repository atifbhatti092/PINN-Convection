import os, sys, time, numpy as np, pandas as pd, tensorflow as tf
from scipy.optimize import minimize
tf.keras.backend.set_floatx('float64')
OUT='results/limitations'; os.makedirs(OUT,exist_ok=True)
N=200
col=lambda a: tf.constant(np.asarray(a).reshape(-1,1),dtype=tf.float64)
def exact(x,e): a=np.exp(-1/e); return x-(np.exp(-(1-x)/e)-a)/(1-a)
def net(): return tf.keras.Sequential([tf.keras.Input((1,))]+[tf.keras.layers.Dense(32,activation='tanh') for _ in range(4)]+[tf.keras.layers.Dense(1)])
def shish(e):
    tau=min(.5,2*e*np.log(N)); h=N//2
    return tau, np.r_[np.linspace(0,1-tau,h+1)[1:],np.linspace(1-tau,1,N-h+2)[1:-1]]
def d2(fun,x):
    with tf.GradientTape() as t2:
        t2.watch(x)
        with tf.GradientTape() as t1:
            t1.watch(x); u=fun(x)
        ux=t1.gradient(u,x)
    return u,ux,t2.gradient(ux,x)

def run(method,e,seed,adam=5000,lbfgs=5000):
    rng=np.random.default_rng(seed); tf.keras.utils.set_random_seed(seed); t0=time.time()
    tau,sp=shish(e); extra={}
    if method=='decomposition':
        nets=[net(),net()]; c=1-tau
        uL=lambda x: x*nets[0](2*x/c-1); uR=lambda x: (1-x)*nets[1](2*(x-c)/tau-1)
        xL=col(sp[:N//2]); xR=col(sp[N//2:]); xi=col([c])
        V=nets[0].trainable_variables+nets[1].trainable_variables
        def loss():
            _,a,b=d2(uL,xL); r1=-e*b+a-1
            _,a,b=d2(uR,xR); r2=-e*b+a-1
            p,px,_=d2(uL,xi); q,qx,_=d2(uR,xi)
            return (tf.reduce_sum(r1**2)+tf.reduce_sum(r2**2))/N + 100*tf.reduce_sum((p-q)**2+(e*(px-qx))**2)
        def pred(x): return np.where(x<=c, uL(col(x)).numpy().ravel(), uR(col(x)).numpy().ravel())
        pts=sp
    else:
        m=net(); V=m.trainable_variables; u_=lambda x: x*(1-x)*m(2*x-1)
        x0=np.sort(rng.random(N)) if method=='rad' else sp
        X=tf.Variable(col(x0))
        def loss():
            z=tf.convert_to_tensor(X); _,a,b=d2(u_,z); r=-e*b+a-1
            if method=='weighted': r=r*tf.stop_gradient(1/(1+0.1*tf.abs(a)))
            return tf.reduce_mean(r**2)
        def pred(x): return u_(col(x)).numpy().ravel()
    opt=tf.keras.optimizers.Adam(1e-3)
    @tf.function
    def lg():
        with tf.GradientTape() as t: L=loss()
        return L, t.gradient(L,V)
    @tf.function
    def steps(n):
        for _ in tf.range(n):
            with tf.GradientTape() as t: L=loss()
            opt.apply_gradients(zip(t.gradient(L,V),V))
    opt.build(V)
    for k in range(adam//1000 or 1):
        if method=='rad' and k>0:
            cand=rng.random(20*N); _,a,b=d2(u_,col(cand)); r=np.abs((-e*b+a-1).numpy().ravel())
            p=r/r.mean()+1; X.assign(col(np.sort(rng.choice(cand,N,replace=False,p=p/p.sum()))))
        steps(tf.constant(min(1000,adam)))
    sh=[v.shape for v in V]; sz=[int(np.prod(s)) for s in sh]
    def setw(w):
        for v,a,s in zip(V,np.split(w,np.cumsum(sz)[:-1]),sh): v.assign(a.reshape(s))
    def f(w):
        setw(w); L,g=lg(); return float(L), np.concatenate([q.numpy().ravel() for q in g])
    s=minimize(f,np.concatenate([v.numpy().ravel() for v in V]),jac=True,method='L-BFGS-B',options=dict(maxiter=lbfgs,maxcor=50,ftol=1e-16,gtol=1e-10))
    setw(s.x); L=float(f(s.x)[0])
    if method=='rad': pts=X.numpy().ravel()
    elif method!='decomposition': pts=sp
    xt=np.unique(np.r_[np.linspace(0,1,10001),np.linspace(max(0,1-20*e),1,5001)])
    u=pred(xt)
    np.savez_compressed(f'{OUT}/{method}_{e:g}_{seed}.npz',x=xt,u=u,pts=pts)
    return dict(method=method,eps=e,seed=seed,max_error=np.abs(u-exact(xt,e)).max(),final_loss=L,seconds=time.time()-t0)

if __name__=='__main__':
    jobs=[(m,e,s) for e in [1e-2,5e-3,1e-3] for m in ['rad','shishkin','weighted','decomposition'] for s in range(5)]
    jobs+=[('rad',1e-4,s) for s in range(5)]
    csv=OUT+'/runs.csv'
    rows=pd.read_csv(csv).to_dict('records') if os.path.exists(csv) else []
    done={(r['method'],float(r['eps']),int(r['seed'])) for r in rows}
    start=time.time(); last=0
    for j in jobs:
        if j in done: continue
        if time.time()-start+max(last,90)*1.15>290: break
        r=run(*j); rows.append(r); last=r['seconds']; pd.DataFrame(rows).to_csv(csv,index=False)
        print(j,f"{r['max_error']:.2e} {r['seconds']:.0f}s",flush=True)
    print('done',len(rows),'/',len(jobs))
