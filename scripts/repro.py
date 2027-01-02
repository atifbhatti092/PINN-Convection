import os, time, numpy as np, pandas as pd, tensorflow as tf
import remedies_lim as lim
tf.config.threading.set_intra_op_parallelism_threads(1); tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.experimental.enable_op_determinism()
lim.OUT='results/reproducibility'; os.makedirs(lim.OUT,exist_ok=True)
orig=lim.net
csv=lim.OUT+'/runs.csv'
rows=pd.read_csv(csv).to_dict('records') if os.path.exists(csv) else []
done={(r['condition'],int(r['seed'])) for r in rows}; start=time.time()
for cond in ['run_A','run_B','perturbed_1e-12']:
    for s in range(5):
        if (cond,s) in done: continue
        if time.time()-start>215: break
        def net():
            m=orig()
            if cond.startswith('pert'):
                for v in m.trainable_variables: v.assign(v*(1+1e-12))
            return m
        lim.net=net
        r=lim.run('shishkin',5e-3,s)
        os.replace(f'{lim.OUT}/shishkin_0.005_{s}.npz',f'{lim.OUT}/{cond}_{s}.npz')
        r['condition']=cond; rows.append(r); pd.DataFrame(rows).to_csv(csv,index=False)
        print(cond,s,f"{r['max_error']:.6e} loss={r['final_loss']:.3e} {r['seconds']:.0f}s",flush=True)
print('done',len(rows),'/ 15')
