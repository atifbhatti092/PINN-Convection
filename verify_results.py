"""Recompute the paper's tables from raw results. Run from the repository root:
   python scripts/verify_results.py"""
import glob, io, zipfile
import os
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu

def folder(name):
    for p in (f'results/{name}', f'{name} Result', name):
        if os.path.isdir(p): return p
    raise SystemExit(f'folder for {name} not found: run from the repository root')

def solutions(name):
    out = {}
    for p in glob.glob(os.path.join(folder(name), 'solutions_*.zip')):
        z = zipfile.ZipFile(p)
        for f in z.namelist():
            if f.endswith('.npz'): out[f[:-4]] = (z, f)
    return out

def osc(entry, eps, prob):
    z, f = entry; d = np.load(io.BytesIO(z.read(f))); x, u = d['x'], d['u']
    keep = np.r_[True, np.diff(x) > 1e-9]; x, u = x[keep], u[keep]
    s = np.diff(u)/np.diff(x); xm = (x[1:]+x[:-1])/2; um = (u[1:]+u[:-1])/2
    R = -eps*s + (um - xm if prob == 'linear' else um**2/2)
    return R.max() - R.min()

def key(name, r):
    if name in ('linear_1d', 'burgers_1d', 'remedies'): return f'{r.method}_{r.eps:g}_{r.seed}'
    if name == 'ablation': return f'{r.problem}_{r.method}_{r.variant}_{r.eps:g}_{r.seed}'
    return f'{r.problem}_{r.variant}_{r.eps:g}_{r.seed}'

fixed = {'linear_1d': 'linear', 'burgers_1d': 'burgers', 'remedies': 'linear'}
for name in ['linear_1d','burgers_1d','ablation','two_dim','remedies','verify_refine']:
    d = pd.read_csv(os.path.join(folder(name), 'runs.csv')); d['ok'] = d.max_error < 0.01
    cols = [c for c in ['problem','method','variant','eps'] if c in d]
    print(f'\n===== {name}: {len(d)} runs')
    print(d.groupby(cols).agg(runs=('ok','size'), successes=('ok','sum'), median_max_error=('max_error','median')).to_string())
    if name == 'two_dim': continue
    S = solutions(name)
    d['prob'] = d['problem'] if 'problem' in d else fixed[name]
    d['osc'] = [osc(S[key(name, r)], r.eps, r.prob) for r in d.itertuples()]
    for prob, g in d.groupby('prob'):
        a, b = g[~g.ok], g[g.ok]
        for c in [c for c in ['osc','final_loss'] if c in g]:
            print(prob, 'AUC', c, round(mannwhitneyu(a[c], b[c]).statistic/(len(a)*len(b)), 3))
        print(prob, 'accepted (osc<0.01):', (g.osc < 0.01).sum(), 'of which failed:', ((g.osc < 0.01) & ~g.ok).sum())
