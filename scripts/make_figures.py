"""Regenerates Figures 1-5. Usage: python make_figures.py RESULTS_DIR OUT_DIR
Font: Cambria if installed (otherwise Caladea, which has the same metrics)."""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
R, OUT = sys.argv[1], sys.argv[2]
have = {f.name for f in fm.fontManager.ttflist}
font = 'Cambria' if 'Cambria' in have else 'Caladea'
plt.rcParams.update({'font.family': font, 'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 8,
    'ytick.labelsize': 8, 'legend.fontsize': 8, 'mathtext.fontset': 'custom', 'mathtext.rm': font, 'mathtext.it': font+':italic',
    'mathtext.default': 'it', 'svg.fonttype': 'none', 'lines.markersize': 3.5, 'lines.linewidth': 1})
cm = 1/2.54
C = {'uniform':'#1f77b4','random':'#ff7f0e','shishkin':'#2ca02c','rad':'#d62728'}
N = {'uniform':'Uniform','random':'Random','shishkin':'Shishkin','rad':'RAD'}
def save(fig, name):
    fig.tight_layout(pad=0.4); fig.savefig(f'{OUT}/{name}.png', dpi=600); fig.savefig(f'{OUT}/{name}.svg'); plt.close(fig)
def exact(x,e): return x-(np.exp(-(1-x)/e)-np.exp(-1/e))/(1-np.exp(-1/e))
fig, a = plt.subplots(figsize=(9*cm, 6.5*cm))
for m,l in [('random','PINN, random points'),('shishkin','PINN, Shishkin points')]:
    z = np.load(f'{R}/linear_1d/{m}_0.0001_0.npz'); a.plot(z['x'], z['u'], color=C[m], label=l)
x = np.linspace(0,1,100001); a.plot(x, exact(x,1e-4), 'k--', label='Exact')
a.set(xlabel='$x$', ylabel='$u$'); a.legend(); save(fig, 'Figure1')
d = pd.read_csv(f'{R}/linear_1d/runs.csv'); e = [.1,.05,.01,.005,.001,.0001]
def med(a, d):
    for m,c in C.items():
        g = d[d.method==m].groupby('eps').max_error; q = g.median()
        a.loglog(q.index, q.values, 'o-', color=c, label=N[m]); a.fill_between(q.index, g.min(), g.max(), alpha=.12, color=c)
    a.invert_xaxis(); a.set(xlabel=r'$\varepsilon$', ylabel='Maximum error'); a.grid(alpha=.3)
fig, a = plt.subplots(figsize=(9*cm, 7*cm)); med(a, d)
a.loglog(e, [.00907,.0180,.0837,.153,.534,.903], 'k:', label='FD uniform')
a.loglog(e, [.00903,.0179,.0190,.0190,.0190,.0190], 'k--', label='FD Shishkin')
a.legend(loc='lower left', bbox_to_anchor=(0.48, 0.02)); save(fig, 'Figure2')
t = pd.read_csv(f'{R}/indicator_linear_main.csv')
fig, ax = plt.subplots(1, 2, figsize=(15*cm, 6.5*cm))
for a,v,ti,xl in [(ax[0], d.final_loss, '(a)', 'Training loss'), (ax[1], t.osc, '(b)', 'osc($R$)')]:
    a.scatter(v[t.good], t.err[t.good], s=9, c='#2ca02c', label='Successful'); a.scatter(v[~t.good], t.err[~t.good], s=9, c='#d62728', marker='x', label='Failed')
    a.set(xscale='log', yscale='log', title=ti, xlabel=xl, ylabel='Maximum error'); a.grid(alpha=.3); a.legend()
ax[1].plot([1e-6,2],[1e-6,2],'k--'); save(fig, 'Figure3')
q = pd.read_csv(f'{R}/verify_refine/runs.csv'); q['ok'] = q.max_error<.01
fig, ax = plt.subplots(1, 2, figsize=(15*cm, 6*cm), sharey=True)
for a,p,ti in zip(ax, ['linear','burgers'], ['(a) Linear','(b) Burgers']):
    for i,(v,l,c) in enumerate([('baseline','Baseline','#888888'),('weighted','Weighted loss','#ff7f0e'),('certified','Refinement','#2ca02c')]):
        a.bar(np.arange(3)+(i-1)*.27, [q[(q.problem==p)&(q.variant==v)&(q.eps==k)].ok.sum() for k in [.01,.005,.001]], .27, label=l, color=c)
    a.set_xticks(range(3), ['0.01','0.005','0.001']); a.set(title=ti, xlabel=r'$\varepsilon$', ylim=(0,10.5)); a.grid(axis='y', alpha=.3)
ax[0].set_ylabel('Successful runs (of 10)'); ax[1].legend(); save(fig, 'Figure4')
w = pd.read_csv(f'{R}/two_dim/runs.csv')
fig, a = plt.subplots(figsize=(9*cm, 7*cm)); med(a, w)
a.loglog(e[:4], [.0383,.0915,.408,.647], 'k:', label='FD uniform'); a.loglog(e[:4], [.0374,.0680,.0820,.0841], 'k--', label='FD Shishkin')
a.set_xticks(e[:4], ['0.1','0.05','0.01','0.005']); a.minorticks_off(); a.legend(); save(fig, 'Figure5')
