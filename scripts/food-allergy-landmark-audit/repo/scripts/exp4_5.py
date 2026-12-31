import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import pickle; from fa_lib import *
from imblearn.over_sampling import SMOTE
d = get_data(); oofs = pickle.load(open('results/oof_H3_1_2_3_5.pkl', 'rb'))
# ---- 4a: paired DeLong between models + calibration summary
rows = []; 
for L, r in oofs.items():
    y = r['y']; o = r['oof']
    for a, b in [('HGB', 'LR'), ('HGB', 'ET'), ('LR', 'ET')]:
        diff, p = delong_p(y, o[a], o[b]); rows.append(dict(L=L, comparison=f'{a} - {b}', auc_diff=round(diff, 4), p=round(p, 4)))
pd.DataFrame(rows).to_csv('results/delong_pairs.csv', index=False); print(pd.DataFrame(rows).to_string())
rows = []
for L, r in oofs.items():
    for m in ('LR', 'HGB', 'ET'):
        c = calib(r['y'], r['oof'][m]); c.update(L=L, model=m); rows.append(c)
cal = pd.DataFrame(rows).round(4); cal.to_csv('results/calibration.csv', index=False); print(cal.to_string())
# ---- 4b: decision curve at L=2 and 3
dca = {}
for L in (2.0, 3.0):
    r = oofs[L]; ths = np.arange(0.01, 0.16, 0.005); nb, nball = net_benefit(r['y'], r['oof']['HGB'], ths)
    dca[L] = dict(ths=ths, nb=nb, nball=nball)
    better = ths[nb > np.maximum(nball, 0)]; print('L', L, 'HGB net benefit > treat-all & treat-none for thresholds', (better.min().round(3), better.max().round(3)) if len(better) else 'none')
pickle.dump(dca, open('results/dca.pkl', 'wb'))
# ---- 4c: subgroup performance (OOF, HGB)
rows = []
for L in (2.0, 3.0):
    r = oofs[L]; s = d.loc[r['idx']]; y = r['y']; p = r['oof']['HGB']
    groups = {'sex': s.GENDER_FACTOR, 'race': s.RACE_FACTOR, 'ethnicity': s.ETHNICITY_FACTOR, 'payer': s.PAYER_FACTOR}
    for gk, gv in groups.items():
        for lvl in sorted(gv.unique()):
            mk = (gv == lvl).values
            if y[mk].sum() < 30: continue
            a, lo, hi = auc_ci(y[mk], p[mk]); rows.append(dict(L=L, attribute=gk, group=lvl, n=int(mk.sum()), events=int(y[mk].sum()), auc=round(a, 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4), obs_rate=round(y[mk].mean(), 4), mean_pred=round(p[mk].mean(), 4), oe=round(y[mk].mean() / p[mk].mean(), 3)))
sg = pd.DataFrame(rows); sg.to_csv('results/subgroups.csv', index=False); print(sg[sg.L == 2.0].to_string())
# ---- 5: imbalance handling ablation at L=2, H=3
s, y = landmark(d, 2.0, 3.0); X = features(s, 2.0, 'clean'); rows = []
for name, cw, smp in [('none (unweighted)', None, None), ('class_weight=balanced', 'balanced', None), ('SMOTE (inside training fold)', None, SMOTE(random_state=0))]:
    df, oof, yy = cv_eval(X, y, ('LR', 'HGB'), cw=cw, n_repeats=2, sampler=smp); sm = summarize(df)
    for m in ('LR', 'HGB'):
        c = calib(yy, oof[m]); rows.append(dict(strategy=name, model=m, auc=sm.loc[m, 'auc_mean'], auc_sd=sm.loc[m, 'auc_std'], ap=sm.loc[m, 'ap_mean'], brier=sm.loc[m, 'brier_mean'], cal_slope=round(c['slope'], 3), oe=round(c['oe'], 3), ece=round(c['ece'], 4)))
    print(name, 'done', flush=True)
im = pd.DataFrame(rows); im.to_csv('results/imbalance_ablation.csv', index=False); print(im.to_string())
