import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import pickle, sys; from fa_lib import *
d = get_data(); H = float(sys.argv[1]); Ls = [float(x) for x in sys.argv[2].split(',')]
models = tuple(sys.argv[3].split(',')); res = {}; rows = []
for L in Ls:
    t = time.time(); s, y = landmark(d, L, H); X = features(s, L, 'clean')
    df, oof, yy = cv_eval(X, y, models, n_repeats=2)
    sm = summarize(df)
    for m in models:
        a, lo, hi = auc_ci(yy, oof[m])
        rows.append(dict(L=L, H=H, model=m, n=len(yy), events=int(yy.sum()), prev=round(yy.mean(), 4),
            cv_auc=sm.loc[m, 'auc_mean'], cv_auc_sd=sm.loc[m, 'auc_std'], oof_auc=round(a, 4),
            ci_lo=round(lo, 4), ci_hi=round(hi, 4), ap=sm.loc[m, 'ap_mean'], brier=sm.loc[m, 'brier_mean']))
    res[L] = dict(idx=s.index.values, y=yy, oof=oof)
    print(f'L={L} H={H} done {time.time()-t:.0f}s', flush=True)
pd.DataFrame(rows).to_csv(f'results/grid_H{int(H)}_{sys.argv[2].replace(",", "_")}.csv', index=False)
pickle.dump(res, open(f'results/oof_H{int(H)}_{sys.argv[2].replace(",", "_")}.pkl', 'wb'))
print(pd.DataFrame(rows).to_string())
