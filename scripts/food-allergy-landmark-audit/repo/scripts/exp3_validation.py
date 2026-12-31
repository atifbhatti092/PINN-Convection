import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fa_lib import *
d = get_data(); H = 3.0; rows = []
for L in [1.0, 2.0, 3.0, 5.0]:
    s, y = landmark(d, L, H); X = features(s, L, 'clean'); y = pd.Series(y.values, index=s.index)
    schemes = {
      'Temporal (train born <=2004 -> test born >=2005)': (s.BIRTH_YEAR <= 2004, s.BIRTH_YEAR >= 2005, []),
      'Cohort shift (train cross-sectional -> test closed birth cohort)': (~s.ATOPIC_MARCH_COHORT, s.ATOPIC_MARCH_COHORT, []),
      'Payer shift (non-Medicaid -> Medicaid)': (s.PAYER_FACTOR.str.startswith('P0'), s.PAYER_FACTOR.str.startswith('P1'), ['medicaid']),
      'Payer shift (Medicaid -> non-Medicaid)': (s.PAYER_FACTOR.str.startswith('P1'), s.PAYER_FACTOR.str.startswith('P0'), ['medicaid']),
      'Race shift (White -> Black)': (s.RACE_FACTOR.str.startswith('R0'), s.RACE_FACTOR.str.startswith('R1'), ['race_black', 'race_api', 'race_other', 'race_unknown']),
    }
    for name, (tr, te, drop) in schemes.items():
        Xa = X.drop(columns=drop)
        for m in ('LR', 'HGB'):
            mdl = make_model(m, None, 0).fit(Xa[tr], y[tr]); p = mdl.predict_proba(Xa[te])[:, 1]; yt = y[te].values
            a, lo, hi = auc_ci(yt, p); c = calib(yt, p)
            rows.append(dict(L=L, scheme=name, model=m, n_train=int(tr.sum()), n_test=int(te.sum()), prev_train=round(y[tr].mean(), 4),
                prev_test=round(yt.mean(), 4), auc=round(a, 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                ap=round(average_precision_score(yt, p), 4), cal_slope=round(c['slope'], 3), oe=round(c['oe'], 3), brier_skill=round(c['brier_skill'], 4)))
    print('L', L, 'done', flush=True)
o = pd.DataFrame(rows); o.to_csv('results/validation.csv', index=False)
pd.set_option('display.width', 250); print(o[o.model == 'HGB'][['L', 'scheme', 'n_train', 'n_test', 'prev_train', 'prev_test', 'auc', 'ci_lo', 'ci_hi', 'cal_slope', 'oe']].to_string())
