import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import sys; from fa_lib import *
d = get_data(); Ls = [float(x) for x in sys.argv[1].split(',')]; H = 3.0
LEVELS = ['demo', 'demo_by', 'clean', 'leak_ever', 'leak_rx']
if 'followup' in sys.argv[2:]: LEVELS.append('leak_follow')   # design artefact, see paper Section 3.2
rows = []
if 'paper' in sys.argv[2:]:
    # paper-style: whole cohort, label = any food allergy ever, 15-ish features incl. totals & follow-up window
    X = demo(d); X['birth_year'] = d.BIRTH_YEAR
    for n, c in COMORB.items():
        if n != 'ASTHRX': X['HAS_' + n] = d[c].notna().astype(float)
    X['NUM_ASTHMARX'] = d.NUM_ASTHMARX.fillna(0); X['AGE_START'] = d.AGE_START_YEARS; X['AGE_END'] = d.AGE_END_YEARS
    X = X.drop(columns=['medicaid'])
    df, oof, yy = cv_eval(X, d.y_any, ('LR', 'HGB'), n_repeats=2)
    sm = summarize(df)
    for m in ('LR', 'HGB'):
        a, lo, hi = auc_ci(yy, oof[m]); rows.append(dict(L='paper-style (ever, full cohort)', level='paper_style', model=m, n=len(yy), cv_auc=sm.loc[m, 'auc_mean'], ci_lo=round(lo, 4), ci_hi=round(hi, 4), ap=sm.loc[m, 'ap_mean']))
    print('paper-style done', flush=True)
for L in Ls:
    s, y = landmark(d, L, H)
    for lv in LEVELS:
        X = features(s, L, lv); df, oof, yy = cv_eval(X, y, ('LR', 'HGB'), n_repeats=2); sm = summarize(df)
        for m in ('LR', 'HGB'):
            a, lo, hi = auc_ci(yy, oof[m])
            rows.append(dict(L=L, level=lv, model=m, n=len(yy), cv_auc=sm.loc[m, 'auc_mean'], ci_lo=round(lo, 4), ci_hi=round(hi, 4), ap=sm.loc[m, 'ap_mean']))
        print(f'L={L} {lv} done', flush=True)
out = pd.DataFrame(rows); out.to_csv(f'results/ladder_{sys.argv[1].replace(",", "_")}.csv', index=False)
print(out[['L', 'level', 'model', 'cv_auc', 'ci_lo', 'ci_hi', 'ap']].to_string())
