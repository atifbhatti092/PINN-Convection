import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fa_lib import *
d = get_data(); rows = []
def base():
    X = demo(d).drop(columns=['medicaid']); X['birth_year'] = d.BIRTH_YEAR
    for n, c in COMORB.items():
        if n != 'ASTHRX': X['HAS_' + n] = d[c].notna().astype(float)
    X['NUM_ASTHMARX'] = d.NUM_ASTHMARX.fillna(0); X['AGE_START'] = d.AGE_START_YEARS; X['AGE_END'] = d.AGE_END_YEARS
    return X
B = base()
variants = {
 'A. paper-style (all 15 features)': B,
 'B. - follow-up window (AGE_START, AGE_END)': B.drop(columns=['AGE_START', 'AGE_END']),
 'C. B - NUM_ASTHMARX (post-hoc total)': B.drop(columns=['AGE_START', 'AGE_END', 'NUM_ASTHMARX']),
 'D. C - birth_year': B.drop(columns=['AGE_START', 'AGE_END', 'NUM_ASTHMARX', 'birth_year']),
 'E. D - ever-comorbidity flags (demographics only)': B.drop(columns=['AGE_START', 'AGE_END', 'NUM_ASTHMARX', 'birth_year', 'HAS_DERM', 'HAS_RHIN', 'HAS_ASTH']),
}
for k, X in variants.items():
    df, oof, yy = cv_eval(X, d.y_any, ('LR', 'HGB'), n_repeats=2); sm = summarize(df)
    for m in ('LR', 'HGB'):
        a, lo, hi = auc_ci(yy, oof[m]); rows.append(dict(variant=k, model=m, cv_auc=sm.loc[m, 'auc_mean'], ci_lo=round(lo, 4), ci_hi=round(hi, 4), ap=sm.loc[m, 'ap_mean']))
    print(k, 'done', flush=True)
o = pd.DataFrame(rows); o.to_csv('results/ablation_paper_style.csv', index=False); print(o.to_string())
