import os, numpy as np, pandas as pd, warnings, json, time
warnings.filterwarnings('ignore')
from scipy.stats import rankdata, norm
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

COMORB = {'DERM':'ATOPIC_DERM_START','RHIN':'ALLERGIC_RHINITIS_START',
          'ASTH':'ASTHMA_START','ASTHRX':'FIRST_ASTHMARX'}

# ---------------------------------------------------------------- data
def load(path):
    d = pd.read_csv(path)
    fa = [c for c in d if c.endswith('_ALG_START')]
    d['FA_ONSET'] = d[fa].min(axis=1)            # earliest food-allergy onset age
    d['y_any'] = d.FA_ONSET.notna().astype(int)
    return d

def landmark(d, L, H=3.0):
    """Landmark cohort: alive/observed at age L, no food allergy yet.
    Outcome: first food-allergy onset in (L, L+H]. Patients censored before L+H
    without an event are excluded (standard landmark analysis)."""
    m = (d.AGE_START_YEARS <= L) & (d.AGE_END_YEARS > L) & ~(d.FA_ONSET <= L)
    s = d[m]
    ev = (s.FA_ONSET > L) & (s.FA_ONSET <= L + H)
    ok = ev | (s.AGE_END_YEARS >= L + H)
    return s[ok].copy(), ev[ok].astype(int)

def demo(s):
    X = pd.DataFrame(index=s.index)
    X['sex_female'] = s.GENDER_FACTOR.str.startswith('S1').astype(float)
    r = s.RACE_FACTOR.str[:2]
    X['race_black'] = (r == 'R1').astype(float); X['race_api'] = (r == 'R2').astype(float)
    X['race_other'] = (r == 'R3').astype(float); X['race_unknown'] = (r == 'R4').astype(float)
    X['hispanic'] = s.ETHNICITY_FACTOR.str.startswith('E1').astype(float)
    X['medicaid'] = s.PAYER_FACTOR.str.startswith('P1').astype(float)
    return X

def features(s, L, level='clean'):
    """level: demo | demo_by | clean | + leak ladders (ever, rx_total, followup)."""
    X = demo(s)
    if level == 'demo': return X
    if level == 'demo_by':
        X['birth_year'] = s.BIRTH_YEAR.astype(float); return X
    X['age_entry'] = s.AGE_START_YEARS
    npre = 0
    for n, c in COMORB.items():
        pre = (s[c] < L).fillna(False)
        X['PRE_' + n] = pre.astype(float)
        X['YRS_' + n] = np.where(pre, L - s[c], 0.0)
        if n != 'ASTHRX': npre = npre + pre.astype(float)
    X['N_PRE_COMORB'] = npre
    if level == 'clean': return X
    # ---- leaky additions (information from AFTER the landmark) ----
    if level in ('leak_ever', 'leak_rx', 'leak_follow'):
        for n, c in COMORB.items(): X['EVER_' + n] = s[c].notna().astype(float)
    if level in ('leak_rx', 'leak_follow'):
        X['NUM_ASTHMARX'] = s.NUM_ASTHMARX.fillna(0)
    if level == 'leak_follow':
        X['AGE_END'] = s.AGE_END_YEARS
    return X

# ---------------------------------------------------------------- models
def make_model(name, cw=None, seed=0):
    if name == 'LR':
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight=cw))
    if name == 'HGB':
        return HistGradientBoostingClassifier(max_iter=120, learning_rate=0.08, max_leaf_nodes=15,
               min_samples_leaf=100, l2_regularization=1.0, early_stopping=True,
               class_weight=cw, random_state=seed)
    if name == 'ET':
        return ExtraTreesClassifier(n_estimators=100, min_samples_leaf=50, max_features='sqrt',
               n_jobs=1, class_weight=cw, random_state=seed)
    raise ValueError(name)

# ---------------------------------------------------------------- stats
def delong(y, P):
    """Fast DeLong (Sun & Xu 2014). P: (k, n) scores. Returns aucs (k,), cov (k,k)."""
    y = np.asarray(y); P = np.atleast_2d(P)
    pos, neg = P[:, y == 1], P[:, y == 0]; m, n = pos.shape[1], neg.shape[1]
    tx = np.array([rankdata(p) for p in pos]); ty = np.array([rankdata(p) for p in neg])
    tz = np.array([rankdata(np.concatenate([a, b])) for a, b in zip(pos, neg)])
    aucs = tz[:, :m].sum(1) / (m * n) - (m + 1) / (2 * n)
    v01 = (tz[:, :m] - tx) / n; v10 = 1 - (tz[:, m:] - ty) / m
    S = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, S

def auc_ci(y, p):
    a, S = delong(y, np.asarray(p)[None, :]); se = np.sqrt(S[0, 0])
    return float(a[0]), float(a[0] - 1.96 * se), float(a[0] + 1.96 * se)

def delong_p(y, p1, p2):
    a, S = delong(y, np.vstack([p1, p2])); l = np.array([1, -1])
    z = (a[0] - a[1]) / np.sqrt(l @ S @ l); return float(a[0] - a[1]), float(2 * (1 - norm.cdf(abs(z))))

def calib(y, p, bins=10):
    y = np.asarray(y); p = np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    lg = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=500).fit(lg, y)
    q = pd.qcut(p, bins, duplicates='drop'); g = pd.DataFrame({'p': p, 'y': y, 'q': q}).groupby('q', observed=True)
    ece = float((g.size() / len(y) * (g.p.mean() - g.y.mean()).abs()).sum())
    br = brier_score_loss(y, p); br0 = brier_score_loss(y, np.full(len(y), y.mean()))
    return dict(slope=float(lr.coef_[0, 0]), intercept=float(lr.intercept_[0]), ece=ece,
                brier=float(br), brier_skill=float(1 - br / br0), oe=float(y.mean() / p.mean()))

def net_benefit(y, p, ths):
    y = np.asarray(y); n = len(y); out = []
    for t in ths:
        pr = p >= t; tp = (pr & (y == 1)).sum(); fp = (pr & (y == 0)).sum()
        out.append(tp / n - fp / n * t / (1 - t))
    prev = y.mean(); allr = [prev - (1 - prev) * t / (1 - t) for t in ths]
    return np.array(out), np.array(allr)

# ---------------------------------------------------------------- CV
def cv_eval(X, y, model_names=('LR', 'HGB'), cw=None, n_splits=5, n_repeats=2, seed=42, sampler=None):
    """Repeated stratified CV. Resampling (if any) happens inside the training fold only.
    Returns per-fold metrics and out-of-fold predictions of repeat 0 (each patient once)."""
    X = X.reset_index(drop=True); y = pd.Series(np.asarray(y)).reset_index(drop=True)
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    rows = []; oof = {m: np.zeros(len(y)) for m in model_names}
    for k, (tr, te) in enumerate(rskf.split(X, y)):
        Xtr, ytr = X.iloc[tr], y.iloc[tr]
        if sampler is not None: Xtr, ytr = sampler.fit_resample(Xtr, ytr)
        for m in model_names:
            mdl = make_model(m, cw, seed).fit(Xtr, ytr); p = mdl.predict_proba(X.iloc[te])[:, 1]
            rows.append(dict(model=m, fold=k, auc=roc_auc_score(y.iloc[te], p),
                             ap=average_precision_score(y.iloc[te], p),
                             brier=brier_score_loss(y.iloc[te], p)))
            if k < n_splits: oof[m][te] = p
    return pd.DataFrame(rows), oof, y.values

def summarize(df):
    g = df.groupby('model')[['auc', 'ap', 'brier']].agg(['mean', 'std']).round(4)
    g.columns = ['_'.join(c) for c in g.columns]; return g

def fit_predict(Xtr, ytr, Xte, name='HGB', cw=None, seed=0):
    return make_model(name, cw, seed).fit(Xtr, ytr).predict_proba(Xte)[:, 1]


# ---------------------------------------------------------------- data access
DATA_PATH = os.environ.get('FA_DATA', 'data/food-allergy-analysis-Zenodo.csv')

def get_data():
    """Load the Zenodo CSV (see data/README.md) and make sure the output folders exist."""
    os.makedirs('results/figs', exist_ok=True)
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f'{DATA_PATH} not found. Download it from https://zenodo.org/records/44529 '
                                'and place it in data/ (or set the FA_DATA environment variable).')
    return load(DATA_PATH)
