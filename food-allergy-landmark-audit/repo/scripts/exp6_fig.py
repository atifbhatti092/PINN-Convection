import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import pickle, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, shap
from sklearn.model_selection import train_test_split
from fa_lib import *
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 130})
d = get_data(); oofs = pickle.load(open('results/oof_H3_1_2_3_5.pkl', 'rb'))
C = {'blue': '#2b6cb0', 'red': '#c0392b', 'grey': '#7f8c8d', 'green': '#2f855a', 'orange': '#dd6b20'}
# ---------- SHAP across landmarks
rows = {}; 
for L in (1.0, 2.0, 3.0, 5.0):
    s, y = landmark(d, L, 3.0); X = features(s, L, 'clean')
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=1)
    m = make_model('HGB', None, 0).fit(Xtr, ytr); samp = Xte.sample(3000, random_state=0)
    try:
        ex = shap.TreeExplainer(m); sv = ex.shap_values(samp)
    except Exception as e:
        print('TreeExplainer failed, using Permutation:', e); ex = shap.Explainer(lambda z: m.predict_proba(pd.DataFrame(z, columns=X.columns))[:, 1], Xtr.sample(200, random_state=0)); sv = ex(samp).values
    sv = sv[1] if isinstance(sv, list) else sv
    if sv.ndim == 3: sv = sv[:, :, 1]
    rows[L] = pd.Series(np.abs(sv).mean(0), index=X.columns)
    if L == 2.0: sv2, samp2 = sv, samp
imp = pd.DataFrame(rows); imp.columns = [f'L={int(c)}y' for c in imp.columns]; imp.round(5).to_csv('results/shap_importance.csv'); print(imp.sort_values('L=2y', ascending=False).head(12).round(4))
# ---------- Fig 1: leakage (paper-style ablation + landmark ladder)
ab = pd.read_csv('results/ablation_paper_style.csv'); ab = ab[ab.model == 'HGB']; lad = pd.read_csv('results/ladder_2_3.csv'); lad = lad[(lad.model == 'HGB') & (lad.L == '2.0')]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
lab = ['A. Paper-style\n(15 features)', 'B. - follow-up\nwindow', 'C. - NUM_\nASTHMARX', 'D. - birth\nyear', 'E. Demographics\nonly']
ax[0].bar(range(5), ab.cv_auc, color=[C['red']] * 3 + [C['orange'], C['grey']], yerr=[ab.cv_auc - ab.ci_lo, ab.ci_hi - ab.cv_auc], capsize=3)
for i, v in enumerate(ab.cv_auc): ax[0].text(i, v + .012, f'{v:.3f}', ha='center', fontsize=9)
ax[0].set_xticks(range(5)); ax[0].set_xticklabels(lab, fontsize=8); ax[0].set_ylim(.5, .78); ax[0].set_ylabel('ROC-AUC (HGB, repeated 5-fold CV)'); ax[0].set_title('(a) Paper-style setting: inputs removed one at a time\n(bars A-D still contain ever-comorbidity flags)', fontsize=10)
order = ['demo', 'clean', 'leak_ever', 'leak_rx']; ln = ['Demographics\nonly', 'Clean:\npre-landmark\ncomorbidity', 'Leaky:\n+ever-comorbid\nflags', 'Leaky:\n+total asthma\nRx count']
l2 = lad.set_index('level').loc[order]
ax[1].bar(range(4), l2.cv_auc, color=[C['grey'], C['green'], C['red'], C['red']], yerr=[l2.cv_auc - l2.ci_lo, l2.ci_hi - l2.cv_auc], capsize=3)
for i, v in enumerate(l2.cv_auc): ax[1].text(i, v + .012, f'{v:.3f}', ha='center', fontsize=9)
ax[1].set_xticks(range(4)); ax[1].set_xticklabels(ln, fontsize=8); ax[1].set_ylim(.5, .78); ax[1].set_title('(b) Landmark design (age 2 y, 3-y horizon):\nadding post-landmark information', fontsize=10)
plt.tight_layout(); plt.savefig('results/figs/fig1_leakage.png', dpi=200); plt.close()
# ---------- Fig 2: landmark grid across horizons
fig, ax = plt.subplots(figsize=(6.4, 4.2)); off = {1: -.06, 3: 0, 5: .06}
for H, col in [(1, C['orange']), (3, C['blue']), (5, C['green'])]:
    g = pd.read_csv(f'results/grid_H{H}_1_2_3_5.csv'); g = g[g.model == 'HGB']; x = np.log2(g.L) if False else np.arange(4) + off[H]
    ax.errorbar(x, g.oof_auc, yerr=[g.oof_auc - g.ci_lo, g.ci_hi - g.oof_auc], marker='o', color=col, capsize=3, label=f'{H}-year horizon')
ax.set_xticks(range(4)); ax.set_xticklabels(['1 y', '2 y', '3 y', '5 y']); ax.set_xlabel('Landmark age'); ax.set_ylabel('Out-of-fold ROC-AUC (HGB, 95% CI)'); ax.set_ylim(.57, .68); ax.axhline(.5, color='k', lw=.5); ax.legend(frameon=False); ax.set_title('Dynamic landmark prediction of incident food allergy', fontsize=10)
plt.tight_layout(); plt.savefig('results/figs/fig2_landmark_grid.png', dpi=200); plt.close()
# ---------- Fig 3: validation (discrimination vs calibration transport)
v = pd.read_csv('results/validation.csv'); v = v[(v.model == 'HGB') & (v.L == 2.0)].reset_index(drop=True); cvauc = pd.read_csv('results/grid_H3_1_2_3_5.csv').query("L==2.0 and model=='HGB'").cv_auc.iloc[0]
short = ['Temporal\n(born >=2005)', 'Birth-cohort\nshift', 'Non-Medicaid\n-> Medicaid', 'Medicaid ->\nnon-Medicaid', 'White ->\nBlack']
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
ax[0].bar(range(5), v.auc, color=C['blue'], yerr=[v.auc - v.ci_lo, v.ci_hi - v.auc], capsize=3); ax[0].axhline(cvauc, color=C['red'], ls='--', lw=1, label=f'Internal CV AUC ({cvauc:.3f})'); ax[0].axhline(.5, color='k', lw=.5)
ax[0].set_ylim(.45, .70); ax[0].set_xticks(range(5)); ax[0].set_xticklabels(short, fontsize=8); ax[0].set_ylabel('ROC-AUC in unseen group (95% CI)'); ax[0].legend(frameon=False, fontsize=8); ax[0].set_title('(a) Discrimination transports', fontsize=10)
from matplotlib.ticker import NullFormatter
ax[1].bar(range(5), v.oe - 1, bottom=1, color=[C['red'] if (o < .8 or o > 1.25) else C['green'] for o in v.oe]); ax[1].axhline(1, color='k', lw=1); ax[1].set_yscale('log'); ax[1].set_ylim(.28, 2.0)
ax[1].set_yticks([.3, .5, .7, 1, 1.5, 2]); ax[1].set_yticklabels(['0.3', '0.5', '0.7', '1', '1.5', '2']); ax[1].yaxis.set_minor_formatter(NullFormatter())
for i, o in enumerate(v.oe): ax[1].text(i, o * (1.05 if o > 1 else .93), f'{o:.2f}', ha='center', va='bottom' if o > 1 else 'top', fontsize=9)
ax[1].set_xticks(range(5)); ax[1].set_xticklabels(short, fontsize=8); ax[1].set_ylabel('Observed / expected events'); ax[1].set_title('(b) Calibration does not (1 = perfect)', fontsize=10)
plt.tight_layout(); plt.savefig('results/figs/fig3_validation.png', dpi=200); plt.close()
# ---------- Fig 4: calibration + decision curve
r = oofs[2.0]; y, p = r['y'], r['oof']['HGB']; q = pd.qcut(p, 10, duplicates='drop'); g = pd.DataFrame({'p': p, 'y': y, 'q': q}).groupby('q', observed=True).agg(p=('p', 'mean'), y=('y', 'mean'))
dca = pickle.load(open('results/dca.pkl', 'rb'))[2.0]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot([0, .1], [0, .1], 'k--', lw=1); ax[0].plot(g.p, g.y, 'o-', color=C['blue']); ax[0].set_xlabel('Mean predicted risk (decile)'); ax[0].set_ylabel('Observed event rate'); ax[0].set_title('(a) Reliability, age-2 landmark (out-of-fold)', fontsize=10)
ax[1].plot(dca['ths'], dca['nb'], color=C['blue'], label='HGB model'); ax[1].plot(dca['ths'], dca['nball'], color=C['grey'], label='Treat all'); ax[1].axhline(0, color='k', lw=.8, label='Treat none'); ax[1].set_ylim(-.005, .03); ax[1].set_xlabel('Threshold probability'); ax[1].set_ylabel('Net benefit'); ax[1].legend(frameon=False); ax[1].set_title('(b) Decision curve analysis', fontsize=10)
plt.tight_layout(); plt.savefig('results/figs/fig4_calibration_dca.png', dpi=200); plt.close()
# ---------- Fig 5: SHAP
nice = {'PRE_ASTHRX': 'Asthma Rx before landmark', 'YRS_ASTHRX': 'Years since 1st asthma Rx', 'PRE_DERM': 'Atopic dermatitis before landmark', 'YRS_DERM': 'Years since dermatitis onset', 'PRE_RHIN': 'Allergic rhinitis before landmark', 'YRS_RHIN': 'Years since rhinitis onset', 'PRE_ASTH': 'Asthma dx before landmark', 'YRS_ASTH': 'Years since asthma onset', 'N_PRE_COMORB': 'Number of prior comorbidities', 'age_entry': 'Age at registry entry', 'medicaid': 'Medicaid', 'sex_female': 'Female sex', 'race_black': 'Black race', 'race_api': 'Asian/Pacific Isl.', 'race_other': 'Other race', 'race_unknown': 'Race unknown', 'hispanic': 'Hispanic'}
top = imp.mean(1).sort_values(ascending=False).head(9).index; hm = imp.loc[top]
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={'width_ratios': [1, 1.1]})
im = ax[0].imshow(hm.values, cmap='Blues', aspect='auto'); ax[0].set_xticks(range(4)); ax[0].set_xticklabels(hm.columns); ax[0].set_yticks(range(len(hm))); ax[0].set_yticklabels([nice.get(i, i) for i in hm.index], fontsize=8)
for i in range(hm.shape[0]):
    for j in range(hm.shape[1]): ax[0].text(j, i, f'{hm.values[i, j]:.3f}', ha='center', va='center', fontsize=7, color='white' if hm.values[i, j] > hm.values.max() * .6 else 'black')
ax[0].set_title('(a) Mean |SHAP| by landmark age', fontsize=10)
plt.sca(ax[1]); shap.summary_plot(sv2, samp2.rename(columns=nice), max_display=9, show=False, plot_size=None); ax[1].set_title('(b) SHAP beeswarm, age-2 landmark', fontsize=10)
plt.tight_layout(); plt.savefig('results/figs/fig5_shap.png', dpi=200); plt.close(); print('figs ok')
