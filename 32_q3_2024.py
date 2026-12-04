"""Assurance, inferenční blok: Q3 (FHA vs. běžný úvěr) na 2024 se ZMRAZENOU konfigurací z Part II (bez ladění) + placebo test.
Placebo: 'FHA' se náhodně přeházejí uvnitř banky (zachová podíl FHA banky, přeruší vazbu na žadatele a výsledek) -> efekt má být 0.
"""
import sys, time
from trn_common import *
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import roc_auc_score
YEAR = int(sys.argv[1]) if len(sys.argv) > 1 else 2024
d = load(YEAR); d = d[d.loan_type.isin(["1", "2"])].reset_index(drop=True); t0 = time.time()
cfg = json.load(open(OUT / "q3_dml.json"))["config"]
y = d.y.values; g = d.lender.values; a0 = d.fha.values
X = X_trees(d).drop(columns=["loan_type_n"])
X["lender_n_log"] = np.log(d.groupby("lender").lender.transform("size")); X["lender_mean_ltv"] = d.groupby("lender").ltv.transform("mean")
cat_mask = [c in CAT for c in X.columns]
def make(c, seed): return HGB(early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, max_iter=1500, categorical_features=cat_mask, random_state=seed, **c)
def crossfit(a, seed):
    rng = np.random.RandomState(seed); perm = rng.permutation(g.max() + 1); fold_of = perm[g] % 5
    e = np.zeros(len(y)); m1 = np.zeros(len(y)); m0 = np.zeros(len(y))
    for k in range(5):
        te = np.where(fold_of == k)[0]; tr = np.where(fold_of != k)[0]
        e[te] = make(cfg["propensity"], seed).fit(X.iloc[tr], a[tr]).predict_proba(X.iloc[te])[:, 1]
        t1 = tr[a[tr] == 1]; tz = tr[a[tr] == 0]
        m1[te] = make(cfg["outcome_FHA"], seed).fit(X.iloc[t1], y[t1]).predict_proba(X.iloc[te])[:, 1]
        m0[te] = make(cfg["outcome_conv"], seed).fit(X.iloc[tz], y[tz]).predict_proba(X.iloc[te])[:, 1]
    return e, m1, m0
def aipw(a, e, m1, m0, lo, hi):
    keep = (e > lo) & (e < hi); ec = e[keep]
    psi = (m1 - m0)[keep] + a[keep] * (y[keep] - m1[keep]) / ec - (1 - a[keep]) * (y[keep] - m0[keep]) / (1 - ec)
    est = psi.mean(); s = pd.Series(psi - est).groupby(g[keep]).sum(); se = float(np.sqrt((s ** 2).sum()) / len(psi))
    return dict(est_pp=float(est * 100), se_pp=se * 100, ci_pp=[float((est - 1.96 * se) * 100), float((est + 1.96 * se) * 100)], share_kept=float(keep.mean()), n=int(keep.sum()))
R = dict(year=YEAR, n=int(len(y)), fha_share=float(a0.mean()), raw=dict(fha=float(y[a0 == 1].mean()), conv=float(y[a0 == 0].mean())))
e, m1, m0 = crossfit(a0, SEED); R["propensity_auc"] = float(roc_auc_score(a0, e)); R["share_extreme_prop"] = float(((e < .05) | (e > .95)).mean())
for lo, hi in [(0.0, 1.0), (0.01, 0.99), (0.05, 0.95), (0.1, 0.9)]:
    R[f"aipw_{lo}_{hi}"] = aipw(a0, e, m1, m0, lo, hi); print(lo, hi, R[f"aipw_{lo}_{hi}"], round(time.time() - t0), "s", flush=True)
# placebo: přehození FHA uvnitř banky
rng = np.random.RandomState(SEED + 1)
ap = a0.copy()
for lei, idx in pd.Series(np.arange(len(g))).groupby(g):
    ap[idx.values] = rng.permutation(a0[idx.values])
ep, p1, p0 = crossfit(ap, SEED)
R["placebo"] = {f"{lo}_{hi}": aipw(ap, ep, p1, p0, lo, hi) for lo, hi in [(0.0, 1.0), (0.05, 0.95)]}
pl = R["placebo"]["0.05_0.95"]; R["placebo_t"] = float(pl["est_pp"] / pl["se_pp"]); print("placebo", pl, round(time.time() - t0), "s", flush=True)
est = R["aipw_0.05_0.95"]["est_pp"] / 100; base = R["raw"]["conv"]; rr = (base + est) / base; rr_ = 1 / rr if rr < 1 else rr
R["e_value"] = float(rr_ + np.sqrt(rr_ * (rr_ - 1))); R["config"] = cfg
json.dump(R, open(OUT / f"q3_dml_{YEAR}.json", "w"), indent=1, default=float); print("hotovo", round(time.time() - t0), "s")
