"""Q3 (příčina): FHA vs. běžný úvěr, AIPW / double ML s boostovanými nuisance modely, křížové proložení po bankách. Jen 2023.
Kritérium obou nuisance modelů: log-loss (propensity i výsledek). Hyperparametry nuisance modelů: malá mřížka, 5-násobná CV po bankách
(learning rate x listy), počet stromů early stoppingem. SE z influenční funkce, shlukované po bankách.
Alternativní kritérium: výsledek odhadnutý čtvercovou ztrátou (Brier) místo log-loss.
Citlivost: oříznutí propensity 0.05/0.95 a 0.1/0.9; E-value.
"""
import time
from trn_common import *
from sklearn.ensemble import HistGradientBoostingClassifier as HGB, HistGradientBoostingRegressor as HGR
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss, roc_auc_score

d = load(); d = d[d.loan_type.isin(["1", "2"])].reset_index(drop=True); t0 = time.time()
a = d.fha.values; y = d.y.values; g = d.lender.values
# kovariáty před rozhodnutím + kontext banky (jen z kovariát, ne z výsledku)
X = X_trees(d).drop(columns=["loan_type_n"])
X["lender_n_log"] = np.log(d.groupby("lender").lender.transform("size"))
X["lender_mean_ltv"] = d.groupby("lender").ltv.transform("mean")
cat_mask = [c in CAT for c in X.columns]
folds = list(GroupKFold(5).split(X, a, g))
grid = [dict(learning_rate=lr, max_leaf_nodes=ml) for lr in (0.1, 0.05) for ml in (8, 31)]

def make(cf, seed=SEED, clf=True):
    cls = HGB if clf else HGR
    kw = dict(early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, max_iter=int(os.environ.get("Q3_MAXITER", 1500)), categorical_features=cat_mask, random_state=seed, **cf)
    return cls(**kw)

# ---- ladění nuisance modelů (CV po bankách, log-loss)
tune = []
for name, target, rows_sel in [("propensity", a, None), ("outcome_FHA", y, a == 1), ("outcome_conv", y, a == 0)]:
    for cf in grid:
        ll = []
        for tr, te in folds:
            if rows_sel is not None:
                tr = tr[rows_sel[tr]]; te = te[rows_sel[te]]
            m = make(cf).fit(X.iloc[tr], target[tr])
            ll.append(log_loss(target[te], np.clip(m.predict_proba(X.iloc[te])[:, 1], 1e-6, 1 - 1e-6)))
        tune.append(dict(model=name, **cf, cv_logloss=float(np.mean(ll)), se=float(np.std(ll, ddof=1) / np.sqrt(5)), trees=int(m.n_iter_)))
        print(tune[-1], round(time.time() - t0), "s", flush=True)
tune = pd.DataFrame(tune); tune.to_csv(OUT / "q3_nuisance_tuning.csv", index=False)
best = {n: tune[tune.model == n].sort_values("cv_logloss").iloc[0] for n in tune.model.unique()}
cfg = {n: dict(learning_rate=float(b.learning_rate), max_leaf_nodes=int(b.max_leaf_nodes)) for n, b in best.items()}
print(cfg)

# ---- křížové proložení (jiné rozdělení po bankách než při ladění: seed-based permutace bank)
def crossfit(seed, clf_outcome=True):
    rng = np.random.RandomState(seed); perm = rng.permutation(g.max() + 1); fold_of = perm[g] % 5
    e = np.zeros(len(y)); m1 = np.zeros(len(y)); m0 = np.zeros(len(y)); iters = []
    for k in range(5):
        te = np.where(fold_of == k)[0]; tr = np.where(fold_of != k)[0]
        pe = make(cfg["propensity"], seed).fit(X.iloc[tr], a[tr]); e[te] = pe.predict_proba(X.iloc[te])[:, 1]
        t1 = tr[a[tr] == 1]; t0_ = tr[a[tr] == 0]
        if clf_outcome:
            o1 = make(cfg["outcome_FHA"], seed).fit(X.iloc[t1], y[t1]); o0 = make(cfg["outcome_conv"], seed).fit(X.iloc[t0_], y[t0_])
            m1[te] = o1.predict_proba(X.iloc[te])[:, 1]; m0[te] = o0.predict_proba(X.iloc[te])[:, 1]
        else:
            o1 = make(cfg["outcome_FHA"], seed, clf=False).fit(X.iloc[t1], y[t1]); o0 = make(cfg["outcome_conv"], seed, clf=False).fit(X.iloc[t0_], y[t0_])
            m1[te] = np.clip(o1.predict(X.iloc[te]), 0, 1); m0[te] = np.clip(o0.predict(X.iloc[te]), 0, 1)
        iters.append((pe.n_iter_, o1.n_iter_, o0.n_iter_))
    return e, m1, m0, iters

def aipw(e, m1, m0, lo, hi):
    keep = (e > lo) & (e < hi); ec = e[keep]
    psi = (m1 - m0)[keep] + a[keep] * (y[keep] - m1[keep]) / ec - (1 - a[keep]) * (y[keep] - m0[keep]) / (1 - ec)
    est = psi.mean(); s = pd.Series(psi - est).groupby(g[keep]).sum()
    se = float(np.sqrt((s ** 2).sum()) / len(psi))
    return dict(est_pp=float(est * 100), se_pp=se * 100, ci_pp=[float((est - 1.96 * se) * 100), float((est + 1.96 * se) * 100)], share_kept=float(keep.mean()), n=int(keep.sum()))

results = {}
e, m1, m0, iters = crossfit(SEED)
results["propensity_auc"] = float(roc_auc_score(a, e))
results["propensity_share_lt05_gt95"] = float(((e < .05) | (e > .95)).mean())
for lo, hi in [(0.0, 1.0), (0.01, 0.99), (0.05, 0.95), (0.1, 0.9)]:
    results[f"aipw_trim_{lo}_{hi}"] = aipw(e, m1, m0, lo, hi)
    print(lo, hi, results[f"aipw_trim_{lo}_{hi}"], flush=True)
results["nuisance_trees_per_fold"] = iters
# stabilita přes seedy (jiné rozdělení bank i seed boostingu), ořez 0.05
rep = []
for sd in (1, 2, 3):
    e_, m1_, m0_, _ = crossfit(sd); rep.append(aipw(e_, m1_, m0_, 0.05, 0.95)["est_pp"])
results["seed_spread_est_pp"] = rep
print("seedy", rep, flush=True)
# alternativní kritérium: výsledek čtvercovou ztrátou
e2, m12, m02, _ = crossfit(SEED, clf_outcome=False)
results["alt_squared_loss_outcome"] = aipw(e2, m12, m02, 0.05, 0.95)
print(results["alt_squared_loss_outcome"], flush=True)
# E-value (pro ořez 0.05/0.95)
est = results["aipw_trim_0.05_0.95"]["est_pp"] / 100; base = float(y[a == 0].mean())
rr = (base + est) / base; rr_ = 1 / rr if rr < 1 else rr; results["rr"] = float(rr); results["e_value"] = float(rr_ + np.sqrt(rr_ * (rr_ - 1)))
results["raw"] = dict(fha=float(y[a == 1].mean()), conv=float(y[a == 0].mean()), n=int(len(y)), fha_share=float(a.mean()))
results["config"] = cfg; results["seed"] = SEED
json.dump(results, open(OUT / "q3_dml.json", "w"), indent=1, default=float)
print("hotovo", round(time.time() - t0), "s")
