"""Q2, kandidát B: gradient boosting (HistGradientBoosting, log-loss). Počet stromů B se volí z CV křivky po bankách (early stopping vypnutý).
Ladění: náhodné prohledávání (learning rate na log škále, hloubka/listy, min. list, L2, podíl příznaků), 5-násobná CV po bankách.
Pro každou konfiguraci sledujeme validační log-loss po každém stromu (staged_predict_proba) -> křivka B.
"""
import time
from trn_common import *
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss, roc_auc_score

d = load(); y = d.y.values; g = d.lender.values; X = X_trees(d)
cat_mask = [c in CAT for c in X.columns]
folds = list(GroupKFold(5).split(X, y, g))
rng = np.random.RandomState(SEED)
N_CONF, MAXB = 10, 500
confs = []
for i in range(N_CONF):
    confs.append(dict(learning_rate=float(10 ** rng.uniform(-1.7, -0.7)),     # 0.02 až 0.2, log škála
                      max_leaf_nodes=int(rng.choice([8, 16, 31, 64])),
                      min_samples_leaf=int(rng.choice([20, 50, 100, 200, 400])),
                      l2_regularization=float(rng.choice([0.0, 1.0, 10.0])),
                      max_features=float(rng.choice([0.5, 0.8, 1.0]))))
confs.insert(0, dict(learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=0.0, max_features=1.0))  # výchozí hodnoty sklearn
rows, curves = [], {}
t0 = time.time()
SEARCH = OUT / "q2_boost_search.csv"
if SEARCH.exists():
    print("Načítám hotové prohledávání:", SEARCH)
    rows = pd.read_csv(SEARCH).to_dict("records")
else:
    for ci, cf in enumerate(confs):
        ll_curve = np.zeros((5, MAXB)); aucs = []
        for k, (tr, te) in enumerate(folds):
            m = HGB(loss="log_loss", max_iter=MAXB, early_stopping=False, categorical_features=cat_mask, random_state=SEED, **cf).fit(X.iloc[tr], y[tr])
            for j, p in enumerate(m.staged_predict_proba(X.iloc[te])):
                ll_curve[k, j] = log_loss(y[te], np.clip(p[:, 1], 1e-6, 1 - 1e-6)) if (j % 10 == 9 or j == MAXB - 1) else np.nan
            # AUC při konci
        mean = np.nanmean(ll_curve, axis=0); idx = np.where(~np.isnan(mean))[0]
        jb = idx[np.argmin(mean[idx])]
        se = np.nanstd(ll_curve[:, jb], ddof=1) / np.sqrt(5)
        curves[ci] = mean[idx].tolist()
        rows.append(dict(conf=ci, **cf, best_trees=int(jb + 1), cv_logloss=float(mean[jb]), se=float(se), at_max=bool(jb + 1 >= MAXB - 9)))
        print(ci, rows[-1], round(time.time() - t0), "s", flush=True)

res = pd.DataFrame(rows)
if not SEARCH.exists():
    res.to_csv(SEARCH, index=False); json.dump(curves, open(OUT / "q2_boost_curves.json", "w"))
best = res.loc[res.cv_logloss.idxmin()]
# jednodušší model v rámci 1 SE (méně stromů x menší listy)
# pravidlo jedné SE; konfigurace, jejichž optimum leží na hranici rozsahu (B = max), se nevybírají (hranici bychom měli rozšířit)
ok = res[(res.cv_logloss <= best.cv_logloss + best.se) & (~res.at_max)]
simple = ok.sort_values(["max_leaf_nodes", "best_trees"]).iloc[0]
print("nejlepší", best.to_dict()); print("jednodušší v 1 SE", simple.to_dict())
# finální fit + citlivost na seed (3 seedy) -> rozptyl CV log-lossu a kritéria
cf = {k: simple[k] for k in ["learning_rate", "max_leaf_nodes", "min_samples_leaf", "l2_regularization", "max_features"]}
cf["max_leaf_nodes"] = int(cf["max_leaf_nodes"]); cf["min_samples_leaf"] = int(cf["min_samples_leaf"])
B = int(simple.best_trees)
seed_rows = []
for sd in [1, 2, 3]:
    oof = np.zeros(len(y))
    for k, (tr, te) in enumerate(folds):
        m = HGB(loss="log_loss", max_iter=B, early_stopping=False, categorical_features=cat_mask, random_state=sd, **cf).fit(X.iloc[tr], y[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
    seed_rows.append(dict(seed=sd, logloss=float(log_loss(y, oof)), auc=float(roc_auc_score(y, oof))))
    print(seed_rows[-1], flush=True)
final = HGB(loss="log_loss", max_iter=B, early_stopping=False, categorical_features=cat_mask, random_state=SEED, **cf).fit(X, y)
train_ll = float(log_loss(y, final.predict_proba(X)[:, 1]))
# alternativní kritérium: čtvercová ztráta (Brier) místo log-loss, stejné hyperparametry
from sklearn.ensemble import HistGradientBoostingRegressor as HGR
oof_l = np.zeros(len(y)); oof_s = np.zeros(len(y))
for k, (tr, te) in enumerate(folds):
    m1 = HGB(loss="log_loss", max_iter=B, early_stopping=False, categorical_features=cat_mask, random_state=SEED, **cf).fit(X.iloc[tr], y[tr])
    m2 = HGR(loss="squared_error", max_iter=B, early_stopping=False, categorical_features=cat_mask, random_state=SEED, **cf).fit(X.iloc[tr], y[tr])
    oof_l[te] = m1.predict_proba(X.iloc[te])[:, 1]; oof_s[te] = m2.predict(X.iloc[te])
alt = dict(brier_logloss_fit=float(np.mean((y - oof_l) ** 2)), brier_squared_fit=float(np.mean((y - oof_s) ** 2)),
           auc_logloss_fit=float(roc_auc_score(y, oof_l)), auc_squared_fit=float(roc_auc_score(y, oof_s)),
           logloss_logloss_fit=float(log_loss(y, np.clip(oof_l, 1e-6, 1 - 1e-6))), logloss_squared_fit=float(log_loss(y, np.clip(oof_s, 0.001, 0.999))),
           share_sq_outside_01=float(((oof_s < 0) | (oof_s > 1)).mean()), corr=float(np.corrcoef(oof_l, oof_s)[0, 1]))
print(alt)
oof_all = dict(oof_boost=oof_l.tolist())
json.dump(dict(best=best.to_dict(), chosen=simple.to_dict(), B=B, seeds=seed_rows, train_logloss=train_ll, alt=alt, n_iter_final=int(final.n_iter_),
               confs=len(confs), maxB=MAXB, seed=SEED), open(OUT / "q2_boost.json", "w"), indent=1, default=float)
np.save(OUT / "oof_boost.npy", oof_l)
print("hotovo", round(time.time() - t0), "s")
