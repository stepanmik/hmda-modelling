"""Základní modely pro Q2: průměr z tréninku a logistika jen z DTI a LTV (bez penalizace), CV po bankách uvnitř 2023."""
from trn_common import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss
d = load(); y = d.y.values; g = d.lender.values
oof0 = np.zeros(len(y)); oof1 = np.zeros(len(y)); it = []
for tr, te in GroupKFold(5).split(d, y, g):
    oof0[te] = y[tr].mean()
    Z = d[["dti", "ltv"]].copy(); med = Z.iloc[tr].median(); Z = Z.fillna(med); Z["dti_na"] = d.dti_na
    sc = StandardScaler().fit(Z.iloc[tr]); m = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000, tol=1e-8).fit(sc.transform(Z.iloc[tr]), y[tr])
    oof1[te] = m.predict_proba(sc.transform(Z.iloc[te]))[:, 1]; it.append(int(m.n_iter_[0]))
res = {k: dict(logloss=float(log_loss(y, np.clip(o, 1e-6, 1 - 1e-6))), brier=float(brier_score_loss(y, o)), auc=float(roc_auc_score(y, o)))
       for k, o in [("mean", oof0), ("logit_dti_ltv", oof1)]}
res["iters_lbfgs"] = it
print(res); json.dump(res, open(OUT / "q2_baseline.json", "w"), indent=1)
