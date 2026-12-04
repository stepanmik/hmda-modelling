"""Q2, kandidát A: elastic-net logistická regrese se splajny. Kritérium: log-loss + elastic-net penalizace.
Alternativní kritérium: čtvercová ztráta (penalizovaný lineární pravděpodobnostní model).
Ladění: 5-násobná CV seskupená podle banky UVNITŘ 2023; cesta lambda (log škála) x alpha; pravidlo jedné SE.
"""
import time
from trn_common import *
from enet import fit_logit_enet, predict
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss
from sklearn.linear_model import ElasticNet

d = load(); y = d.y.values; g = d.lender.values
folds = list(GroupKFold(5).split(d, y, g))
ALPHAS = [0.2, 0.8]          # podíl L1 (0.2 ~ ridge-like, 0.8 ~ lasso-like)
NLAM, RATIO = 20, 1e-4       # lambda: 20 hodnot na log škále z lambda_max dolů na 1e-4 * lambda_max
rows = []
t0 = time.time()
CVF = OUT / 'q2_enet_cv.csv'
prep = []
for k, (tr, te) in enumerate(folds):
    X = X_linear(d, ref=d.iloc[tr]); sc = StandardScaler().fit(X.iloc[tr])
    prep.append((sc.transform(X.iloc[tr]), sc.transform(X.iloc[te])))
if CVF.exists():
    print('Načítám hotové ladění:', CVF); agg = pd.read_csv(CVF); cv = None
else:
    for alpha in ALPHAS:
        for k, (tr, te) in enumerate(folds):
            Xtr, Xte = prep[k]
            lam_max = np.max(np.abs(Xtr.T @ (y[tr] - y[tr].mean()))) / (len(tr) * alpha)
            lams = lam_max * np.logspace(0, np.log10(RATIO), NLAM)
            b = None
            for lam in lams:
                b, info = fit_logit_enet(Xtr, y[tr], lam, alpha, b0=b, tol=1e-5, max_iter=2000)
                p = np.clip(predict(Xte, b), 1e-6, 1 - 1e-6)
                rows.append(dict(alpha=alpha, fold=k, lam=lam, logloss=log_loss(y[te], p), auc=roc_auc_score(y[te], p),
                                 brier=brier_score_loss(y[te], p), nnz=info["nnz"], iters=info["iters"], conv=info["converged"],
                                 gradmap=info["grad_map"]))
            print("alpha", alpha, "fold", k, "hotovo", round(time.time() - t0), "s", flush=True)
    cv = pd.DataFrame(rows)
    # lambda se mezi foldy liší (lam_max závisí na foldu) -> index podle pořadí na cestě
    cv["step"] = cv.groupby(["alpha", "fold"]).cumcount()
    agg = cv.groupby(["alpha", "step"]).agg(lam=("lam", "mean"), ll=("logloss", "mean"), sd=("logloss", "std"), auc=("auc", "mean"),
                                             nnz=("nnz", "mean"), conv=("conv", "mean")).reset_index()
    agg["se"] = agg.sd / np.sqrt(5)
    agg.to_csv(OUT / "q2_enet_cv.csv", index=False)

best = agg.loc[agg.ll.idxmin()]
ok = agg[(agg.alpha == best.alpha) & (agg.ll <= best.ll + best.se)]
chosen = ok.loc[ok.lam.idxmax()]          # pravidlo jedné SE: nejsilnější penalizace v rámci 1 SE
print("min CV log-loss", best.to_dict()); print("one-SE", chosen.to_dict())

# --- finální fit na celém 2023 s vybranou penalizací (relativně k lambda_max, protože lam_max se liší podle dat)
X = X_linear(d, ref=d); cols = list(X.columns); sc = StandardScaler().fit(X); Xs = sc.transform(X)
alpha = float(chosen.alpha); rel = chosen.lam / agg[(agg.alpha == alpha) & (agg.step == 0)].lam.iloc[0]
lam_max = np.max(np.abs(Xs.T @ (y - y.mean()))) / (len(y) * alpha)
lam = lam_max * rel
coef, info = fit_logit_enet(Xs, y, lam, alpha, tol=1e-6, max_iter=5000)
p = predict(Xs, coef)
beta = pd.Series(coef[1:], index=cols); top = beta.reindex(beta.abs().sort_values(ascending=False).index).head(8)
print("finální fit", info, "lam", lam, "nnz", (coef[1:] != 0).sum(), "z", len(cols))

# --- alternativní kritérium: čtvercová ztráta (elastic net lineární pravděpodobnostní model), ladění CV podle Brierova skóre
alts = []
for a2 in [0.2]:
    for lam2 in [1e-3, 1e-4, 1e-5]:
        bs = []
        for k, (tr, te) in enumerate(folds):
            Xtr, Xte = prep[k]
            m = ElasticNet(alpha=lam2, l1_ratio=a2, max_iter=300, tol=1e-3, random_state=SEED).fit(Xtr, y[tr])
            bs.append(np.mean((y[te] - m.predict(Xte)) ** 2))
        alts.append(dict(l1_ratio=a2, lam=lam2, brier_cv=np.mean(bs)))
alts = pd.DataFrame(alts); alts.to_csv(OUT / "q2_enet_alt_cv.csv", index=False)
ba = alts.loc[alts.brier_cv.idxmin()]
m2 = ElasticNet(alpha=ba.lam, l1_ratio=ba.l1_ratio, max_iter=5000, tol=1e-6, random_state=SEED).fit(Xs, y)
p2 = m2.predict(Xs)
# srovnání v CV (stejné foldy): predikce log-loss modelu vs. LPM
oof1 = np.zeros(len(y)); oof2 = np.zeros(len(y))
for k, (tr, te) in enumerate(folds):
    Xtr, Xte = prep[k]
    lam_max_k = np.max(np.abs(Xtr.T @ (y[tr] - y[tr].mean()))) / (len(tr) * alpha)
    b, _ = fit_logit_enet(Xtr, y[tr], lam_max_k * rel, alpha, tol=1e-5, max_iter=3000)
    oof1[te] = predict(Xte, b)
    oof2[te] = ElasticNet(alpha=ba.lam, l1_ratio=ba.l1_ratio, max_iter=3000, tol=1e-5, random_state=SEED).fit(Xtr, y[tr]).predict(Xte)
cmp = dict(
    logloss_logit=log_loss(y, np.clip(oof1, 1e-6, 1 - 1e-6)), brier_logit=brier_score_loss(y, oof1), auc_logit=roc_auc_score(y, oof1),
    brier_lpm=float(np.mean((y - oof2) ** 2)), auc_lpm=roc_auc_score(y, oof2),
    logloss_lpm_clipped=log_loss(y, np.clip(oof2, 0.005, 0.995)),
    share_lpm_outside_01=float(((oof2 < 0) | (oof2 > 1)).mean()), corr_pred=float(np.corrcoef(oof1, oof2)[0, 1]),
    mean_abs_diff_pred=float(np.mean(np.abs(oof1 - oof2))),
    nnz_lpm=int((m2.coef_ != 0).sum()))
# koeficienty: shoda znamének a pořadí (standardizované vstupy, LPM v p.b. vs. logit v log-šancích)
both = pd.DataFrame({"logit": beta, "lpm": pd.Series(m2.coef_, index=cols)})
nz = both[(both.logit != 0) | (both.lpm != 0)]
cmp["sign_agreement_nonzero_both"] = float((np.sign(nz.logit) == np.sign(nz.lpm))[(nz.logit != 0) & (nz.lpm != 0)].mean())
cmp["spearman_abs_coef"] = float(both.abs().corr(method="spearman").iloc[0, 1])
print(cmp)
res = dict(chosen=chosen.to_dict(), best=best.to_dict(), final=dict(info=info, lam=lam, alpha=alpha, rel_lam=rel, nnz=int((coef[1:] != 0).sum()), p_total=len(cols),
           top=top.round(3).to_dict(), train_logloss=float(log_loss(y, p))), alt=dict(best=ba.to_dict(), cmp=cmp, scale=float(len(cols))),
           conv_share_cv=float(agg.conv.mean()),
           seed=SEED, tol=1e-5, tol_final=1e-6)
json.dump(res, open(OUT / "q2_enet.json", "w"), indent=1, default=float)
beta.to_csv(OUT / "q2_enet_coef.csv"); print("hotovo", round(time.time() - t0), "s")
