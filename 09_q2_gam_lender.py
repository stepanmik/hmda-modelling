"""Q2, kandidát C: aditivní splajnový logistický model s náhodným interceptem banky (GAM + random intercept).
Kritérium: Laplaceova aproximace marginální log-věrohodnosti s ridge penalizací splajnů.
Ladění: počet uzlů splajnu {4, 6} x ridge penalizace {10, 100} (první běh i 1) (v jednotkách součtu log-věrohodnosti), 5-násobná CV po bankách.
V CV jsou validační banky NEZNÁMÉ (intercept = 0), což odpovídá nové bance; doplňkově měříme i případ známé banky (náhodné foldy).
Sigma náhodného interceptu se odhaduje na plných datech; v CV je pevná (kvůli času), v finálním fitu se odhaduje znovu.
"""
import time
from trn_common import *
import glmm
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import log_loss, roc_auc_score

d = load(); y = d.y.values; g = d.lender.values
t0 = time.time()

def design(d, tr, knots):
    X = X_linear(d, ref=d.iloc[tr], knots=knots)
    sc = StandardScaler().fit(X.iloc[tr]); Z = sc.transform(X)
    return np.c_[np.ones(len(Z)), Z]

def lam_vec(p, lam):
    v = np.full(p, float(lam)); v[0] = 0.0; return v

# 1) sigma na plných datech (výchozí konfigurace) -> pevné sigma pro CV
all_idx = np.arange(len(y))
X0 = design(d, all_idx, 5)
if os.environ.get("GAM_SIGMA_CACHED"):
    r0 = dict(s=float(os.environ["GAM_SIGMA_CACHED"]), info={"cached": True})     # sigma z prvního běhu
else:
    r0 = glmm.fit(X0, y, g, lam=lam_vec(X0.shape[1], 10.0))
s_cv = r0["s"]; print("sigma (plná data, knots=5, lam=10):", round(s_cv, 3), r0["info"], round(time.time() - t0), "s", flush=True)

# Pozn.: první běh (viz gam_run1.out) dopočítal (4, 1) a (4, 10): CV log-loss 0.33167 a 0.33169 -> penalizace skoro nemá vliv.
# Kvůli času (jeden fit ~11 min) zúžená mřížka: uzly {4, 6} x penalizace {10, 100}; (4,1) vynecháno.
grid = [(4, 10.0), (4, 100.0), (6, 10.0), (6, 100.0)]
folds = list(GroupKFold(5).split(d, y, g)); folds_seen = list(KFold(5, shuffle=True, random_state=SEED).split(d))
rows = []
for knots, lam in grid:
    ll, auc, ll_seen = [], [], []
    for k, (tr, te) in enumerate(folds):
        X = design(d, tr, knots); lv = lam_vec(X.shape[1], lam)
        r = glmm.fit(X[tr], y[tr], g[tr], lam=lv, s_fixed=s_cv)
        p = glmm.predict(X[te], None, r)                       # neznámé banky: intercept 0
        ll.append(log_loss(y[te], np.clip(p, 1e-6, 1 - 1e-6))); auc.append(roc_auc_score(y[te], p))
    # známé banky: náhodné foldy, intercept banky z trénovací části (jen pro konfiguraci, bez dalšího ladění)
    tr, te = folds_seen[0]
    X = design(d, tr, knots); lv = lam_vec(X.shape[1], lam)
    codes = pd.Series(g[tr]).astype("category"); cmap = {c: i for i, c in enumerate(codes.cat.categories)}
    r = glmm.fit(X[tr], y[tr], codes.cat.codes.values, lam=lv, s_fixed=s_cv)
    gte = np.array([cmap.get(c, -1) for c in g[te]])
    p = glmm.predict(X[te], gte, r)
    ll_seen = log_loss(y[te], np.clip(p, 1e-6, 1 - 1e-6))
    rows.append(dict(knots=knots, lam=lam, cv_logloss=np.mean(ll), se=np.std(ll, ddof=1) / np.sqrt(5), cv_auc=np.mean(auc),
                     known_lender_logloss_1fold=ll_seen, grad_norm_b=r["info"]["grad_norm_b"], iters=r["info"]["iters"]))
    print(rows[-1], round(time.time() - t0), "s", flush=True)
res = pd.DataFrame(rows); res.to_csv(OUT / "q2_gam_cv.csv", index=False)
best = res.loc[res.cv_logloss.idxmin()]
ok = res[res.cv_logloss <= best.cv_logloss + best.se]
chosen = ok.sort_values(["lam", "knots"], ascending=[False, True]).iloc[0]    # pravidlo jedné SE: silnější penalizace, méně uzlů
print("nejlepší", best.to_dict()); print("vybráno", chosen.to_dict())

# 2) finální fit s odhadem sigma na plných datech 2023, několik startů pro kontrolu konvergence
Xf = design(d, all_idx, int(chosen.knots)); lv = lam_vec(Xf.shape[1], chosen.lam)
fits = []
for start_s in (0.3, 1.0):
    r = glmm.fit(Xf, y, g, lam=lv, s_bounds=(start_s / 3, start_s * 3))      # různé rozsahy vyhledávání sigma
    fits.append(dict(bounds=(start_s / 3, start_s * 3), sigma=r["s"], loglik=r["info"]["loglik_laplace"], grad_b=r["info"]["grad_norm_b"], grad_u=r["info"]["grad_norm_u"], iters=r["info"]["iters"]))
    print(fits[-1], flush=True)
rF = glmm.fit(Xf, y, g, lam=lv)
json.dump(dict(chosen=chosen.to_dict(), best=best.to_dict(), sigma_cv=s_cv, final=rF["info"], starts=fits,
               sigma_trace=rF["trace"], seed=SEED), open(OUT / "q2_gam.json", "w"), indent=1, default=float)
print("hotovo", round(time.time() - t0), "s")
