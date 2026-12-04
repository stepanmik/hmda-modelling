"""Q1 (inference): rozdíl v míře zamítnutí Black vs. White pro zvolený rok; výstup vysledky/q1_inference_<rok>.json.
Model Development II: python 10_q1_inference.py (rok 2023). Model Assurance I (I1): python 10_q1_inference.py 2024.
Odhadované parametry a standardní chyby:
  (1) rozdíl podílů, bootstrap po bankách (+ naivní SE a clusterově robustní SE jako srovnání)
  (2) logit s fixními efekty banky + předem dané kovariáty (ML, clusterově robustní sandwich SE po bankách), průměrný efekt v p.b. (ATT)
  (3) alternativní kritérium: lineární pravděpodobnostní model s fixními efekty (OLS, čtvercová ztráta), clusterové SE
  (4) smíšený logit: náhodný intercept banky (Laplace), model-based SE
Kovariáty jsou dány předem (žádný výběr proměnných na datech).
"""
import time
from trn_common import *
import glmm
from sklearn.preprocessing import StandardScaler

import sys
YEAR = int(sys.argv[1]) if len(sys.argv) > 1 else 2023
d = load(YEAR); t0 = time.time()
r = d[d.derived_race.isin(["White", "Black or African American"])].reset_index(drop=True)
y = r.y.values.astype(float); bl = r.black.values; g = r.lender.astype("category").cat.codes.values; G = g.max() + 1
print("n", len(r), "Black", bl.sum(), "banky", G)
out = {}

# ---- (1) rozdíl podílů, bootstrap po bankách
nb = np.bincount(g, bl, G); kb = np.bincount(g, bl * y, G)
nw = np.bincount(g, 1 - bl, G); kw = np.bincount(g, (1 - bl) * y, G)
gap = kb.sum() / nb.sum() - kw.sum() / nw.sum()
rng = np.random.RandomState(SEED); B = 4000
bs = np.empty(B)
for i in range(B):
    s = rng.randint(0, G, G)
    bs[i] = kb[s].sum() / nb[s].sum() - kw[s].sum() / nw[s].sum()
p1, p0 = kb.sum() / nb.sum(), kw.sum() / nw.sum()
se_naive = np.sqrt(p1 * (1 - p1) / nb.sum() + p0 * (1 - p0) / nw.sum())
# linearizace (delta metoda) po bankách
infl = (kb - p1 * nb) / nb.sum() - (kw - p0 * nw) / nw.sum()
se_cl = float(np.sqrt((infl ** 2).sum()))
out["diff"] = dict(rate_black=p1, rate_white=p0, gap=gap, se_naive=se_naive, se_cluster_delta=se_cl, boot_se=float(bs.std(ddof=1)),
                   ci_boot=np.percentile(bs, [2.5, 97.5]).tolist(), ci_naive=[gap - 1.96 * se_naive, gap + 1.96 * se_naive], B=B, seed=SEED)
print(out["diff"], flush=True)

# ---- společné kovariáty (předem dané): splajny DTI/LTV/příjem/výše úvěru, pásma DTI, typ úvěru, věk, dummy; bez county
X = X_linear(r, ref=r, knots=4)
X = X[[c for c in X.columns if not c.startswith("county_code_")]]
cols = list(X.columns); Xs = StandardScaler().fit_transform(X)
X1 = np.c_[bl.astype(float), Xs]                       # první sloupec = Black

# ---- (2) logit s fixními efekty banky (IRLS; efekty banky ~ nepenalizované: s = 1000), clusterový sandwich
def fe_logit(X1, y, g, G, lam_small=1e-3):
    p = X1.shape[1]; lam = np.full(p, lam_small)
    b, u, Hg, info = glmm.fit_given_sigma(X1, y, g, G, 1000.0, lam, tol=1e-9, max_iter=200)
    eta = X1 @ b + u[g]; mu = glmm._sig(eta); W = mu * (1 - mu) + 1e-12
    # partializace banky: x~ = x - (sum_g W x)/(sum_g W)
    xw = np.zeros((G, p)); np.add.at(xw, g, X1 * W[:, None]); Hg = np.bincount(g, W, G)
    Xt = X1 - (xw / Hg[:, None])[g]
    A = (Xt * W[:, None]).T @ Xt + np.diag(lam)
    sc = Xt * (y - mu)[:, None]
    S = np.zeros((G, p)); np.add.at(S, g, sc)
    Bm = S.T @ S
    Ai = np.linalg.inv(A)
    V = Ai @ Bm @ Ai * (G / (G - 1))
    return b, u, V, Ai, info
b_fe, u_fe, V_fe, Ai, info_fe = fe_logit(X1, y, g, G)
se_b = float(np.sqrt(V_fe[0, 0])); se_model = float(np.sqrt(Ai[0, 0]))
# průměrný efekt (ATT) v p.b.: střední rozdíl p(Black=1) - p(Black=0) mezi Black žadateli, banky fixní
def ame_att(bvec, u):
    idx = bl == 1
    eta0 = Xs[idx] @ bvec[1:] + u[g[idx]]
    return float(np.mean(glmm._sig(eta0 + bvec[0]) - glmm._sig(eta0)))
ame = ame_att(b_fe, u_fe)
draws = np.random.RandomState(SEED).multivariate_normal(b_fe, V_fe, size=1000)
ame_d = np.array([ame_att(bd, u_fe) for bd in draws])
out["fe_logit"] = dict(coef_black=float(b_fe[0]), odds_ratio=float(np.exp(b_fe[0])), se_cluster=se_b, se_model=se_model,
                       ci_or=[float(np.exp(b_fe[0] - 1.96 * se_b)), float(np.exp(b_fe[0] + 1.96 * se_b))], ame_att_pp=ame * 100,
                       ame_ci_pp=np.percentile(ame_d, [2.5, 97.5]).tolist(), info=info_fe, n_param=int(X1.shape[1] + G), tol=1e-9)
print(out["fe_logit"], round(time.time() - t0), "s", flush=True)

# nejhrubší kontrola: jen fixní efekty banky bez kovariát (logit)
Xb = bl.astype(float)[:, None]
b0_, u0_, V0_, Ai0, inf0 = fe_logit(Xb, y, g, G)
out["fe_logit_nocov"] = dict(coef=float(b0_[0]), se_cluster=float(np.sqrt(V0_[0, 0])), ame_att_pp=0.0)
idx = bl == 1
eta0 = u0_[g[idx]]; out["fe_logit_nocov"]["ame_att_pp"] = float(np.mean(glmm._sig(eta0 + b0_[0]) - glmm._sig(eta0))) * 100

# ---- (3) alternativní kritérium: LPM s fixními efekty (within), clusterové SE
def within(v, g, G):
    m = np.bincount(g, v, G) / np.bincount(g, None, G); return v - m[g]
yw = within(y, g, G); Xw = np.column_stack([within(X1[:, j], g, G) for j in range(X1.shape[1])])
bl_ols = np.linalg.lstsq(Xw, yw, rcond=1e-8)[0]   # minimální norma při kolinearitě dummy
res_ = yw - Xw @ bl_ols
A_ = Xw.T @ Xw; S = np.zeros((G, Xw.shape[1])); np.add.at(S, g, Xw * res_[:, None])
Ai_ = np.linalg.pinv(A_, rcond=1e-8, hermitian=True)
V_ = Ai_ @ (S.T @ S) @ Ai_ * (G / (G - 1))
out["fe_lpm"] = dict(gap_pp=float(bl_ols[0] * 100), se_pp=float(np.sqrt(V_[0, 0]) * 100),
                     ci_pp=[float((bl_ols[0] - 1.96 * np.sqrt(V_[0, 0])) * 100), float((bl_ols[0] + 1.96 * np.sqrt(V_[0, 0])) * 100)])
# bez kovariát
Xw0 = within(bl.astype(float), g, G)[:, None]; b0 = (Xw0[:, 0] @ yw) / (Xw0[:, 0] @ Xw0[:, 0])
out["fe_lpm_nocov_gap_pp"] = float(b0 * 100)
print(out["fe_lpm"], out["fe_lpm_nocov_gap_pp"], flush=True)

# ---- (4) smíšený logit s náhodným interceptem banky (Laplace)
Xm = np.c_[np.ones(len(y)), X1]
lam_m = np.r_[0.0, np.full(X1.shape[1], 1e-3)]
rm = glmm.fit(Xm, y, g, lam=lam_m)
sd_b = float(np.sqrt(rm["cov"][1, 1]))
# AME ATT s náhodným interceptem: banky podle odhadnutých u
def ame_mixed(bvec, u):
    idx = bl == 1
    eta0 = bvec[0] + Xs[idx] @ bvec[2:] + u[g[idx]]
    return float(np.mean(glmm._sig(eta0 + bvec[1]) - glmm._sig(eta0)))
out["mixed"] = dict(coef_black=float(rm["b"][1]), odds_ratio=float(np.exp(rm["b"][1])), se_model=sd_b,
                    ci_or=[float(np.exp(rm["b"][1] - 1.96 * sd_b)), float(np.exp(rm["b"][1] + 1.96 * sd_b))],
                    sigma_u=rm["s"], ame_att_pp=ame_mixed(rm["b"], rm["u"]) * 100, info=rm["info"])
print(out["mixed"], round(time.time() - t0), "s", flush=True)
out["n"] = int(len(r)); out["n_black"] = int(bl.sum()); out["lenders"] = int(G); out["covariates"] = cols
json.dump(out, open(OUT / f"q1_inference_{YEAR}.json", "w"), indent=1, default=float)
print("hotovo", round(time.time() - t0), "s")
