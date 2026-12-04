import numpy as np, pandas as pd, warnings, json
warnings.filterwarnings("ignore")
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from sklearn.preprocessing import StandardScaler

from pathlib import Path
P = str(Path(__file__).resolve().parent / "data" / "tmp_purchase_2023_subset.csv")
d = pd.read_csv(P, low_memory=False)
print(d.shape); print(d.action_taken.value_counts()); print(d.loan_type.value_counts())
print(d.derived_race.value_counts().head(8))
d = d[d.action_taken.isin([1, 3])].copy()
d["y"] = (d.action_taken == 3).astype(int)
print("n", len(d), "denial", d.y.mean().round(4), "lenders", d.lei.nunique())

# DTI parse: bands -> midpoint, integers -> value
def dti(s):
    s = str(s)
    if s in ("nan", "Exempt"): return np.nan
    if s.replace(".", "").isdigit(): return float(s)
    m = {"<20%": 15, "20%-<30%": 25, "30%-<36%": 33, "50%-60%": 55, ">60%": 65}
    return m.get(s, np.nan)
d["dti"] = d.debt_to_income_ratio.map(dti)
d["dti_na"] = d.dti.isna().astype(int)
for c in ["loan_amount", "income", "property_value"]:
    d["l_" + c] = np.log(d[c].where(d[c] > 0))
d["ltv"] = pd.to_numeric(d.loan_to_value_ratio, errors="coerce").clip(upper=150)
print("missing %:", d[["dti", "income", "property_value", "ltv"]].isna().mean().round(3).to_dict())

# ---------- Q2: prediction, lender-grouped CV inside 2023 only ----------
num = ["l_loan_amount", "l_income", "l_property_value", "ltv", "dti", "dti_na", "loan_term",
       "tract_minority_population_percent", "tract_to_msa_income_percentage", "loan_type"]
cat = ["derived_dwelling_category", "applicant_age", "conforming_loan_limit", "county_code"]
X = d[num].copy()
for c in cat:
    X[c] = d[c].astype("category").cat.codes
y = d.y.values; g = d.lei.values

def lin_matrix(df):
    Z = df[["l_loan_amount", "l_income", "ltv", "dti"]].copy()
    Z = Z.fillna(Z.median())
    Z["dti_na"] = df.dti_na
    for b, lo, hi in [("d1", 0, 20), ("d2", 20, 36), ("d3", 36, 50), ("d4", 50, 60), ("d5", 60, 999)]:
        Z[b] = ((df.dti >= lo) & (df.dti < hi)).astype(int)
    Z["fha"] = (df.loan_type == 2).astype(int)
    return Z

def evaluate(n_train=None, seed=0):
    rng = np.random.RandomState(seed)
    res = {k: [] for k in ["base", "logit_simple", "logit_rich", "logit_samefeat", "hgb"]}
    for tr, te in GroupKFold(5).split(X, y, g):
        if n_train and len(tr) > n_train:
            tr = rng.choice(tr, n_train, replace=False)
        p0 = np.full(len(te), y[tr].mean())
        res["base"].append((roc_auc_score(y[te], p0), log_loss(y[te], p0), brier_score_loss(y[te], p0)))
        # simple: DTI and LTV only
        Zs = d[["dti", "ltv"]].copy(); Zs = Zs.fillna(Zs.median())
        m = LogisticRegression(max_iter=300).fit(StandardScaler().fit(Zs.iloc[tr]).transform(Zs.iloc[tr]), y[tr])
        sc = StandardScaler().fit(Zs.iloc[tr]); p = m.predict_proba(sc.transform(Zs.iloc[te]))[:, 1]
        res["logit_simple"].append((roc_auc_score(y[te], p), log_loss(y[te], p), brier_score_loss(y[te], p)))
        Zr = lin_matrix(d); sc = StandardScaler().fit(Zr.iloc[tr])
        m = LogisticRegression(max_iter=500, C=1.0).fit(sc.transform(Zr.iloc[tr]), y[tr])
        p = m.predict_proba(sc.transform(Zr.iloc[te]))[:, 1]
        res["logit_rich"].append((roc_auc_score(y[te], p), log_loss(y[te], p), brier_score_loss(y[te], p)))
        Zf = pd.concat([lin_matrix(d), d[["loan_term","tract_minority_population_percent","tract_to_msa_income_percentage"]].fillna(0), pd.get_dummies(d[["derived_dwelling_category","applicant_age","conforming_loan_limit","county_code"]].astype(str), dtype=float)], axis=1)
        Zf["loan_term"] = Zf["loan_term"].fillna(360)
        sc = StandardScaler().fit(Zf.iloc[tr]); m = LogisticRegression(max_iter=500, C=0.3).fit(sc.transform(Zf.iloc[tr]), y[tr])
        p = m.predict_proba(sc.transform(Zf.iloc[te]))[:, 1]
        res["logit_samefeat"].append((roc_auc_score(y[te], p), log_loss(y[te], p), brier_score_loss(y[te], p)))
        m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, max_leaf_nodes=31,
                                           early_stopping=True, random_state=0).fit(X.iloc[tr], y[tr])
        p = m.predict_proba(X.iloc[te])[:, 1]
        res["hgb"].append((roc_auc_score(y[te], p), log_loss(y[te], p), brier_score_loss(y[te], p)))
    return {k: np.mean(v, axis=0).round(4).tolist() for k, v in res.items()}

print("\nQ2 lender-grouped 5-fold on 2023 (AUC, logloss, Brier), full n")
r_full = evaluate(); [print(k, v) for k, v in r_full.items()]
for n in (20000,):
    print("\nlearning curve n_train =", n)
    r = evaluate(n); [print(k, v) for k, v in r.items()]

# random vs grouped split gap for HGB (leakage check)
from sklearn.model_selection import KFold
aucs = []
for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
    m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, early_stopping=True, random_state=0).fit(X.iloc[tr], y[tr])
    aucs.append(roc_auc_score(y[te], m.predict_proba(X.iloc[te])[:, 1]))
print("\nHGB AUC random-split 5-fold (with county, no lender id):", np.mean(aucs).round(4))

# ---------- Q3: FHA vs conventional overlap ----------
c = d[d.loan_type.isin([1, 2])].copy(); c["fha"] = (c.loan_type == 2).astype(int)
Zc = lin_matrix(c).drop(columns=["fha"])
Zc["age_n"] = c.applicant_age.astype("category").cat.codes
Zc["minority"] = c.tract_minority_population_percent.fillna(c.tract_minority_population_percent.median())
Zc["tract_inc"] = c.tract_to_msa_income_percentage.fillna(c.tract_to_msa_income_percentage.median())
sc = StandardScaler().fit(Zc)
gk = GroupKFold(5); ps = np.zeros(len(c))
for tr, te in gk.split(Zc, c.fha, c.lei):
    m = HistGradientBoostingClassifier(max_iter=200, early_stopping=True, random_state=0).fit(Zc.iloc[tr], c.fha.iloc[tr])
    ps[te] = m.predict_proba(Zc.iloc[te])[:, 1]
print("\nQ3 n =", len(c), "FHA share", round(c.fha.mean(),3), "propensity AUC (lender-grouped CV)", round(roc_auc_score(c.fha, ps),3))
print("share ps<0.05 or >0.95:", round(((ps < .05) | (ps > .95)).mean(),4), " share ps<0.02 or >0.98:", round(((ps < .02) | (ps > .98)).mean(),4))
print("ps quantiles FHA:", np.quantile(ps[c.fha == 1], [.05, .5, .95]).round(3), " conv:", np.quantile(ps[c.fha == 0], [.05, .5, .95]).round(3))
for v in ["dti", "ltv", "l_income", "l_loan_amount"]:
    a, b = c.loc[c.fha == 1, v], c.loc[c.fha == 0, v]
    print("SMD", v, round((a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2), 3))
print("denial FHA vs conv:", c.groupby("fha").y.mean().round(4).to_dict())
# lender-level heterogeneity of FHA share
ls = c.groupby("lei").agg(n=("fha", "size"), s=("fha", "mean"))
ls = ls[ls.n >= 200]
print("lenders n>=200:", len(ls), " FHA share across lenders p10/p50/p90:", ls.s.quantile([.1, .5, .9]).round(3).tolist())
# lender fixed effect partly explains FHA? within-lender variance share
tot = c.fha.var(); within = (c.groupby("lei").fha.transform(lambda s: s - s.mean())).var()
print("share of FHA variance between lenders:", round(1 - within / tot, 3))

# ---------- Q1: race gap ----------
r = d[d.derived_race.isin(["White", "Black or African American"])].copy()
r["black"] = (r.derived_race == "Black or African American").astype(int)
gap = r.groupby("black").y.mean(); raw = gap[1] - gap[0]
print("\nQ1 raw gap (2023 subset):", round(raw * 100, 2), "pp; rates", gap.round(4).to_dict())
lenders = r.lei.unique(); rng = np.random.RandomState(1)
grp = {k: v for k, v in r.groupby("lei")}
bs = []
for _ in range(400):
    pick = rng.choice(lenders, len(lenders))
    s = pd.concat([grp[k] for k in pick])
    gg = s.groupby("black").y.mean(); bs.append(gg[1] - gg[0])
print("lender-cluster bootstrap 95% CI (pp):", np.percentile(bs, [2.5, 97.5]).round(4) * 100)
n1, n0 = (r.black == 1).sum(), (r.black == 0).sum()
se = np.sqrt(gap[1] * (1 - gap[1]) / n1 + gap[0] * (1 - gap[0]) / n0)
print("naive 95% CI (pp):", ((raw - 1.96 * se) * 100).round(2), ((raw + 1.96 * se) * 100).round(2))
# within-lender gap and adjusted gap
r["ym"] = r.groupby("lei").y.transform("mean")
r["bm"] = r.groupby("lei").black.transform("mean")
w = r[(r.bm > 0) & (r.bm < 1)]
Y = w.y - w.ym; B = w.black - w.bm
print("lender-FE gap (pp):", round(float((B * Y).sum() / (B * B).sum()) * 100, 2))
Z = lin_matrix(w).drop(columns=["fha"]); Z = (Z - Z.groupby(w.lei).transform("mean"))
Zm = np.column_stack([B.values, Z.values])
beta = np.linalg.lstsq(Zm, Y.values, rcond=None)[0]
print("lender-FE + DTI/LTV/income/loan adj. gap (pp):", round(beta[0] * 100, 2))
# lender heterogeneity of denial: ICC
icc_b = r.groupby("lei").y.mean().var()
lt = d.groupby("lei").agg(n=("y", "size"), m=("y", "mean")); lt = lt[lt.n >= 200]
print("lenders n>=200 denial rate p10/p50/p90:", lt.m.quantile([.1, .5, .9]).round(3).tolist())
print("share of denial variance between lenders:", round(1 - d.groupby("lei").y.transform(lambda s: s - s.mean()).var() / d.y.var(), 3))
# race missing among all 'purchase' rows
print("race not available share:", round((d.derived_race == "Race Not Available").mean(),3))
