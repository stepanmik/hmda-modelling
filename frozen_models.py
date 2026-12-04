"""Zmrazení kandidátů (Model Assurance, část I): všechny modely se učí JEN z roku 2023 a ukládají se; nic z 2024 se nenačítá.
Pipeline každého modelu nese vše, co se učilo z dat (kategorie, uzly splajnů, mediány, standardizaci, seznam bank),
takže predikce na 2024 používají přesně stejné transformace jako trénink.
"""
import pickle, time
from trn_common import *
import glmm
from enet import fit_logit_enet, predict as enet_predict
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.linear_model import LogisticRegression

CONT = ["dti", "ltv", "l_income", "l_loan_amount"]
EXTRA = ["loan_term", "tract_minority_population_percent", "tract_to_msa_income_percentage"]
DCAT = ["derived_dwelling_category", "applicant_age", "conforming_loan_limit", "county_code", "loan_type"]


class LinDesign:
    """Splajny + pásma DTI + dummy; uzly, mediány, sloupce dummy a standardizace se učí z tréninku a pak jsou pevné."""
    def __init__(self, knots=5):
        self.knots = knots

    def fit(self, d):
        self.med = d[CONT + EXTRA].median()
        self.st = SplineTransformer(n_knots=self.knots, degree=3, knots="quantile", include_bias=False).fit(d[CONT].fillna(self.med[CONT]))
        D = pd.get_dummies(d[DCAT].astype(str), dtype=float); self.dcols = list(D.columns)
        self.sc = StandardScaler().fit(self._raw(d))
        return self

    def _raw(self, d):
        S = pd.DataFrame(self.st.transform(d[CONT].fillna(self.med[CONT])), index=d.index).add_prefix("s")
        B = pd.DataFrame({
            "dti_na": d.dti_na, "d_lt20": (d.dti < 20).astype(int), "d_50_60": ((d.dti >= 50) & (d.dti < 60)).astype(int),
            "d_ge60": (d.dti >= 60).astype(int), "fha": d.fha, "loan_term": d.loan_term.fillna(self.med["loan_term"]),
            "minor": d.tract_minority_population_percent.fillna(self.med["tract_minority_population_percent"]),
            "tinc": d.tract_to_msa_income_percentage.fillna(self.med["tract_to_msa_income_percentage"]),
            "ltv_na": d.ltv.isna().astype(int)}, index=d.index)
        D = pd.get_dummies(d[DCAT].astype(str), dtype=float).reindex(columns=self.dcols, fill_value=0.0)   # nové kategorie -> samé nuly
        return pd.concat([S, B, D], axis=1)

    def transform(self, d):
        return self.sc.transform(self._raw(d))


class TreeDesign:
    """Číselné vstupy + kategorie jako kódy podle KATEGORIÍ Z TRÉNINKU; nová kategorie -> NaN (strom ji bere jako chybějící)."""
    def fit(self, d):
        self.cats = {c: list(pd.Categorical(d[c].astype(str)).categories) for c in CAT}
        return self

    def transform(self, d):
        X = d[NUM].copy()
        for c in CAT:
            codes = pd.Categorical(d[c].astype(str), categories=self.cats[c]).codes.astype(float)
            codes[codes < 0] = np.nan
            X[c] = codes
        return X

    def mask(self):
        return [c in CAT for c in NUM + CAT]


def freeze(d, out="models_2023.pkl"):
    t0 = time.time(); y = d.y.values; res = {}
    prm = json.load(open(OUT / "q2_boost.json"))["chosen"]; en = json.load(open(OUT / "q2_enet.json")); ga = json.load(open(OUT / "q2_gam.json"))
    # --- naivní a jednoduchý benchmark
    res["naive_mean"] = float(y.mean())
    Z = d[["dti", "ltv"]]; med = Z.median(); Zf = Z.fillna(med).assign(dti_na=d.dti_na); sc0 = StandardScaler().fit(Zf)
    lg = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000, tol=1e-8).fit(sc0.transform(Zf), y)
    res["logit_dti_ltv"] = dict(med=med, sc=sc0, m=lg)
    # --- B: boosting (champion)
    td = TreeDesign().fit(d)
    b = HGB(loss="log_loss", max_iter=int(prm["best_trees"]), early_stopping=False, categorical_features=td.mask(), random_state=SEED,
            learning_rate=prm["learning_rate"], max_leaf_nodes=int(prm["max_leaf_nodes"]), min_samples_leaf=int(prm["min_samples_leaf"]),
            l2_regularization=prm["l2_regularization"], max_features=prm["max_features"]).fit(td.transform(d), y)
    res["boost"] = dict(td=td, m=b, train_ll=float(log_loss_(y, b.predict_proba(td.transform(d))[:, 1])))
    print("boosting hotov", round(time.time() - t0), "s", flush=True)
    # --- A: elastic net
    ld = LinDesign(knots=5).fit(d); Xs = ld.transform(d)
    alpha = en["final"]["alpha"]; lam_max = np.max(np.abs(Xs.T @ (y - y.mean()))) / (len(y) * alpha); lam = lam_max * en["final"]["rel_lam"]
    coef, info = fit_logit_enet(Xs, y, lam, alpha, tol=1e-6, max_iter=5000)
    res["enet"] = dict(ld=ld, coef=coef, info=info, lam=float(lam), alpha=alpha)
    print("elastic net hotov", info, round(time.time() - t0), "s", flush=True)
    # --- C: GAM s náhodným interceptem banky
    ld4 = LinDesign(knots=int(ga["chosen"]["knots"])).fit(d); X4 = np.c_[np.ones(len(d)), ld4.transform(d)]
    lv = np.full(X4.shape[1], float(ga["chosen"]["lam"])); lv[0] = 0.0
    leis = list(pd.Categorical(d.lei).categories); g = pd.Categorical(d.lei, categories=leis).codes
    r = glmm.fit(X4, y, g, lam=lv)
    res["gam"] = dict(ld=ld4, b=r["b"], u=r["u"], s=r["s"], leis=leis, info=r["info"])
    print("GAM hotov", r["info"], round(time.time() - t0), "s", flush=True)
    res["meta"] = dict(n=len(d), lenders=len(leis), seed=SEED)
    pickle.dump(res, open(out, "wb"))
    return res


def log_loss_(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def predict_all(res, d):
    """Predikce všech kandidátů pro data d (libovolný rok). Banky neznámé z tréninku mají intercept 0."""
    out = {}
    out["naive"] = np.full(len(d), res["naive_mean"])
    L = res["logit_dti_ltv"]; Z = d[["dti", "ltv"]].fillna(L["med"]).assign(dti_na=d.dti_na)
    out["logit"] = L["m"].predict_proba(L["sc"].transform(Z))[:, 1]
    B = res["boost"]; out["boost"] = B["m"].predict_proba(B["td"].transform(d))[:, 1]
    E = res["enet"]; out["enet"] = enet_predict(E["ld"].transform(d), E["coef"])
    G = res["gam"]; X = np.c_[np.ones(len(d)), G["ld"].transform(d)]
    gcode = pd.Categorical(d.lei, categories=G["leis"]).codes
    out["gam"] = glmm.predict(X, gcode, dict(b=G["b"], u=G["u"]))              # známé banky: s interceptem
    out["gam_nolender"] = glmm.predict(X, None, dict(b=G["b"], u=G["u"]))      # bez interceptu banky (jako nová banka)
    return out


if __name__ == "__main__":
    d = load(2023)
    print("2023:", d.shape, "zamítnuto", round(d.y.mean(), 4))
    res = freeze(d)
    P = predict_all(res, d)
    print({k: round(log_loss_(d.y.values, v), 4) for k, v in P.items()})
