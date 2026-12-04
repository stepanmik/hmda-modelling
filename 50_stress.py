"""Assurance část III: stres. Rozsah dat, případy mimo rozsah, pesimistický scénář, reverzní stres, rozbitá data, posun dat (PSI, KS, doménový klasifikátor).
Používá jen zmrazené modely z 2023; 2024 slouží jako 'nejnovější data'."""
import sys, pickle, time
from trn_common import *
from frozen_models import *
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import roc_auc_score
from scipy.stats import ks_2samp
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
YEAR = int(sys.argv[1]) if len(sys.argv) > 1 else 2024
TAG = f"stress_{YEAR}"; t0 = time.time()
res = pickle.load(open("models_2023.pkl", "rb")); d23 = load(2023); dn = load(YEAR); R = dict(year=YEAR)
KEY = ["dti", "ltv", "income", "loan_amount", "property_value"]

def recompute(e):
    """Po změně surových vstupů dopočítá odvozené sloupce (logaritmy, příznak chybějícího DTI)."""
    e = e.copy()
    for c in ["loan_amount", "income", "property_value"]: e["l_" + c] = np.log(e[c].where(e[c] > 0))
    e["dti_na"] = e.dti.isna().astype(int); return e

# 1) rozsah trénovacích dat
rng_tab = []
for c in KEY:
    s = d23[c].dropna(); rng_tab.append(dict(vstup=c, min=float(s.min()), p1=float(s.quantile(.01)), p99=float(s.quantile(.99)), max=float(s.max()),
                                            share_new_outside_p1p99=float(((dn[c] < s.quantile(.01)) | (dn[c] > s.quantile(.99))).mean()), share_new_above_max=float((dn[c] > s.max()).mean())))
R["ranges"] = rng_tab; print(pd.DataFrame(rng_tab).round(2).to_string(), flush=True)
R["categories"] = dict(loan_type=sorted(d23.loan_type.unique().tolist()), counties=int(d23.county_code.nunique()), lenders=int(d23.lei.nunique()),
                       new_counties_in_new=int(len(set(dn.county_code) - set(d23.county_code))), rows_new_county=float((~dn.county_code.isin(set(d23.county_code))).mean()),
                       rows_new_lender=float((~dn.lei.isin(set(d23.lei))).mean()))

# 2) případy mimo rozsah: profil předpovědi podél jednoho vstupu při jinak typickém případu
typ = d23[(d23.loan_type == "1")].copy()
base = typ.iloc[[0]].copy()
# pozn.: income je v HMDA v tisících USD (110 = 110 tis. USD), loan_amount a property_value v USD
for c, v in dict(dti=36.0, ltv=80.0, income=110.0, loan_amount=330000.0, property_value=420000.0, loan_term=360.0).items(): base[c] = v
base["derived_dwelling_category"] = d23.derived_dwelling_category.mode()[0]; base["applicant_age"] = "35-44"; base["conforming_loan_limit"] = "C"
base["county_code"] = d23.county_code.mode()[0]; base["loan_type"] = "1"; base["fha"] = 0; base["loan_type_n"] = 1.0
base["tract_minority_population_percent"] = d23.tract_minority_population_percent.median(); base["tract_to_msa_income_percentage"] = d23.tract_to_msa_income_percentage.median()
base["lei"] = d23.lei.mode()[0]; base = recompute(base)
def profile(col, grid, link=None):
    rows = pd.concat([base] * len(grid), ignore_index=True); rows[col] = grid
    if link: rows = link(rows)
    rows = recompute(rows); P = predict_all(res, rows); return {m: P[m] for m in ["boost", "gam", "enet", "logit"]}
grids = {"dti": np.linspace(5, 100, 60), "ltv": np.linspace(20, 140, 60),
         "loan_amount": np.geomspace(5e4, 6e6, 60), "income": np.geomspace(10, 3000, 60)}   # příjem v tis. USD
# při změně výše úvěru se mění i hodnota nemovitosti, aby LTV zůstalo 80 (jinak by vznikaly nekonzistentní vstupy)
links = {"loan_amount": lambda r: r.assign(property_value=r.loan_amount / 0.8)}
prof = {c: profile(c, g, links.get(c)) for c, g in grids.items()}
R["profile_points"] = {c: dict(grid=g.tolist(), **{m: v.tolist() for m, v in prof[c].items()}) for c, g in grids.items()}
# číselně: jumbo úvěr 3 mil. USD při příjmu 600 tis. USD, DTI 36, LTV 80 (nikdy neviděno v tréninku)
jum = base.copy(); jum["loan_amount"] = 3.0e6; jum["income"] = 600.0; jum["property_value"] = 3.75e6; jum = recompute(jum)
jj = predict_all(res, jum); R["case_jumbo"] = {m: float(jj[m][0]) for m in ["boost", "gam", "enet", "logit"]}
typ_ = predict_all(res, base); R["case_typical"] = {m: float(typ_[m][0]) for m in ["boost", "gam", "enet", "logit"]}
hd = base.copy(); hd["dti"] = 85.0; hd = recompute(hd); h_ = predict_all(res, hd); R["case_dti85"] = {m: float(h_[m][0]) for m in ["boost", "gam", "enet", "logit"]}
nc = base.copy(); nc["county_code"] = "99999"; n_ = predict_all(res, recompute(nc)); R["case_new_county"] = {m: float(n_[m][0]) for m in ["boost", "gam", "enet", "logit"]}
nl = base.copy(); nl["lei"] = "NEWLENDER000000000000"; l_ = predict_all(res, recompute(nl)); R["case_new_lender"] = {m: float(l_[m][0]) for m in ["boost", "gam", "enet", "logit"]}
print(R["case_typical"], R["case_jumbo"], R["case_dti85"], R["case_new_county"], R["case_new_lender"], flush=True)

# 3) pesimistický scénář (recese): příjem -10 %, dluhy stejné => DTI / 0,9; ceny nemovitostí -5 % => LTV / 0,95
def shock(e, inc=0.0, prop=0.0):
    e = e.copy(); e["income"] = e.income * (1 - inc); e["dti"] = e.dti / (1 - inc) if inc > 0 else e.dti
    e["property_value"] = e.property_value * (1 - prop); e["ltv"] = (e.ltv / (1 - prop)).clip(upper=150) if prop > 0 else e.ltv
    return recompute(e)
Pb = predict_all(res, dn); thr = {m: np.quantile(Pb[m], 0.8) for m in ["boost", "gam", "enet", "logit"]}
sc = shock(dn, 0.10, 0.05); Ps = predict_all(res, sc)
R["scenario"] = {m: dict(mean_base=float(Pb[m].mean()), mean_stress=float(Ps[m].mean()), flagged_base=float((Pb[m] >= thr[m]).mean()), flagged_stress=float((Ps[m] >= thr[m]).mean()),
                         per100k_extra_denials=float((Ps[m].mean() - Pb[m].mean()) * 1e5)) for m in ["boost", "gam", "enet", "logit"]}
sc_seg = pd.DataFrame({"fha": dn.loan_type.map({"1": "konvenční", "2": "FHA", "3": "VA", "4": "USDA"}), "base": Pb["boost"], "stress": Ps["boost"]}).groupby("fha").mean()
R["scenario_segments_boost"] = sc_seg.round(4).to_dict(); print(R["scenario"], flush=True)

# 4) reverzní stres: o kolik musí klesnout příjem (s odpovídajícím DTI), aby průměrná předpověď vzrostla o 50 % / 100 % a podíl nad prahem na 30 %
shocks = np.linspace(0, 0.6, 25); curve = []
for s_ in shocks:
    Pq = predict_all(res, shock(dn, s_, 0.0)); curve.append(dict(income_drop=float(s_), **{f"mean_{m}": float(Pq[m].mean()) for m in ["boost", "gam", "enet"]}, **{f"flag_{m}": float((Pq[m] >= thr[m]).mean()) for m in ["boost", "gam", "enet"]}))
cv_ = pd.DataFrame(curve); cv_.to_csv(OUT / f"{TAG}_reverse.csv", index=False)
def first(col, level):
    k = cv_[cv_[col] >= level]; return None if k.empty else float(k.income_drop.iloc[0])
R["reverse"] = {m: dict(mean_x1_5=first(f"mean_{m}", 1.5 * Pb[m].mean()), mean_x2=first(f"mean_{m}", 2 * Pb[m].mean()), flag_30=first(f"flag_{m}", 0.30)) for m in ["boost", "gam", "enet"]}
print(R["reverse"], flush=True)

# 5) rozbitá data: jednotky a chybějící hodnoty; validátor vstupů, který to musí zachytit
def validate(e, ref=d23, tol=0.05):
    flags = {}
    for c in KEY:
        s = ref[c].dropna(); out_ = ((e[c] < s.quantile(.001)) | (e[c] > s.max() * 1.5)).mean(); flags[c] = float(out_)
    flags["dti_missing"] = float(e.dti.isna().mean()); flags["unseen_county"] = float((~e.county_code.isin(set(ref.county_code))).mean())
    flags["unseen_lender"] = float((~e.lei.isin(set(ref.lei))).mean())
    alarm = [k for k, v in flags.items() if (k in KEY and v > tol) or (k == "dti_missing" and v > 0.05) or (k == "unseen_county" and v > 0.01)]
    return flags, alarm
broken = {"žádná chyba (2024)": dn, "příjem v dolarech místo tisíců": dn.assign(income=dn.income * 1000), "výše úvěru v tisících": dn.assign(loan_amount=dn.loan_amount / 1000),
          "DTI chybí u všech": dn.assign(dti=np.nan), "příjem chybí u 30 % žádostí": dn.assign(income=dn.income.where(np.random.RandomState(SEED).rand(len(dn)) > .3))}
R["broken"] = {}
for k, e in broken.items():
    e2 = recompute(e); Pq = predict_all(res, e2); fl, al = validate(e2)
    R["broken"][k] = dict(mean_boost=float(Pq["boost"].mean()), mean_gam=float(Pq["gam"].mean()), mean_enet=float(Pq["enet"].mean()), alarm=al,
                          n_nan_pred=int(np.isnan(Pq["boost"]).sum() + np.isnan(Pq["enet"]).sum()))
print(R["broken"], flush=True)

# 6) posun dat 2023 -> 2024: PSI, KS, doménový klasifikátor
def psi_num(a, b, bins=10):
    qs = np.unique(np.nanquantile(a, np.linspace(0, 1, bins + 1))); qs[0], qs[-1] = -np.inf, np.inf
    pa = np.histogram(a.dropna(), qs)[0] / a.notna().sum(); pb = np.histogram(b.dropna(), qs)[0] / b.notna().sum()
    pa, pb = np.clip(pa, 1e-4, None), np.clip(pb, 1e-4, None); return float(((pb - pa) * np.log(pb / pa)).sum())
def psi_cat(a, b):
    ca = a.astype(str).value_counts(normalize=True); cb = b.astype(str).value_counts(normalize=True); k = ca.index.union(cb.index)
    pa, pb = ca.reindex(k, fill_value=0).clip(lower=1e-4), cb.reindex(k, fill_value=0).clip(lower=1e-4); return float(((pb - pa) * np.log(pb / pa)).sum())
shift = []
for c in ["dti", "ltv", "income", "loan_amount", "property_value", "loan_term", "tract_minority_population_percent", "tract_to_msa_income_percentage"]:
    a, b = d23[c], dn[c]; shift.append(dict(vstup=c, psi=psi_num(a, b), ks=float(ks_2samp(a.dropna(), b.dropna()).statistic), median_2023=float(a.median()), median_nove=float(b.median()), missing_2023=float(a.isna().mean()), missing_nove=float(b.isna().mean())))
for c in ["loan_type", "applicant_age", "derived_dwelling_category", "county_code", "conforming_loan_limit"]:
    shift.append(dict(vstup=c, psi=psi_cat(d23[c], dn[c]), ks=None, median_2023=None, median_nove=None, missing_2023=None, missing_nove=None))
R["shift"] = shift; print(pd.DataFrame(shift).round(3).to_string(), flush=True)
td = res["boost"]["td"]; Xa = pd.concat([td.transform(d23), td.transform(dn)]); lab = np.r_[np.zeros(len(d23)), np.ones(len(dn))]
perm = np.random.RandomState(SEED).permutation(len(lab)); tr, te = perm[:int(.7 * len(lab))], perm[int(.7 * len(lab)):]
dc = HGB(max_iter=150, learning_rate=0.1, categorical_features=td.mask(), random_state=SEED).fit(Xa.iloc[tr], lab[tr])
R["domain_auc"] = float(roc_auc_score(lab[te], dc.predict_proba(Xa.iloc[te])[:, 1]))
R["lender_mix"] = dict(rate_2023=float(d23.y.mean()), rate_new=float(dn.y.mean()), lenders_2023=int(d23.lei.nunique()), lenders_new=int(dn.lei.nunique()), share_loan_fha_2023=float(d23.fha.mean()), share_loan_fha_new=float(dn.fha.mean()))
json.dump(R, open(OUT / f"{TAG}.json", "w"), indent=1, default=float)

fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0), dpi=200); cols = {"boost": "#1f5fa8", "gam": "#c8602d", "enet": "#4c9a52", "logit": "#888888"}
for a_, c, lab_ in [(ax[0], "dti", "DTI (%)"), (ax[1], "loan_amount", "výše úvěru (USD, log škála)"), (ax[2], "ltv", "LTV (%)")]:
    g = grids[c]
    for m in ["boost", "gam", "enet"]: a_.plot(g, prof[c][m], lw=1.3, color=cols[m], label={"boost": "champion", "gam": "GAM", "enet": "elastic net"}[m])
    s = d23[c].dropna(); a_.axvspan(s.quantile(.01), s.quantile(.99), color="#dddddd", alpha=.5, lw=0)
    if c == "loan_amount": a_.set_xscale("log")
    a_.set_xlabel(lab_); a_.set_ylabel("předpověď zamítnutí"); a_.tick_params(labelsize=6); a_.xaxis.label.set_size(7); a_.yaxis.label.set_size(7); a_.spines[["top", "right"]].set_visible(False)
ax[0].legend(fontsize=6, frameon=False); ax[0].set_title("Šedě: 1.–99. percentil tréninku", fontsize=7.5)
plt.tight_layout(); plt.savefig(OUT / f"{TAG}_obrazek.png"); print("hotovo", round(time.time() - t0), "s")
