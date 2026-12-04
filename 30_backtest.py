"""Model Assurance, část I: backtest zmrazených kandidátů na testovacích datech a registr testů T01-T08 podle test_plan.md.
Spuštění:  python 30_backtest.py 2024      (ostře, jen jednou)
           python 30_backtest.py 2023      (ladicí běh na tréninkových datech: jen ověření mechaniky, výsledky nejsou test)
Výstupy: vysledky/assure_<rok>_*.json|csv|png, predikce v predikce_<rok>.npz
"""
import sys, pickle
from trn_common import *
from frozen_models import *
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

YEAR = int(sys.argv[1]) if len(sys.argv) > 1 else 2024
TAG = f"assure_{YEAR}"
CV_LL_CHAMPION = 0.3054909502747867           # z Part II
res = pickle.load(open("models_2023.pkl", "rb"))
d = load(YEAR); y = d.y.values.astype(float)
P = predict_all(res, d)
MODELS = ["naive", "logit", "enet", "gam", "boost"]
rng = np.random.RandomState(SEED)

# ---- banky a bootstrap po bankách
leis_train = set(res["gam"]["leis"])
d["lender_known"] = d.lei.isin(leis_train).astype(int)
gcode = pd.Categorical(d.lei).codes; G = gcode.max() + 1
def lsum(v): return np.bincount(gcode, v, G)
n_g = np.bincount(gcode, None, G).astype(float)
B = 4000
boot_idx = rng.randint(0, G, size=(B, G))
def boot_ratio(num_g, den_g):
    """bootstrap po bankách pro poměr součtů (průměr) """
    return np.array([num_g[i].sum() / den_g[i].sum() for i in boot_idx])

def ll_vec(p): p = np.clip(p, 1e-6, 1 - 1e-6); return -(y * np.log(p) + (1 - y) * np.log(1 - p))
LL = {m: ll_vec(P[m]) for m in MODELS + ["gam_nolender"]}
LLg = {m: lsum(v) for m, v in LL.items()}
Brier = {m: (y - P[m]) ** 2 for m in MODELS}

def capture(p, frac=0.2):
    k = int(len(p) * frac); idx = np.argpartition(-p, k)[:k]; return y[idx].sum() / y.sum()

out = {"year": YEAR, "n": int(len(d)), "lenders": int(G), "denied_rate": float(y.mean()), "share_rows_known_lender": float(d.lender_known.mean())}
tab = []
for m in MODELS + ["gam_nolender"]:
    pm = P[m]
    ll = LL[m].mean(); ci = np.percentile(boot_ratio(LLg[m], n_g), [2.5, 97.5])
    row = dict(model=m, logloss=float(ll), ll_lo=float(ci[0]), ll_hi=float(ci[1]),
               brier=float(Brier[m].mean()) if m in Brier else float(((y - pm) ** 2).mean()),
               auc=float(roc_auc_score(y, pm)) if np.ptp(pm) > 0 else 0.5, capture20=float(capture(pm)) if np.ptp(pm) > 0 else 0.2, mean_pred=float(pm.mean()))
    tab.append(row)
tab = pd.DataFrame(tab); tab.to_csv(OUT / f"{TAG}_metrics.csv", index=False)
print(tab.round(4).to_string(), flush=True)

# AUC a capture: bootstrap po bankách (menší B kvůli času) pro champion a hlavní srovnání
def auc_boot(p, Bsub=200):
    r = []
    for i in boot_idx[:Bsub]:
        w = np.bincount(i, minlength=G)[gcode]; m = w > 0
        r.append(roc_auc_score(y[m], p[m], sample_weight=w[m]))
    return np.percentile(r, [2.5, 97.5]).tolist()
out["auc_ci"] = {m: auc_boot(P[m]) for m in ["logit", "enet", "gam", "boost"]}

reg = []   # registr testů
def status(val, g, a, higher_better=True):
    if higher_better: return "zelená" if val >= g else ("oranžová" if val >= a else "červená")
    return "zelená" if val <= g else ("oranžová" if val <= a else "červená")

# ---- T01, T02: skill
ll_b, ll_n, ll_l = LL["boost"].mean(), LL["naive"].mean(), LL["logit"].mean()
def skill_ci(mb, mo):
    num = boot_ratio(LLg[mb], n_g); den = boot_ratio(LLg[mo], n_g); return 1 - num / den
for tid, other, g_, a_ in [("T01", "naive", 0.20, 0.05), ("T02", "logit", 0.10, 0.03)]:
    s = 1 - LL["boost"].mean() / LL[other].mean(); ci = np.percentile(skill_ci("boost", other), [2.5, 97.5])
    reg.append(dict(id=tid, statistika=f"skill = 1 - LL_champion/LL_{other}", hodnota=float(s), ci=ci.tolist(), stav=status(s, g_, a_)))

# ---- T03: champion vs challengeři, rozdíl LL na týchž žádostech (bootstrap po bankách), Holm
t03 = []
for ch in ["gam", "enet"]:
    dg = LLg["boost"] - LLg[ch]
    dist = np.array([dg[i].sum() / n_g[i].sum() for i in boot_idx]); est = float(dg.sum() / n_g.sum())
    p = 2 * min((dist >= 0).mean(), (dist <= 0).mean()); p = max(p, 1 / B)
    t03.append(dict(challenger=ch, diff=est, lo=float(np.percentile(dist, 2.5)), hi=float(np.percentile(dist, 97.5)), p_raw=float(p)))
order = np.argsort([t["p_raw"] for t in t03]); m_ = len(t03); run = 0.0
for rank, i in enumerate(order):
    run = max(run, min(1.0, t03[i]["p_raw"] * (m_ - rank))); t03[i]["p_holm"] = run
for t in t03:
    sig = t["p_holm"] < 0.05
    if sig and t["diff"] < 0 and abs(t["diff"]) >= 0.005: st = "zelená"          # champion významně a prakticky lepší
    elif (sig and t["diff"] < 0) or (not sig and t["diff"] < 0): st = "oranžová"
    elif sig and t["diff"] > 0: st = "červená"
    else: st = "oranžová"
    t["stav"] = st
    reg.append(dict(id="T03", statistika=f"LL_champion - LL_{t['challenger']} (záporné = champion lepší), Holm p = {t['p_holm']:.3f}", hodnota=t["diff"], ci=[t["lo"], t["hi"]], stav=st))
out["T03"] = t03

# ---- T04: kalibrace (sklon, intercept)
def calib(p, w=None):
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    m = LogisticRegression(penalty=None, solver="lbfgs", max_iter=500, tol=1e-9).fit(z, y, sample_weight=w)
    # intercept při pevném sklonu 1 (kalibrace "v celku"): offset-logit přes Newton
    a = 0.0
    for _ in range(25):
        q = 1 / (1 + np.exp(-(z[:, 0] + a))); a += ((y - q) * (1 if w is None else w)).sum() / ((q * (1 - q)) * (1 if w is None else w)).sum()
    return float(m.coef_[0, 0]), float(m.intercept_[0]), float(a)
cal = {}
for m in ["logit", "enet", "gam", "boost"]:
    sl, ic, a_fix = calib(P[m]); bs = []
    for i in boot_idx[:150]:
        w = np.bincount(i, minlength=G)[gcode].astype(float); bs.append(calib(P[m], w))
    bs = np.array(bs); cal[m] = dict(slope=sl, intercept=ic, intercept_fixed_slope=a_fix,
                                     slope_ci=np.percentile(bs[:, 0], [2.5, 97.5]).tolist(), intercept_ci=np.percentile(bs[:, 2], [2.5, 97.5]).tolist())
out["calibration"] = cal
c = cal["boost"]
st = "zelená" if (0.9 <= c["slope"] <= 1.1 and abs(c["intercept_fixed_slope"]) < 0.10) else ("oranžová" if 0.8 <= c["slope"] <= 1.2 else "červená")
reg.append(dict(id="T04", statistika="sklon a intercept (při sklonu 1) kalibrační regrese, champion", hodnota=[c["slope"], c["intercept_fixed_slope"]], ci=[c["slope_ci"], c["intercept_ci"]], stav=st))

# ---- T05: zkreslení po segmentech (champion), bootstrap po bankách, Holm
def seg_def(d):
    S = {}
    lt = d.loan_type.map({"1": "konvenční", "2": "FHA", "3": "VA", "4": "USDA"}).fillna("jiný")
    S["typ úvěru"] = lt
    dti = d.dti.copy()
    S["pásmo DTI"] = pd.cut(dti, [-1, 19.99, 35.99, 49.99, 59.99, 1000], labels=["<20", "20-36", "36-50", "50-60", ">=60"]).astype(object).where(dti.notna(), "chybí")
    race = d.derived_race.where(d.derived_race.isin(["White", "Black or African American", "Asian"]), "ostatní/neuvedeno")
    S["rasa"] = race.replace({"Black or African American": "Black"})
    sz = d.groupby("lei").lei.transform("size"); S["velikost banky"] = pd.cut(sz, [0, 200, 2000, 1e9], labels=["<200", "200-2000", ">2000"]).astype(object)
    S["banka v tréninku"] = d.lender_known.map({1: "známá", 0: "nová"})
    return S
segs = seg_def(d); rows5 = []; pm = P["boost"]
num_all = {}
for fam, s in segs.items():
    for lev in sorted(s.dropna().unique(), key=str):
        mk = (s == lev).values
        if mk.sum() < 500: continue
        o_g = lsum(y * mk); e_g = lsum(pm * mk)
        b_est = o_g.sum() / e_g.sum() - 1
        dist = np.array([o_g[i].sum() / e_g[i].sum() - 1 for i in boot_idx])
        p = max(2 * min((dist >= 0).mean(), (dist <= 0).mean()), 1 / B)
        rows5.append(dict(rodina=fam, segment=str(lev), n=int(mk.sum()), pozorováno=float(y[mk].mean()), předpověděno=float(pm[mk].mean()), b=float(b_est),
                          lo=float(np.percentile(dist, 2.5)), hi=float(np.percentile(dist, 97.5)), p_raw=float(p)))
r5 = pd.DataFrame(rows5); o = np.argsort(r5.p_raw.values); mm = len(r5)
holm = np.empty(mm); run = 0.0
for rank, i in enumerate(o):
    run = max(run, min(1.0, r5.p_raw.values[i] * (mm - rank))); holm[i] = run
r5["p_holm"] = holm
def st5(r):
    a = abs(r.b); sig = r.p_holm < 0.05
    if a < 0.10 or not sig: return "zelená" if a < 0.10 else "oranžová"      # nevýznamné odchylky > 10 % jen upozorní
    return "oranžová" if a <= 0.20 else "červená"
r5["stav"] = r5.apply(st5, axis=1); r5.to_csv(OUT / f"{TAG}_segmenty.csv", index=False)
worst = r5.stav.map({"zelená": 0, "oranžová": 1, "červená": 2}).max()
reg.append(dict(id="T05", statistika=f"zkreslení po {mm} segmentech (Holm); nejhorší |b| = {r5.b.abs().max():.3f}", hodnota=float(r5.b.abs().max()),
                ci=None, stav=["zelená", "oranžová", "červená"][int(worst)]))
print(r5.round(3).to_string(), flush=True)

# ---- T06: neznámé banky
k = d.lender_known.values == 1
ll_known, ll_new = LL["boost"][k].mean(), (LL["boost"][~k].mean() if (~k).any() else np.nan)
if (~k).sum() > 0:
    ratio = ll_new / ll_known
    num = np.array([lsum(LL["boost"] * (~k))[i].sum() / lsum((~k).astype(float))[i].sum() for i in boot_idx[:1000]])
    den = np.array([lsum(LL["boost"] * k)[i].sum() / lsum(k.astype(float))[i].sum() for i in boot_idx[:1000]])
    rci = np.percentile(num / den, [2.5, 97.5]).tolist()
    reg.append(dict(id="T06", statistika=f"LL(nové banky)/LL(známé banky), n_nové = {int((~k).sum())}, banky {len(set(d.lei[~k]))}", hodnota=float(ratio), ci=rci, stav=status(ratio, 1.10, 1.25, higher_better=False)))
    out["T06"] = dict(ll_known=float(ll_known), ll_new=float(ll_new), n_new=int((~k).sum()), lenders_new=int(len(set(d.lei[~k]))))
else:
    reg.append(dict(id="T06", statistika="žádné nové banky", hodnota=None, ci=None, stav="nelze posoudit"))

# ---- T07: winner's curse
gap = ll_b - CV_LL_CHAMPION
reg.append(dict(id="T07", statistika=f"LL_test - CV LL (0,3055) = {gap:.4f}", hodnota=float(gap), ci=None, stav=status(gap, 0.02, 0.05, higher_better=False)))

# ---- T08: směrová kontrola (champion): DTI +10 b. (jen DTI>=36), LTV +10 b., příjem -20 %
def mod(d_, what):
    e = d_.copy()
    if what == "dti":   e["dti"] = e.dti.where(~(e.dti >= 36), e.dti + 10)
    if what == "ltv":   e["ltv"] = (e.ltv + 10).clip(upper=150)
    if what == "inc":   e["income"] = e.income * 0.8; e["l_income"] = np.log(e.income.where(e.income > 0))
    return e
dirs = {}
for what, mask, exp_sign in [("dti", (d.dti >= 36).values, +1), ("ltv", d.ltv.notna().values, +1), ("inc", (d.income > 0).values, +1)]:
    base = P["boost"][mask]; new = predict_all(res, mod(d[mask], what))["boost"]
    dirs[what] = dict(n=int(mask.sum()), wrong_strict=float((new < base - 1e-12).mean()), wrong_gt05pp=float((new < base - 0.005).mean()), mean_change_pp=float((new - base).mean() * 100))
    dirs[what + "_models"] = {m: float((predict_all(res, mod(d[mask], what))[m] < P[m][mask] - 1e-12).mean()) for m in ["enet", "gam", "logit"]}
out["direction"] = dirs
worst_wrong = max(dirs[w]["wrong_strict"] for w in ["dti", "ltv", "inc"])
reg.append(dict(id="T08", statistika="podíl žádostí s poklesem pravděpodobnosti při DTI +10 (DTI>=36), LTV +10, příjem -20 %: " + ", ".join(f"{w} {dirs[w]['wrong_strict']:.3f}" for w in ["dti", "ltv", "inc"]),
                hodnota=float(worst_wrong), ci=None, stav=status(worst_wrong, 0.05, 0.15, higher_better=False)))
out["register"] = reg
json.dump(out, open(OUT / f"{TAG}.json", "w"), indent=1, default=float)
np.savez_compressed(f"predikce_{YEAR}.npz", y=y, lei=d.lei.values.astype(str), **{k_: v for k_, v in P.items()})

# ---- chyby jako rozdělení: po bankách; spolehlivostní diagram; rezidua
per_l = pd.DataFrame({"lei": d.lei, "n": 1, "y": y, **{m: LL[m] for m in ["naive", "logit", "enet", "gam", "boost"]}}).groupby("lei").agg(n=("n", "sum"), y=("y", "mean"), **{m: (m, "mean") for m in ["naive", "logit", "enet", "gam", "boost"]})
per_l = per_l[per_l.n >= 200]; per_l.to_csv(OUT / f"{TAG}_per_banka.csv")
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.1), dpi=200)
dec = pd.qcut(P["boost"], 10, duplicates="drop")
for m, c_, lab in [("boost", "#1f5fa8", "champion (boosting)"), ("gam", "#c8602d", "GAM"), ("enet", "#4c9a52", "elastic net"), ("logit", "#888888", "logit DTI+LTV")]:
    q = pd.qcut(P[m], 10, duplicates="drop"); g_ = pd.DataFrame({"p": P[m], "y": y}).groupby(q, observed=True).mean()
    ax[0].plot(g_.p, g_.y, "o-", ms=3, lw=1, color=c_, label=lab)
ax[0].plot([0, 0.8], [0, 0.8], "k:", lw=.7); ax[0].set_xlabel("předpověď (decily)"); ax[0].set_ylabel("pozorované zamítnutí"); ax[0].legend(fontsize=6, frameon=False); ax[0].set_title("Kalibrace na testu", fontsize=8)
for m, c_ in [("boost", "#1f5fa8"), ("gam", "#c8602d"), ("logit", "#888888"), ("naive", "#cccccc")]:
    ax[1].hist(per_l[m], bins=np.linspace(0, 1.0, 41), histtype="step", color=c_, lw=1.1, label=m)
ax[1].set_xlabel("log-loss banky (banky s ≥ 200 žádostmi)"); ax[1].set_ylabel("počet bank"); ax[1].set_title("Chyba po bankách", fontsize=8); ax[1].legend(fontsize=6, frameon=False)
rr = r5.sort_values("b").reset_index(drop=True); ax[2].errorbar(rr.b * 100, range(len(rr)), xerr=[(rr.b - rr.lo) * 100, (rr.hi - rr.b) * 100], fmt="o", ms=3, lw=.8, color="#1f5fa8")
ax[2].axvline(0, color="k", lw=.6); [ax[2].axvline(v, color="#c8602d", ls=":", lw=.7) for v in (-10, 10)]
ax[2].set_yticks(range(len(rr))); ax[2].set_yticklabels((rr.rodina.str[:6] + ": " + rr.segment).tolist(), fontsize=5); ax[2].set_xlabel("zkreslení b (%)"); ax[2].set_title("Zkreslení po segmentech (95 % CI)", fontsize=8)
for a in ax: a.tick_params(labelsize=6); a.xaxis.label.set_size(7); a.yaxis.label.set_size(7); a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(OUT / f"{TAG}_obrazek.png"); print("hotovo")
for r in reg: print(r["id"], r["stav"], r["hodnota"], r["statistika"][:110])
