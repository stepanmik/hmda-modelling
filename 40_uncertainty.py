"""Assurance část II: nejistota. (a) kalibrace s intervaly po bankách, (b) intervaly pro očekávaný počet zamítnutí u banky a jejich pokrytí,
(c) rozptyl championa při opakovaném fitu (bootstrap bank), (d) shoda kandidátů. Jen zmrazené modely, 2024 se používá jen jako testovací data."""
import sys, pickle, time
from trn_common import *
from frozen_models import *
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
YEAR = int(sys.argv[1]) if len(sys.argv) > 1 else 2024
TAG = f"uncert_{YEAR}"; t0 = time.time(); rng = np.random.RandomState(SEED)
res = pickle.load(open("models_2023.pkl", "rb")); d = load(YEAR); y = d.y.values.astype(float)
P = predict_all(res, d); R = dict(year=YEAR)
gc = pd.Categorical(d.lei).codes; G = gc.max() + 1; ls = lambda v: np.bincount(gc, v, G)
idx = rng.randint(0, G, size=(500, G))

# (a) kalibrace champion po decilech + CI po bankách, ECE
p = P["boost"]; q = pd.qcut(p, 10, labels=False, duplicates="drop"); rows = []
for k in range(q.max() + 1):
    m = (q == k); o_g = ls(y * m); e_g = ls(p * m); n_g = ls(m.astype(float))
    ob = np.array([o_g[i].sum() / n_g[i].sum() for i in idx])
    rows.append(dict(decil=k + 1, n=int(m.sum()), pred=float(p[m].mean()), obs=float(y[m].mean()), lo=float(np.percentile(ob, 2.5)), hi=float(np.percentile(ob, 97.5))))
cal = pd.DataFrame(rows); cal.to_csv(OUT / f"{TAG}_kalibrace.csv", index=False)
R["ece"] = float((cal.n * (cal.pred - cal.obs).abs()).sum() / cal.n.sum()); R["calib_deciles_inside_ci"] = float(((cal.pred >= cal.lo) & (cal.pred <= cal.hi)).mean())
print(cal.round(3).to_string(), R["ece"], flush=True)

# (b) interval pro počet zamítnutí u banky: Poisson-binomický rozptyl, naivní vs. rozšířený o přebytečný rozptyl z 2023 (OOF predikce boostingu z Part II)
def lender_z(yv, pv, g_, minn=100):
    G_ = g_.max() + 1; n = np.bincount(g_, None, G_); o = np.bincount(g_, yv, G_); e = np.bincount(g_, pv, G_); v = np.bincount(g_, pv * (1 - pv), G_)
    k = n >= minn; return (o[k] - e[k]) / np.sqrt(v[k]), n[k], o[k], e[k], v[k]
d23 = load(2023); oof = np.load(OUT / "oof_boost.npy"); assert len(oof) == len(d23)
z23, *_ = lender_z(d23.y.values.astype(float), oof, pd.Categorical(d23.lei).codes)
phi = float(np.var(z23)); R["phi_2023_oof"] = phi; R["n_lenders_2023"] = int(len(z23))
cov = {}
for name, pm in [("boost", P["boost"]), ("gam", P["gam"]), ("logit", P["logit"])]:
    z, n, o, e, v = lender_z(y, pm, gc)
    sd = np.sqrt(v)
    cov[name] = dict(lenders=int(len(z)), naive90=float((np.abs(z) <= 1.645).mean()), widened90=float((np.abs(z) <= 1.645 * np.sqrt(phi)).mean()),
                     var_z=float(np.var(z)), mean_z=float(z.mean()))
R["lender_interval_coverage"] = cov; print(cov, flush=True)
# stejné pro 80 % interval
R["lender_interval_coverage80"] = {nm: dict(naive80=float((np.abs(lender_z(y, pm, gc)[0]) <= 1.2816).mean()), widened80=float((np.abs(lender_z(y, pm, gc)[0]) <= 1.2816 * np.sqrt(phi)).mean())) for nm, pm in [("boost", P["boost"]), ("gam", P["gam"])]}

# (c) rozptyl při opakovaném fitu (bootstrap bank v tréninku 2023), 20 refitů championa se zmrazeným nastavením
prm = json.load(open(OUT / "q2_boost.json"))["chosen"]; td = res["boost"]["td"]; Xte = td.transform(d)
Xtr = td.transform(d23); ytr = d23.y.values; g23 = pd.Categorical(d23.lei).codes; G23 = g23.max() + 1
rows_by_l = [np.where(g23 == k)[0] for k in range(G23)]; preds = []
for r in range(20):
    pick = np.random.RandomState(100 + r).randint(0, G23, G23); ii = np.concatenate([rows_by_l[k] for k in pick])
    m = HGB(loss="log_loss", max_iter=int(prm["best_trees"]), early_stopping=False, categorical_features=td.mask(), random_state=SEED + r,
            learning_rate=prm["learning_rate"], max_leaf_nodes=int(prm["max_leaf_nodes"]), min_samples_leaf=int(prm["min_samples_leaf"]),
            l2_regularization=prm["l2_regularization"], max_features=prm["max_features"]).fit(Xtr.iloc[ii], ytr[ii])
    preds.append(m.predict_proba(Xte)[:, 1]); print("refit", r, round(time.time() - t0), "s", flush=True)
Pm = np.array(preds); sdp = Pm.std(axis=0, ddof=1); lo90, hi90 = np.percentile(Pm, [5, 95], axis=0)
thr = np.quantile(P["boost"], 0.8)
R["refit"] = dict(n_refits=20, sd_median=float(np.median(sdp)), sd_p95=float(np.quantile(sdp, 0.95)), width90_median=float(np.median(hi90 - lo90)),
                  share_interval_crosses_flag_threshold=float(((lo90 < thr) & (hi90 > thr)).mean()), mean_abs_diff_refit_vs_frozen=float(np.abs(Pm.mean(0) - P["boost"]).mean()),
                  mean_of_refit_ll=float(np.mean([log_loss_(y, pp) for pp in Pm])), sd_of_refit_ll=float(np.std([log_loss_(y, pp) for pp in Pm], ddof=1)))
dtib = pd.cut(d.dti, [-1, 19.99, 35.99, 49.99, 59.99, 1000], labels=["<20", "20-36", "36-50", "50-60", ">=60"]).astype(object).where(d.dti.notna(), "chybí")
R["refit_sd_by_dti"] = pd.Series(sdp).groupby(dtib.values).median().to_dict(); print(R["refit"], flush=True)

# (d) shoda kandidátů
flag = {m: P[m] >= np.quantile(P[m], 0.8) for m in ["boost", "gam", "enet", "logit"]}
R["agreement"] = {f"boost_vs_{m}": dict(mean_abs_diff_pp=float(np.abs(P["boost"] - P[m]).mean() * 100), p95_abs_diff_pp=float(np.quantile(np.abs(P["boost"] - P[m]), .95) * 100),
                  flag_overlap=float((flag["boost"] & flag[m]).sum() / flag["boost"].sum()), corr=float(np.corrcoef(P["boost"], P[m])[0, 1])) for m in ["gam", "enet", "logit"]}
json.dump(R, open(OUT / f"{TAG}.json", "w"), indent=1, default=float)

fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0), dpi=200)
ax[0].errorbar(cal.pred, cal.obs, yerr=[cal.obs - cal.lo, cal.hi - cal.obs], fmt="o", ms=3, lw=.9, color="#1f5fa8"); ax[0].plot([0, .8], [0, .8], "k:", lw=.7)
ax[0].set_xlabel("předpověď championa (decily)"); ax[0].set_ylabel("pozorované zamítnutí (95 % CI po bankách)"); ax[0].set_title("Kalibrace s intervaly", fontsize=8)
zb = lender_z(y, P["boost"], gc)[0]; zg = lender_z(y, P["gam"], gc)[0]
ax[1].hist(zb, bins=np.linspace(-8, 8, 41), histtype="step", color="#1f5fa8", label="boosting"); ax[1].hist(zg, bins=np.linspace(-8, 8, 41), histtype="step", color="#c8602d", label="GAM s interceptem banky")
ax[1].axvspan(-1.645, 1.645, color="#dddddd", alpha=.5, lw=0); ax[1].set_xlabel("(pozorováno − očekáváno) / SD u banky"); ax[1].set_ylabel("počet bank"); ax[1].legend(fontsize=6, frameon=False); ax[1].set_title("Interval pro počet zamítnutí u banky", fontsize=8)
ax[2].hist(hi90 - lo90, bins=40, color="#1f5fa8", alpha=.8); ax[2].set_xlabel("šířka 90 % intervalu z 20 refitů (p. b. /100)"); ax[2].set_ylabel("počet žádostí"); ax[2].set_title("Rozptyl championa při refitu", fontsize=8)
for a in ax: a.tick_params(labelsize=6); a.xaxis.label.set_size(7); a.yaxis.label.set_size(7); a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(OUT / f"{TAG}_obrazek.png"); print("hotovo", round(time.time() - t0), "s")
