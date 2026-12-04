"""Jeden obrázek: CV křivky ladění (elastic net: lambda; boosting: počet stromů) - validace po bankách uvnitř 2023."""
import json
from trn_common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
agg = pd.read_csv(OUT / "q2_enet_cv.csv"); bs = pd.read_csv(OUT / "q2_boost_search.csv"); cur = json.load(open(OUT / "q2_boost_curves.json"))
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5), dpi=200)
for al, c in [(0.2, "#1f5fa8"), (0.8, "#c8602d")]:
    a = agg[agg.alpha == al]; ax[0].errorbar(a.lam, a.ll, a.se, color=c, lw=1.2, capsize=1.5, label=f"α = {al}")
ch = json.load(open(OUT / "q2_enet.json"))["chosen"]; ax[0].axvline(ch["lam"], color="k", ls="--", lw=.8)
ax[0].set_xscale("log"); ax[0].set_xlabel("penalizace λ (log škála)"); ax[0].set_ylabel("CV log-loss (po bankách)"); ax[0].legend(frameon=False, fontsize=7)
ax[0].set_title("Elastic net: cesta λ, pravidlo jedné SE", fontsize=8)
sel = json.load(open(OUT / "q2_boost.json"))["chosen"]["conf"]
for k, v in cur.items():
    x = np.arange(1, len(v) + 1) * 10
    ax[1].plot(x, v, color="#1f5fa8" if int(k) == int(sel) else "#bbbbbb", lw=1.6 if int(k) == int(sel) else .8)
ax[1].set_ylim(0.30, 0.36); ax[1].set_xlabel("počet stromů B"); ax[1].set_ylabel("CV log-loss"); ax[1].set_title("Boosting: 11 konfigurací (vybraná modře)", fontsize=8)
for a_ in ax: a_.tick_params(labelsize=7); a_.xaxis.label.set_size(7.5); a_.yaxis.label.set_size(7.5); a_.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(HERE.parent / "rep2" / "cv_krivky.png"); print("ok")
