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


num = ['l_loan_amount','l_income','l_property_value','ltv','dti','dti_na','loan_term','tract_minority_population_percent','tract_to_msa_income_percentage','loan_type']
cat = ['derived_dwelling_category','applicant_age','conforming_loan_limit','county_code']

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
Zall = pd.concat([lin_matrix(d) if False else pd.DataFrame(index=d.index)], axis=1)
def lin_matrix(df):
    Z = df[["l_loan_amount", "l_income", "ltv", "dti"]].copy(); Z = Z.fillna(Z.median()); Z["dti_na"] = df.dti_na
    for b, lo, hi in [("d1", 0, 20), ("d2", 20, 36), ("d3", 36, 50), ("d4", 50, 60), ("d5", 60, 999)]:
        Z[b] = ((df.dti >= lo) & (df.dti < hi)).astype(int)
    Z["fha"] = (df.loan_type == 2).astype(int); return Z
X = d[num].copy()
for c_ in cat: X[c_] = d[c_].astype("category").cat.codes
y = d.y.values; g = d.lei.values
Zf = pd.concat([lin_matrix(d), d[["loan_term","tract_minority_population_percent","tract_to_msa_income_percentage"]].fillna(0), pd.get_dummies(d[["derived_dwelling_category","applicant_age","conforming_loan_limit","county_code"]].astype(str), dtype=float)], axis=1)
Zf["loan_term"] = Zf["loan_term"].fillna(360)
ns=[2000,5000,20000,60000,None]; lc={"logit":[], "hgb":[]}; rng=np.random.RandomState(0)
for n in ns:
    a={"logit":[], "hgb":[]}
    for tr,te in GroupKFold(5).split(X,y,g):
        if n and len(tr)>n: tr=rng.choice(tr,n,replace=False)
        sc=StandardScaler().fit(Zf.iloc[tr]); m=LogisticRegression(max_iter=500,C=0.3).fit(sc.transform(Zf.iloc[tr]),y[tr])
        a["logit"].append(roc_auc_score(y[te],m.predict_proba(sc.transform(Zf.iloc[te]))[:,1]))
        m=HistGradientBoostingClassifier(max_iter=250,learning_rate=0.08,early_stopping=True,random_state=0).fit(X.iloc[tr],y[tr])
        a["hgb"].append(roc_auc_score(y[te],m.predict_proba(X.iloc[te])[:,1]))
    for k in a: lc[k].append(float(np.mean(a[k])))
    print(n,{k:round(v[-1],4) for k,v in lc.items()},flush=True)
cc = d[d.loan_type.isin([1, 2])].copy(); cc["fha"]=(cc.loan_type==2).astype(int)
Zc = lin_matrix(cc).drop(columns=["fha"]); Zc["age_n"]=cc.applicant_age.astype("category").cat.codes
Zc["minority"]=cc.tract_minority_population_percent.fillna(cc.tract_minority_population_percent.median()); Zc["tract_inc"]=cc.tract_to_msa_income_percentage.fillna(cc.tract_to_msa_income_percentage.median())
ps=np.zeros(len(cc))
for tr,te in GroupKFold(5).split(Zc,cc.fha,cc.lei):
    m=HistGradientBoostingClassifier(max_iter=200,early_stopping=True,random_state=0).fit(Zc.iloc[tr],cc.fha.iloc[tr]); ps[te]=m.predict_proba(Zc.iloc[te])[:,1]
fig,ax=plt.subplots(1,2,figsize=(7.2,2.2),dpi=200)
xs=[2000,5000,20000,60000,len(d)*4//5]
ax[0].plot(xs,lc["hgb"],"o-",color="#1f6f8b",label="Gradient boosting",ms=3.5,lw=1.4)
ax[0].plot(xs,lc["logit"],"s-",color="#c0562f",label="Logistic (same inputs)",ms=3.5,lw=1.4)
ax[0].set_xscale("log"); ax[0].set_xlabel("training rows (log scale)",fontsize=7.5); ax[0].set_ylabel("AUC, lender-grouped CV",fontsize=7.5)
ax[0].set_title("(a) Q2: flexible model keeps gaining with n",fontsize=8,loc="left"); ax[0].legend(fontsize=7,frameon=False); ax[0].tick_params(labelsize=7)
bins=np.linspace(0,1,41)
ax[1].hist(ps[cc.fha==0],bins=bins,alpha=.75,color="#1f6f8b",label="conventional",density=True)
ax[1].hist(ps[cc.fha==1],bins=bins,alpha=.65,color="#c0562f",label="FHA",density=True)
ax[1].set_yscale("log"); ax[1].set_xlabel("estimated P(FHA | observed covariates)",fontsize=7.5); ax[1].set_ylabel("density (log)",fontsize=7.5)
ax[1].set_title("(b) Q3: little overlap between FHA and conventional",fontsize=8,loc="left"); ax[1].legend(fontsize=7,frameon=False); ax[1].tick_params(labelsize=7)
for a_ in ax:
    a_.spines[["top","right"]].set_visible(False)
plt.tight_layout(); plt.savefig("fig_prelim.png"); print("saved")
