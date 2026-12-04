import sys, json, numpy as np, pandas as pd, pickle
from frozen_models import *
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import roc_auc_score
import trn_common as T
exec(open("50_stress.py").read().split("# 1)")[0]) if False else None
res = pickle.load(open("models_2023.pkl","rb"))
d23 = T.load(2023); dn = T.load(2024)
td = res["boost"]["td"]
Xa = pd.concat([td.transform(d23), td.transform(dn)]); lab = np.r_[np.zeros(len(d23)), np.ones(len(dn))]
print(list(Xa.columns))
perm = np.random.RandomState(42).permutation(len(lab)); tr, te = perm[:int(.7*len(lab))], perm[int(.7*len(lab)):]
mask = td.mask()
out={}
for name, drop in [("vse",[]),("bez_banky",[c for c in Xa.columns if "lei" in c or "lender" in c]),("bez_banky_okresu",[c for c in Xa.columns if "lei" in c or "lender" in c or "county" in c])]:
    cols=[c for c in Xa.columns if c not in drop]
    cm=[m for c,m in zip(Xa.columns,mask) if c in cols]
    m=HGB(max_iter=150,learning_rate=0.1,categorical_features=cm,random_state=42).fit(Xa[cols].iloc[tr],lab[tr])
    out[name]=float(roc_auc_score(lab[te],m.predict_proba(Xa[cols].iloc[te])[:,1])); print(name,out[name],flush=True)
json.dump(out,open("vysledky/stress_2024_domain_check.json","w"))
