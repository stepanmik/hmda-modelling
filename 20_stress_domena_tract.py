"""Assurance III, doplněk: doménový klasifikátor 2023 vs. 2024 jen z tract proměnných a bez tract proměnných a okresu."""
import numpy as np, pandas as pd, pickle
from frozen_models import *
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import roc_auc_score
import trn_common as T
res=pickle.load(open("models_2023.pkl","rb")); td=res["boost"]["td"]
d23=T.load(2023); dn=T.load(2024)
Xa=pd.concat([td.transform(d23),td.transform(dn)]); lab=np.r_[np.zeros(len(d23)),np.ones(len(dn))]
perm=np.random.RandomState(42).permutation(len(lab)); tr,te=perm[:int(.7*len(lab))],perm[int(.7*len(lab)):]
mk=dict(zip(Xa.columns,td.mask()))
for name,cols in [("jen tract",["tract_minority_population_percent","tract_to_msa_income_percentage"]),("bez tract a okresu",[c for c in Xa.columns if c not in ["tract_minority_population_percent","tract_to_msa_income_percentage","county_code"]])]:
    m=HGB(max_iter=100,learning_rate=0.1,categorical_features=[mk[c] for c in cols],random_state=42).fit(Xa[cols].iloc[tr],lab[tr])
    print(name,round(roc_auc_score(lab[te],m.predict_proba(Xa[cols].iloc[te])[:,1]),3),flush=True)
