"""Společné funkce pro Model Development Report, část II (HMDA Florida, vzorek "nákup", jen rok 2023).

Rok 2024 se zde NIKDE nenačítá (finální test patří do dalšího bloku).
Spuštění: python 07_q2_elastic_net.py  (ostatní skripty analogicky); výsledky se ukládají do složky vysledky/.
"""
import os, json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("HMDA_DATA", HERE / "data"))
OUT = HERE / "vysledky"; OUT.mkdir(exist_ok=True)
SEED = 42

COLS = ["lei", "county_code", "conforming_loan_limit", "derived_dwelling_category", "derived_race", "action_taken",
        "loan_type", "loan_amount", "loan_to_value_ratio", "loan_term", "property_value", "income",
        "debt_to_income_ratio", "applicant_age", "co-applicant_age", "tract_minority_population_percent",
        "tract_to_msa_income_percentage"]


def _raw_purchase(year=2023):
    """Sestaví vzorek 'nákup' z HMDA_<rok>_FL.csv (stejná pravidla jako v části I)."""
    use = COLS + ["loan_purpose", "occupancy_type", "lien_status", "open-end_line_of_credit", "business_or_commercial_purpose"]
    d = pd.read_csv(DATA / f"HMDA_{year}_FL.csv", usecols=use, dtype=str, keep_default_na=False, low_memory=False)
    k = ((d.loan_purpose == "1") & (d.occupancy_type == "1") & (d.lien_status == "1") & (d["open-end_line_of_credit"] == "2")
         & (d.business_or_commercial_purpose == "2") & d.derived_dwelling_category.str.startswith("Single")
         & d.action_taken.isin(["1", "3"]))
    return d.loc[k, COLS].reset_index(drop=True)


def load(year=2023):
    """Načte vzorek 'nákup' pro daný rok (z hotového podvzorku, jinak z hrubých dat)."""
    sub = DATA / f"tmp_purchase_{year}_subset.csv"
    if sub.exists():
        d = pd.read_csv(sub, usecols=COLS, dtype=str, keep_default_na=False)
    else:
        d = _raw_purchase(year)
    d["y"] = (d.action_taken == "3").astype(int)
    for c in ["loan_amount", "income", "property_value", "loan_term", "loan_to_value_ratio",
              "tract_minority_population_percent", "tract_to_msa_income_percentage"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    band = {"<20%": 15, "20%-<30%": 25, "30%-<36%": 33, "50%-60%": 55, ">60%": 65}
    def dti(v):
        if v in band: return band[v]
        try: return float(v)
        except Exception: return np.nan
    d["dti"] = d.debt_to_income_ratio.map(dti)
    d["dti_na"] = d.dti.isna().astype(int)
    for c in ["loan_amount", "income", "property_value"]:
        d["l_" + c] = np.log(d[c].where(d[c] > 0))
    d["ltv"] = d.loan_to_value_ratio.clip(upper=150)
    d["fha"] = (d.loan_type == "2").astype(int)
    d["loan_type_n"] = pd.to_numeric(d.loan_type, errors="coerce")
    d["black"] = (d.derived_race == "Black or African American").astype(int)
    d["lender"] = d.lei.astype("category").cat.codes
    return d


NUM = ["l_loan_amount", "l_income", "l_property_value", "ltv", "dti", "dti_na", "loan_term",
       "tract_minority_population_percent", "tract_to_msa_income_percentage", "loan_type_n"]
CAT = ["derived_dwelling_category", "applicant_age", "conforming_loan_limit", "county_code"]


def X_trees(d):
    """Vstup pro boosting: čísla + kategorie jako kódy (chybějící hodnoty zůstávají NaN)."""
    X = d[NUM].copy()
    for c in CAT:
        X[c] = d[c].astype("category").cat.codes
    return X


def X_linear(d, ref=None, knots=5):
    """Vstup pro lineární / aditivní modely: splajny (DTI, LTV, příjem, výše úvěru) + pásma DTI + dummy.
    Imputace mediánem se učí z `ref` (trénovací část), aby nic neuniklo z validace."""
    from sklearn.preprocessing import SplineTransformer
    ref = d if ref is None else ref
    cont = ["dti", "ltv", "l_income", "l_loan_amount"]
    med = ref[cont + ["loan_term", "tract_minority_population_percent", "tract_to_msa_income_percentage"]].median()
    Z = d[cont].fillna(med[cont])
    st = SplineTransformer(n_knots=knots, degree=3, knots="quantile", include_bias=False).fit(ref[cont].fillna(med[cont]))
    S = pd.DataFrame(st.transform(Z), index=d.index).add_prefix("s")
    B = pd.DataFrame({
        "dti_na": d.dti_na,
        "d_lt20": ((d.dti < 20)).astype(int), "d_50_60": ((d.dti >= 50) & (d.dti < 60)).astype(int), "d_ge60": (d.dti >= 60).astype(int),
        "fha": d.fha, "loan_term": d.loan_term.fillna(med["loan_term"]),
        "minor": d.tract_minority_population_percent.fillna(med["tract_minority_population_percent"]),
        "tinc": d.tract_to_msa_income_percentage.fillna(med["tract_to_msa_income_percentage"]),
        "ltv_na": d.ltv.isna().astype(int)}, index=d.index)
    D = pd.get_dummies(d[["derived_dwelling_category", "applicant_age", "conforming_loan_limit", "county_code", "loan_type"]].astype(str), dtype=float)
    return pd.concat([S, B, D], axis=1)
