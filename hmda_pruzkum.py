# %% [markdown]
# # HMDA Florida – průzkum dat (4EK481 Problem Definition Report, část I)
# Spouštěj po buňkách (Shift+Enter) ve VS Code (Python extension / Jupyter).
# Potřebuje: pip install pandas pyarrow matplotlib
# Funguje s libovolnou podmnožinou let v data/ (HMDA_2022_FL.csv, HMDA_2023_FL.csv, HMDA_2024_FL.csv).

# %% Nastavení
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA = ROOT / "data"
PQ = DATA / "parquet"
PQ.mkdir(exist_ok=True)
SAMPLE_N = 250_000          # řádků vzorku na rok
SEED = 42
pd.set_option("display.width", 200, "display.max_columns", 120, "display.max_rows", 200)

ACTION_LABELS = {
    1: "Loan originated", 2: "Approved, not accepted", 3: "Denied",
    4: "Withdrawn", 5: "File closed incomplete", 6: "Purchased by institution",
    7: "Preapproval denied", 8: "Preapproval approved, not accepted",
}
# Číselné proměnné; vše ostatní načteme jako kategorii/řetězec.
NUMERIC = [
    "loan_amount", "interest_rate", "rate_spread", "total_loan_costs", "total_points_and_fees",
    "origination_charges", "discount_points", "lender_credits", "loan_term", "property_value",
    "income", "tract_population", "tract_minority_population_percent",
    "ffiec_msa_md_median_family_income", "tract_to_msa_income_percentage",
    "tract_owner_occupied_units", "tract_one_to_four_family_homes",
    "tract_median_age_of_housing_units", "combined_loan_to_value_ratio", "loan_to_value_ratio",
    "prepayment_penalty_term", "intro_rate_period", "total_units",
]

# %% 1) CSV -> Parquet (po blocích, šetří paměť; spustit jednou na rok)
def csv_to_parquet(year: int, chunksize: int = 200_000) -> Path:
    src = DATA / f"HMDA_{year}_FL.csv"
    dst = PQ / f"HMDA_{year}_FL.parquet"
    if dst.exists():
        print(f"{dst.name} už existuje, přeskakuji")
        return dst
    import pyarrow as pa, pyarrow.parquet as pq
    writer = None
    schema = None
    for i, chunk in enumerate(pd.read_csv(src, dtype=str, chunksize=chunksize, low_memory=False)):
        for c in chunk.columns:
            if c in NUMERIC:
                chunk[c] = pd.to_numeric(chunk[c], errors="coerce")   # "Exempt" apod. -> NaN
        tbl = pa.Table.from_pandas(chunk, preserve_index=False)
        if schema is None:
            schema = tbl.schema
            writer = pq.ParquetWriter(dst, schema, compression="zstd")
        else:
            tbl = tbl.cast(schema)
        writer.write_table(tbl)
        print(f"  {year}: blok {i + 1}", end="\r")
    writer.close()
    print(f"\nUloženo {dst}")
    return dst

years = sorted(int(p.stem.split("_")[1]) for p in DATA.glob("HMDA_*_FL.csv"))
print("Nalezené roky:", years)
for y in years:
    csv_to_parquet(y)

# %% 2) Kontrola shody sloupců mezi roky
import pyarrow.parquet as pq
cols = {y: list(pq.ParquetFile(PQ / f"HMDA_{y}_FL.parquet").schema_arrow.names) for y in years}
base = years[-1]
for y in years:
    print(y, len(cols[y]), "sloupců | chybí oproti", base, ":", sorted(set(cols[base]) - set(cols[y])),
          "| navíc:", sorted(set(cols[y]) - set(cols[base])))

# %% 3) Vzorek (stratifikovaný náhodný, SAMPLE_N na rok) -> Parquet
for y in years:
    out = PQ / f"HMDA_{y}_FL_sample.parquet"
    if out.exists():
        continue
    df = pd.read_parquet(PQ / f"HMDA_{y}_FL.parquet")
    s = df.sample(n=min(SAMPLE_N, len(df)), random_state=SEED)
    s.to_parquet(out, compression="zstd")
    print(y, len(df), "->", len(s))
    del df, s

# %% Načtení dat pro průzkum (celý rok = přesné počty; mění se jen y)
YEAR = years[-1]
df = pd.read_parquet(PQ / f"HMDA_{YEAR}_FL.parquet")
df["action_taken"] = pd.to_numeric(df["action_taken"], errors="coerce").astype("Int64")
print(YEAR, df.shape, f"{df.memory_usage(deep=True).sum() / 1e6:.0f} MB")

# %% Okruh 2+3: velikost, co je řádek
print("Řádků:", len(df), "| sloupců:", df.shape[1])
print("Unikátních LEI (věřitelů):", df["lei"].nunique())
print("Unikátních okresů:", df["county_code"].nunique(), "| census tracts:", df["census_tract"].nunique())
print("Duplicitní řádky (všechny sloupce):", df.duplicated().sum())

# %% Okruh 4: typy proměnných
kind = pd.Series({c: ("numerická" if c in NUMERIC else "kategorická/text") for c in df.columns})
print(kind.value_counts())
print(df.nunique().sort_values().to_string())

# %% Cíl action_taken
t = df["action_taken"].value_counts().sort_index().to_frame("n")
t["podíl %"] = (100 * t["n"] / t["n"].sum()).round(2)
t["význam"] = [ACTION_LABELS.get(i) for i in t.index]
print(t)
# Pro modelování typicky: 1 vs 3 (schváleno/uzavřeno vs. zamítnuto)
bin_ = df[df["action_taken"].isin([1, 3])]
print("\nPodíl zamítnutých mezi 1 a 3: %.1f %%  (n=%d)" % (100 * (bin_["action_taken"] == 3).mean(), len(bin_)))

# %% Okruh 5: chybějící hodnoty
# Pozor: v HMDA se "nepoužitelné" hodnoty často kódují jako 'NA', 'Exempt', 1111, 8888 apod.
miss = df.isna().mean().mul(100).round(2).sort_values(ascending=False).to_frame("% NaN")
miss["% 'Exempt'/'NA'"] = [
    round(100 * df[c].astype(str).isin(["Exempt", "NA", "1111", "8888"]).mean(), 2) for c in miss.index
]
print(miss.to_string())
print("\nSloupců >50 % NaN:", (miss["% NaN"] > 50).sum(), "| <5 % NaN:", (miss["% NaN"] < 5).sum())

# %% Chybění podle cíle (je chybění informativní?)
for c in ["interest_rate", "rate_spread", "debt_to_income_ratio", "property_value", "income"]:
    print(c, (df[c].isna().groupby(df["action_taken"]).mean() * 100).round(1).to_dict())

# %% Okruh 6: odlehlé hodnoty a kvalita
num = [c for c in ["loan_amount", "income", "property_value", "interest_rate", "rate_spread",
                   "total_loan_costs", "loan_term"] if c in df.columns]
q = df[num].describe(percentiles=[.001, .01, .05, .5, .95, .99, .999]).T
print(q.round(2).to_string())
print("\nloan_amount <= 0:", (df["loan_amount"] <= 0).sum(),
      "| income <= 0:", (df["income"] <= 0).sum(),
      "| interest_rate > 20:", (df["interest_rate"] > 20).sum(),
      "| property_value < loan_amount:", (df["property_value"] < df["loan_amount"]).sum())
# Poznámka: income je v tisících USD; DTI je často řetězec ("<20%", "20%-<30%", "50%-60%", ">60%")
print(df["debt_to_income_ratio"].value_counts(dropna=False).head(20))

# %% Grafy rozdělení (log škála kvůli šikmosti)
fig, ax = plt.subplots(1, 3, figsize=(15, 3.5))
for a, c in zip(ax, ["loan_amount", "income", "property_value"]):
    x = df[c].dropna()
    a.hist(np.log10(x[x > 0]), bins=80)
    a.set_title(f"log10({c})")
plt.tight_layout(); plt.show()

# %% Okruh 7: populace, výběrové zkreslení
print(df["lei"].value_counts().head(15))
print("Podíl 10 největších věřitelů: %.1f %%" % (100 * df["lei"].value_counts().head(10).sum() / len(df)))
for c in ["loan_purpose", "loan_type", "occupancy_type", "derived_dwelling_category", "lien_status",
          "business_or_commercial_purpose", "reverse_mortgage", "open-end_line_of_credit"]:
    print("\n", c); print(df[c].value_counts(dropna=False, normalize=True).mul(100).round(1).head(8))

# %% Okruh 8: signál vs. šum – rychlý orientační model (1 vs 3, vzorek)
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
d = bin_.sample(n=min(len(bin_), 200_000), random_state=SEED)
y = (d["action_taken"] == 3).astype(int)
feat_num = ["loan_amount", "income", "property_value", "loan_term", "tract_minority_population_percent",
            "tract_to_msa_income_percentage"]
feat_cat = ["loan_type", "loan_purpose", "occupancy_type", "lien_status", "derived_dwelling_category",
            "debt_to_income_ratio", "applicant_age", "open-end_line_of_credit", "business_or_commercial_purpose"]
X = d[feat_num].copy()
for c in feat_cat:
    X[c] = d[c].astype("category")
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, random_state=SEED, stratify=y)
m = HistGradientBoostingClassifier(categorical_features="from_dtype", max_iter=200, random_state=SEED)
m.fit(Xtr, ytr)
print("AUC (zamítnuto vs. uzavřeno, bez kreditního skóre):", round(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]), 3))
print("Základní míra zamítnutí:", round(y.mean(), 3))
# Pozn.: neobsahuje kreditní skóre ani adresu -> strop signálu je omezen; to je argument do reportu.

# %% Posun rozdělení mezi roky (spustit, až budou 2+ roky)
if len(years) > 1:
    rows = []
    for y_ in years:
        s = pd.read_parquet(PQ / f"HMDA_{y_}_FL_sample.parquet")
        s["action_taken"] = pd.to_numeric(s["action_taken"], errors="coerce")
        rows.append(dict(year=y_, n_sample=len(s),
                         denied_pct=100 * (s["action_taken"] == 3).mean(),
                         median_loan=s["loan_amount"].median(),
                         median_income=s["income"].median(),
                         median_rate=s["interest_rate"].median(),
                         rate_missing_pct=100 * s["interest_rate"].isna().mean()))
    print(pd.DataFrame(rows).round(2).to_string(index=False))
else:
    print("Zatím jen jeden rok – doplň HMDA_2023_FL.csv / HMDA_2022_FL.csv do data/ a spusť znovu od začátku.")
