"""Sestaví vzorek 'nákup' 2024 z hrubých dat stejnými pravidly jako 2023 a porovná s hotovým podvzorkem. Žádné modely."""
import os
os.environ["HMDA_DATA"] = "/mnt/user-data/uploads/tomanova modeling/data"
from trn_common import *
import trn_common
d_raw = trn_common._raw_purchase(2024)
print("z hrubých dat:", d_raw.shape, "lenders", d_raw.lei.nunique())
d_raw.to_pickle("raw_2024_purchase.pkl")
sub = pd.read_csv(os.environ["HMDA_DATA"] + "/tmp_purchase_2024_subset.csv", dtype=str, keep_default_na=False)
print("podvzorek ve složce:", sub.shape)
# shoda obsahu
key = ["lei", "county_code", "loan_amount", "action_taken", "income", "debt_to_income_ratio", "loan_to_value_ratio", "derived_race"]
a = d_raw[key].astype(str).apply("|".join, axis=1).sort_values().reset_index(drop=True)
b = sub[key].astype(str).apply("|".join, axis=1).sort_values().reset_index(drop=True)
print("stejné řádky:", len(a) == len(b) and bool((a == b).all()))
