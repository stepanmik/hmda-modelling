"""Sdílené cesty a konstanty pro HMDA notebooky (01_priprava_dat, 02_pruzkum, 03_signal_a_posun)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PQ = DATA / "parquet"
PQ.mkdir(exist_ok=True)
SAMPLE_N = 250_000          # řádků vzorku na rok
SEED = 42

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


def available_years() -> list[int]:
    """Roky, pro které je v data/ stažené CSV."""
    return sorted(int(p.stem.split("_")[1]) for p in DATA.glob("HMDA_*_FL.csv"))
