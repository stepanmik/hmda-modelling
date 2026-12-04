"""Zmrazení kandidátů na celém roce 2023 -> models_2023.pkl (Model Assurance, část I).
Třídy a funkce jsou v modulu frozen_models.py (pickle na ně odkazuje, proto se modul nepřejmenovává).
Potřebuje vysledky/q2_boost.json, q2_enet.json a q2_gam.json (skripty 07–09)."""
from frozen_models import *

d = load(2023)
print("2023:", d.shape, "zamítnuto", round(d.y.mean(), 4))
res = freeze(d)
P = predict_all(res, d)
print({k: round(log_loss_(d.y.values, v), 4) for k, v in P.items()})
