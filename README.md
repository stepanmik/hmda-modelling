# HMDA Florida – model zamítnutí žádosti o hypotéku (4EK481 Modelling in Data Science)

Semestrální projekt (P. Tomanová): nákupní hypotéky, Florida. Trénink 2023, out-of-time test 2024.

## Struktura
- `01–04*` – příprava a průzkum dat, předběžná čísla
- `05–11*` – Model Development II: elastic-net, boosting, GAM s náhodným efektem banky, inference (FE/LPM/smíšený logit), DML
- `trn_common.py`, `enet.py`, `glmm.py` – sdílené moduly (načtení dat, vlastní FISTA elastic-net, Laplaceův logit s náhodným interceptem)
- `frozen_models.py`, `test_plan.md`, `test_plan.sha256.txt`, `30_backtest.py`, `31`–`32` – Model Assurance I (zmrazení modelů na 2023, plán zamčený hashem před otevřením 2024)
- `40_uncertainty.py` – Assurance II; `50_stress.py`, `dom_check.py`, `dom2.py` – Assurance III
- `build_2024.py` – kontrola: sestavení vzorku „nákup“ 2024 z hrubých dat a porovnání s hotovým podvzorkem
- `hmda_common.py` – sdílené cesty a konstanty pro notebooky 01–03; `hmda_pruzkum.py` – průzkum dat (Problem Definition Report)

## Reprodukce
Python 3.13, scikit-learn 1.9.1, pandas 3.0.5, numpy 2.5.3, scipy 1.18.1; seed 42.
Data nejsou součástí repozitáře. Skripty čtou `data/tmp_purchase_2023_subset.csv` a `data/tmp_purchase_2024_subset.csv`, příp. surové `data/HMDA_<rok>_FL.csv` (veřejně ke stažení z FFIEC HMDA Data Browser). Výstupy se ukládají do `vysledky/`, která se vytvoří při běhu.
Pořadí a časy běhů viz `README_assurance.txt` a `README_cast2.txt`.
Skripty se spouštějí z kořene repozitáře (`python 30_backtest.py 2024`).

Návaznost: Assurance potřebuje výstupy části II ve `vysledky/`. `frozen_models.py` čte `q2_boost.json`, `q2_enet.json` a `q2_gam.json` (skripty 05–07), `40_uncertainty.py` čte `oof_boost.npy` (06) a `32_q3_2024.py` čte `q3_dml.json` (09). Skripty 30, 40, 50 a `dom*.py` čtou `models_2023.pkl` z `frozen_models.py`.

## Pozn.
Testovací rok 2024 se otevírá jednou. Změna modelu po backtestu znamená návrat do Develop a výsledek z 2024 už není poctivý.
