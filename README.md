# HMDA Florida – model zamítnutí žádosti o hypotéku (4EK481 Modelling in Data Science)

Semestrální projekt (P. Tomanová): nákupní hypotéky, Florida. Trénink 2023, out-of-time test 2024.

## Struktura
- `01–04*` – příprava a průzkum dat, předběžná čísla
- `05–11*` – Model Development II: elastic-net, boosting, GAM s náhodným efektem banky, inference (FE/LPM/smíšený logit), DML
- `trn_common.py`, `enet.py`, `glmm.py` – sdílené moduly (načtení dat, vlastní FISTA elastic-net, Laplaceův logit s náhodným interceptem)
- `frozen_models.py`, `test_plan.md`, `test_plan.sha256.txt`, `30_backtest.py`, `31`–`32` – Model Assurance I (zmrazení modelů na 2023, plán zamčený hashem před otevřením 2024)
- `40_uncertainty.py` – Assurance II; `50_stress.py`, `dom_check.py`, `dom2.py` – Assurance III
- `predchozi_projekty/` – Seminar 0 (4EK481)
- `zpravy/build.py` – generování Word zpráv Assurance

## Reprodukce
Python 3.13, scikit-learn 1.9.1, pandas 3.0.5, numpy 2.5.3, scipy 1.18.1; seed 42.
Data viz `data/README.md`. Pořadí a časy běhů viz `README_assurance.txt` a `README_cast2.txt`.
Skripty se spouštějí z kořene repozitáře (`python 30_backtest.py 2024`).

## Pozn.
Testovací rok 2024 se otevírá jednou. Změna modelu po backtestu znamená návrat do Develop a výsledek z 2024 už není poctivý.
