# HMDA Florida – model zamítnutí žádosti o hypotéku (4EK481 Modelling in Data Science)

Semestrální projekt (P. Tomanová): nákupní hypotéky, Florida. Trénink 2023, out-of-time test 2024.

## Struktura
Skripty jsou číslované v pořadí spouštění.

| Soubor | Co dělá | Zpráva |
|---|---|---|
| `01_priprava_dat.ipynb` | CSV → Parquet, kontrola sloupců mezi roky, vzorek | Problem Definition |
| `02_pruzkum.ipynb` | průzkum dat: velikost, proměnné, chybějící a odlehlé hodnoty, populace | Problem Definition |
| `03_signal_a_posun.ipynb` | orientační model a posun mezi roky | Problem Definition |
| `04_prelim_cisla.py` | předběžná čísla pro Q1–Q3 (2023, CV po bankách) | Model Development I |
| `05_prelim_krivka_uceni.py` | učicí křivka logitu a boostingu | Model Development I |
| `06_q2_zaklad.py` | benchmarky: průměr a logit z DTI a LTV | Model Development II |
| `07_q2_elastic_net.py` | elastic-net logit se splajny | Model Development II |
| `08_q2_boosting.py` | gradient boosting (champion) | Model Development II |
| `09_q2_gam_lender.py` | GAM s náhodným interceptem banky | Model Development II |
| `10_q1_inference.py` | Q1: rozdíl Black–White (rozdíl podílů, FE logit, FE LPM, smíšený logit), 2023 | Model Development II |
| `11_q3_dml.py` | Q3: FHA vs. běžný úvěr, AIPW / double ML | Model Development II |
| `12_kontrola_vzorku_2024.py` | kontrola, že vzorek 2024 odpovídá pravidlům z 2023 | Model Assurance |
| `13_zmrazeni_modelu.py` | zmrazení kandidátů na 2023 → `models_2023.pkl` | Model Assurance I |
| `14_backtest.py` | backtest na 2024 a registr testů T01–T08 podle `test_plan.md` | Model Assurance I |
| `15_q1_inference_rok.py` | Q1 pro zvolený rok (I1) | Model Assurance I |
| `16_q3_dml_2024.py` | Q3 na 2024 se zmrazenou konfigurací a placebo (I2, I3) | Model Assurance I |
| `17_uncertainty.py` | kalibrace, intervaly u bank, rozptyl při refitu | Model Assurance II |
| `18_stress.py` | rozsah dat, scénář recese, reverzní stres, rozbitá data, posun | Model Assurance III |
| `19_stress_domena_okres.py`, `20_stress_domena_tract.py` | doménový klasifikátor 2023 vs. 2024 | Model Assurance III |

Sdílené moduly (bez čísla, importují je skripty):
- `trn_common.py` – načtení vzorku „nákup“ a příprava vstupů; `enet.py` – vlastní FISTA elastic-net; `glmm.py` – Laplaceův logit s náhodným interceptem
- `frozen_models.py` – třídy a funkce zmrazených modelů (na ně odkazuje `models_2023.pkl`, proto se modul nepřejmenovává)
- `hmda_common.py` – cesty a konstanty pro notebooky 01–03; `hmda_pruzkum.py` – totéž co notebooky 01–03 jako jeden skript
- `test_plan.md`, `test_plan.sha256.txt` – testovací plán zamčený hashem před otevřením 2024

Zprávy uvádějí původní čísla skriptů: 05–09 a 11 z Model Development II jsou teď 07–11 a 06; 30–32, 40, 50 z Model Assurance jsou 14–18; `dom_check.py` a `dom2.py` jsou 19 a 20; `build_2024.py` je 12.

## Reprodukce
Python 3.13, scikit-learn 1.9.1, pandas 3.0.5, numpy 2.5.3, scipy 1.18.1 (notebooky navíc pyarrow); seed 42 všude.
Data nejsou součástí repozitáře. Skripty čtou `data/tmp_purchase_2023_subset.csv` a `data/tmp_purchase_2024_subset.csv`; když podvzorek chybí, sestaví ho z `data/HMDA_<rok>_FL.csv` (FFIEC HMDA Data Browser). Výstupy se ukládají do `vysledky/`, která se vytvoří při běhu. Skripty se spouštějí z kořene repozitáře.

### Model Development II (jen rok 2023)
```
python 06_q2_zaklad.py
python 07_q2_elastic_net.py      # ~35 min
python 08_q2_boosting.py         # ~18 min
python 09_q2_gam_lender.py       # ~1 h 10 min; GAM_SIGMA_CACHED=0.38885 přeskočí odhad sigma
python 10_q1_inference.py        # ~3 min
python 11_q3_dml.py              # ~40 min (2 jádra)
```
- Skripty 07 a 08 načtou hotové ladění z `vysledky/q2_enet_cv.csv` a `vysledky/q2_boost_search.csv`, pokud existují; pro přepočet od začátku je smažte.
- Čísla pro Q3 ve zprávě jsou z limitu 1 500 stromů (výchozí hodnota v `11_q3_dml.py`); dřívější běh s 600 stromy dal pro ořez 0,05–0,95 −4,2 p. b. místo −4,6.

### Model Assurance (zmrazené modely z 2023, test na 2024)
```
python 13_zmrazeni_modelu.py                 # -> models_2023.pkl
                                             # test_plan.md + test_plan.sha256.txt zamčeny PŘED dalším krokem
python 14_backtest.py 2024                   # část I; test se otevírá jednou
python 15_q1_inference_rok.py 2024           # I1
python 16_q3_dml_2024.py 2024                # I2, I3 (~40 min)
python 17_uncertainty.py                     # část II (~45 min, 20 refitů)
python 18_stress.py                          # část III
python 19_stress_domena_okres.py
python 20_stress_domena_tract.py             # kontrola doménového klasifikátoru
```
Návaznost: `13_zmrazeni_modelu.py` čte `q2_boost.json`, `q2_enet.json` a `q2_gam.json` (skripty 07–09), `17_uncertainty.py` čte `oof_boost.npy` (08) a `16_q3_dml_2024.py` čte `q3_dml.json` (11). Skripty 14 a 17–20 čtou `models_2023.pkl` z kroku 13.

## Pozn.
Testovací rok 2024 se otevírá jednou. Změna modelu po backtestu znamená návrat do Develop a výsledek z 2024 už není poctivý.
