Model Assurance – kód a postup (4EK481)
Prostředí: Python 3.13, sklearn 1.9.1, pandas 3.0.5, numpy 2.5.3, scipy 1.18.1; seed 42 všude.
Data: data/tmp_purchase_2023_subset.csv a data/tmp_purchase_2024_subset.csv (nejsou v balíku, HMDA se nesmí šířit).
Pořadí:
 1) python frozen_models.py        -> models_2023.pkl (zmrazení modelů na 2023)
 2) test_plan.md + test_plan.sha256.txt  (plán zamčen PŘED krokem 3)
 3) python 30_backtest.py 2024     -> vysledky/assure_2024*.{json,csv,png}  (část I; test se otevírá jednou)
 4) python 31_q1_inference_year.py 2024 ; python 32_q3_2024.py 2024   -> I1, I2, I3 (dlouhé, ~40 min)
 5) python 40_uncertainty.py       -> část II (~45 min, 20 refitů)
 6) python 50_stress.py            -> část III
 7) python dom_check.py ; python dom2.py  -> kontrola doménového klasifikátoru
 8) python zpravy/build.py         -> Word zprávy (PDF přes soffice)
Skripty používají from frozen_models import * kvůli načtení pickle.
Pomocné moduly z Part II: trn_common.py (load(year)), enet.py, glmm.py.
