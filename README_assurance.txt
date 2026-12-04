Model Assurance – kód a postup (4EK481)
Prostředí: Python 3.13, sklearn 1.9.1, pandas 3.0.5, numpy 2.5.3, scipy 1.18.1; seed 42 všude.
Data: data/tmp_purchase_2023_subset.csv a data/tmp_purchase_2024_subset.csv (nejsou v balíku, HMDA se nesmí šířit).
Pořadí:
 1) python 13_zmrazeni_modelu.py  -> models_2023.pkl (zmrazení modelů na 2023)
 2) test_plan.md + test_plan.sha256.txt  (plán zamčen PŘED krokem 3)
 3) python 14_backtest.py 2024    -> vysledky/assure_2024*.{json,csv}  (část I; test se otevírá jednou)
 4) python 15_q1_inference_rok.py 2024 ; python 16_q3_dml_2024.py 2024   -> I1, I2, I3 (dlouhé, ~40 min)
 5) python 17_uncertainty.py      -> část II (~45 min, 20 refitů)
 6) python 18_stress.py           -> část III
 7) python 19_stress_domena_okres.py ; python 20_stress_domena_tract.py  -> kontrola doménového klasifikátoru
Skripty používají from frozen_models import * kvůli načtení pickle.
Pomocné moduly z Part II: trn_common.py (load(year)), enet.py, glmm.py.
