Model Development Report, část II: kód (jen rok 2023).
Umístění: zkopírujte soubory do složky projektu (vedle složky data/). Data se čtou z data/tmp_purchase_2023_subset.csv,
a pokud neexistuje, vzorek "nákup" se sestaví z data/HMDA_2023_FL.csv. Výsledky se ukládají do vysledky/.
Pořadí: 06_q2_zaklad.py, 07_q2_elastic_net.py, 08_q2_boosting.py, 09_q2_gam_lender.py, 10_q1_inference.py, 11_q3_dml.py
Čas: elastic net ~35 min, boosting ~18 min, GAM ~1 h 10 min (proměnná GAM_SIGMA_CACHED=0.38885 přeskočí odhad sigma), Q1 ~3 min, Q3 ~40 min (2 jádra).
Potřebuje: numpy, pandas, scipy, scikit-learn. Žádný rok 2024 se nenačítá.
Pozor: čísla ve zprávě pro Q3 jsou z limitu 1500 stromů (výchozí hodnota v 11_q3_dml.py je teď 1500; dřívější běh s 600 dal pro ořez 0,05-0,95 -4,2 p. b. místo -4,6).
Skripty 07 a 08 načtou hotové ladění z vysledky/*.csv, pokud existuje; pro přepočet od začátku soubory q2_enet_cv.csv a q2_boost_search.csv smažte.
