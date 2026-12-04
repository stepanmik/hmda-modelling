# Testovací plán (Model Assurance, část I), zapsán PŘED načtením testovacích dat 2024

Autor a vlastník testů: Štěpán Mikule. Plán se nesmí měnit po otevření roku 2024; případná změna modelu = návrat do Develop a výsledek už není poctivé číslo.

## 1. Zmrazení kandidáti (trénink: jen 2023, 301 166 žádostí, 1 165 bank)
| Role | Model | Zmrazené nastavení (z Part II) |
|---|---|---|
| Champion | B gradient boosting (HistGradientBoosting, log-loss) | learning rate 0,04846, 16 listů, min. list 400, L2 = 1, max_features = 1,0, 470 stromů, seed 42 |
| Challenger 1 | C aditivní splajnový logit s náhodným interceptem banky | 4 uzly splajnu, ridge 100, σ banky odhadnuto znovu na celém 2023; u banky známé z 2023 se použije její intercept, u neznámé 0 |
| Challenger 2 | A elastic-net logit se splajny | α = 0,2, λ = 0,03 (relativně k λmax: 0,0336), FISTA tol 1e-6 |
| Naivní benchmark | průměrné zamítnutí v tréninku (17,5 %) | bez parametrů |
| Jednoduchý benchmark | logit jen z DTI a LTV (+ příznak chybějící DTI) | bez penalizace |
Po zmrazení se nic neladí ani nepřefitovává. Žádná rekalibrace na testu.

## 2. Testovací data a návrh
Rok 2024, stejný vzorek „nákup“ (první hypotéka, vlastní bydlení, 1–4 jednotky, uzavřený úvěr, bez firemního účelu, rozhodnutí poskytnuto/zamítnuto). Je to out-of-time test (budoucí rok) a zároveň částečně skupinový test (banky nové v 2024). Veřejná data HMDA nemají datum žádosti, proto nejsou měsíční origins; chyba se uvádí jako rozdělení po bankách a po segmentech (typ úvěru, pásmo DTI, rasa, velikost banky, banka známá/neznámá). Intervaly: bootstrap po bankách (4 000 opakování, seed 42). Rozhodovací ztráta: log-loss (rozhodujeme na pravděpodobnostech). Doplňkově: Brierovo skóre, AUC a podíl zamítnutí zachycených v 20 % žádostí s nejvyšším rizikem (rozhodnutí: která pětina žádostí jde k ruční kontrole).
Poznámka k poctivosti: popisné souhrny 2024 (míra zamítnutí 16,7 %, rozdíl 10,5 p. b., počet žádostí a bank) jsem znal už z části I; kvalitu žádného modelu na 2024 jsem neviděl.

## 3. Registr testů (statistika, zelená / oranžová / červená, akce)
Vícenásobné testování: Holm (FWER) uvnitř rodin T03 (2 srovnání) a T05 (všechny segmenty); ostatní testy jsou jednotlivé.
| ID | Otázka | Statistika | Zelená | Oranžová | Červená | Akce při oranžové / červené |
|---|---|---|---|---|---|---|
| T01 | Je champion lepší než naivní průměr? | skill = 1 − LL_champion / LL_naive | ≥ 20 % | 5–20 % | < 5 % | O: zkontrolovat posun dat; Č: zpět do Develop |
| T02 | Je champion lepší než logit DTI+LTV? | skill = 1 − LL_champion / LL_logit | ≥ 10 % | 3–10 % | < 3 % | O: ověřit, zda se složitost vyplatí; Č: nasadit jednodušší model |
| T03 | Je champion opravdu lepší než každý challenger? | rozdíl log-loss na týchž žádostech, bootstrap po bankách (obdoba Diebold–Mariano), Holm | CI vylučuje 0 ve prospěch championa a rozdíl ≥ 0,005 | významné, ale < 0,005, nebo nevýznamné s bodovým odhadem ve prospěch championa | challenger významně lepší | O: zvážit jednodušší model; Č: vyměnit championa |
| T04 | Jsou pravděpodobnosti kalibrované? | sklon a intercept logistické regrese y na logit(p) | sklon 0,9–1,1 a \|intercept\| < 0,10 | sklon 0,8–1,2 | mimo | O: plánovat rekalibraci; Č: zpět do Develop (rekalibrace) |
| T05 | Je některý segment systematicky nadhodnocen nebo podhodnocen? | zkreslení b = (pozorováno − předpověděno) / předpovězeno po segmentech (typ úvěru, pásmo DTI, rasa, velikost banky), bootstrap po bankách, Holm | \|b\| < 10 % nebo nevýznamné | \|b\| 10–20 % a významné | \|b\| > 20 % a významné | O: sledovat; Č: oprava segmentu nebo záložní pravidlo |
| T06 | Funguje model na bankách, které v tréninku nebyly? | poměr LL(neznámé banky) / LL(známé banky), champion | ≤ 1,10 | 1,10–1,25 | > 1,25 | O: širší interval u nových bank; Č: pro nové banky záložní model |
| T07 | Jak velká je „winner's curse“? | LL na testu − CV LL championa z Part II (0,3055) | ≤ 0,02 | 0,02–0,05 | > 0,05 | O: příčinou je posun dat, ne přeučení: zkontrolovat v části III; Č: zpět do Develop |
| T08 | Reaguje champion na změnu vstupu správným směrem? | podíl žádostí, u kterých pravděpodobnost klesne při DTI +10 b. (jen DTI ≥ 36 %), LTV +10 b., příjem −20 % | < 5 % | 5–15 % | > 15 % | O: omezit monotónností; Č: zpět do Develop (monotónní omezení) |
Doplňkový blok pro inferenci (nejde o přesnost předpovědí):
| ID | Otázka | Statistika | Zelená | Oranžová | Červená |
|---|---|---|---|---|---|
| I1 | Shodují se odhady rozdílu Black–White (logit s fixními efekty, LPM s fixními efekty, smíšený logit) na 2024? | největší rozdíl mezi průměrnými efekty (p. b.) | ≤ 1 | 1–2 | > 2 |
| I2 | Placebo: dá náhodně přiřazené „FHA“ uvnitř banky a pásma propensity nulový efekt? | \|efekt\| / SE (AIPW, placebo) | < 1,96 | 1,96–3 | > 3 |
| I3 | Jak silný skrytý zmatek by vysvětlil efekt FHA? | E-value (jen popis, bez prahu) | | | |
Rozhodnutí o stavu: champion zůstane championem, jen když T01, T02, T04, T06 a T07 nejsou červené a T03 není červená; jinak postupuji podle akce v tabulce a výsledek označím jako nepoctivý (po návratu do Develop).

## 4. Postup
1. Zmrazit a přetrénovat kandidáty na celém 2023 (jednou). 2. Uložit predikce modelů. 3. Načíst 2024 a spočítat všechny testy najednou. 4. Rozhodnutí podle pravidel výše. Seed 42, verze knihoven se zapisují do reportu.
