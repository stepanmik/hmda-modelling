# -*- coding: utf-8 -*-
import json
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
V = "vysledky/"
A = json.load(open(V+"assure_2024.json")); U = json.load(open(V+"uncert_2024.json")); S = json.load(open(V+"stress_2024.json"))
Q3 = json.load(open(V+"q3_dml_2024.json"))
HASH = open("test_plan.sha256.txt").read().split()[0]

def new(title, sub):
    d = Document(); s = d.sections[0]; s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin = s.right_margin = Cm(2); s.top_margin = s.bottom_margin = Cm(1.8)
    st = d.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10); st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    st.paragraph_format.space_after = Pt(4)
    p = d.add_paragraph(); r = p.add_run(title); r.bold = True; r.font.size = Pt(15)
    p = d.add_paragraph(); r = p.add_run(sub); r.font.size = Pt(9); r.font.color.rgb = RGBColor(90, 90, 90)
    return d
def h(d, t):
    p = d.add_paragraph(); r = p.add_run(t); r.bold = True; r.font.size = Pt(11.5); p.paragraph_format.space_before = Pt(8); p.paragraph_format.space_after = Pt(2)
def para(d, t, bold_lead=None):
    p = d.add_paragraph()
    if bold_lead: p.add_run(bold_lead).bold = True
    p.add_run(t); return p
def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:fill"), color); tcPr.append(sh)
COL = {"zelená": "CDE8CD", "oranžová": "FBE3B5", "červená": "F4C2C2"}
def table(d, rows, widths, header=True, size=8.5, color_col=None):
    t = d.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.cell(i, j); c.width = Cm(widths[j]); c.text = ""
            p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0); r = p.add_run(str(v)); r.font.size = Pt(size)
            if i == 0 and header: r.bold = True; shade(c, "E6E6E6")
            elif color_col is not None and j == color_col and v in COL: shade(c, COL[v])
    d.add_paragraph().paragraph_format.space_after = Pt(2); return t
def fig(d, path, w=17, cap=None):
    d.add_picture(path, width=Cm(w)); d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if cap:
        p = d.add_paragraph(); r = p.add_run(cap); r.italic = True; r.font.size = Pt(8)
f3 = lambda x: f"{x:.3f}".replace(".", ","); f1 = lambda x: f"{x:.1f}".replace(".", ","); pc = lambda x: f"{100*x:.1f} %".replace(".", ",")

# ---------------- ASSURANCE I ----------------
M = {r["model"] if "model" in r else r.get("Unnamed: 0"): r for r in __import__("pandas").read_csv(V+"assure_2024_metrics.csv").to_dict("records")}
d = new("Model Assurance – část I: Backtesting", "4EK481 Modelling in Data Science · HMDA Florida, nákup domu, zamítnutí žádosti · champion: gradient boosting trénovaný na 2023, test: 2024 (289 336 žádostí, 1 080 bank)")
h(d, "1. Testovací plán (napsán před otevřením testovací sady)")
para(d, f"Plán je zamčený hashem SHA-256 {HASH} (soubor test_plan.md, čas 2026-12-04 16:02 UTC). Zmrazení kandidáti: champion HistGradientBoosting; challengeři GAM (splajnový logit s náhodným interceptem banky) a elastic-net logit; benchmarky logit DTI+LTV a naivní průměr. Všechny modely jsou natrénované jen na 2023, hyperparametry jsou z Part II. Testovací rok 2024 byl otevřen jednou. Test proto měří out-of-time výkon na nových datech, ne zpětnou shodu. Statistika je log-loss, protože cena rozhodnutí je asymetrická a závisí na pravděpodobnosti. Intervaly jsou bootstrap po bankách (B = 4 000, seed 42), protože žádosti u jedné banky nejsou nezávislé. Korekce vícenásobného testování je Holmova.")
para(d, "Pravidlo rozhodnutí: champion zůstává, pokud není červený žádný z T01, T02, T03, T04, T06, T07. T05 a T08 jsou varování a zapíšou se jako známý limit.")
h(d, "2. Výsledky backtestu")
rows = [["Model", "log-loss [90 % CI]", "Brier", "AUC", "Odhalí zamítnutí v top 20 %"]]
nm = {"naive": "naivní průměr", "logit": "logit DTI+LTV", "enet": "elastic-net", "gam": "GAM + banka", "boost": "boosting (champion)"}
for k in ["boost", "gam", "enet", "logit", "naive"]:
    r = M[k]; rows.append([nm[k], f"{f3(r['logloss'])} [{f3(r['ll_lo'])}; {f3(r['ll_hi'])}]", f3(r["brier"]), f3(r["auc"]), pc(r["capture20"])])
table(d, rows, [4.2, 4.6, 2, 2, 4.2])
fig(d, V+"assure_2024_obrazek.png", 17, "Obr. 1: kalibrace championa, log-loss po bankách a zkreslení po segmentech (2024).")
para(d, "Chybu ukazujeme jako rozdělení, ne jen průměr: log-loss po bankách se liší výrazně, protože malé banky mají málo žádostí (obr. 1, střed). Kalibrace je dobrá, sklon 1,06 [0,97; 1,16], intercept při sklonu 1 je −0,04 [−0,15; 0,06]. Boosting nevykazuje winner's curse: test log-loss 0,276 je nižší než CV odhad 0,3055 o 0,029. Příčinu rozdílu jsme netestovali (2024 má o něco nižší míru zamítnutí, 16,7 % oproti 17,5 %), takže ho nečteme jako zlepšení modelu.")
h(d, "3. Champion vs. challenger na stejných případech")
rows = [["Srovnání", "Δ log-loss [95 % CI]", "Holm p", "V rozhodovacích jednotkách (na 100 000 žádostí)"]]
g, e = A["T03"][0], A["T03"][1]
cap = {k: M[k]["capture20"] for k in M}; rate = A["denied_rate"]
rows.append(["boosting − GAM", f"{f3(g['diff'])} [{f3(g['lo'])}; {f3(g['hi'])}]", "0,001", f"+{round(rate*1e5*(cap['boost']-cap['gam'])):,} odhalených zamítnutí v top 20 %".replace(",", " ")])
rows.append(["boosting − elastic-net", f"{f3(e['diff'])} [{f3(e['lo'])}; {f3(e['hi'])}]", "0,001", f"+{round(rate*1e5*(cap['boost']-cap['enet'])):,} odhalených zamítnutí v top 20 %".replace(",", " ")])
table(d, rows, [3.6, 4.4, 1.6, 7.4])
para(d, "Rozhodovací ztráta je log-loss. Praktický práh významnosti byl předem 0,005. Horní mez CI proti GAM (−0,008) leží pod prahem, takže zisk je statisticky i věcně významný. Cena zisku je nižší interpretovatelnost a slabší směrové chování (T08). GAM je transparentnější, ale na 100 000 žádostí odhalí přibližně o 440 zamítnutí méně a jeho LTV efekt míří ve špatném směru u 21,6 % případů, takže ani směrově není lepší.")
h(d, "4. Kontroly smysluplnosti a inference")
para(d, "Reziduální kontrola: u 19 segmentů je největší zkreslení u nových bank (−43 %, n = 2 653, nevýznamné po Holmovi), u chybějícího DTI (−33 %, n = 2 660; model předpovídá 67 % zamítnutí, pozorováno je 45 %) a u skupiny Black (+10 %, Holm p = 0,005; model zamítnutí podhodnocuje). Malé banky (<200 žádostí) jsou nadhodnocené o 11 %. U známých bank je zkreslení v průměru −1,7 %.", "")
para(d, "Směrová kontrola (T08): při DTI +10 b. (DTI ≥ 36) klesne předpověď u 5,8 % žádostí, při LTV +10 u 6,9 %, při příjmu −20 % u 31,6 %. Podle předem daného ostrého kritéria (jakýkoli pokles) je T08 červená. Většinou jde o drobné poklesy: pokles větší než 0,5 p. b. nastal u 1,5 % / 3,6 % / 5,7 % žádostí a průměrná změna při poklesu příjmu je +0,6 p. b. Tento rozbor jsme přidali až po výsledku a rating nemění. Doporučení do Develop: monotónní omezení pro DTI, LTV a příjem.")
para(d, "Inferenční otázka (rozdíl v zamítnutí Black vs. White): tři odhady na 2024 se shodují, FE logit 3,88 p. b., FE LPM 4,02 p. b., smíšený logit 4,01 p. b. (max. rozdíl 0,15 p. b., I1 zelená). Odhad z AIPW pro efekt FHA je nestabilní (propenzita AUC 0,98, 74 % pozorování v extrému). Při ořezu 5/95 je odhad −9,6 p. b. [−12,9; −6,2], v 2023 byl −4,6 p. b., takže se velikost nereplikuje. Placebo (permutace FHA v rámci banky) má t = −1,70 (I2 zelená, ale citlivost na ořez je velká). E-hodnota je 3,7 (I3, popisná).")
h(d, "5. Registr testů")
reg = [["ID", "Test", "Hodnota", "Stav"],
 ["T01", "skill vs. naivní (≥20 %)", "38,7 %", "zelená"], ["T02", "skill vs. logit DTI+LTV (≥10 %)", "31,8 %", "zelená"],
 ["T03", "champion vs. GAM / enet (Holm)", "−0,020 / −0,044", "zelená"], ["T04", "kalibrace: sklon / intercept", "1,06 / −0,04", "zelená"],
 ["T05", "zkreslení segmentů (19, Holm)", "max. |b| 43 % (nové banky), Black +10 %", "oranžová"], ["T06", "LL nové / známé banky (≤1,10)", "0,93", "zelená"],
 ["T07", "LL test − CV (0,3055) (≤0,02)", "−0,029", "zelená"], ["T08", "směr: podíl špatného směru (<5 %)", "5,8 / 6,9 / 31,6 %", "červená"],
 ["I1", "shoda odhadů (≤1 p. b.)", "0,15 p. b.", "zelená"], ["I2", "placebo |t| (<1,96)", "1,70", "zelená"], ["I3", "E-hodnota", "3,7 (popisná)", "–"]]
table(d, reg, [1.3, 7.2, 5.8, 2.2], color_col=3)
para(d, "Rozhodnutí: champion zůstává (žádný z rozhodujících testů není červený). Známé limity: směrové chování boostingu (T08), podhodnocení skupiny Black a chybějící DTI. Pokud do modelu přidáme monotónní omezení, jde to zpět do Develop a toto číslo z 2024 už není poctivé, protože sadu jsme viděli. Nový model by se musel testovat na nových datech (2025).", "Verdikt. ")
d.save("zpravy/Model_Assurance_Report_part1_backtesting_CZ.docx")

# ---------------- ASSURANCE II ----------------
d = new("Model Assurance – část II: Nejistota", "Klasifikátor zamítnutí žádosti: kalibrace, intervaly pro počty zamítnutí u bank a rozptyl modelu · testovací data 2024 z části I")
h(d, "1. Co je nejisté a jak to měříme")
para(d, "Model vrací pravděpodobnost zamítnutí, takže nejistotu ukazujeme třemi způsoby: (a) kalibrace, (b) interval pro očekávaný počet zamítnutí u banky, (c) rozptyl predikce při opakovaném trénování. Všechny intervaly jsou ověřeny na stejných datech 2024 jako v části I. Parametr rozšíření intervalů φ byl odhadnut z 2023 (out-of-fold), ne z testu.")
h(d, "2. Výsledky")
c = U["lender_interval_coverage"]; r = U["refit"]
rows = [["Co", "Nominálně", "Skutečné pokrytí 2024", "Pozn."],
 ["Kalibrace: decily predikce uvnitř 95 % CI", "95 %", "9 z 10 (90 %)", "ECE 0,006; decily 1–3 mírně nadhodnocené"],
 ["Interval pro počet zamítnutí u banky, naivní (Poisson-binomický)", "90 %", pc(c["boost"]["naive90"]), "270 bank; banky mají společné chyby, interval je příliš úzký"],
 ["totéž rozšířené φ = 61 (z 2023 OOF), boosting", "90 %", pc(c["boost"]["widened90"]), "80 % interval: " + pc(U["lender_interval_coverage80"]["boost"]["widened80"])],
 ["totéž, GAM", "90 %", pc(c["gam"]["widened90"]), "příliš široký (konzervativní)"],
 ["totéž, logit DTI+LTV", "90 %", pc(c["logit"]["widened90"]), "zkreslený, průměrné z = −1,2"]]
table(d, rows, [6.4, 1.9, 3.2, 5.5])
fig(d, V+"uncert_2024_obrazek.png", 17, "Obr. 1: kalibrace po decilech s CI, z-skóre bank vůči intervalům, rozptyl predikce z 20 refitů.")
para(d, f"Kalibrace je v pořádku: ECE {f3(U['ece'])}. Hlavní nález je, že naivní interval kryje jen 30 % bank místo 90 %. Chyba nejsou jen náhodné výsledky jednotlivých žádostí, ale i vliv banky, který model nezná. Rozptyl z banka-úrovně (var z = 41) je při φ = 61 odhadnutém z 2023 dobře pokrytý (93,7 %), proto při reportování počtů zamítnutí u banky používáme φ-rozšířený interval. Model nejistoty: 20 refitů championa na bootstrapu bank dalo medián SD predikce {f1(100*r['sd_median'])} p. b., 95. percentil {f1(100*r['sd_p95'])} p. b. a medián šířky 90 % intervalu {f1(100*r['width90_median'])} p. b. U žádostí s chybějícím DTI je SD až {f1(100*U['refit_sd_by_dti']['chybí'])} p. b. Interval 90 % z refitů překračuje hranici „top 20 % nejrizikovějších“ u {pc(r['share_interval_crosses_flag_threshold'])} žádostí. U těchto žádostí je zařazení do skupiny nejisté a nemělo by se automatizovat. Shoda kandidátů: boosting a GAM se liší v průměru o {f1(U['agreement']['boost_vs_gam']['mean_abs_diff_pp'])} p. b., překryv top 20 % je {pc(U['agreement']['boost_vs_gam']['flag_overlap'])}, takže skupina nejrizikovějších se mezi modely podstatně mění.")
para(d, "Pro užití: u jednotlivé žádosti uvádět pravděpodobnost s intervalem z refitů, u banky φ-rozšířený interval, a u žádostí s chybějícím DTI nebo blízko hranice top 20 % dávat ke kontrole člověku. Omezení: φ je odhadnuto z jednoho předchozího roku a refity zachycují jen náhodnost trénovacích dat, ne chybu specifikace modelu.", "Doporučení. ")
d.save("zpravy/Model_Assurance_Report_part2_uncertainty_CZ.docx")

# ---------------- ASSURANCE III ----------------
d = new("Model Assurance – část III: Stres a limity", "Rozsah trénovacích dat, případy mimo něj, scénář recese, rozbitá data a posun mezi 2023 a 2024")
h(d, "1. Rozsah modelu a případy mimo něj")
rg = {x["vstup"]: x for x in S["ranges"]}
para(d, f"Model je natrénován na žádostech z Floridy 2023 (nákup, jednotka domu, 68 okresů, 1 165 bank). Rozsah: DTI 15–65, LTV 1. percentil {f1(rg['ltv']['p1'])} až 99. percentil {f1(rg['ltv']['p99'])}, příjem 22–769 tis. USD, výše úvěru 55 tis.–1,4 mil. USD (1.–99. percentil). V testu 2024 leží mimo 1.–99. percentil 1,7–2,3 % žádostí, nové okresy tvoří 0,14 % a nové banky 0,92 % žádostí.")
rows = [["Případ mimo rozsah", "boosting", "GAM", "elastic-net", "logit", "Poznámka"],
 ["typická žádost (referenční)", f3(S["case_typical"]["boost"]), f3(S["case_typical"]["gam"]), f3(S["case_typical"]["enet"]), f3(S["case_typical"]["logit"]), ""],
 ["jumbo úvěr 3 mil., příjem 600 tis.", f3(S["case_jumbo"]["boost"]), f3(S["case_jumbo"]["gam"]), f3(S["case_jumbo"]["enet"]), f3(S["case_jumbo"]["logit"]), "mimo p99 výše úvěru; modely se liší 6×"],
 ["DTI 85 (maximum tréninku 65)", f3(S["case_dti85"]["boost"]), f3(S["case_dti85"]["gam"]), f3(S["case_dti85"]["enet"]), f3(S["case_dti85"]["logit"]), "boosting plošně extrapoluje, ostatní rostou"],
 ["nový okres", f3(S["case_new_county"]["boost"]), f3(S["case_new_county"]["gam"]), f3(S["case_new_county"]["enet"]), f3(S["case_new_county"]["logit"]), "kategorie bez dat → bez efektu"]]
table(d, rows, [4.4, 1.8, 1.6, 1.9, 1.6, 5.7])
h(d, "2. Stresová volba: scénář recese a reverzní stres")
sc = S["scenario"]
para(d, f"Scénář: příjem −10 %, DTI /0,9, hodnota nemovitosti −5 %, LTV /0,95 u všech žádostí 2024. Průměrná předpověď boostingu vzroste z {pc(sc['boost']['mean_base'])} na {pc(sc['boost']['mean_stress'])}, tedy více než dvojnásobně, GAM na {pc(sc['gam']['mean_stress'])}, elastic-net na {pc(sc['enet']['mean_stress'])}, logit na {pc(sc['logit']['mean_stress'])}. Podíl žádostí nad původním prahem top 20 % je u boostingu {pc(sc['boost']['flagged_stress'])}. Největší skok je u FHA ({pc(S['scenario_segments_boost']['base']['FHA'])} → {pc(S['scenario_segments_boost']['stress']['FHA'])}). Modely se v reakci výrazně liší (6–22 tis. dalších zamítnutí na 100 000 žádostí) a žádný nelze označit za správný, protože v datech není recese. Reverzní stres: pokles příjmu, při kterém boosting zdvojnásobí podíl nad prahem, je kolem 10 % (skok z 20 % na 43 % mezi 7,5 a 10 %), protože model reprodukuje pravidla DTI kolem prahů. Je to prudká hrana, ne plynulá reakce, a v recesi by ji model přehnal.")
fig(d, V+"stress_2024_obrazek.png", 17, "Obr. 1: profily DTI, výše úvěru a LTV pro čtyři modely (prázdná část = mimo trénovací rozsah).")
h(d, "3. Rozbitá data a posun světa")
b = S["broken"]
para(d, f"Validátor vstupů (rozsahy, kategorie, podíl chybějících) zachytí: výši úvěru v tisících (alarm), DTI chybí u všech (alarm). Nezachytí: příjem v tisících místo dolarů, protože hodnoty jsou stále v pozorovaném rozsahu (boosting předpověď {pc(b['příjem v tisících místo dolarů']['mean_boost'])} místo {pc(b['žádná chyba (2024)']['mean_boost'])}, GAM {pc(b['příjem v tisících místo dolarů']['mean_gam'])}). Příjem chybí u 30 % žádostí: bez alarmu, předpověď roste mírně na {pc(b['příjem chybí u 30 % žádostí']['mean_boost'])}. Posun 2023 → 2024 je malý (PSI všech vstupů < 0,02, podíl FHA 24,5 % → 27,7 %, míra zamítnutí 17,5 % → 16,7 %). Doménový klasifikátor ale rozliší roky s AUC {f3(S['domain_auc'])}. Samotné tract proměnné dávají 0,887, bez nich 0,58. Jde tedy o změnu vintage údajů o okrscích, ne o jiné žadatele, a výkon se neměnil (část I).")
h(d, "4. Známé limity a záložní postup")
rows = [["#", "Limit", "Důkaz", "Záložní postup"],
 ["1", "Extrapolace mimo rozsah (DTI > 65, jumbo, nové okresy)", "modely se liší 6× u jumbo, DTI 85: 0,38 vs. 0,81", "validátor odmítne vstup mimo 1.–99. percentil, rozhodne člověk"],
 ["2", "Skok a přehnaná reakce na zhoršení příjmu/DTI", "scénář recese: průměr 17 % → 40 %, skok při −10 % příjmu", "monotónní omezení v Develop; v recesi model přetrénovat a nepoužívat k automatickému zamítání"],
 ["3", "Chyby vstupů v jednotkách uvnitř rozsahu", "příjem v tisících: nezachyceno, 17 % → 26 %", "kontrola jednotek a distribuční kontrola (medián příjmu) před předpovědí"]]
table(d, rows, [0.7, 4.5, 5.6, 6.2])
d.save("zpravy/Model_Assurance_Report_part3_stress_CZ.docx")
