"""Put 2016-2026 on one blitz definition (FTN's 5+ rusher count) and check the who-rushes definition.

Translation: on 2022 plays charted by both Next Gen Stats and FTN, the share FTN calls a blitz is computed for each NGS rusher count.
Every 2016-2021 play gets that share as its probability of being an FTN-defined blitz. 2022-2026 use FTN directly.
Edges use the probability in place of the 0/1 call (regression calibration), with offense-season, defense-season and situation-cell
fixed effects (situation group x field position x score margin x quarter) and yards to go, standard errors clustered by game.
Assumptions: (1) NGS and FTN disagreed in 2016-2021 the way they did in 2022; (2) the NGS count is related to outcomes only through the
FTN-equivalent call. Who-rushes check (2022-2025): blitz = 5+ rushers OR 4 rushers including a linebacker or defensive back (FTN).
Outputs: out/definitions/*.csv
"""
from config import DATA as _DATA, OUT as _OUT, BDB2020 as _BDB2020, LAST_GAME_DATE_2026  # noqa: E402
import os
import numpy as np
import pandas as pd
import pyfixest as pf

OUT = f"{_OUT}/definitions"
os.makedirs(OUT, exist_ok=True)
d = pd.read_parquet(f"{_DATA}/dropbacks_2016_2026.parquet")

# ---------- 1. the translation table ----------
b = d[(d.season == 2022) & (d.ngs_rushers > 0)].copy()
b["ngs"] = b.ngs_rushers.clip(upper=7).astype(int)
mp = b.groupby("ngs").agg(plays=("blitz", "size"), p_ftn_blitz=("blitz", "mean"))
mp["p_early_downs"] = b[b.down <= 2].groupby("ngs").blitz.mean()
mp["p_late_downs"] = b[b.down >= 3].groupby("ngs").blitz.mean()
mp["p_weeks_1_9"] = b[b.week <= 9].groupby("ngs").blitz.mean()
mp["p_weeks_10_plus"] = b[b.week >= 10].groupby("ngs").blitz.mean()
mp = mp.reset_index().rename(columns={"ngs": "ngs_rushers"})
mp["ngs_rushers"] = mp.ngs_rushers.astype(str).replace({"7": "7+"})
mp.to_csv(f"{OUT}/translation_table.csv", index=False)
b["p"] = b.ngs.map(b.groupby("ngs").blitz.mean())
stab = pd.DataFrame([{"plays": lab, "ftn_blitz_rate": g.blitz.mean(), "translated_rate": g.p.mean()} for lab, g in
                     [("1st-2nd down", b[b.down <= 2]), ("3rd-4th down", b[b.down >= 3]), ("Weeks 1-9", b[b.week <= 9]), ("Weeks 10+", b[b.week >= 10]), ("All 2022 overlap", b)]])
stab.to_csv(f"{OUT}/translation_stability.csv", index=False)
pmap = b.groupby("ngs").blitz.mean().to_dict()

# ---------- 2. translated probability for every play ----------
d["p_ftn"] = np.where(d.season <= 2021, d.rushers.clip(upper=7).map(pmap), d.blitz.astype(float))
d["blitz_f"] = d.blitz.astype(float)


def sit(a, t):
    if a == 1:
        return "1st down"
    if a == 2:
        return "2nd & 1-6" if t <= 6 else "2nd & 7+"
    if a == 3:
        return "3rd & 1-4" if t <= 4 else ("3rd & 5-9" if t <= 9 else "3rd & 10+")
    return "4th down"


SITS = ["1st down", "2nd & 1-6", "2nd & 7+", "3rd & 1-4", "3rd & 5-9", "3rd & 10+", "4th down"]
d["sit"] = [sit(a, t) for a, t in zip(d.down, d.ydstogo)]
d["ds"] = d.defteam + d.season.astype(str)
d["os"] = d.posteam + d.season.astype(str)
d["off_game"] = d.posteam + "_" + d.game_id
d["cell"] = (d.sit + "|" + pd.cut(d.yardline_100, [0, 10, 20, 40, 60, 80, 100]).astype(str) + "|"
             + pd.cut(d.score_differential, [-100, -17, -9, -4, 3, 8, 16, 100]).astype(str) + "|" + d.qtr.astype(str))
FE = "ds + os + cell"


def edge(df, x, fe=FE):
    r = pf.feols(f"epa ~ {x} + ydstogo | {fe}", data=df, vcov={"CRV1": "game_id"}).tidy().loc[x]
    return -r.Estimate, r["Std. Error"], r["Pr(>|t|)"]


# ---------- 3. eras on one definition ----------
rows = []
for lab, df, x in [("2016-2021, Next Gen Stats count", d[d.season <= 2021], "blitz_f"),
                   ("2016-2021, translated to FTN's count", d[d.season <= 2021], "p_ftn"),
                   ("2022-2026, FTN's count", d[d.season >= 2022], "blitz_f"),
                   ("2016-2026, one definition (FTN's)", d, "p_ftn"),
                   ("2016-2026, as charted (mixed)", d, "blitz_f")]:
    e, se, p = edge(df, x)
    rows.append({"sample": lab, "dropbacks": len(df), "blitz_rate": df[x].mean(), "edge": e, "se": se, "ci_low": e - 1.96 * se, "ci_high": e + 1.96 * se, "p_value": p})
eras = pd.DataFrame(rows)
eras.to_csv(f"{OUT}/eras_one_definition.csv", index=False)
# did the edge change between eras? interaction model on one definition
d["p_x_ftn_era"] = d.p_ftn * (d.season >= 2022)
r = pf.feols(f"epa ~ p_ftn + p_x_ftn_era + ydstogo | {FE}", data=d, vcov={"CRV1": "game_id"}).tidy()
change = pd.DataFrame([{"edge_2016_2021": -r.loc["p_ftn", "Estimate"], "change_in_edge_2022_2026": -r.loc["p_x_ftn_era", "Estimate"],
                        "se_change": r.loc["p_x_ftn_era", "Std. Error"], "p_change": r.loc["p_x_ftn_era", "Pr(>|t|)"]}])
change.to_csv(f"{OUT}/era_change_test.csv", index=False)

# ---------- 4. season by season ----------
rows = []
for y, g in d.groupby("season"):
    e, se, p = edge(g, "p_ftn")
    rows.append({"season": int(y), "source": "NGS (translated)" if y <= 2021 else "FTN", "dropbacks": len(g), "blitz_rate_as_charted": g.blitz_f.mean(),
                 "blitz_rate_one_definition": g.p_ftn.mean(), "edge": e, "se": se, "ci_low": e - 1.96 * se, "ci_high": e + 1.96 * se})
seasons = pd.DataFrame(rows)
seasons.to_csv(f"{OUT}/season_trend_one_definition.csv", index=False)
cor = np.corrcoef(seasons.blitz_rate_one_definition, seasons.edge)[0, 1]

# ---------- 5. situations on one definition (2016-2026) ----------
for s in SITS:
    d[f"bp_{s}"] = (d.sit == s) * d.p_ftn
cols = [f"bp_{s}" for s in SITS]
rows = []
for lab, fe in [("Offense- and defense-season", FE), ("Same offense, same game", "off_game + cell")]:
    tt = pf.feols(f"epa ~ {' + '.join('Q(' + repr(c) + ')' for c in cols)} + ydstogo | {fe}", data=d, vcov={"CRV1": "game_id"}).tidy()
    for s in SITS:
        rr = tt.loc[f"Q('bp_{s}')"]
        rows.append({"controls": lab, "situation": s, "edge": -rr.Estimate, "se": rr["Std. Error"], "p_value": rr["Pr(>|t|)"]})
sit_tab = pd.DataFrame(rows)
sit_tab.to_csv(f"{OUT}/situations_one_definition.csv", index=False)

# ---------- 6. who-rushes definition (2022-2025, FTN) ----------
w = d[d.season.between(2022, 2025)].copy()
w = w[(w.rushers != 4) | w.n_blitzers.notna()]           # need FTN's blitzer count to classify four-man rushes
w["blitz_who"] = ((w.rushers >= 5) | ((w.rushers == 4) & (w.n_blitzers > 0))).astype(float)
rows = []
for lab, x in [("Count: 5+ rushers", "blitz_f"), ("Who rushes: 5+, or 4 including a linebacker or DB", "blitz_who")]:
    e, se, p = edge(w, x)
    row = {"definition": lab, "dropbacks": len(w), "blitz_rate": w[x].mean(), "edge_all": e, "se_all": se, "p_all": p}
    for s in ["1st down", "3rd & 5-9", "3rd & 10+"]:
        es, ses, ps = edge(w[w.sit == s], x)
        row.update({f"edge_{s}": es, f"se_{s}": ses, f"p_{s}": ps})
    rows.append(row)
who = pd.DataFrame(rows)
who.to_csv(f"{OUT}/who_rushes_check.csv", index=False)

# ---------- 7. rush types with controls (2022-2025, FTN): who rushes vs how many ----------
# EPA allowed by each rush type relative to a standard four-man rush, same sample and controls as the who-rushes check.
# The simulated-pressure-minus-five-man difference comes from the same model with the five-man blitz as the baseline.
w["rt_sim"] = ((w.rushers == 4) & (w.n_blitzers > 0)).astype(float)
w["rt_std4"] = ((w.rushers == 4) & (w.n_blitzers == 0)).astype(float)
w["rt_five"] = (w.rushers == 5).astype(float)
w["rt_six"] = (w.rushers >= 6).astype(float)
w["rt_d8"] = (w.rushers <= 3).astype(float)
rows = []
for spec, fe in [("a", FE), ("c", "off_game + cell")]:
    for base, terms in [("Standard 4-man", ["rt_sim", "rt_five", "rt_six", "rt_d8"]), ("5-man blitz", ["rt_sim", "rt_std4", "rt_six", "rt_d8"])]:
        t = pf.feols(f"epa ~ {' + '.join(terms)} + ydstogo | {fe}", data=w, vcov={"CRV1": "game_id"}).tidy()
        for term in terms:
            rows.append({"spec": spec, "baseline": base, "term": term, "plays": int(w[term].sum()), "epa_vs_baseline": t.loc[term, "Estimate"],
                         "se": t.loc[term, "Std. Error"], "p_value": t.loc[term, "Pr(>|t|)"]})
rtm = pd.DataFrame(rows)
rtm.to_csv(f"{OUT}/rush_type_model.csv", index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(mp.round(3).to_string(index=False)); print(stab.round(3).to_string(index=False))
print(eras.round(4).to_string(index=False)); print(change.round(4).to_string(index=False))
print(seasons.round(4).to_string(index=False)); print("corr(blitz rate, edge) across seasons:", round(cor, 2))
print(sit_tab.round(4).to_string(index=False)); print(who.round(4).T.to_string()); print(rtm.round(4).to_string(index=False))
