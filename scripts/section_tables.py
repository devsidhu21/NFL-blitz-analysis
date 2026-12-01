"""Tables for the paper draft: blitz vs no blitz and rush types by offensive look (2022-2025).

Offense class by wide receivers on the field (5 - RB/FB - TE): spread = 3+ WR, balanced = 2 WR, heavy = 0-1 WR.
Formation from FTN: empty backfield; otherwise QB under center vs shotgun/pistol.
Defensive package by DBs on the field: base <= 4, nickel = 5, dime+ >= 6.
Outputs CSVs in out/paper/.
"""
from config import DATA as _DATA, OUT as _OUT, BDB2020 as _BDB2020, LAST_GAME_DATE_2026  # noqa: E402
import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

OUT = f"{_OUT}/paper"
os.makedirs(OUT, exist_ok=True)
d = pd.read_parquet(f"{_DATA}/dropbacks_2016_2026.parquet")
d = d[(d.season <= 2025) & d.off_pers.notna() & d.def_dbs.notna() & d.qb_align.notna()].copy()
rb = d.off_pers.str[0].astype(int)
te = d.off_pers.str[1].astype(int)
wr = 5 - rb - te
d["off_cls"] = np.select([wr >= 3, wr == 2], ["Spread (3+ WR)", "Balanced (2 WR)"], "Heavy (0-1 WR)")
d["def_cls"] = np.select([d.def_dbs <= 4, d.def_dbs == 5], ["Base (4 or fewer DB)", "Nickel (5 DB)"], "Dime+ (6+ DB)")
d["form"] = np.where(d["empty"] == 1, "Empty backfield", np.where(d.qb_align == "Under center", "Under center", "Shotgun/pistol"))
d["rt"] = np.select([d.rushers <= 3, (d.rushers == 4) & (d.n_blitzers > 0), d.rushers == 4, d.rushers == 5],
                    ["Drop 8 (3 or fewer)", "Simulated pressure", "Standard 4-man", "5-man blitz"], "6+ man blitz")


def split(g):
    b, n = g[g.blitz == 1], g[g.blitz == 0]
    e = n.epa.mean() - b.epa.mean()
    se = np.sqrt(b.epa.var() / len(b) + n.epa.var() / len(n))
    out = {"dropbacks": len(g), "blitz_rate": g.blitz.mean(), "epa_blitz": b.epa.mean(), "epa_no_blitz": n.epa.mean(),
           "edge": e, "ci_low": e - 1.96 * se, "ci_high": e + 1.96 * se}
    for c, lab in [("success", "success"), ("conv", "first_down"), ("pressure", "pressure"), ("sack", "sack"),
                   ("explosive", "explosive"), ("interception", "int"), ("time_to_throw", "ttt")]:
        out[f"{lab}_blitz"] = b[c].astype(float).mean()
        out[f"{lab}_no_blitz"] = n[c].astype(float).mean()
    return pd.Series(out)


def rush(g):
    return pd.Series({"plays": len(g), "epa": g.epa.mean(), "success": g.success.mean(), "pressure": g.pressure.astype(float).mean(),
                      "sack": g.sack.mean(), "explosive": g.explosive.mean(), "ttt": g.time_to_throw.mean()})


tabs = {
    "overall_blitz_vs_no": d.groupby(lambda _: "All dropbacks").apply(split, include_groups=False),
    "by_formation": d.groupby("form").apply(split, include_groups=False),
    "by_offense_class": d.groupby("off_cls").apply(split, include_groups=False),
    "by_defense_package": d.groupby("def_cls").apply(split, include_groups=False),
    "offense_x_formation": d.groupby(["off_cls", "form"]).apply(split, include_groups=False),
    "rush_type_by_formation": d[d.season >= 2022].groupby(["form", "rt"]).apply(rush, include_groups=False),
    "rush_type_by_offense_class": d[d.season >= 2022].groupby(["off_cls", "rt"]).apply(rush, include_groups=False),
    "by_formation_by_era": d.assign(era=np.where(d.season <= 2021, "NGS 2016-2021", "FTN 2022-2025")).groupby(["era", "form"]).apply(split, include_groups=False),
    "offense_x_formation_by_era": d.assign(era=np.where(d.season <= 2021, "NGS 2016-2021", "FTN 2022-2025")).groupby(["era", "off_cls", "form"]).apply(split, include_groups=False),
}
for k, v in tabs.items():
    v.to_csv(f"{OUT}/{k}.csv")

# Joint model: does each look change the blitz edge once the others are held fixed?
d["dd"] = d.down.astype(str) + "_" + pd.cut(d.ydstogo, [0, 3, 6, 10, 99]).astype(str)
m = smf.ols('epa ~ blitz*C(form, Treatment("Shotgun/pistol")) + blitz*C(off_cls, Treatment("Spread (3+ WR)"))'
            ' + blitz*C(def_cls, Treatment("Nickel (5 DB)")) + C(dd) + C(season)', data=d).fit(
    cov_type="cluster", cov_kwds={"groups": d.game_id})
rows = []
for k in m.params.index:
    if k.startswith("blitz:"):
        lab = k.split("[T.")[1].rstrip("]")
        rows.append({"look": lab, "extra_blitz_edge": -m.params[k], "se": m.bse[k], "p_value": m.pvalues[k]})
rows.append({"look": "Baseline: shotgun/pistol, spread, nickel", "extra_blitz_edge": -m.params["blitz"], "se": m.bse["blitz"], "p_value": m.pvalues["blitz"]})
pd.DataFrame(rows).to_csv(f"{OUT}/joint_model.csv", index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
for k, v in tabs.items():
    print("==", k)
    print(v.round(3))
print(pd.DataFrame(rows).round(3))
