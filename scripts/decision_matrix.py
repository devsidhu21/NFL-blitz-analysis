"""Blitz decision matrix: down-and-distance situation by quarterback archetype, for every formation and score filter.

Sample: 2022-2026, where FTN charted every play (the paper's lead sample; see lead_sample.py for why 2016-2021 is left out).

For each filter (formation x score state, "All" included) one model is fit on the dropbacks in that filter:
    EPA ~ sum over (situation, archetype) cells of [cell indicator x blitz] + yards to go
          | offense-season + defense-season + situation cell (down-distance group x field position x score margin x quarter)
with standard errors clustered by game. Edge = minus the cell's coefficient (positive favors blitzing).

Thin cells are stabilized by empirical-Bayes shrinkage, shrunk = w * cell + (1 - w) * target, w = tau^2 / (tau^2 + se^2):
  - main matrix (all formations, all scores): the target is the situation's own edge (the same model with one blitz term per
    situation), and tau^2, the variance of true cell edges around their situation, is the DerSimonian-Laird method-of-moments
    estimate over the 35 cells;
  - filtered matrices: the target is the main matrix's shrunk value for the same cell, and tau^2, the variance of true
    filter-specific departures from it, is one DerSimonian-Laird estimate pooled over every filtered cell (filters move a cell
    only as far as their own data support).

Lean (on the shrunk edge): "Blitz" if above +0.02 EPA per dropback, "Don't blitz" if below -0.02, otherwise "Mix".
Drive check: a "Blitz" lean becomes "Mix" in a situation where drives with a blitz ended in touchdowns more often at the 5% level
(team_value.py, out/team/drive_points.csv), because the two measures of the same call then disagree. On 2022-2026 that is first down.
Firm vs less certain: a lean is firm only if the cell's own p-value passes a 10% Benjamini-Hochberg false discovery rate across
the matrix's cells; cells with fewer than 150 blitzes are marked "Too few plays".
Outputs: out/decision/matrix_long.csv and matrix.json (for the web page).
"""
from config import DATA as _DATA, OUT as _OUT  # noqa: E402
import json
import os
import numpy as np
import pandas as pd
import pyfixest as pf

OUT = f"{_OUT}/decision"
os.makedirs(OUT, exist_ok=True)
d = pd.read_parquet(f"{_DATA}/dropbacks_2016_2026.parquet")
d = d[d.season >= 2022].copy()
pid = pd.concat([pd.read_parquet(f"{_DATA}/play_by_play_{y}.parquet", columns=["game_id", "play_id", "passer_id"]) for y in range(2022, 2027)])
d = d.merge(pid, on=["game_id", "play_id"], how="left")
prof = pd.read_csv(f"{_OUT}/qb/qb_season_profiles.csv")
d = d.merge(prof[["season", "qb_id", "archetype"]].rename(columns={"qb_id": "passer_id"}), on=["season", "passer_id"], how="left")
d["archetype"] = d.archetype.fillna("Backup / low volume")

d["p_ftn"] = d.blitz.astype(float)


def sit(a, t):
    if a == 1:
        return "1st down"
    if a == 2:
        return "2nd & 1-6" if t <= 6 else "2nd & 7+"
    if a == 3:
        return "3rd & 1-4" if t <= 4 else ("3rd & 5-9" if t <= 9 else "3rd & 10+")
    return "4th down"


SITS = ["1st down", "2nd & 1-6", "2nd & 7+", "3rd & 1-4", "3rd & 5-9", "3rd & 10+", "4th down"]
ARCH = ["Pocket passer, quick release", "Pocket passer, holds the ball", "Mobile, quick release", "Mobile, extends plays", "Backup / low volume"]
d["sit"] = [sit(a, t) for a, t in zip(d.down, d.ydstogo)]
d["ds"] = d.defteam + d.season.astype(str)
d["os"] = d.posteam + d.season.astype(str)
d["cell"] = (d.sit + "|" + pd.cut(d.yardline_100, [0, 10, 20, 40, 60, 80, 100]).astype(str) + "|"
             + pd.cut(d.score_differential, [-100, -17, -9, -4, 3, 8, 16, 100]).astype(str) + "|" + d.qtr.astype(str))
d["form_f"] = np.where(d.formation.astype(str).str.startswith("Empty"), "Empty backfield",
                       np.where(d.formation == "Under center", "Under center", np.where(d.formation.isin(["Shotgun", "Pistol"]), "Shotgun or pistol", None)))
d["score_f"] = np.where(d.score_differential <= -9, "Offense trails by 9+", np.where(d.score_differential >= 9, "Offense leads by 9+", "Within 8 points"))
FORMS = ["All", "Under center", "Shotgun or pistol", "Empty backfield"]
SCORES = ["All", "Offense trails by 9+", "Within 8 points", "Offense leads by 9+"]
THRESH, MIN_BLITZ, FDR = 0.02, 150, 0.10


def fit(g, terms):
    m = pf.feols(f"epa ~ {' + '.join(terms)} + ydstogo | ds + os + cell", data=g, vcov={"CRV1": "game_id"}).tidy()
    return m


def bh(p):
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p, kind="mergesort")
    q = np.empty(m)
    q[o] = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1].clip(max=1)
    return q


rows = []
for fo in FORMS:
    for sc in SCORES:
        g = d[((d.form_f == fo) | (fo == "All")) & ((d.score_f == sc) | (sc == "All"))].copy()
        terms, stems = [], []
        for i, s_ in enumerate(SITS):
            g[f"s{i}"] = (g.sit == s_) * g.p_ftn
            for j, a_ in enumerate(ARCH):
                g[f"c{i}_{j}"] = ((g.sit == s_) & (g.archetype == a_)) * g.p_ftn
        cells = [(i, j) for i in range(len(SITS)) for j in range(len(ARCH))
                 if ((g.sit == SITS[i]) & (g.archetype == ARCH[j])).sum() > 0 and g.loc[(g.sit == SITS[i]) & (g.archetype == ARCH[j]), "p_ftn"].std() > 0]
        mc = fit(g, [f"c{i}_{j}" for i, j in cells])
        ms = fit(g, [f"s{i}" for i in range(len(SITS)) if (g.sit == SITS[i]).sum() > 0])
        part = []
        for i, j in cells:
            k = f"c{i}_{j}"
            if k not in mc.index:
                continue
            h = g[(g.sit == SITS[i]) & (g.archetype == ARCH[j])]
            bl, nb = h[h.blitz == 1], h[h.blitz == 0]
            srow = ms.loc[f"s{i}"]
            part.append({"formation": fo, "score": sc, "situation": SITS[i], "archetype": ARCH[j], "dropbacks": len(h),
                         "expected_blitzes": h.p_ftn.sum(), "blitz_rate": h.p_ftn.mean(),
                         "edge": -mc.loc[k, "Estimate"], "se": mc.loc[k, "Std. Error"], "p_value": mc.loc[k, "Pr(>|t|)"],
                         "situation_edge": -srow.Estimate, "situation_se": srow["Std. Error"],
                         "sack_blitz": bl.sack.mean(), "sack_no_blitz": nb.sack.mean(),
                         "explosive_blitz": bl.explosive.mean(), "explosive_no_blitz": nb.explosive.mean(),
                         "pressure_blitz": bl.pressure.mean(), "pressure_no_blitz": nb.pressure.mean(),
                         "conv_blitz": bl.conv.mean(), "conv_no_blitz": nb.conv.mean()})
        rows.append(pd.DataFrame(part))

M = pd.concat(rows, ignore_index=True)


def dl_tau2(dev, se):
    w = 1 / se ** 2
    Q = (w * (dev - (w * dev).sum() / w.sum()) ** 2).sum()
    return max(0.0, (Q - (len(dev) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))


main = (M.formation == "All") & (M.score == "All")
tau_main = dl_tau2(M[main].edge - M[main].situation_edge, M[main].se)
M.loc[main, "target"] = M.loc[main, "situation_edge"]
M.loc[main, "tau2"] = tau_main
base = M[main].set_index(["situation", "archetype"])
M["main_edge"] = [base.edge.get((a, b_), np.nan) for a, b_ in zip(M.situation, M.archetype)]
M.loc[main, "weight"] = tau_main / (tau_main + M.loc[main, "se"] ** 2)
M.loc[main, "shrunk_edge"] = M.weight * M.edge + (1 - M.weight) * M.target
base = M[main].set_index(["situation", "archetype"])
M.loc[~main, "target"] = [base.shrunk_edge.get((a, b_), np.nan) for a, b_ in zip(M[~main].situation, M[~main].archetype)]
# filtered cells: departures from the main matrix's raw cell edge, pooled over all filtered cells
fl = ~main & M.target.notna()
tau_f = dl_tau2(M[fl].edge - M[fl].main_edge, M[fl].se)
M.loc[~main, "tau2"] = tau_f
M.loc[~main, "weight"] = tau_f / (tau_f + M.loc[~main, "se"] ** 2)
M.loc[~main, "shrunk_edge"] = M.weight * M.edge + (1 - M.weight) * M.target
M["q_value"] = np.nan
for (fo, sc), g in M.groupby(["formation", "score"]):
    M.loc[g.index, "q_value"] = bh(g.p_value)
M["lean"] = np.where(M.shrunk_edge > THRESH, "Blitz", np.where(M.shrunk_edge < -THRESH, "Don't blitz", "Mix"))
drive = pd.read_csv(f"{_OUT}/team/drive_points.csv").query("outcome == 'td'").set_index("situation")
CONFLICT = [s_ for s_ in SITS if drive.effect[s_] > 0 and drive.p[s_] < 0.05]
M["drive_conflict"] = M.situation.isin(CONFLICT)
M.loc[M.drive_conflict & (M.lean == "Blitz"), "lean"] = "Mix"
print("drives end worse for the defense after a blitz:", CONFLICT)
M["certainty"] = np.where(M.expected_blitzes < MIN_BLITZ, "Too few plays", np.where(M.q_value < FDR, "Firm", "Less certain"))
print("tau main", round(np.sqrt(tau_main), 4), "tau filters", round(np.sqrt(tau_f), 4))
for (fo, sc), g in M.groupby(["formation", "score"], sort=False):
    print(fo, "|", sc, g.lean.value_counts().to_dict(), g.certainty.value_counts().to_dict())
M.to_csv(f"{OUT}/matrix_long.csv", index=False)
keep = ["situation", "archetype", "dropbacks", "expected_blitzes", "blitz_rate", "edge", "se", "p_value", "q_value", "situation_edge", "target", "weight", "shrunk_edge",
        "lean", "certainty", "sack_blitz", "sack_no_blitz", "explosive_blitz", "explosive_no_blitz", "pressure_blitz", "pressure_no_blitz", "conv_blitz", "conv_no_blitz"]
js = {"situations": SITS, "archetypes": ARCH, "formations": FORMS, "scores": SCORES, "threshold": THRESH, "min_blitzes": MIN_BLITZ, "fdr": FDR,
      "matrices": {f"{fo}||{sc}": json.loads(M[(M.formation == fo) & (M.score == sc)][keep].round(5).to_json(orient="records")) for fo in FORMS for sc in SCORES}}
json.dump(js, open(f"{OUT}/matrix.json", "w"))

# compact copy for the interactive call sheet (web/call_sheet/index.html loads data.json from its own folder)
F = ["dropbacks", "expected_blitzes", "blitz_rate", "edge", "se", "p_value", "q_value", "target", "weight", "shrunk_edge", "sack_blitz", "sack_no_blitz",
     "explosive_blitz", "explosive_no_blitz", "pressure_blitz", "pressure_no_blitz", "conv_blitz", "conv_no_blitz"]
LC, CC = {"Blitz": "B", "Don't blitz": "N", "Mix": "M"}, {"Firm": "F", "Less certain": "L", "Too few plays": "T"}
web = {"sits": SITS, "archs": ARCH, "forms": FORMS, "scores": SCORES, "fields": ["s", "a"] + F + ["lean", "cert"], "drive_conflict": [SITS.index(s_) for s_ in CONFLICT], "m": {}}
for fo in FORMS:
    for sc in SCORES:
        web["m"][f"{fo}||{sc}"] = [[SITS.index(r.situation), ARCH.index(r.archetype)] + [None if pd.isna(getattr(r, f)) else round(float(getattr(r, f)), 4) for f in F]
                                   + [LC[r.lean], CC[r.certainty]] for r in M[(M.formation == fo) & (M.score == sc)].itertuples()]
WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "web", "call_sheet")
os.makedirs(WEB, exist_ok=True)
json.dump(web, open(os.path.join(WEB, "data.json"), "w"), separators=(",", ":"))
