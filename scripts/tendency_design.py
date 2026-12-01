"""Blitz tendency design: runs (and all plays) vs the defense's blitz rate in the same situation, measured on its passes in OTHER games.
The blitz call is made before the snap, so a defense's situational blitz rate on passes estimates its blitz rate on runs too."""
from config import DATA as _DATA, OUT as _OUT, BDB2020 as _BDB2020, LAST_GAME_DATE_2026  # noqa: E402
import numpy as np, pandas as pd, pyfixest as pf
D = _DATA
d = pd.read_parquet(f"{D}/dropbacks_2016_2026.parquet")
d = d[d.season <= 2025]
def sit(a, b):
    if a == 1: return "1st down"
    if a == 2: return "2nd & 1-6" if b <= 6 else "2nd & 7+"
    if a == 3: return "3rd & 1-4" if b <= 4 else ("3rd & 5-9" if b <= 9 else "3rd & 10+")
    return "4th down"
runs = []
for y in range(2016, 2026):
    p = pd.read_parquet(f"{D}/play_by_play_{y}.parquet", columns=["game_id", "play_id", "season", "posteam", "defteam", "down", "ydstogo", "yardline_100",
                                                                   "score_differential", "qtr", "play_type", "qb_dropback", "qb_kneel", "epa", "success"])
    r = p[(p.play_type == "run") & (p.qb_dropback != 1) & (p.qb_kneel != 1) & p.down.notna() & p.epa.notna()].copy()
    if y <= 2021:
        part = pd.read_parquet(f"{D}/pbp_participation_{y}.parquet", columns=["nflverse_game_id", "play_id", "defenders_in_box"]).rename(columns={"nflverse_game_id": "game_id", "defenders_in_box": "box"})
    else:
        part = pd.read_parquet(f"{D}/ftn_charting_{y}.parquet", columns=["nflverse_game_id", "nflverse_play_id", "n_defense_box"]).rename(columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id", "n_defense_box": "box"})
    runs.append(r.merge(part.drop_duplicates(["game_id", "play_id"]), on=["game_id", "play_id"], how="left"))
r = pd.concat(runs, ignore_index=True)
for x in (d, r):
    x["sit"] = [sit(a, b) for a, b in zip(x.down, x.ydstogo)]
    x["ds"] = x.defteam + x.season.astype(str)
    x["os"] = x.posteam + x.season.astype(str)
    x["cell"] = (x.sit + "|" + pd.cut(x.yardline_100, [0, 10, 20, 40, 60, 80, 100]).astype(str) + "|"
                 + pd.cut(x.score_differential, [-100, -17, -9, -4, 3, 8, 16, 100]).astype(str) + "|" + x.qtr.astype(str))
# leave-one-game-out situational blitz rate of the defense, from its dropbacks
key = ["ds", "sit"]
tot = d.groupby(key).agg(B=("blitz", "sum"), N=("blitz", "size"))
gm = d.groupby(key + ["game_id"]).agg(b=("blitz", "sum"), n=("blitz", "size"))
def attach(x):
    x = x.join(tot, on=key).join(gm, on=key + ["game_id"])
    x[["b", "n"]] = x[["b", "n"]].fillna(0)
    x["rate"] = (x.B - x.b) / (x.N - x.n)
    return x[(x.N - x.n) >= 15]
d2, r2 = attach(d.copy()), attach(r.copy())
d2["box"] = d2["box"] if "box" in d2 else np.nan
print("runs with a rate:", len(r2), " passes:", len(d2))
print("spread of the situational blitz rate (SD):", round(r2.rate.std(), 3), "| within defense-season after situation means:",
      round((r2.rate - r2.groupby("ds").rate.transform("mean") - r2.groupby("sit").rate.transform("mean") + r2.rate.mean()).std(), 3))
out = []
def run(lab, df, yvar, fe, extra=""):
    m = pf.feols(f"{yvar} ~ rate{extra} | {fe}", data=df, vcov={"CRV1": "game_id"}).tidy().loc["rate"]
    out.append({"model": lab, "outcome": yvar, "plays": len(df), "coef_on_rate": m.Estimate, "se": m["Std. Error"], "p": m["Pr(>|t|)"]})
FE = "ds + os + cell"
# validation on passes: (1) the rate predicts the actual blitz call ~1:1; (2) reduced form on EPA
run("Passes: actual blitz on rate (first stage)", d2, "blitz", FE)
run("Passes: EPA on rate", d2, "epa", FE)
run("Passes: EPA on actual blitz (benchmark)", d2.assign(rate=d2.blitz), "epa", FE)
# runs
r2 = r2[r2.box.notna()]
run("Runs: EPA on rate", r2, "epa", FE, " + box")
run("Runs: success on rate", r2, "success", FE, " + box")
for s_ in ["1st down", "2nd & 1-6", "2nd & 7+"]:
    run(f"Runs, {s_}: EPA on rate", r2[r2.sit == s_], "epa", FE, " + box")
allp = pd.concat([d2.assign(is_run=0)[["epa", "success", "rate", "ds", "os", "cell", "game_id", "sit", "is_run"]],
                  r2.assign(is_run=1)[["epa", "success", "rate", "ds", "os", "cell", "game_id", "sit", "is_run"]]])
run("All plays: EPA on rate", allp, "epa", FE, " + is_run")
run("All plays, 1st down: EPA on rate", allp[allp.sit == "1st down"], "epa", FE, " + is_run")
res = pd.DataFrame(out)
res["implied_edge"] = -res.coef_on_rate
pd.set_option("display.width", 220)
print(res.round(4).to_string(index=False))
res.to_csv(f"{_OUT}/tendency_design.csv", index=False)
