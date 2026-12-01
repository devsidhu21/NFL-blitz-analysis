"""Outcomes of runs by the handoff-snapshot blitz flag (Big Data Bowl 2020 runs, 2017-2019), joined to nflverse play-by-play.
Read as an UPPER BOUND on the value of blitzing against the run: the flag counts unblocked run defenders as blitzers and misses blitzers who were blocked."""
import os as _os, sys as _sys  # noqa: E402
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'scripts'))
from config import DATA as _DATA, OUT as _OUT, BDB2020 as _BDB2020, LAST_GAME_DATE_2026  # noqa: E402
import numpy as np, pandas as pd, pyfixest as pf
_os.makedirs(f"{_OUT}/bdb2020", exist_ok=True)
t = pd.read_csv(f"{_BDB2020}/train.csv", low_memory=False)
FIX = {"ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU"}
for c in ["PossessionTeam", "FieldPosition"]:
    t[c] = t[c].replace(FIX)
t["def_team"] = np.where(t.PossessionTeam == t.HomeTeamAbbr, t.VisitorTeamAbbr, t.HomeTeamAbbr)
t["is_off"] = np.where(t.Team == "home", t.HomeTeamAbbr == t.PossessionTeam, t.VisitorTeamAbbr == t.PossessionTeam)
left = t.PlayDirection == "left"
t["x"] = np.where(left, 120 - t.X, t.X)
t["los"] = np.where(t.FieldPosition == t.PossessionTeam, 10 + t.YardLine, 110 - t.YardLine)
t["vx"] = t.S * np.sin(np.deg2rad(np.where(left, (t.Dir + 180) % 360, t.Dir)))
t["depth"] = t.x - t.los
d = t[~t.is_off].copy()
n_dl = d.DefensePersonnel.str.extract(r"(\d+) DL")[0].astype(float)
d["offball"] = d.Position.isin(["ILB", "MLB", "LB", "CB", "SS", "FS", "S", "DB", "SAF"]) | ((d.Position == "OLB") & (n_dl >= 4))
RULES = {"1+ yd into backfield (main)": d.offball & (d.depth <= -1), "at or past the line": d.offball & (d.depth <= 0),
         "2+ yd into backfield": d.offball & (d.depth <= -2), "at/past line and moving in": d.offball & (d.depth <= 0) & (d.vx < -2)}
pl = d.groupby("PlayId").agg(GameId=("GameId", "first"), season=("Season", "first"), def_team=("def_team", "first"), off_team=("PossessionTeam", "first"),
                              box=("DefendersInTheBox", "first"), formation=("OffenseFormation", "first"), def_pers=("DefensePersonnel", "first")).reset_index()
for name, flag in RULES.items():
    pl[name] = d.assign(f=flag).groupby("PlayId").f.any().reindex(pl.PlayId).to_numpy()
pl["play_id"] = pl.PlayId - pl.GameId * 10000
pbp = []
for y in [2017, 2018, 2019]:
    p = pd.read_parquet(f"{_DATA}/play_by_play_{y}.parquet", columns=["old_game_id", "play_id", "down", "ydstogo", "yardline_100", "qtr",
                                                                              "score_differential", "epa", "success", "first_down", "yards_gained", "play_type"])
    pbp.append(p)
pbp = pd.concat(pbp)
pbp["GameId"] = pd.to_numeric(pbp.old_game_id)
r = pl.merge(pbp, on=["GameId", "play_id"], how="inner")
print(f"joined {len(r):,} of {len(pl):,} BDB run plays to play-by-play; play types: {r.play_type.value_counts().to_dict()}")
r = r[r.epa.notna() & r.down.notna()]
def sit(a, b):
    if a == 1: return "1st down"
    if a == 2: return "2nd & 1-6" if b <= 6 else "2nd & 7+"
    if a == 3: return "3rd & 1-4" if b <= 4 else ("3rd & 5-9" if b <= 9 else "3rd & 10+")
    return "4th down"
r["sit"] = [sit(a, b) for a, b in zip(r.down, r.ydstogo)]
r["ds"] = r.def_team + r.season.astype(str)
r["os"] = r.off_team + r.season.astype(str)
r["cell"] = (r.sit + "|" + pd.cut(r.yardline_100, [0, 10, 20, 40, 60, 80, 100]).astype(str) + "|"
             + pd.cut(r.score_differential, [-100, -17, -9, -4, 3, 8, 16, 100]).astype(str) + "|" + r.qtr.astype(str))
r["box"] = r.box.fillna(r.box.median())
SITS = ["1st down", "2nd & 1-6", "2nd & 7+", "3rd & 1-4", "3rd & 5-9", "3rd & 10+", "4th down"]

def split(g, f):
    b, n = g[g[f]], g[~g[f]]
    e = n.epa.mean() - b.epa.mean(); se = np.sqrt(b.epa.var() / len(b) + n.epa.var() / len(n))
    s = n.success.mean() - b.success.mean(); sse = np.sqrt(b.success.var() / len(b) + n.success.var() / len(n))
    return pd.Series({"runs": len(g), "blitz_rate": g[f].mean(), "success_blitz": b.success.mean(), "success_no_blitz": n.success.mean(),
                      "success_edge": s, "success_ci": f"{s - 1.96 * sse:+.3f} to {s + 1.96 * sse:+.3f}", "epa_blitz": b.epa.mean(), "epa_no_blitz": n.epa.mean(),
                      "epa_edge": e, "epa_ci": f"{e - 1.96 * se:+.3f} to {e + 1.96 * se:+.3f}", "yards_blitz": b.yards_gained.mean(), "yards_no_blitz": n.yards_gained.mean()})
MAIN = "1+ yd into backfield (main)"
by_sit = r.groupby("sit").apply(split, MAIN, include_groups=False).reindex(SITS)
overall = split(r, MAIN).to_frame("All runs").T
rules_tab = pd.DataFrame({k: split(r, k) for k in RULES}).T
regs = []
for name in RULES:
    for lab, df in [("All runs", r), ("1st down", r[r.sit == "1st down"]), ("2nd down", r[r.sit.isin(["2nd & 1-6", "2nd & 7+"])])]:
        for y in ["success", "epa"]:
            m = pf.feols(f"{y} ~ flag + box | ds + os + cell + formation", data=df.assign(flag=df[name].astype(float)), vcov={"CRV1": "GameId"}).tidy().loc["flag"]
            regs.append({"flag": name, "runs": lab, "outcome": y, "blitz_effect_for_defense": -m.Estimate, "se": m["Std. Error"], "p": m["Pr(>|t|)"]})
regs = pd.DataFrame(regs)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print("\nMain flag, by situation (edge = no-blitz minus blitz; positive favors the defense):")
print(pd.concat([by_sit, overall]).round(3).to_string())
print("\nAll runs, each version of the flag:")
print(rules_tab.round(3).to_string())
print("\nWith controls (box count, situation x field position x score x quarter, formation, offense- and defense-season; clustered by game):")
print(regs.round(4).to_string(index=False))
r.to_csv(f"{_OUT}/bdb2020/run_outcomes_joined.csv", index=False)
pd.concat([by_sit, overall]).to_csv(f"{_OUT}/bdb2020/runs_by_situation.csv")
rules_tab.to_csv(f"{_OUT}/bdb2020/runs_by_flag_version.csv")
regs.to_csv(f"{_OUT}/bdb2020/runs_regressions.csv", index=False)
