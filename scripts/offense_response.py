"""The offense's side of the blitz game.

A. Is the run-play blitz flag measuring the defense's call? (2017-2019, Big Data Bowl 2020 handoff snapshot)
   If the flag picks up pre-snap blitz calls, a defense's run-flag rate should move with its pass-blitz rate (Next Gen Stats 5+ rushers)
   from game to game, because the defense calls the blitz before it knows run or pass.
B. The 2x2 game, 2017-2019: offense run or pass x defense blitz or no blitz, by situation, in the same games.
   Pooled model: epa ~ blitz + pass + blitz:pass + ydstogo | defense-season + offense-season + cell, clustered by game.
   Edge on runs = -b_blitz; edge on passes = -(b_blitz + b_int); all-plays edge at the offense's actual pass share q = -(b_blitz + q b_int).
   Offense's gain from passing at the defense's actual blitz rate p (pass-side rate) = b_pass + p b_int.
   The run flag overstates how well blitzes do against runs (it counts unblocked run defenders, misses blocked blitzers), so the run
   and all-plays edges are upper bounds; the break-even run edge shows how badly blitzes would have to do against runs to cancel the pass edge.
C. Pass designs against blitz and no blitz, 2022-2026 (FTN): standard dropback, play action, screen, RPO pass.
D. Anticipation, 2022-2026: do offenses change their calls against defenses that have blitzed more in earlier games this season,
   and do defenses blitz less against offenses that have screened more?
E. Man vs zone, 2023-2025: the defense's call split by coverage family. Before 2023 (Next Gen Stats) coverage is not charted on sacks
   or scrambles, which would hide much of what a blitz achieves, so only FTN's 2023-2025 charting is used.
Outputs: out/offense/*.csv
"""
from config import DATA as _DATA, OUT as _OUT, BDB2020 as _BDB2020, LAST_GAME_DATE_2026  # noqa: E402
import os
import numpy as np
import pandas as pd
import pyfixest as pf

DATA, OUTR = _DATA, _OUT
OUT = f"{OUTR}/offense"
os.makedirs(OUT, exist_ok=True)
SITS = ["1st down", "2nd & 1-6", "2nd & 7+", "3rd & 1-4", "3rd & 5-9", "3rd & 10+", "4th down"]
FLAG = "1+ yd into backfield (main)"


def sit(a, t):
    if a == 1:
        return "1st down"
    if a == 2:
        return "2nd & 1-6" if t <= 6 else "2nd & 7+"
    if a == 3:
        return "3rd & 1-4" if t <= 4 else ("3rd & 5-9" if t <= 9 else "3rd & 10+")
    return "4th down"


def add_cells(df):
    df["sit"] = [sit(a, t) for a, t in zip(df.down, df.ydstogo)]
    df["ds"] = df.defteam + df.season.astype(str)
    df["os"] = df.posteam + df.season.astype(str)
    df["cell"] = (df.sit + "|" + pd.cut(df.yardline_100, [0, 10, 20, 40, 60, 80, 100]).astype(str) + "|"
                  + pd.cut(df.score_differential, [-100, -17, -9, -4, 3, 8, 16, 100]).astype(str) + "|" + df.qtr.astype(str))
    return df


def fit(formula, df):
    return pf.feols(formula, data=df, vcov={"CRV1": "game_id"})


def lin(m, w):
    """Estimate, SE, p for a linear combination sum(w[name] * coef[name])."""
    b, V = m.coef(), m._vcov
    names = list(b.index)
    a = np.array([w.get(n, 0.0) for n in names])
    est, se = float(a @ b.to_numpy()), float(np.sqrt(a @ V @ a))
    from scipy import stats
    dfree = m._G[0] - 1 if hasattr(m, "_G") else None
    p = 2 * stats.t.sf(abs(est / se), dfree) if dfree else 2 * stats.norm.sf(abs(est / se))
    return est, se, p


# ---------------- data: 2017-2019 runs (flag) and dropbacks (NGS count) in the same games ----------------
runs = pd.read_csv(f"{_OUT}/bdb2020/run_outcomes_joined.csv")
runs = runs.rename(columns={"def_team": "defteam", "off_team": "posteam"})
runs[["defteam", "posteam"]] = runs[["defteam", "posteam"]].replace({"OAK": "LV"})   # nflverse uses LV for the Raiders in every season
runs["blitz"] = runs[FLAG].astype(bool)
ids = pd.concat([pd.read_parquet(f"{DATA}/play_by_play_{y}.parquet", columns=["game_id", "old_game_id"]).drop_duplicates() for y in (2017, 2018, 2019)])
ids["old_game_id"] = ids.old_game_id.astype("int64")
runs = runs.merge(ids, left_on="GameId", right_on="old_game_id", how="left")
assert runs.game_id.notna().all()
d = pd.read_parquet(f"{DATA}/dropbacks_2016_2026.parquet")
p17 = d[d.season.between(2017, 2019) & d.game_id.isin(runs.game_id.unique()) & (d.season_type == "REG")].copy()
cols = ["game_id", "season", "posteam", "defteam", "down", "ydstogo", "yardline_100", "score_differential", "qtr", "epa", "success", "blitz"]
g = pd.concat([runs[cols].assign(is_pass=0), p17[cols].assign(is_pass=1)], ignore_index=True)
g = g[g.down.between(1, 4) & g.epa.notna()].copy()
g["blitz"] = g.blitz.astype(float)
g = add_cells(g)
g["bxp"] = g.blitz * g.is_pass

# ---------------- A. does the run flag move with the defense's pass-blitz calls? ----------------
sit_rates = []
for s in SITS + ["All"]:
    x = g if s == "All" else g[g.sit == s]
    sit_rates.append({"situation": s, "runs": int((x.is_pass == 0).sum()), "dropbacks": int((x.is_pass == 1).sum()),
                      "run_flag_rate": x[x.is_pass == 0].blitz.mean(), "pass_blitz_rate": x[x.is_pass == 1].blitz.mean()})
sit_rates = pd.DataFrame(sit_rates)
sit_rates.to_csv(f"{OUT}/run_flag_vs_pass_blitz_by_situation.csv", index=False)
gd = (g.groupby(["game_id", "defteam", "ds", "is_pass"]).blitz.agg(["mean", "size"]).unstack("is_pass"))
gd.columns = ["run_rate", "pass_rate", "n_runs", "n_pass"]
gd = gd.dropna().reset_index()
gd = gd[(gd.n_runs >= 10) & (gd.n_pass >= 10)]
mg = pf.feols("run_rate ~ pass_rate | ds", data=gd, weights="n_runs", vcov={"CRV1": "ds"})
tg = mg.tidy().loc["pass_rate"]
ts = g.groupby(["ds", "is_pass"]).blitz.mean().unstack()
validity = pd.DataFrame([
    {"test": "Team-seasons: correlation of run-flag rate with pass-blitz rate", "n": len(ts), "estimate": ts[0].corr(ts[1]), "se": np.nan, "p_value": np.nan},
    {"test": "Games within a defense-season: change in run-flag rate per 1.0 change in pass-blitz rate", "n": len(gd),
     "estimate": tg.Estimate, "se": tg["Std. Error"], "p_value": tg["Pr(>|t|)"]},
])
validity.to_csv(f"{OUT}/run_flag_validity.csv", index=False)
# how much of the flag is the play's result? flag rate by how the run turned out
ro = runs.copy()
ro["result"] = pd.cut(ro.yards_gained, [-100, 0, 3, 100], labels=["0 or fewer yards", "1-3 yards", "4+ yards"])
flag_by_result = ro.groupby("result", observed=True).agg(runs=("blitz", "size"), flag_rate=("blitz", "mean")).reset_index()
flag_by_result.to_csv(f"{OUT}/run_flag_by_result.csv", index=False)

# ---------------- B. the 2x2 game by situation ----------------
FE = "ds + os + cell"
rows = []
for s in ["All"] + SITS:
    x = g if s == "All" else g[g.sit == s]
    q = x.is_pass.mean()
    pr = x[x.is_pass == 1].blitz.mean()
    raw = x.groupby(["is_pass", "blitz"]).epa.agg(["mean", "size"])
    m = fit(f"epa ~ blitz + is_pass + bxp + ydstogo | {FE}", x)
    e_run = lin(m, {"blitz": -1})
    e_pass = lin(m, {"blitz": -1, "bxp": -1})
    e_all = lin(m, {"blitz": -1, "bxp": -q})
    adv = lin(m, {"is_pass": 1, "bxp": pr})
    rows.append({"situation": s, "plays": len(x), "pass_share": q, "pass_blitz_rate": pr,
                 "n_run_blitz": int(raw.loc[(0, 1.0), "size"]), "n_run_no": int(raw.loc[(0, 0.0), "size"]),
                 "n_pass_blitz": int(raw.loc[(1, 1.0), "size"]), "n_pass_no": int(raw.loc[(1, 0.0), "size"]),
                 "epa_run_blitz": raw.loc[(0, 1.0), "mean"], "epa_run_no": raw.loc[(0, 0.0), "mean"],
                 "epa_pass_blitz": raw.loc[(1, 1.0), "mean"], "epa_pass_no": raw.loc[(1, 0.0), "mean"],
                 "edge_run": e_run[0], "se_run": e_run[1], "p_run": e_run[2],
                 "edge_pass": e_pass[0], "se_pass": e_pass[1], "p_pass": e_pass[2],
                 "edge_all": e_all[0], "se_all": e_all[1], "p_all": e_all[2],
                 "break_even_run_edge": -q * e_pass[0] / (1 - q),
                 "pass_advantage": adv[0], "se_pass_adv": adv[1], "p_pass_adv": adv[2]})
game = pd.DataFrame(rows)
game.to_csv(f"{OUT}/game_matrix_2017_2019.csv", index=False)

# ---------------- C. pass designs vs blitz / no blitz, 2022-2026 ----------------
c = d[(d.season >= 2022) & d.is_screen_pass.notna()].copy()
c = add_cells(c)
c["design"] = np.select([c.is_screen_pass.astype(bool), c.is_rpo.astype(bool), c.is_play_action.astype(bool)],
                        ["Screen", "RPO pass", "Play action"], "Standard dropback")
DES = ["Standard dropback", "Play action", "Screen", "RPO pass"]
SHORT = {"Standard dropback": "std", "Play action": "pa", "Screen": "scr", "RPO pass": "rpo"}
c["blitz"] = c.blitz.astype(float)
for k, v in SHORT.items():
    c[f"des_{v}"] = (c.design == k).astype(float)
    c[f"b_{v}"] = c.blitz * c[f"des_{v}"]
mc = fit("epa ~ b_std + b_pa + b_scr + b_rpo + des_pa + des_scr + des_rpo + ydstogo | " + FE, c)
tc = mc.tidy()
drows = []
for k in DES:
    x = c[c.design == k]
    r = tc.loc[f"b_{SHORT[k]}"]
    drows.append({"design": k, "dropbacks": len(x), "share": len(x) / len(c), "blitz_rate": x.blitz.mean(),
                  "epa_blitz": x[x.blitz == 1].epa.mean(), "epa_no_blitz": x[x.blitz == 0].epa.mean(),
                  "pressure_blitz": x[x.blitz == 1].pressure.mean(), "pressure_no_blitz": x[x.blitz == 0].pressure.mean(),
                  "edge": -r.Estimate, "se": r["Std. Error"], "ci_low": -r.Estimate - 1.96 * r["Std. Error"],
                  "ci_high": -r.Estimate + 1.96 * r["Std. Error"], "p_value": r["Pr(>|t|)"]})
designs = pd.DataFrame(drows)
designs.to_csv(f"{OUT}/pass_designs_2022_2026.csv", index=False)

# ---------------- D. anticipation, 2022-2026 ----------------
pbp = []
for y in range(2022, 2027):
    p = pd.read_parquet(f"{DATA}/play_by_play_{y}.parquet", columns=["game_id", "play_id", "season", "week", "posteam", "defteam", "down", "ydstogo",
                                                                     "yardline_100", "score_differential", "qtr", "play_type", "qb_dropback", "game_date"])
    if y == 2026:
        p = p[p.game_date <= LAST_GAME_DATE_2026] if LAST_GAME_DATE_2026 else p
    pbp.append(p)
pbp = pd.concat(pbp)
pbp = pbp[pbp.play_type.isin(["run", "pass"]) & pbp.down.between(1, 4) & pbp.posteam.notna()].copy()
ftn = pd.concat([pd.read_parquet(f"{DATA}/ftn_charting_{y}.parquet", columns=["nflverse_game_id", "nflverse_play_id", "is_rpo"]) for y in range(2022, 2027)])
ftn = ftn.rename(columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"}).drop_duplicates(["game_id", "play_id"])
pbp = pbp.merge(ftn, on=["game_id", "play_id"], how="inner")
pbp = add_cells(pbp)
pbp["is_pass"] = pbp.qb_dropback.astype(float)
pbp["is_rpo"] = pbp.is_rpo.astype(float)
# season-to-date tendencies from earlier games only (games ordered by week)
dd = c.copy()
dd["screen"] = (dd.design == "Screen").astype(float)
dd["pa"] = (dd.design == "Play action").astype(float)
gw = dd.groupby(["season", "week", "game_id", "defteam"]).agg(b=("blitz", "sum"), n=("blitz", "size")).reset_index()
gw = gw.sort_values(["defteam", "season", "week"])
gw["b_prior"] = gw.groupby(["defteam", "season"]).b.cumsum() - gw.b
gw["n_prior"] = gw.groupby(["defteam", "season"]).n.cumsum() - gw.n
gw["games_prior"] = gw.groupby(["defteam", "season"]).cumcount()
gw["opp_blitz_prior"] = gw.b_prior / gw.n_prior
go = dd.groupby(["season", "week", "game_id", "posteam"]).agg(s=("screen", "sum"), a=("pa", "sum"), n=("screen", "size")).reset_index()
go = go.sort_values(["posteam", "season", "week"])
for col in ["s", "a", "n"]:
    go[f"{col}_prior"] = go.groupby(["posteam", "season"])[col].cumsum() - go[col]
go["games_prior"] = go.groupby(["posteam", "season"]).cumcount()
go["off_screen_prior"] = go.s_prior / go.n_prior
go["off_pa_prior"] = go.a_prior / go.n_prior
pa = pbp.merge(gw[["game_id", "defteam", "opp_blitz_prior", "games_prior"]], on=["game_id", "defteam"], how="inner")
pa = pa[pa.games_prior >= 2]
dda = dd.merge(gw[["game_id", "defteam", "opp_blitz_prior", "games_prior"]], on=["game_id", "defteam"], how="inner")
dda = dda[dda.games_prior >= 2]
ddo = dd.merge(go[["game_id", "posteam", "off_screen_prior", "off_pa_prior", "games_prior"]], on=["game_id", "posteam"], how="inner")
ddo = ddo[ddo.games_prior >= 2]
arows = []
for lab, df, y, x, fe in [("Offense passes (all plays)", pa, "is_pass", "opp_blitz_prior", "os + cell"),
                          ("Offense calls an RPO (all plays)", pa, "is_rpo", "opp_blitz_prior", "os + cell"),
                          ("Offense calls a screen (dropbacks)", dda, "screen", "opp_blitz_prior", "os + cell"),
                          ("Offense calls play action (dropbacks)", dda, "pa", "opp_blitz_prior", "os + cell"),
                          ("Defense blitzes, by offense's screen rate (dropbacks)", ddo, "blitz", "off_screen_prior", "ds + cell"),
                          ("Defense blitzes, by offense's play-action rate (dropbacks)", ddo, "blitz", "off_pa_prior", "ds + cell")]:
    r = fit(f"{y} ~ {x} | {fe}", df).tidy().loc[x]
    arows.append({"test": lab, "plays": len(df), "mean_outcome": df[y].mean(), "tendency_sd": df[x].std(),
                  "effect_per_10_points": r.Estimate * 0.10, "se_per_10_points": r["Std. Error"] * 0.10, "p_value": r["Pr(>|t|)"]})
antic = pd.DataFrame(arows)
antic.to_csv(f"{OUT}/anticipation_2022_2026.csv", index=False)

# ---------------- E. man vs zone, 2018-2025 ----------------
e = d[d.season.between(2023, 2025) & d.man_zone.isin(["Man", "Zone"])].copy()
e = add_cells(e)
e["blitz"] = e.blitz.astype(float)
e["man"] = (e.man_zone == "Man").astype(float)
e["call"] = np.where(e.blitz == 1, "Blitz, ", "No blitz, ") + e.man_zone.str.lower()
CALLS = ["No blitz, zone", "No blitz, man", "Blitz, zone", "Blitz, man"]
CS = {"No blitz, man": "c_nbm", "Blitz, zone": "c_bz", "Blitz, man": "c_bm"}
for k, v in CS.items():
    e[v] = (e.call == k).astype(float)
me = fit("epa ~ c_nbm + c_bz + c_bm + ydstogo | " + FE, e)
te = me.tidy()
erows = []
for k in CALLS:
    x = e[e.call == k]
    if k == CALLS[0]:
        est, se, p = 0.0, np.nan, np.nan
    else:
        r = te.loc[CS[k]]
        est, se, p = r.Estimate, r["Std. Error"], r["Pr(>|t|)"]
    erows.append({"call": k, "dropbacks": len(x), "share": len(x) / len(e), "epa": x.epa.mean(), "pressure": x.pressure.mean(),
                  "sack": x.sack.mean(), "explosive": x.explosive.mean(),
                  "epa_vs_no_blitz_zone": est, "se": se, "p_value": p})
mz = pd.DataFrame(erows)
mz.to_csv(f"{OUT}/man_zone_calls_2023_2025.csv", index=False)
e["b_man"] = e.blitz * e.man
e["b_zone"] = e.blitz * (1 - e.man)
mz2 = fit(f"epa ~ b_man + b_zone + man + ydstogo | {FE}", e).tidy()
blitz_by_cov = pd.DataFrame([{"coverage": lab, "blitz_rate": e[e.man == mv].blitz.mean(), "edge": -mz2.loc[k].Estimate,
                              "se": mz2.loc[k]["Std. Error"], "p_value": mz2.loc[k]["Pr(>|t|)"]}
                             for lab, k, mv in [("Man", "b_man", 1), ("Zone", "b_zone", 0)]])
blitz_by_cov.to_csv(f"{OUT}/blitz_edge_by_coverage_2023_2025.csv", index=False)
x22 = c[c.season.between(2023, 2025) & c.man_zone.isin(["Man", "Zone"])].copy()
x22["call"] = np.where(x22.blitz == 1, "Blitz, ", "No blitz, ") + x22.man_zone.str.lower()
cross = x22.groupby(["design", "call"]).epa.agg(["mean", "size"]).unstack("call")
cross.columns = [f"{a}|{b}" for a, b in cross.columns]
cross = cross.reindex(DES).reset_index()
cross.to_csv(f"{OUT}/design_by_call_2023_2025.csv", index=False)
print(sit_rates.round(3).to_string(index=False)); print(validity.round(4).to_string(index=False)); print(flag_by_result.round(3).to_string(index=False))
print(game.round(3).to_string(index=False)); print(designs.round(3).to_string(index=False)); print(antic.round(4).to_string(index=False))
print(mz.round(3).to_string(index=False)); print(blitz_by_cov.round(3).to_string(index=False)); print(cross.round(3).to_string(index=False))
