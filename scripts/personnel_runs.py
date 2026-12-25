"""Does blitzing pay less against heavy personnel than against spread once run plays are counted? (paper Section 5.6)

Personnel class = wide receivers actually listed on the field: spread 3+, balanced 2, heavy 0-1. (Section 3 infers the class as
5 - backs - tight ends, which puts plays with a sixth offensive lineman one class too light; class_check.csv counts them.)

A. Passes, 2022-2025, FTN's own calls: blitz edge by class, by class and down, and on pressure, sacks and first downs.
   (2026 personnel is not published yet, so 2026 is not used.)
B. Runs, 2017-2019: Rule 1's handoff flag (Section 1.6) by class. An upper bound, because the flag partly records the result.
C. Both: all-plays edge = q * pass edge + (1 - q) * run edge, with q the 2022-2025 pass share of the class (kneels, spikes and sneaks out).
   Passes and runs come from different seasons, so the two estimates are independent. Break-even run edge = -q * pass edge / (1 - q).
D. Inside the 10-yard line, by era, with a fixed effect for the exact yard line. 2016-2021 calls are translated to FTN's definition.
Models: offense-season, defense-season, situation cell and class-by-down-group fixed effects, yards to go; clustered by game.
Needs out/bdb2020/run_outcomes_joined.csv. Outputs: out/personnel/*.csv
"""
from config import DATA, OUT as _OUT  # noqa: E402
import os
import numpy as np
import pandas as pd
import pyfixest as pf
from scipy import stats

OUT = f"{_OUT}/personnel"
os.makedirs(OUT, exist_ok=True)
CLASSES = ["Spread (3+ WR)", "Balanced (2 WR)", "Heavy (0-1 WR)"]
DOWNS = ["1st down", "2nd down", "3rd and 4th down"]
FLAG = "1+ yd into backfield (main)"
FE = "ds + os + cell + class_down"


def receivers(y):
    """Wide receivers on the field for every play of a season."""
    p = pd.read_parquet(f"{DATA}/pbp_participation_{y}.parquet").rename(columns={"nflverse_game_id": "game_id"})
    p = p.drop_duplicates(["game_id", "play_id"])
    if "offense_positions" in p.columns:
        pos = p.offense_positions.fillna("").str.split(";")
        wr = pos.map(lambda s: s.count("WR"))
        skill = pos.map(lambda s: sum(s.count(k) for k in ("WR", "RB", "FB", "TE")))
    else:
        n = {k: pd.to_numeric(p.offense_personnel.str.extract(rf"(\d+) {k}")[0]).fillna(0) for k in ("WR", "RB", "TE")}
        wr, skill = n["WR"], n["WR"] + n["RB"] + n["TE"]
    p["wr"] = wr.where(skill > 0).astype(float)
    return p[["game_id", "play_id", "wr"]]


def add_groups(df):
    down, togo = df.down, df.ydstogo
    df["cls"] = np.select([df.wr >= 3, df.wr == 2, df.wr <= 1], CLASSES, None)
    df["down_grp"] = np.select([down == 1, down == 2], DOWNS[:2], DOWNS[2])
    sit = np.select([down == 1, (down == 2) & (togo <= 6), down == 2, (down == 3) & (togo <= 4), (down == 3) & (togo <= 9), down == 3],
                    ["1st down", "2nd & 1-6", "2nd & 7+", "3rd & 1-4", "3rd & 5-9", "3rd & 10+"], "4th down")
    df["ds"] = df.defteam + df.season.astype(str)
    df["os"] = df.posteam + df.season.astype(str)
    df["cell"] = (pd.Series(sit, index=df.index) + "|" + pd.cut(df.yardline_100, [0, 10, 20, 40, 60, 80, 100]).astype(str) + "|"
                  + pd.cut(df.score_differential, [-100, -17, -9, -4, 3, 8, 16, 100]).astype(str) + "|" + df.qtr.astype(str))
    df["class_down"] = df.cls + "|" + df.down_grp
    df["yard"] = df.yardline_100.astype(int).astype(str)
    return df[df.cls.notna()].copy()


def edges(df, call, y="epa", by="cls", levels=CLASSES, fe=FE, extra=""):
    """Blitz edge (no blitz minus blitz) for each level of `by`, and its difference from the first level."""
    df = df.copy()
    names = [f"b{i}" for i in range(len(levels))]
    for nm, lev in zip(names, levels):
        df[nm] = (df[by] == lev) * df[call].astype(float)
    df["y"] = df[y].astype(float)
    m = pf.feols(f"y ~ {' + '.join(names)} + ydstogo{extra} | {fe}", data=df, vcov={"CRV1": "game_id"})
    coef = m.coef()
    V = pd.DataFrame(m._vcov, index=coef.index, columns=coef.index)
    dof = df.game_id.nunique() - 1
    rows = []
    for nm, lev in zip(names, levels):
        g = df[df[by] == lev]
        e, se = -coef[nm], np.sqrt(V.loc[nm, nm])
        r = {by: lev, "plays": len(g), "blitzes": g[call].sum(), "blitz_rate": g[call].mean(), "edge": e, "se": se,
             "p": 2 * stats.t.sf(abs(e / se), dof), "vs_spread": np.nan, "vs_spread_se": np.nan, "vs_spread_p": np.nan}
        if nm != "b0":
            dif = e + coef["b0"]
            sd = np.sqrt(V.loc[nm, nm] + V.loc["b0", "b0"] - 2 * V.loc[nm, "b0"])
            r.update(vs_spread=dif, vs_spread_se=sd, vs_spread_p=2 * stats.t.sf(abs(dif / sd), dof))
        rows.append(r)
    return pd.DataFrame(rows)


def combine(passes, runs, share):
    """All-plays edge and break-even run edge from independent pass and run estimates."""
    t = passes[["cls", "plays", "blitz_rate", "edge", "se", "p"]].rename(columns={"plays": "dropbacks", "edge": "edge_pass", "se": "se_pass", "p": "p_pass"})
    t["pass_share"] = share.reindex(CLASSES).to_numpy()
    t["runs"], t["flag_rate"], t["edge_run"], t["se_run"], t["p_run"] = runs.plays, runs.blitz_rate, runs.edge, runs.se, runs.p
    q = t.pass_share
    t["edge_all"] = q * t.edge_pass + (1 - q) * t.edge_run
    t["se_all"] = np.hypot(q * t.se_pass, (1 - q) * t.se_run)
    t["p_all"] = 2 * stats.norm.sf(abs(t.edge_all / t.se_all))
    t["break_even_run"] = -q * t.edge_pass / (1 - q)
    return t


# ---------------- data ----------------
wr = pd.concat([receivers(y) for y in range(2016, 2026)], ignore_index=True)
raw = pd.read_parquet(f"{DATA}/dropbacks_2016_2026.parquet")
raw = raw[raw.season <= 2025].merge(wr, on=["game_id", "play_id"], how="left")
overlap = raw[(raw.season == 2022) & (raw.ngs_rushers > 0)]
share_blitz = overlap.groupby(overlap.ngs_rushers.clip(upper=7).astype(int)).blitz.mean()
raw["call"] = np.where(raw.season <= 2021, raw.rushers.clip(upper=7).map(share_blitz), raw.blitz)
d = add_groups(raw)
ftn = d[d.season >= 2022]

all_plays = []
for y in range(2022, 2026):
    p = pd.read_parquet(f"{DATA}/play_by_play_{y}.parquet", columns=["game_id", "play_id", "season", "posteam", "defteam", "down", "ydstogo", "yardline_100",
                                                                     "qtr", "score_differential", "play_type", "qb_dropback", "qb_kneel", "epa"])
    f = pd.read_parquet(f"{DATA}/ftn_charting_{y}.parquet", columns=["nflverse_game_id", "nflverse_play_id", "is_qb_sneak"])
    f = f.rename(columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"}).drop_duplicates(["game_id", "play_id"])
    all_plays.append(p.merge(f, on=["game_id", "play_id"], how="left"))
all_plays = pd.concat(all_plays, ignore_index=True)
is_run = ((all_plays.play_type == "run") & (all_plays.qb_dropback != 1) & (all_plays.qb_kneel != 1) & all_plays.down.notna() & all_plays.epa.notna()
          & ~all_plays.is_qb_sneak.fillna(False).astype(bool))
runs_now = add_groups(all_plays[is_run].merge(wr, on=["game_id", "play_id"], how="left"))


def pass_share(passes, runs):
    n_pass, n_run = passes.groupby("cls").size(), runs.groupby("cls").size()
    return n_pass / (n_pass + n_run)


flagged = pd.read_csv(f"{_OUT}/bdb2020/run_outcomes_joined.csv", usecols=["GameId", "play_id", "box", FLAG])
ids = pd.concat([pd.read_parquet(f"{DATA}/play_by_play_{y}.parquet", columns=["game_id", "old_game_id", "play_id", "season", "posteam", "defteam", "down", "ydstogo",
                                                                            "yardline_100", "qtr", "score_differential", "epa", "success"]) for y in (2017, 2018, 2019)])
ids["GameId"] = pd.to_numeric(ids.old_game_id)
r = add_groups(flagged.merge(ids, on=["GameId", "play_id"], how="inner").merge(wr, on=["game_id", "play_id"], how="left"))
r["call"] = r[FLAG].astype(float)

# ---------------- A. passes ----------------
by_class = edges(ftn, "blitz")
by_class.to_csv(f"{OUT}/pass_edge_by_class.csv", index=False)
by_down = pd.concat([edges(ftn[ftn.down_grp == k], "blitz").assign(down_grp=k) for k in DOWNS], ignore_index=True)
by_down.to_csv(f"{OUT}/pass_edge_by_class_and_down.csv", index=False)
effects = pd.concat([edges(ftn[ftn[y].notna()], "blitz", y).assign(outcome=y) for y in ("success", "pressure", "sack", "explosive", "conv")], ignore_index=True)
effects.to_csv(f"{OUT}/pass_outcomes_by_class.csv", index=False)

# ---------------- B and C. runs, and the two together ----------------
run_class = edges(r, "call")
run_class.to_csv(f"{OUT}/run_flag_edge_by_class.csv", index=False)
edges(r[r.box.notna()], "call", extra=" + box").to_csv(f"{OUT}/run_flag_edge_by_class_box.csv", index=False)
game = combine(by_class, run_class, pass_share(ftn, runs_now))
game.to_csv(f"{OUT}/all_plays_by_class.csv", index=False)
h, s = game.iloc[2], game.iloc[0]
diff, sd = h.edge_all - s.edge_all, np.hypot(h.se_all, s.se_all)
pd.DataFrame([{"heavy_minus_spread": diff, "se": sd, "p": 2 * stats.norm.sf(abs(diff / sd)),
               "flag_share_needed": h.break_even_run / h.edge_run}]).to_csv(f"{OUT}/all_plays_heavy_vs_spread.csv", index=False)

# ---------------- D. inside the 10 ----------------
near = d[d.yardline_100 <= 10]
rows = []
for era, x in [("2016-2021", near[near.season <= 2021]), ("2022-2025", near[near.season >= 2022]), ("2016-2025", near)]:
    for y in ("epa", "success"):
        rows.append(edges(x, "call", y, fe=FE + " + yard").assign(era=era, outcome=y))
    rows.append(edges(x.assign(class_yard=x.cls + x.yard), "call", fe=FE + " + class_yard").assign(era=era, outcome="epa, class-by-yard-line effects"))
rows.append(edges(ftn[ftn.yardline_100 > 10], "blitz").assign(era="2022-2025", outcome="epa, outside the 10"))
inside = pd.concat(rows, ignore_index=True)
inside.to_csv(f"{OUT}/inside_10_by_class.csv", index=False)
near_ftn = near[near.season >= 2022]
near_run = edges(r[r.yardline_100 <= 10], "call", fe=FE + " + yard")
near_pass = inside[(inside.era == "2022-2025") & (inside.outcome == "epa")].reset_index(drop=True)
combine(near_pass, near_run, pass_share(near_ftn, runs_now[runs_now.yardline_100 <= 10])).to_csv(f"{OUT}/inside_10_all_plays.csv", index=False)

# ---------------- E. how often Section 3's inferred class differs ----------------
inferred = 5 - ftn.off_pers.str[0].astype(int) - ftn.off_pers.str[1].astype(int)
ftn_check = ftn.assign(inferred=np.select([inferred >= 3, inferred == 2], CLASSES[:2], CLASSES[2]))
pd.crosstab(ftn_check.inferred, ftn_check.cls).to_csv(f"{OUT}/class_check.csv")
edges(ftn_check.assign(class_down=ftn_check.inferred + ftn_check.down_grp), "blitz", by="inferred").to_csv(f"{OUT}/pass_edge_inferred_class.csv", index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
for f in sorted(os.listdir(OUT)):
    print("==", f)
    print(pd.read_csv(f"{OUT}/{f}").round(3).to_string(index=False))
