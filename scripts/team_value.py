"""What a team can use (paper Section 8), 2022-2026 on FTN's own calls.

1. What a higher blitz rate is worth: 10 more points of blitz rate x dropbacks faced per game x the headline edge.
2. Do blitz splits repeat? For defenses, offenses and quarterbacks: the gain from blitzing in odd against even weeks and in one
   season against the next, beside how well the blitz rate repeats. EPA is first adjusted for offense, defense and situation cell.
   The spread of true gains between units comes from the Q-profile method: the spreads for which Cochran's Q is within its 95% range.
3. Simulated pressure and the five-man blitz against a standard four-man rush on six outcomes, 2022-2025, with the same model as the
   paper's Section 3.4; without the five defenses that use simulated pressure most; and by season.
4. Points on the drive: does the drive end in a touchdown, and how many net points does it give up, after a blitz? By situation,
   with an effect for the exact yard line, because field position drives how drives end.
5. Which opponents: does the edge change with the offense's quality or with the defense's own four-man pressure? Both are measured in
   the team's other games that season, on plays without a blitz.
These were found by looking, so the paper labels them exploratory. Outputs: out/team/*.csv
"""
from config import DATA, OUT as _OUT  # noqa: E402
import os
import numpy as np
import pandas as pd
import pyfixest as pf
from scipy.optimize import brentq
from scipy.stats import chi2

OUT = f"{_OUT}/team"
os.makedirs(OUT, exist_ok=True)
FE = "ds + os + cell"
SITS = ["1st down", "2nd & 1-6", "2nd & 7+", "3rd & 1-4", "3rd & 5-9", "3rd & 10+", "4th down"]
MIN_SEASON, MIN_HALF, MIN_DROPBACKS = 60, 30, 200   # blitzes per unit-season, blitzes per half, dropbacks for a blitz rate

d = pd.read_parquet(f"{DATA}/dropbacks_2016_2026.parquet")
d = d[d.season >= 2022].copy()
extra = pd.concat([pd.read_parquet(f"{DATA}/play_by_play_{y}.parquet", columns=["game_id", "play_id", "passer_id", "fixed_drive_result"]) for y in range(2022, 2027)])
d = d.merge(extra, on=["game_id", "play_id"], how="left")
a, t = d.down, d.ydstogo
d["sit"] = np.select([a == 1, (a == 2) & (t <= 6), a == 2, (a == 3) & (t <= 4), (a == 3) & (t <= 9), a == 3], SITS[:6], SITS[6])
d["ds"], d["os"] = d.defteam + d.season.astype(str), d.posteam + d.season.astype(str)
d["cell"] = (d.sit + "|" + pd.cut(d.yardline_100, [0, 10, 20, 40, 60, 80, 100]).astype(str) + "|"
             + pd.cut(d.score_differential, [-100, -17, -9, -4, 3, 8, 16, 100]).astype(str) + "|" + d.qtr.astype(str))
d["b"] = d.blitz.astype(float)
for c in ["success", "conv", "explosive", "sack"]:
    d[c] = d[c].astype(float)


def fit(df, y, rhs, fe=FE):
    return pf.feols(f"{y} ~ {rhs} + ydstogo | {fe}", data=df, vcov={"CRV1": "game_id"}).tidy()


# ---------- 1. what a higher blitz rate is worth ----------
h = fit(d, "epa", "b").loc["b"]
per_game = len(d) / d.groupby(["game_id", "defteam"]).ngroups
lo, hi = -h.Estimate - 1.96 * h["Std. Error"], -h.Estimate + 1.96 * h["Std. Error"]
pd.DataFrame([{"dropbacks_per_game": per_game, "more_blitzes": 0.10 * per_game, "points_per_game": -0.10 * per_game * h.Estimate,
               "ci_low": 0.10 * per_game * lo, "ci_high": 0.10 * per_game * hi, "points_17_games": -1.7 * per_game * h.Estimate}]).to_csv(f"{OUT}/rate_value.csv", index=False)

# what a blitz trades, over all dropbacks, and how often each situation is blitzed
rows = []
for y in ["sack", "explosive", "conv", "success"]:
    m = fit(d, y, "b").loc["b"]
    rows.append({"outcome": y, "effect": m.Estimate, "se": m["Std. Error"], "p": m["Pr(>|t|)"]})
pd.DataFrame(rows).to_csv(f"{OUT}/trade.csv", index=False)
d.groupby("sit").b.agg(dropbacks="size", blitz_rate="mean").reindex(SITS).rename_axis("situation").to_csv(f"{OUT}/situation_rates.csv")

# ---------- 2. do blitz splits repeat? ----------
d["r"] = np.asarray(pf.feols(f"epa ~ ydstogo | {FE}", data=d, fixef_rm="none").resid())
d["half"] = d.week % 2


def gains(g, keys):
    """Gain from blitzing (adjusted EPA without a blitz minus with one) for each unit, with its sampling variance."""
    q = g.groupby(keys + ["b"]).r.agg(["mean", "var", "size"]).unstack("b")
    return pd.DataFrame({"gain": q["mean"][0.0] - q["mean"][1.0], "var": q["var"][0.0] / q["size"][0.0] + q["var"][1.0] / q["size"][1.0], "blitzes": q["size"][1.0]}).dropna()


def corr(x, y):
    m = pd.concat([x, y], axis=1, keys=["x", "y"]).dropna()
    r, n = m.x.corr(m.y), len(m)
    z, s = np.arctanh(r), 1.96 / np.sqrt(n - 3)
    return {"r": r, "n": n, "ci_low": np.tanh(z - s), "ci_high": np.tanh(z + s)}


def next_season(s):
    s = s.copy()
    s.index = s.index.set_levels(s.index.levels[1] - 1, level=1)
    return s


def spread(g):
    """Q-profile 95% interval for the standard deviation of true gains, and the Q test that there is none."""
    k = len(g) - 1

    def q(tau):
        w = 1 / (g["var"] + tau ** 2)
        return (w * (g.gain - (w * g.gain).sum() / w.sum()) ** 2).sum()
    low = 0.0 if q(0) <= chi2.ppf(0.975, k) else brentq(lambda x: q(x) - chi2.ppf(0.975, k), 0, 2)
    high = 0.0 if q(0) <= chi2.ppf(0.025, k) else brentq(lambda x: q(x) - chi2.ppf(0.025, k), 0, 2)
    return {"units": len(g), "sd_seen": g.gain.std(), "sd_noise": np.sqrt(g["var"].mean()), "q_p": chi2.sf(q(0), k), "sd_true_low": low, "sd_true_high": high,
            "max_signal_share": high ** 2 / (high ** 2 + g["var"].mean())}


rows, sp = [], []
for lab, k in [("Defenses", "defteam"), ("Offenses", "posteam"), ("Quarterbacks", "passer_id")]:
    g = d[d[k].notna()]
    full = gains(g, [k, "season"])
    full = full[full.blitzes >= MIN_SEASON]
    halves = [gains(g[g.half == i], [k, "season"]) for i in (1, 0)]
    halves = [x[x.blitzes >= MIN_HALF].gain for x in halves]
    rate = g.groupby([k, "season"]).b.agg(["mean", "size"])
    rate = rate[rate["size"] >= MIN_DROPBACKS]["mean"]
    rows += [{"unit": lab, "measure": "rate_year", **corr(rate, next_season(rate))}, {"unit": lab, "measure": "gain_year", **corr(full.gain, next_season(full.gain))},
             {"unit": lab, "measure": "gain_half", **corr(*halves)}]
    sp.append({"unit": lab, **spread(full)})
    if lab == "Quarterbacks":           # is play against the blitz its own skill, or overall quality?
        m = {(v, i): s[s["size"] >= MIN_HALF]["mean"] for v in (0, 1) for i in (1, 0)
             for s in [g[(g.b == v) & (g.half == i)].groupby([k, "season"]).epa.agg(["mean", "size"])]}
        both = pd.concat(m, axis=1).dropna()
        for nm, x, y in [("blitz_from_blitz", 1, 1), ("blitz_from_other", 0, 1)]:      # predict EPA against the blitz in one half from the other half
            u = corr(both[(x, 1)], both[(y, 0)])
            v = corr(both[(x, 0)], both[(y, 1)])
            rows.append({"unit": lab, "measure": nm, "r": (u["r"] + v["r"]) / 2, "n": u["n"], "ci_low": np.nan, "ci_high": np.nan})
pd.DataFrame(rows).to_csv(f"{OUT}/repeatability.csv", index=False)
pd.DataFrame(sp).to_csv(f"{OUT}/true_spread.csv", index=False)

# ---------- 3. simulated pressure ----------
s = d[d.season <= 2025].copy()
s["four"], s["sim"] = ((s.rushers == 4) & (s.n_blitzers == 0)).astype(float), ((s.rushers == 4) & (s.n_blitzers > 0)).astype(float)
s["five"], s["six"], s["d8"] = (s.rushers == 5).astype(float), (s.rushers >= 6).astype(float), (s.rushers <= 3).astype(float)
use = s.groupby("defteam").sim.sum().sort_values(ascending=False)
top = list(use.index[:5])
rows = []
for y in ["pressure", "sack", "conv", "explosive", "success", "epa"]:
    g = s[s[y].notna()]
    for sample, gg in [("all", g), ("without top five", g[~g.defteam.isin(top)])]:
        m = fit(gg, y, "sim + five + six + d8")
        rows += [{"outcome": y, "sample": sample, "term": k, "versus": "four", "effect": m.loc[k, "Estimate"], "se": m.loc[k, "Std. Error"], "p": m.loc[k, "Pr(>|t|)"]} for k in ["sim", "five"]]
    m = fit(g, y, "sim + four + six + d8").loc["sim"]
    rows.append({"outcome": y, "sample": "all", "term": "sim", "versus": "five", "effect": m.Estimate, "se": m["Std. Error"], "p": m["Pr(>|t|)"]})
for yr, g in s.groupby("season"):
    m = fit(g, "epa", "sim + five + six + d8").loc["sim"]
    rows.append({"outcome": "epa", "sample": str(yr), "term": "sim", "versus": "four", "effect": m.Estimate, "se": m["Std. Error"], "p": m["Pr(>|t|)"]})
pd.DataFrame(rows).to_csv(f"{OUT}/simulated_pressure.csv", index=False)
pd.DataFrame([{"plays": use.sum(), "share": s.sim.mean(), "top_five": ", ".join(top), "top_five_share": use[:5].sum() / use.sum()}]).to_csv(f"{OUT}/simulated_pressure_users.csv", index=False)

# ---------- 4. points on the drive ----------
d["td"] = (d.fixed_drive_result == "Touchdown").astype(float)
d["net"] = d.fixed_drive_result.map({"Touchdown": 7, "Field goal": 3, "Opp touchdown": -7, "Safety": -2}).fillna(0).astype(float)
d["yard"] = d.yardline_100.astype(int).astype(str)
for i, k in enumerate(SITS):
    d[f"b{i}"] = d.b * (d.sit == k)
rows = []
for y in ["td", "net", "epa"]:
    m = fit(d, y, "b", FE + " + yard").loc["b"]
    rows.append({"situation": "All", "outcome": y, "effect": m.Estimate, "se": m["Std. Error"], "p": m["Pr(>|t|)"]})
    m = fit(d, y, " + ".join(f"b{i}" for i in range(7)), FE + " + yard")
    rows += [{"situation": k, "outcome": y, "effect": m.loc[f"b{i}", "Estimate"], "se": m.loc[f"b{i}", "Std. Error"], "p": m.loc[f"b{i}", "Pr(>|t|)"]} for i, k in enumerate(SITS)]
pd.DataFrame(rows).to_csv(f"{OUT}/drive_points.csv", index=False)


# ---------- 5. which opponents ----------
def other_games(df, unit, y):
    """The unit's average of y on plays without a blitz in its other games that season."""
    v = df[y].where(df.b == 0)
    tot, own = v.groupby(df[unit]), v.groupby([df[unit], df.game_id])
    return (tot.transform("sum") - own.transform("sum")) / (tot.transform("count") - own.transform("count"))


z = d[d.season <= 2025].copy()
z["off_quality"], z["own_front"] = other_games(z, "os", "epa"), other_games(z, "ds", "pressure")
rows = []
for k in ["off_quality", "own_front"]:
    g = z[z[k].notna()].copy()
    one = g.drop_duplicates(["game_id", "defteam"])[k]          # one row per defense-game
    g["m"] = (g[k] - one.mean()) / one.std()
    g["bm"] = g.b * g.m
    for y in ["epa", "sack"]:
        m = fit(g, y, "b + bm + m").loc["bm"]
        rows.append({"moderator": k, "outcome": y, "sd": one.std(), "effect_per_sd": m.Estimate, "se": m["Std. Error"], "p": m["Pr(>|t|)"]})
pd.DataFrame(rows).to_csv(f"{OUT}/opponents.csv", index=False)

pd.set_option("display.width", 220, "display.max_columns", 30)
for f in ["rate_value", "trade", "situation_rates", "repeatability", "true_spread", "simulated_pressure", "simulated_pressure_users", "drive_points", "opponents"]:
    print("==", f)
    print(pd.read_csv(f"{OUT}/{f}.csv").round(4).to_string(index=False))
