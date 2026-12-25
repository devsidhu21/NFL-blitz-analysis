"""Further equilibrium tests, win probability and propensity weighting.

All blitz effects use the one-definition blitz measure (FTN's 5+ rusher count; 2016-2021 Next Gen Stats counts translated,
as in harmonize_definitions.py), with standard errors clustered by game. Edge = EPA (or WPA) allowed without a blitz minus
with one, so positive favors blitzing.

1. Third down side by side: EPA, conversion, sack and explosive-play effects of a blitz on 3rd down, same offense same game.
2. Is the blitz call predictable?
   (a) serial correlation: does a blitz on the defense's previous dropback in the game predict a blitz now? (charted calls,
       each provider's own era)
   (b) a pre-snap model of the blitz call (2022-2025, FTN calls): how well do situation, look and tendency predict it, and
       do predictable blitzes pay less than surprise ones?
3. Out of sample: pick situation-by-score cells where blitzing paid in 2016-2023, then check 2024-2026.
4. Win probability: the edge in win probability added (WPA) in the 4th quarter of close games, by which side leads.
5. Propensity weighting (2016-2025): reweight plays so blitzes and non-blitzes have the same pre-snap profile.
Outputs: out/eq/*.csv
"""
from config import DATA as _DATA, OUT as _OUT  # noqa: E402
import os
import numpy as np
import pandas as pd
import pyfixest as pf
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

OUT = f"{_OUT}/eq"
os.makedirs(OUT, exist_ok=True)
d = pd.read_parquet(f"{_DATA}/dropbacks_2016_2026.parquet")

# one-definition blitz probability (same translation as harmonize_definitions.py)
b = d[(d.season == 2022) & (d.ngs_rushers > 0)]
pmap = b.groupby(b.ngs_rushers.clip(upper=7).astype(int)).blitz.mean().to_dict()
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
d["yl_bin"] = pd.cut(d.yardline_100, [0, 10, 20, 40, 60, 80, 100]).astype(str)
d["sd_bin"] = pd.cut(d.score_differential, [-100, -17, -9, -4, 3, 8, 16, 100]).astype(str)
d["cell"] = d.sit + "|" + d.yl_bin + "|" + d.sd_bin + "|" + d.qtr.astype(str)
FE = "ds + os + cell"


def coef(df, y, x, fe, extra=""):
    m = pf.feols(f"{y} ~ {x}{extra} + ydstogo | {fe}", data=df, vcov={"CRV1": "game_id"}).tidy()
    return m


# ---------- 1. third down: EPA, conversion, sacks, explosive plays side by side ----------
# one model per outcome on all dropbacks, with a blitz term for each situation (as in Section 3.7), same offense same game
for k in SITS:
    d[f"bp_{SITS.index(k)}"] = (d.sit == k) * d.p_ftn
BP = " + ".join(f"bp_{i}" for i in range(len(SITS)))
rows = []
for y in ["epa", "conv", "sack", "explosive"]:
    tt = pf.feols(f"{y} ~ {BP} + ydstogo | off_game + cell", data=d, vcov={"CRV1": "game_id"}).tidy()
    for s_ in ["3rd & 1-4", "3rd & 5-9", "3rd & 10+"]:
        r = tt.loc[f"bp_{SITS.index(s_)}"]
        g = d[d.sit == s_]
        sign = 1 if y == "sack" else -1  # change for the defense: fewer EPA / conversions / explosives, more sacks
        rows.append({"situation": s_, "outcome": y, "dropbacks": len(g), "rate_or_mean": g[y].mean(),
                     "blitz_effect": r.Estimate, "defense_gain": sign * r.Estimate, "se": r["Std. Error"], "p_value": r["Pr(>|t|)"]})
third = pd.DataFrame(rows)
third.to_csv(f"{OUT}/third_down_side_by_side.csv", index=False)

# ---------- 2a. serial correlation of blitz calls within a game ----------
d = d.sort_values(["game_id", "defteam", "play_id"]).reset_index(drop=True)  # play_id runs in game order
d["prev_blitz"] = d.groupby(["game_id", "defteam"]).blitz_f.shift()
d["prev_epa"] = d.groupby(["game_id", "defteam"]).epa.shift()
rows = []
for lab, g in [("2016-2021 (Next Gen Stats calls)", d[d.season <= 2021]), ("2022-2026 (FTN calls)", d[d.season >= 2022])]:
    g = g[g.prev_blitz.notna()]
    r = coef(g, "blitz_f", "prev_blitz", "ds + cell").loc["prev_blitz"]
    g = g.assign(prev_blitz_paid=g.prev_blitz * (g.prev_epa < 0))
    r2 = coef(g, "blitz_f", "prev_blitz", "ds + cell", " + prev_blitz_paid").loc["prev_blitz_paid"]
    g = g.assign(def_game=g.defteam + "_" + g.game_id)
    r3 = coef(g, "blitz_f", "prev_blitz", "def_game + cell").loc["prev_blitz"]
    # placebo: shuffle the order of each defense's calls within the game (keeping each call's situation fixed is not
    # possible, so the calls themselves are permuted), re-estimate, average over 20 shuffles. This is what the
    # within-game estimate looks like when calls are independent, since a game fixed effect biases it downward.
    rng = np.random.default_rng(2026)
    full = d[d.season <= 2021] if lab.startswith("2016") else d[d.season >= 2022]
    full = full.assign(def_game=full.defteam + "_" + full.game_id)
    plac = []
    for _ in range(20):
        sh = full.copy()
        sh["blitz_f"] = sh.groupby("def_game").blitz_f.transform(lambda v: rng.permutation(v.to_numpy()))
        sh["prev_blitz"] = sh.groupby("def_game").blitz_f.shift()
        sh = sh[sh.prev_blitz.notna()]
        plac.append(coef(sh, "blitz_f", "prev_blitz", "def_game + cell").loc["prev_blitz"].Estimate)
    rows.append({"sample": lab, "dropbacks": len(g), "blitz_rate": g.blitz_f.mean(), "after_blitz_minus_after_no_blitz": r.Estimate,
                 "se": r["Std. Error"], "p_value": r["Pr(>|t|)"], "extra_if_last_blitz_won": r2.Estimate, "p_extra": r2["Pr(>|t|)"],
                 "within_game": r3.Estimate, "within_game_p": r3["Pr(>|t|)"], "within_game_placebo": float(np.mean(plac)),
                 "within_game_minus_placebo": r3.Estimate - float(np.mean(plac)), "within_game_z_vs_placebo": (r3.Estimate - float(np.mean(plac))) / r3["Std. Error"]})
serial = pd.DataFrame(rows)
serial.to_csv(f"{OUT}/serial_correlation.csv", index=False)

# ---------- 2b. a pre-snap model of the blitz call (2022-2025, FTN) ----------
f = d[d.season.between(2022, 2025) & d.prev_blitz.notna()].copy()
# the defense's blitz rate in its other games that season (leave this game out), and in this situation group
tot = f.groupby("ds").blitz_f.agg(["sum", "count"])
gam = f.groupby(["ds", "game_id"]).blitz_f.agg(["sum", "count"])
f = f.join(tot, on="ds").join(gam, on=["ds", "game_id"], rsuffix="_g")
f["def_rate_loo"] = (f["sum"] - f["sum_g"]) / (f["count"] - f["count_g"])
f["def_rate_loo"] = f.def_rate_loo.fillna(f.blitz_f.mean())
# formation: quarterback alignment, with every empty-backfield look as one group (some empty alignments have only a handful of plays)
d["form4"] = np.where(d.formation.astype(str).str.startswith("Empty"), "Empty", d.formation)
f["form4"] = np.where(f.formation.astype(str).str.startswith("Empty"), "Empty", f.formation)
CAT = ["sit", "yl_bin", "sd_bin", "qtr", "off_pers_grp", "form4"]
X = pd.get_dummies(f[CAT].astype(object).fillna("missing").astype(str), drop_first=True).astype(float)  # a missing look is its own category
X["ydstogo"] = f.ydstogo.clip(upper=20)
X["def_rate_loo"] = f.def_rate_loo
X["prev_blitz"] = f.prev_blitz
# out-of-fold predictions: hold out whole seasons, so no game is used to predict itself
f["phat"] = np.nan
for yr in range(2022, 2026):
    tr, te = (f.season != yr).to_numpy(), (f.season == yr).to_numpy()
    mdl = sm.GLM(f.blitz_f[tr], sm.add_constant(X[tr], has_constant="add"), family=sm.families.Binomial()).fit(method="IRLS", tol=1e-12, maxiter=200)
    f.loc[te, "phat"] = mdl.predict(sm.add_constant(X[te], has_constant="add"))
auc = roc_auc_score(f.blitz_f, f.phat)
base_auc = roc_auc_score(f.blitz_f, f.def_rate_loo)
f["phat_c"] = (f.phat - f.phat.mean()) / 0.10   # per 10 points of predicted blitz probability
f["b_x_phat"] = f.blitz_f * f.phat_c
m = pf.feols("epa ~ blitz_f + b_x_phat + phat_c + ydstogo | off_game + cell", data=f, vcov={"CRV1": "game_id"}).tidy()
q = f.phat.quantile([1 / 3, 2 / 3]).to_numpy()
f["tercile"] = np.select([f.phat <= q[0], f.phat <= q[1]], ["Least predictable third", "Middle third"], "Most predictable third")
terc = []
for k, g in f.groupby("tercile"):
    r = coef(g, "epa", "blitz_f", "off_game + cell").loc["blitz_f"]
    terc.append({"group": k, "dropbacks": len(g), "blitz_rate": g.blitz_f.mean(), "mean_predicted": g.phat.mean(), "edge": -r.Estimate, "se": r["Std. Error"], "p_value": r["Pr(>|t|)"]})
pred = pd.DataFrame([{"dropbacks": len(f), "auc_model": auc, "auc_defense_rate_only": base_auc,
                      "edge_at_mean": -m.loc["blitz_f", "Estimate"], "edge_at_mean_p": m.loc["blitz_f", "Pr(>|t|)"],
                      "edge_change_per_10pts_predicted": -m.loc["b_x_phat", "Estimate"], "se_change": m.loc["b_x_phat", "Std. Error"],
                      "p_change": m.loc["b_x_phat", "Pr(>|t|)"]}])
pred.to_csv(f"{OUT}/predictability.csv", index=False)
pd.DataFrame(terc).to_csv(f"{OUT}/predictability_terciles.csv", index=False)

# ---------- 3. out of sample: choose on 2016-2023, check on 2024-2026 ----------
d["score_state"] = np.select([d.score_differential <= -9, d.score_differential >= 9], ["Offense trails by 9+", "Offense leads by 9+"], "Within 8")
d["oos_cell"] = d.sit + " | " + d.score_state
train, test = d[d.season <= 2023].copy(), d[d.season >= 2024].copy()
rows = []
for c, g in train.groupby("oos_cell"):
    r = coef(g, "epa", "p_ftn", FE).loc["p_ftn"] if len(g) >= 1000 else None
    if r is None:
        continue
    rows.append({"cell": c, "train_dropbacks": len(g), "train_blitz_rate": g.p_ftn.mean(), "train_edge": -r.Estimate, "train_p": r["Pr(>|t|)"]})
cells = pd.DataFrame(rows)
cells["picked"] = (cells.train_edge > 0) & (cells.train_p < 0.10)
picked = set(cells[cells.picked].cell)
test = test[test.oos_cell.isin(set(cells.cell))].copy()
test["in_picked"] = test.oos_cell.isin(picked).astype(float)
test["b_pick"] = test.p_ftn * test.in_picked
r_in = coef(test[test.in_picked == 1], "epa", "p_ftn", FE).loc["p_ftn"]
r_out = coef(test[test.in_picked == 0], "epa", "p_ftn", FE).loc["p_ftn"]
r_d = coef(test, "epa", "p_ftn", FE, " + b_pick").loc["b_pick"]
tr_in = train[train.oos_cell.isin(picked)]
tr_out = train[train.oos_cell.isin(set(cells.cell) - picked)]
oos = pd.DataFrame([{"cells": len(cells), "picked_cells": len(picked), "picked_list": "; ".join(sorted(picked)),
                     "test_dropbacks_picked": int(test.in_picked.sum()), "test_dropbacks_other": int((1 - test.in_picked).sum()),
                     "test_edge_picked": -r_in.Estimate, "test_ci_low_picked": -r_in.Estimate - 1.96 * r_in["Std. Error"], "test_ci_high_picked": -r_in.Estimate + 1.96 * r_in["Std. Error"],
                     "test_p_picked": r_in["Pr(>|t|)"], "test_edge_other": -r_out.Estimate, "test_p_other": r_out["Pr(>|t|)"],
                     "test_difference": -r_d.Estimate, "test_difference_p": r_d["Pr(>|t|)"],
                     "train_rate_picked": tr_in.p_ftn.mean(), "test_rate_picked": test[test.in_picked == 1].p_ftn.mean(),
                     "train_rate_other": tr_out.p_ftn.mean(), "test_rate_other": test[test.in_picked == 0].p_ftn.mean()}])
te_edges = []
for c in cells.cell:
    g = test[test.oos_cell == c]
    te_edges.append(-coef(g, "epa", "p_ftn", FE).loc["p_ftn"].Estimate if len(g) >= 300 else np.nan)
cells["test_edge"] = te_edges
cells["test_dropbacks"] = [int((test.oos_cell == c).sum()) for c in cells.cell]
ok_ = cells.test_edge.notna()
oos["cells_with_test_edge"] = int(ok_.sum())
oos["train_test_correlation"] = np.corrcoef(cells.train_edge[ok_], cells.test_edge[ok_])[0, 1]
oos["train_test_rank_correlation"] = cells.train_edge[ok_].rank().corr(cells.test_edge[ok_].rank())
cells.to_csv(f"{OUT}/out_of_sample_cells.csv", index=False)
oos.to_csv(f"{OUT}/out_of_sample.csv", index=False)

# ---------- 4. win probability in the 4th quarter of close games ----------
late = d[(d.qtr == 4) & (d.score_differential.abs() <= 8) & d.wpa.notna()].copy()
late["defense_state"] = np.select([late.score_differential > 0, late.score_differential < 0], ["Defense trails", "Defense leads"], "Tied")
rows = []
for lab, g in [("All 4th-quarter dropbacks within 8 points", late)] + [(k, late[late.defense_state == k]) for k in ["Defense trails", "Tied", "Defense leads"]]:
    rw = coef(g, "wpa", "p_ftn", "ds + os + cell").loc["p_ftn"]
    re = coef(g, "epa", "p_ftn", "ds + os + cell").loc["p_ftn"]
    rows.append({"sample": lab, "dropbacks": len(g), "blitz_rate": g.p_ftn.mean(), "wpa_edge": -rw.Estimate, "wpa_se": rw["Std. Error"], "wpa_p": rw["Pr(>|t|)"],
                 "epa_edge": -re.Estimate, "epa_p": re["Pr(>|t|)"]})
late["b_lead"] = late.p_ftn * (late.defense_state == "Defense leads")
late["b_tied"] = late.p_ftn * (late.defense_state == "Tied")
rd = coef(late, "wpa", "p_ftn", "ds + os + cell", " + b_lead + b_tied").loc["b_lead"]
wp = pd.DataFrame(rows)
wp["lead_vs_trail_difference"] = -rd.Estimate
wp["lead_vs_trail_p"] = rd["Pr(>|t|)"]
wp.to_csv(f"{OUT}/win_probability.csv", index=False)

# ---------- 5. propensity weighting (2016-2025, as charted within each provider's era) ----------
pw = d[d.season <= 2025].copy()
pw["prev_blitz"] = pw.prev_blitz.fillna(pw.groupby("ds").blitz_f.transform("mean"))
tot = pw.groupby("ds").blitz_f.agg(["sum", "count"])
gam = pw.groupby(["ds", "game_id"]).blitz_f.agg(["sum", "count"])
pw = pw.join(tot, on="ds").join(gam, on=["ds", "game_id"], rsuffix="_g")
pw["def_rate_loo"] = ((pw["sum"] - pw["sum_g"]) / (pw["count"] - pw["count_g"])).fillna(pw.blitz_f.mean())
pw["era"] = (pw.season >= 2022).astype(str)
XP = pd.get_dummies(pw[CAT + ["era"]].astype(object).fillna("missing").astype(str), drop_first=True).astype(float)
XP["ydstogo"] = pw.ydstogo.clip(upper=20)
XP["def_rate_loo"] = pw.def_rate_loo
XP["prev_blitz"] = pw.prev_blitz
XPc = sm.add_constant(XP, has_constant="add")
ps = sm.GLM(pw.blitz_f, XPc, family=sm.families.Binomial()).fit(method="IRLS", tol=1e-12, maxiter=200).predict(XPc).to_numpy()
pw["ps"] = ps
keep = (pw.ps >= 0.02) & (pw.ps <= 0.98)
w = pw[keep].copy()
w["w"] = np.where(w.blitz_f == 1, 1 / w.ps, 1 / (1 - w.ps))
mb = np.average(w.epa[w.blitz_f == 1], weights=w.w[w.blitz_f == 1])
mn = np.average(w.epa[w.blitz_f == 0], weights=w.w[w.blitz_f == 0])
raw = w.epa[w.blitz_f == 0].mean() - w.epa[w.blitz_f == 1].mean()
wm = pf.feols("epa ~ blitz_f", data=w, weights="w", vcov={"CRV1": "game_id"}).tidy().loc["blitz_f"]
# balance: standardized difference in the defense's blitz tendency and situation mix, before and after weighting


def smd(col, wt=None):
    a, c = w[w.blitz_f == 1], w[w.blitz_f == 0]
    if wt is None:
        ma, mc = a[col].mean(), c[col].mean()
    else:
        ma, mc = np.average(a[col], weights=a[wt]), np.average(c[col], weights=c[wt])
    return (ma - mc) / np.sqrt((a[col].var() + c[col].var()) / 2)


w["third_long"] = (w.sit == "3rd & 10+").astype(float)
prop = pd.DataFrame([{"dropbacks": int(len(pw)), "kept_after_trimming": int(keep.sum()), "share_kept": keep.mean(),
                      "auc": roc_auc_score(pw.blitz_f, pw.ps), "raw_edge_kept": raw, "weighted_edge": mn - mb,
                      "weighted_se": wm["Std. Error"], "weighted_p": wm["Pr(>|t|)"],
                      "smd_def_rate_before": smd("def_rate_loo"), "smd_def_rate_after": smd("def_rate_loo", "w"),
                      "smd_third_long_before": smd("third_long"), "smd_third_long_after": smd("third_long", "w")}])
prop.to_csv(f"{OUT}/propensity_weighting.csv", index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
for nm, t in [("third", third), ("serial", serial), ("pred", pred), ("terc", pd.DataFrame(terc)), ("cells", cells), ("oos", oos), ("wp", wp), ("prop", prop)]:
    print("==", nm)
    print(t.round(4).to_string())
