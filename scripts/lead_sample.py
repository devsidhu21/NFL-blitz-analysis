"""The paper's lead sample: 2022-2026, where one provider (FTN) charted every play, so no translation is needed.

Why: harmonize_definitions.py puts 2016-2021 on FTN's definition by assuming the Next Gen Stats rusher count is related to outcomes
only through the blitz call it implies. Part 1 tests that on the 2022 plays both providers charted. It fails for sacks and success
rate, so the headline, the third-down results, the late-game results and the decision matrix use 2022-2026, with 2016-2021 as support.

1. Provider check, 2022: the effect of a blitz on each outcome, measured with FTN's call and with the translated Next Gen Stats count
   on the same plays; the gap's standard error comes from the two slopes' game-level scores, so the overlap in plays is accounted for.
   Also: outcomes of FTN four-man rushes by whether Next Gen Stats counted five or more, and the reverse.
2. Blitz edge by down and distance.
3. Third down: EPA, conversions, sacks and explosive plays.
4. Win probability in the 4th quarter of close games.
5. Propensity weighting (2022-2025, the seasons with personnel data).
6. Joint look model (2022-2025), quarterback controls, archetype differences and continuous slopes.
Same fixed effects, controls and clustering as the all-season scripts. Outputs: out/lead/*.csv
"""
from config import DATA as _DATA, OUT as _OUT  # noqa: E402
import os
import numpy as np
import pandas as pd
import pyfixest as pf
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score

OUT = f"{_OUT}/lead"
os.makedirs(OUT, exist_ok=True)
d = pd.read_parquet(f"{_DATA}/dropbacks_2016_2026.parquet")
d = d[d.season >= 2022].copy()
pid = pd.concat([pd.read_parquet(f"{_DATA}/play_by_play_{y}.parquet", columns=["game_id", "play_id", "passer_id"]) for y in range(2022, 2027)])
d = d.merge(pid, on=["game_id", "play_id"], how="left")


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
d["blitz_f"] = d.blitz.astype(float)
d["ds"] = d.defteam + d.season.astype(str)
d["os"] = d.posteam + d.season.astype(str)
d["off_game"] = d.posteam + "_" + d.game_id
d["yl_bin"] = pd.cut(d.yardline_100, [0, 10, 20, 40, 60, 80, 100]).astype(str)
d["sd_bin"] = pd.cut(d.score_differential, [-100, -17, -9, -4, 3, 8, 16, 100]).astype(str)
d["cell"] = d.sit + "|" + d.yl_bin + "|" + d.sd_bin + "|" + d.qtr.astype(str)
FE = "ds + os + cell"
GAME = "off_game + cell"


def fit(df, y, rhs, fe):
    return pf.feols(f"{y} ~ {rhs} + ydstogo | {fe}", data=df, vcov={"CRV1": "game_id"}).tidy()


# ---------- 1. provider check on the 2022 plays both charted ----------
b = d[(d.season == 2022) & (d.ngs_rushers > 0)].copy()
b["n7"] = b.ngs_rushers.clip(upper=7).astype(int)
b["p_ngs"] = b.n7.map(b.groupby("n7").blitz.mean())
rows = []
for y in ["sack", "success", "epa", "explosive"]:
    b["yy"] = b[y].astype(float)
    # each column with the fixed effects and yards to go removed; keep singleton cells so all columns cover the same plays
    r = {c: np.asarray(pf.feols(f"{c} ~ ydstogo | {FE}", data=b, fixef_rm="none").resid()) for c in ["yy", "blitz_f", "p_ngs"]}
    g = b.game_id.astype("category").cat.codes.to_numpy()
    k = g.max() + 1
    est, infl = {}, {}
    for x in ["blitz_f", "p_ngs"]:
        sxx = (r[x] ** 2).sum()
        est[x] = (r[x] * r["yy"]).sum() / sxx
        infl[x] = np.bincount(g, weights=r[x] * (r["yy"] - est[x] * r[x]), minlength=k) / sxx
    gap = est["p_ngs"] - est["blitz_f"]
    se = np.sqrt(k / (k - 1) * ((infl["p_ngs"] - infl["blitz_f"]) ** 2).sum())
    rows.append({"outcome": y, "plays": len(b), "effect_ftn": est["blitz_f"], "effect_ngs_translated": est["p_ngs"], "gap": gap, "se_gap": se,
                 "ci_low": gap - 1.96 * se, "ci_high": gap + 1.96 * se})
check = pd.DataFrame(rows)
check.to_csv(f"{OUT}/provider_check_2022.csv", index=False)
b["ngs5"] = b.ngs_rushers >= 5
rows = []
for lab, m in [("FTN: standard four", (b.rushers == 4) & (b.n_blitzers == 0)), ("FTN: blitz", b.blitz == 1)]:
    for v in [False, True]:
        h = b[m & (b.ngs5 == v)]
        rows.append({"ftn_call": lab, "ngs_5plus": v, "plays": len(h), "sack": h.sack.mean(), "success": h.success.mean(), "epa": h.epa.mean()})
pd.DataFrame(rows).to_csv(f"{OUT}/provider_disagreements_2022.csv", index=False)

# ---------- 2-3. down and distance; third down side by side ----------
for i, s_ in enumerate(SITS):
    d[f"b{i}"] = (d.sit == s_) * d.blitz_f
BS = " + ".join(f"b{i}" for i in range(len(SITS)))
rows = []
for spec, fe in [("a", FE), ("c", GAME)]:
    for y in ["epa", "conv", "sack", "explosive"]:
        if spec == "a" and y != "epa":
            continue
        t = fit(d, y, BS, fe)
        for i, s_ in enumerate(SITS):
            g = d[d.sit == s_]
            r = t.loc[f"b{i}"]
            rows.append({"spec": spec, "situation": s_, "outcome": y, "dropbacks": len(g), "mean": g[y].mean(), "blitz_effect": r.Estimate, "se": r["Std. Error"], "p_value": r["Pr(>|t|)"]})
sits = pd.DataFrame(rows)
sits.to_csv(f"{OUT}/situations.csv", index=False)

# ---------- 4. win probability in the 4th quarter of close games ----------
late = d[(d.qtr == 4) & (d.score_differential.abs() <= 8) & d.wpa.notna()].copy()
late["state"] = np.select([late.score_differential > 0, late.score_differential < 0], ["trails", "leads"], "tied")
rows = []
for k, g in [("all", late)] + [(k, late[late.state == k]) for k in ["trails", "tied", "leads"]]:
    w, e = fit(g, "wpa", "blitz_f", FE).loc["blitz_f"], fit(g, "epa", "blitz_f", FE).loc["blitz_f"]
    rows.append({"key": k, "dropbacks": len(g), "blitz_rate": g.blitz_f.mean(), "wpa_edge": -w.Estimate, "wpa_p": w["Pr(>|t|)"], "epa_edge": -e.Estimate, "epa_p": e["Pr(>|t|)"]})
late["b_lead"], late["b_tied"] = late.blitz_f * (late.state == "leads"), late.blitz_f * (late.state == "tied")
wp = pd.DataFrame(rows)
wp["lead_vs_trail_p"] = fit(late, "wpa", "blitz_f + b_lead + b_tied", FE).loc["b_lead", "Pr(>|t|)"]
wp.to_csv(f"{OUT}/win_probability.csv", index=False)

# ---------- 5. propensity weighting, 2022-2025 ----------
d = d.sort_values(["game_id", "defteam", "play_id"]).reset_index(drop=True)
d["prev_blitz"] = d.groupby(["game_id", "defteam"]).blitz_f.shift()
d["form4"] = np.where(d.formation.astype(str).str.startswith("Empty"), "Empty", d.formation)
w = d[d.season <= 2025].copy()
w["prev_blitz"] = w.prev_blitz.fillna(w.groupby("ds").blitz_f.transform("mean"))
tot, gam = w.groupby("ds").blitz_f, w.groupby(["ds", "game_id"]).blitz_f
w["def_rate_loo"] = ((tot.transform("sum") - gam.transform("sum")) / (tot.transform("size") - gam.transform("size"))).fillna(w.blitz_f.mean())
X = pd.get_dummies(w[["sit", "yl_bin", "sd_bin", "qtr", "off_pers_grp", "form4"]].astype(object).fillna("missing").astype(str), drop_first=True).astype(float)
X["ydstogo"], X["def_rate_loo"], X["prev_blitz"] = w.ydstogo.clip(upper=20), w.def_rate_loo, w.prev_blitz
X = sm.add_constant(X, has_constant="add")
w["ps"] = sm.GLM(w.blitz_f, X, family=sm.families.Binomial()).fit(method="IRLS", tol=1e-12, maxiter=200).predict(X).to_numpy()
k = w[w.ps.between(0.02, 0.98)].copy()
k["w"] = np.where(k.blitz_f == 1, 1 / k.ps, 1 / (1 - k.ps))
r = pf.feols("epa ~ blitz_f", data=k, weights="w", vcov={"CRV1": "game_id"}).tidy().loc["blitz_f"]
prop = pd.DataFrame([{"dropbacks": len(w), "kept": len(k), "auc": roc_auc_score(w.blitz_f, w.ps), "raw_edge": k.epa[k.blitz_f == 0].mean() - k.epa[k.blitz_f == 1].mean(),
                      "edge": -r.Estimate, "se": r["Std. Error"], "p_value": r["Pr(>|t|)"]}])
prop.to_csv(f"{OUT}/propensity_weighting.csv", index=False)

# ---------- 6. looks and quarterbacks ----------
j = d[(d.season <= 2025) & d.off_pers.notna() & d.def_dbs.notna() & d.qb_align.notna()].copy()
n = j.off_pers.astype(str)
wr = 5 - n.str[0].astype(int) - n.str[1].astype(int)
j["off_cls"] = np.where(wr >= 3, "Spread (3+ WR)", np.where(wr == 2, "Balanced (2 WR)", "Heavy (0-1 WR)"))
j["def_cls"] = np.where(j.def_dbs <= 4, "Base (4 or fewer DB)", np.where(j.def_dbs == 5, "Nickel (5 DB)", "Dime+ (6+ DB)"))
j["form"] = np.where(j["empty"] == 1, "Empty backfield", np.where(j.qb_align == "Under center", "Under center", "Shotgun/pistol"))
j["dd"] = j.down.astype(str) + "_" + pd.cut(j.ydstogo, [0, 3, 6, 10, 99]).astype(str)
m = smf.ols('epa ~ blitz*C(form, Treatment("Shotgun/pistol")) + blitz*C(off_cls, Treatment("Spread (3+ WR)"))'
            ' + blitz*C(def_cls, Treatment("Nickel (5 DB)")) + C(dd) + C(season)', data=j).fit(cov_type="cluster", cov_kwds={"groups": j.game_id})
rows = [{"look": "Baseline: shotgun/pistol, spread, nickel", "extra_blitz_edge": -m.params["blitz"], "se": m.bse["blitz"], "p_value": m.pvalues["blitz"]}]
rows += [{"look": q.split("[T.")[1].rstrip("]"), "extra_blitz_edge": -m.params[q], "se": m.bse[q], "p_value": m.pvalues[q]} for q in m.params.index if q.startswith("blitz:")]
joint = pd.DataFrame(rows).assign(dropbacks=len(j))
joint.to_csv(f"{OUT}/joint_model.csv", index=False)

prof = pd.read_csv(f"{_OUT}/qb/qb_season_profiles.csv")
cut = pd.read_csv(f"{_OUT}/qb/archetype_cutoffs.csv").iloc[0]
d = d.merge(prof[["season", "qb_id", "archetype", "mobility", "ttt"]].rename(columns={"qb_id": "passer_id"}), on=["season", "passer_id"], how="left")
d["archetype"] = d.archetype.fillna(ARCH[4])
d["qb_s"] = d.passer_id.fillna("none").astype(str) + d.season.astype(str)
rows = [{"model": f"overall_{s_}", "term": "edge", "x": fit(d, "epa", "blitz_f", fe).loc["blitz_f"]} for s_, fe in [("a", FE), ("b", "os + ds + qb_s + cell"), ("c", GAME)]]
for i in range(1, 5):
    d[f"bx{i}"] = d.blitz_f * (d.archetype == ARCH[i])
    d[f"ar{i}"] = (d.archetype == ARCH[i]).astype(float)
t = fit(d, "epa", "blitz_f + bx1 + bx2 + bx3 + bx4", GAME)
rows += [{"model": "archetype", "term": ARCH[i], "x": t.loc["blitz_f" if i == 0 else f"bx{i}"]} for i in range(5)]
c = d[(d.archetype != ARCH[4])].copy()
c["mob_c"], c["ttt_c"] = (c.mobility - cut.mobility_cut_70th_pct) / 0.05, (c.ttt - cut.time_to_throw_median) / 0.1
c["b_mob"], c["b_ttt"] = c.blitz_f * c.mob_c, c.blitz_f * c.ttt_c
t = fit(c, "epa", "blitz_f + b_mob + b_ttt", GAME)
rows += [{"model": "continuous", "term": k_, "x": t.loc[v]} for k_, v in [("base", "blitz_f"), ("mob", "b_mob"), ("ttt", "b_ttt")]]
qb = pd.DataFrame([{"model": r_["model"], "term": r_["term"], "edge": -r_["x"].Estimate, "se": r_["x"]["Std. Error"], "p_value": r_["x"]["Pr(>|t|)"]} for r_ in rows])
qb.to_csv(f"{OUT}/quarterback.csv", index=False)

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
for nm, t in [("check", check), ("disagreements", pd.read_csv(f"{OUT}/provider_disagreements_2022.csv")), ("situations", sits), ("wp", wp), ("propensity", prop), ("joint", joint), ("qb", qb)]:
    print("==", nm)
    print(t.round(4).to_string(index=False))
