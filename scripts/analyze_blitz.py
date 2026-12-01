"""Blitz vs. non-blitz splits for the NFL blitz study.

Input : data/dropbacks_2016_2026.parquet  (built by build_dataset.py)
Output: out/*.csv and out/blitz_tables.xlsx

Sign convention: EPA is from the offense's point of view, so lower = better for the defense.
"Blitz edge" = EPA/play when NOT blitzing minus EPA/play when blitzing.
  > 0  -> blitzing allowed less EPA (blitz worked better for the defense in that context)
  < 0  -> blitzing allowed more EPA
"""
from config import DATA as _DATA, OUT as _OUT, BDB2020 as _BDB2020, LAST_GAME_DATE_2026  # noqa: E402
import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from build_dataset import BUCKET_ORDER

DATA = f"{_DATA}/dropbacks_2016_2026.parquet"
OUT = _OUT
os.makedirs(OUT, exist_ok=True)

COARSE = {
    "1st & 10": "1st down", "1st & <10": "1st down", "1st & 11+": "1st down",
    "2nd & 1-3": "2nd & 1-6", "2nd & 4-6": "2nd & 1-6", "2nd & 7-10": "2nd & 7+", "2nd & 11+": "2nd & 7+",
    "3rd & 1-2": "3rd & 1-4", "3rd & 3-4": "3rd & 1-4", "3rd & 5-6": "3rd & 5-9", "3rd & 7-9": "3rd & 5-9",
    "3rd & 10-14": "3rd & 10+", "3rd & 15+": "3rd & 10+", "4th & 1-2": "4th down", "4th & 3+": "4th down",
}
COARSE_ORDER = ["1st down", "2nd & 1-6", "2nd & 7+", "3rd & 1-4", "3rd & 5-9", "3rd & 10+", "4th down"]


def split_stats(g):
    b, n = g[g.blitz == 1], g[g.blitz == 0]
    out = {
        "dropbacks": len(g),
        "blitzes": len(b),
        "blitz_rate": len(b) / len(g) if len(g) else np.nan,
        "epa_blitz": b.epa.mean(),
        "epa_no_blitz": n.epa.mean(),
    }
    out["blitz_edge"] = out["epa_no_blitz"] - out["epa_blitz"]
    se = np.sqrt(b.epa.var() / max(len(b), 1) + n.epa.var() / max(len(n), 1)) if len(b) > 1 and len(n) > 1 else np.nan
    out["edge_se"] = se
    out["edge_ci_low"] = out["blitz_edge"] - 1.96 * se if se == se else np.nan
    out["edge_ci_high"] = out["blitz_edge"] + 1.96 * se if se == se else np.nan
    for col, lab in [("success", "success"), ("conv", "first_down_rate"), ("sack", "sack_rate"),
                     ("pressure", "pressure_rate"), ("interception", "int_rate"),
                     ("explosive", "explosive_rate"), ("time_to_throw", "time_to_throw")]:
        out[f"{lab}_blitz"] = b[col].mean()
        out[f"{lab}_no_blitz"] = n[col].mean()
    return pd.Series(out)


def order(df, col, cats):
    df[col] = pd.Categorical(df[col], cats, ordered=True)
    return df.sort_values(col)


def main():
    d = pd.read_parquet(DATA)
    d["coarse"] = d["dd"].map(COARSE)
    d["formation2"] = np.where(d["empty"] == 1, "Empty backfield", d["qb_align"])
    d["late_close"] = ((d.qtr >= 4) & (d.score_differential.abs() <= 8)).astype(int)
    d["two_min"] = (((d.qtr == 2) | (d.qtr >= 4)) & ((d.game_seconds_remaining % 1800) <= 120)).astype(int)
    tables = {}

    # 1. League by detailed down & distance (2022-2026)
    t = d.groupby("dd").apply(split_stats, include_groups=False).reset_index()
    tables["league_by_down_distance"] = order(t, "dd", BUCKET_ORDER)

    # 1b. Coarse buckets
    t = d.groupby("coarse").apply(split_stats, include_groups=False).reset_index()
    tables["league_by_coarse_bucket"] = order(t, "coarse", COARSE_ORDER)

    # 2. By season (trend)
    tables["league_by_season"] = d.groupby("season").apply(split_stats, include_groups=False).reset_index()
    t = d.groupby(["season", "coarse"]).apply(split_stats, include_groups=False).reset_index()
    tables["season_by_coarse_bucket"] = order(t, "coarse", COARSE_ORDER).sort_values(["season", "coarse"])

    # 3. 3rd down by exact yards to go
    t3 = d[(d.down == 3) & (d.ydstogo <= 15)]
    tables["third_down_by_yards_to_go"] = t3.groupby("ydstogo").apply(split_stats, include_groups=False).reset_index()

    # 4. Rush type x coarse bucket (4-man, sim pressure, 5, 6+, drop 8)
    def rush_type_stats(g):
        return pd.Series({"plays": len(g), "share": np.nan, "epa": g.epa.mean(), "success": g.success.mean(),
                          "first_down_rate": g.conv.mean(), "sack_rate": g.sack.mean(),
                          "pressure_rate": g.pressure.mean(), "int_rate": g.interception.mean(),
                          "explosive_rate": g.explosive.mean(), "time_to_throw": g.time_to_throw.mean()})
    rt = d[(d.season >= 2022) & (d.season <= 2025)]  # n_blitzers is FTN-only (2022+); FTN's 2026 file does not separate simulated pressures
    t = rt.groupby(["coarse", "rush_type"]).apply(rush_type_stats, include_groups=False).reset_index()
    t["share"] = t["plays"] / t.groupby("coarse")["plays"].transform("sum")
    tables["rush_type_by_bucket"] = order(t, "coarse", COARSE_ORDER).sort_values(["coarse", "rush_type"])
    t = rt.groupby("rush_type").apply(rush_type_stats, include_groups=False).reset_index()
    t["share"] = t["plays"] / t["plays"].sum()
    tables["rush_type_overall"] = t

    # 5. Offensive personnel faced (2022-2025 participation)
    p = d[d.off_pers_grp.notna()]
    t = p.groupby("off_pers_grp").apply(split_stats, include_groups=False).reset_index()
    tables["offense_personnel"] = t.sort_values("dropbacks", ascending=False)
    t = p[p.off_pers_grp.isin(["11", "12", "21", "13", "10"])].groupby(["off_pers_grp", "coarse"]).apply(
        split_stats, include_groups=False).reset_index()
    tables["personnel_by_bucket"] = order(t, "coarse", COARSE_ORDER).sort_values(["off_pers_grp", "coarse"])

    # 6. Formation / pre-snap features
    tables["formation"] = d[d.formation2.notna()].groupby("formation2").apply(split_stats, include_groups=False).reset_index()
    t = d[d.formation2.notna()].groupby(["formation2", "coarse"]).apply(split_stats, include_groups=False).reset_index()
    tables["formation_by_bucket"] = order(t, "coarse", COARSE_ORDER).sort_values(["formation2", "coarse"])
    feats = []
    for col, lab in [("is_play_action", "Play action"), ("is_screen_pass", "Screen"), ("is_motion", "Pre-snap motion"),
                     ("is_no_huddle", "No huddle"), ("is_rpo", "RPO"), ("red_zone", "Red zone"),
                     ("late_close", "4th qtr, within 8"), ("two_min", "Two-minute")]:
        for val in [True, False]:
            g = d[d[col].notna() & (d[col].astype(bool) == val)]
            s = split_stats(g)
            s["feature"] = lab
            s["value"] = "Yes" if val else "No"
            feats.append(s)
    tables["presnap_features"] = pd.DataFrame(feats)[["feature", "value"] + list(split_stats(d.head(50)).index)]
    t = d[d.box.between(4, 8)].groupby("box").apply(split_stats, include_groups=False).reset_index()
    tables["defenders_in_box"] = t

    # 7. Defensive package
    tables["defense_package"] = d[d.def_pkg.notna()].groupby("def_pkg").apply(split_stats, include_groups=False).reset_index()

    # 8. Coverage behind the rush (2022-2025)
    # coverage labels are missing on sacks before 2023 (NGS participation), which would bias EPA upward: use 2023-2025
    c = d[d.coverage.notna() & (d.coverage != "BLOWN") & d.season.between(2023, 2025)]
    def cov_stats(g):
        return pd.Series({"plays": len(g), "epa": g.epa.mean(), "success": g.success.mean(),
                          "first_down_rate": g.conv.mean(), "sack_rate": g.sack.mean(),
                          "pressure_rate": g.pressure.mean(), "explosive_rate": g.explosive.mean(),
                          "int_rate": g.interception.mean()})
    t = c.groupby(["blitz", "coverage"]).apply(cov_stats, include_groups=False).reset_index()
    t["blitz"] = t["blitz"].map({1: "Blitz (5+)", 0: "No blitz (≤4)"})
    t["share_within_rush"] = t["plays"] / t.groupby("blitz")["plays"].transform("sum")
    tables["coverage_behind_rush"] = t.sort_values(["blitz", "plays"], ascending=[True, False])
    t = c[c.man_zone.notna()].groupby(["coarse", "blitz", "man_zone"]).apply(cov_stats, include_groups=False).reset_index()
    t["blitz"] = t["blitz"].map({1: "Blitz (5+)", 0: "No blitz (≤4)"})
    tables["man_zone_by_bucket"] = order(t, "coarse", COARSE_ORDER).sort_values(["coarse", "blitz", "man_zone"])

    # 8b. Charting eras: NGS 2016-2021 vs FTN 2022-2026, and the 2022 bridge season coded both ways
    d["era"] = np.where(d.season <= 2021, "NGS 2016-2021", "FTN 2022-2026")
    t = d.groupby(["era", "dd"]).apply(split_stats, include_groups=False).reset_index()
    tables["league_by_down_distance_by_era"] = order(t, "dd", BUCKET_ORDER).sort_values(["era", "dd"])
    t = d.groupby(["era", "coarse"]).apply(split_stats, include_groups=False).reset_index()
    tables["league_by_situation_by_era"] = order(t, "coarse", COARSE_ORDER).sort_values(["era", "coarse"])
    br = d[(d.season == 2022) & d.ngs_blitz_2022.notna()].copy()
    rows = []
    for lab, col in [("FTN definition", "blitz"), ("NGS definition", "ngs_blitz_2022")]:
        b2 = br.assign(blitz=br[col].astype(int))
        for cb, g in b2.groupby("coarse"):
            s2 = split_stats(g)
            s2["coding"] = lab
            s2["coarse"] = cb
            rows.append(s2)
        s2 = split_stats(b2)
        s2["coding"] = lab
        s2["coarse"] = "All dropbacks"
        rows.append(s2)
    t = pd.DataFrame(rows)
    t["agreement_with_other_coding"] = ((br.blitz == br.ngs_blitz_2022).mean())
    tables["bridge_2022_ngs_vs_ftn"] = t[["coding", "coarse"] + [c for c in t.columns if c not in ("coding", "coarse")]]

    # 9. Team level
    tt = d.groupby(["season", "defteam", "dd"]).apply(split_stats, include_groups=False).reset_index()
    tt = order(tt, "dd", BUCKET_ORDER).sort_values(["season", "defteam", "dd"])
    tables["team_season_by_down_distance"] = tt
    tc = d.groupby(["season", "defteam", "coarse"]).apply(split_stats, include_groups=False).reset_index()
    tc = order(tc, "coarse", COARSE_ORDER).sort_values(["season", "defteam", "coarse"])
    # empirical-Bayes shrinkage of each team-season's blitz edge toward the league value for that bucket
    shr = []
    for (s, cb), g in tc.groupby(["season", "coarse"], observed=True):
        g = g.copy()
        ok = g.edge_se.notna() & (g.blitzes >= 5)
        lg = d[(d.season == s) & (d.coarse == cb)]
        league_edge = lg[lg.blitz == 0].epa.mean() - lg[lg.blitz == 1].epa.mean()
        tau2 = max(np.var(g.loc[ok, "blitz_edge"]) - np.mean(g.loc[ok, "edge_se"] ** 2), 0.0)
        w = tau2 / (tau2 + g["edge_se"] ** 2)
        g["league_edge"] = league_edge
        g["shrink_weight"] = np.where(ok, w, 0.0)
        g["blitz_edge_shrunk"] = league_edge + g["shrink_weight"] * (g["blitz_edge"].fillna(league_edge) - league_edge)
        shr.append(g)
    tc = pd.concat(shr)
    tc = order(tc, "coarse", COARSE_ORDER).sort_values(["season", "defteam", "coarse"])
    tables["team_season_by_coarse_bucket"] = tc
    # team totals per season
    tables["team_season_overall"] = d.groupby(["season", "defteam"]).apply(split_stats, include_groups=False).reset_index()
    # compact wide team summary per season (blitz rate + shrunk edge by bucket)
    ov = tables["team_season_overall"][["season", "defteam", "dropbacks", "blitz_rate", "epa_blitz", "epa_no_blitz", "blitz_edge"]]
    wide_rate = tc.pivot_table(index=["season", "defteam"], columns="coarse", values="blitz_rate", observed=True)
    wide_rate.columns = [f"blitz_rate | {c}" for c in wide_rate.columns]
    wide_edge = tc.pivot_table(index=["season", "defteam"], columns="coarse", values="blitz_edge_shrunk", observed=True)
    wide_edge.columns = [f"edge_shrunk | {c}" for c in wide_edge.columns]
    tables["team_summary_wide"] = ov.merge(wide_rate.reset_index(), on=["season", "defteam"]).merge(
        wide_edge.reset_index(), on=["season", "defteam"])
    # pooled 2022-2026 team x coarse bucket (more stable, mixes coordinators)
    tp = d.groupby(["defteam", "coarse"]).apply(split_stats, include_groups=False).reset_index()
    tables["team_pooled_by_coarse_bucket"] = order(tp, "coarse", COARSE_ORDER).sort_values(["defteam", "coarse"])

    # 10. Equilibrium checks across teams: does a higher blitz rate go with a smaller blitz edge?
    eq = []
    for cb, g in tc[tc.blitzes >= 10].groupby("coarse", observed=True):
        w = g["blitzes"]
        x, y = g["blitz_rate"], g["blitz_edge"]
        mx, my = np.average(x, weights=w), np.average(y, weights=w)
        cov = np.average((x - mx) * (y - my), weights=w)
        r = cov / np.sqrt(np.average((x - mx) ** 2, weights=w) * np.average((y - my) ** 2, weights=w))
        slope = cov / np.average((x - mx) ** 2, weights=w)
        eq.append({"bucket": cb, "team_seasons": len(g), "weighted_corr_rate_vs_edge": r,
                   "slope_edge_per_1.0_blitz_rate": slope,
                   "mean_blitz_rate": mx, "sd_blitz_rate": np.sqrt(np.average((x - mx) ** 2, weights=w))})
    tables["equilibrium_cross_team"] = pd.DataFrame(eq)

    # 11. Regression-adjusted blitz effect by bucket (off-season & def-season fixed effects, clustered by game)
    r = d.copy()
    r["off_s"] = r.posteam + r.season.astype(str)
    r["def_s"] = r.defteam + r.season.astype(str)
    r["sd_bin"] = pd.cut(r.score_differential, [-100, -17, -9, -4, 3, 8, 16, 100]).astype(str)
    r["yl_bin"] = pd.cut(r.yardline_100, [0, 10, 20, 40, 60, 80, 100]).astype(str)
    r["late"] = ((r.qtr >= 4) | (r.game_seconds_remaining <= 1920)).astype(int)
    import pyfixest as pf
    regs = []
    for cb in COARSE_ORDER:
        r[f"b_{COARSE_ORDER.index(cb)}"] = ((r.coarse == cb) & (r.blitz == 1)).astype(int)
    bcols = [f"b_{i}" for i in range(len(COARSE_ORDER))]
    r["ctrl"] = r["coarse"].astype(str) + "|" + r["yl_bin"] + "|" + r["sd_bin"] + "|" + r["qtr"].astype(str)
    for outcome in ["epa", "success", "conv"]:
        # fixed effects absorbed: offense-season, defense-season, and situation cell
        # (bucket x field-position bin x score bin x quarter); ydstogo as a linear control
        m = pf.feols(f"{outcome} ~ {' + '.join(bcols)} + ydstogo | off_s + def_s + ctrl",
                     data=r, vcov={"CRV1": "game_id"})
        tid = m.tidy()
        for i, cb in enumerate(COARSE_ORDER):
            row = tid.loc[f"b_{i}"]
            regs.append({"outcome": outcome, "bucket": cb, "blitz_coef": row["Estimate"],
                         "se": row["Std. Error"], "p_value": row["Pr(>|t|)"],
                         "ci_low": row["2.5%"], "ci_high": row["97.5%"], "n": int(m._N)})
    reg = pd.DataFrame(regs)
    tables["regression_adjusted"] = reg

    # write
    for k, v in tables.items():
        v.to_csv(f"{OUT}/{k}.csv", index=False)
    with pd.ExcelWriter(f"{OUT}/blitz_tables.xlsx") as xw:
        for k, v in tables.items():
            v.to_excel(xw, sheet_name=k[:31], index=False)
    print("wrote", len(tables), "tables")


if __name__ == "__main__":
    main()
