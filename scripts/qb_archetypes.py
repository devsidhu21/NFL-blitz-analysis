"""QB archetypes and selection controls for the blitz analysis.

1. Build QB-season profiles (2016-2026):
   - mobility: (designed QB runs + scrambles) / (dropbacks + designed QB runs), from nflverse play-by-play
   - release: average time to throw, from NFL Next Gen Stats passing (nflverse ngs_passing)
   - depth:   average intended air yards, from the same NGS file
2. Archetypes (QB-seasons with 150+ dropbacks; percentiles taken over those QB-seasons):
   mobile = top 30% in mobility; quick = time to throw below the median.
     Pocket passer, quick release | Pocket passer, holds the ball | Mobile, quick release | Mobile, extends plays
   QB-seasons under 150 dropbacks -> "Backup / low volume".
3. Does the defense blitz archetypes differently, and does the blitz edge differ by archetype?
4. Do the main blitz effects survive stronger controls for who the quarterback is?
   (a) baseline FE: offense-season, defense-season, situation cell
   (b) + passer-season FE (the specific QB in that season)
   (c) offense-game FE (same offense, QB, line and opponent on the same day)
Outputs: out/qb/*.csv
"""
from config import DATA as _DATA, OUT as _OUT, BDB2020 as _BDB2020, LAST_GAME_DATE_2026  # noqa: E402
import os
import numpy as np
import pandas as pd
import pyfixest as pf

D = _DATA
OUT = f"{_OUT}/qb"
os.makedirs(OUT, exist_ok=True)

# ---------- 1. QB-season profiles ----------
# 2026 is in progress: profiles use complete weeks only (1-11), so the labels do not move when later games are added.
LAST_WEEK = {2026: 11}
rows = []
for y in range(2016, 2027):
    p = pd.read_parquet(f"{D}/play_by_play_{y}.parquet", columns=[
        "game_id", "play_id", "season", "week", "play_type", "qb_dropback", "qb_scramble", "qb_kneel", "passer_id", "rusher_id", "epa"])
    if y in LAST_WEEK:
        p = p[p.week <= LAST_WEEK[y]]
    db = p[(p.qb_dropback == 1) & p.passer_id.notna()]
    drops = db.groupby("passer_id").size().rename("dropbacks")
    scr = db[db.qb_scramble == 1].groupby("passer_id").size().rename("scrambles")
    qbs = set(drops[drops >= 20].index)
    runs = p[(p.play_type == "run") & (p.qb_scramble != 1) & (p.qb_kneel != 1) & p.rusher_id.isin(qbs)]
    dr = runs.groupby("rusher_id").size().rename("designed_runs")
    t = pd.concat([drops, scr, dr], axis=1).fillna(0)
    t["season"] = y
    rows.append(t.reset_index(names="qb_id"))
prof = pd.concat(rows, ignore_index=True)
prof["mobility"] = (prof.designed_runs + prof.scrambles) / (prof.dropbacks + prof.designed_runs)

ngs = pd.read_parquet(f"{D}/ngs_passing.parquet")
ngs = ngs[ngs.season_type == "REG"]
season_rows = ngs[(ngs.week == 0) & ~ngs.season.isin(list(LAST_WEEK))][["season", "player_gsis_id", "avg_time_to_throw", "avg_intended_air_yards", "attempts"]]
# QB-seasons with no season-level row (NGS season tables have an attempts minimum) and the in-progress season:
# attempt-weighted average of weekly rows (through the last complete week for 2026). This equals a season
# average over those games, since NGS time to throw is a per-attempt mean.
wk = ngs[ngs.week > 0].copy()
wk = wk[wk.week <= wk.season.map(LAST_WEEK).fillna(99)]
wk["ttt_x"] = wk.avg_time_to_throw * wk.attempts
wk["ay_x"] = wk.avg_intended_air_yards * wk.attempts
wagg = wk.groupby(["season", "player_gsis_id"]).agg(ttt_x=("ttt_x", "sum"), ay_x=("ay_x", "sum"), attempts=("attempts", "sum")).reset_index()
wagg["avg_time_to_throw"] = wagg.ttt_x / wagg.attempts
wagg["avg_intended_air_yards"] = wagg.ay_x / wagg.attempts
have = set(map(tuple, season_rows[["season", "player_gsis_id"]].values))
wagg = wagg[[(s, g) not in have for s, g in zip(wagg.season, wagg.player_gsis_id)]]
ngs_s = pd.concat([season_rows, wagg[season_rows.columns]], ignore_index=True)
ngs_s = ngs_s.rename(columns={"player_gsis_id": "qb_id", "avg_time_to_throw": "ttt", "avg_intended_air_yards": "adot"})
prof = prof.merge(ngs_s[["season", "qb_id", "ttt", "adot"]], on=["season", "qb_id"], how="left")

q = prof[(prof.dropbacks >= 150) & prof.ttt.notna()]
mob_cut = q.mobility.quantile(0.70)
ttt_cut = q.ttt.median()
prof["mobile_raw"] = prof.mobility >= mob_cut
prof["quick_raw"] = prof.ttt < ttt_cut

# Buffer against label flipping: a quarterback whose measure lands within a fixed distance of the cut-off
# (BUF_MOB of mobility, BUF_TTT seconds of time to throw) keeps the side he was on in his previous season,
# when that previous season (the season before) was also a qualifying season. If his own numbers put him on
# the other side for a second straight season, he switches (so a real shift is not held off indefinitely).
# Outside the band, or with no qualifying season just before, the label follows this season's numbers.
# Only past seasons are used.
BUF_MOB, BUF_TTT = 0.015, 0.05
prof = prof.sort_values(["qb_id", "season"]).reset_index(drop=True)
qualifies = (prof.dropbacks >= 150) & prof.ttt.notna()
prof["mobile"], prof["quick"] = prof.mobile_raw.copy(), prof.quick_raw.copy()
last = {}
for i in prof.index[qualifies]:
    r = prof.loc[i]
    raw = [bool(r.mobile_raw), bool(r.quick_raw)]
    near = [abs(r.mobility - mob_cut) < BUF_MOB, abs(r.ttt - ttt_cut) < BUF_TTT]
    side, held = raw[:], [False, False]
    prev = last.get(r.qb_id)
    if prev is not None and prev[0] == r.season - 1:
        for k in range(2):
            # inside the band and on the other side from last season: hold, unless last season was already held
            if near[k] and raw[k] != prev[1][k] and not prev[2][k]:
                side[k], held[k] = prev[1][k], True
    prof.loc[i, ["mobile", "quick"]] = side
    last[r.qb_id] = (r.season, side, held)
prof["mobile"], prof["quick"] = prof.mobile.astype(bool), prof.quick.astype(bool)


def label(mob, quick):
    return np.select(
        [(prof.dropbacks < 150) | prof.ttt.isna(), ~mob & quick, ~mob & ~quick, mob & quick],
        ["Backup / low volume", "Pocket passer, quick release", "Pocket passer, holds the ball", "Mobile, quick release"],
        "Mobile, extends plays")


prof["archetype"] = label(prof.mobile, prof.quick)
prof["archetype_raw"] = label(prof.mobile_raw, prof.quick_raw)

# how often labels change between back-to-back qualifying seasons, with and without the buffer
qs = prof[qualifies].sort_values(["qb_id", "season"])
nxt = qs.groupby("qb_id").shift(-1)
pair = nxt.season == qs.season + 1
flips = pd.DataFrame([{
    "consecutive_pairs": int(pair.sum()),
    "flip_rate_raw": float((qs.archetype_raw[pair] != nxt.archetype_raw[pair]).mean()),
    "flip_rate_buffered": float((qs.archetype[pair] != nxt.archetype[pair]).mean()),
    "seasons_held_by_buffer": int((qs.archetype != qs.archetype_raw).sum()),
    "buffer_mobility": BUF_MOB, "buffer_ttt_s": BUF_TTT}])
prof.to_csv(f"{OUT}/qb_season_profiles.csv", index=False)

# names for readability
names = []
for y in range(2016, 2027):
    p = pd.read_parquet(f"{D}/play_by_play_{y}.parquet", columns=["season", "passer_id", "passer"])
    names.append(p.dropna().drop_duplicates("passer_id"))
names = pd.concat(names).drop_duplicates(["season", "passer_id"]).rename(columns={"passer_id": "qb_id", "passer": "qb_name"})
prof = prof.merge(names, on=["season", "qb_id"], how="left")
prof.to_csv(f"{OUT}/qb_season_profiles.csv", index=False)
cuts = pd.DataFrame([{"mobility_cut_70th_pct": mob_cut, "time_to_throw_median": ttt_cut, "qualifying_qb_seasons": len(q)}])
cuts.to_csv(f"{OUT}/archetype_cutoffs.csv", index=False)
flips.to_csv(f"{OUT}/archetype_flip_rates.csv", index=False)

# ---------- attach to dropbacks ----------
d = pd.read_parquet(f"{D}/dropbacks_2016_2026.parquet")
pid = []
for y in range(2016, 2027):
    p = pd.read_parquet(f"{D}/play_by_play_{y}.parquet", columns=["game_id", "play_id", "passer_id"])
    pid.append(p)
pid = pd.concat(pid)
d = d.merge(pid, on=["game_id", "play_id"], how="left")
d = d.merge(prof[["season", "qb_id", "archetype", "mobility", "ttt", "adot"]].rename(columns={"qb_id": "passer_id"}),
            on=["season", "passer_id"], how="left")
d["archetype"] = d.archetype.fillna("Backup / low volume")
d["era"] = np.where(d.season <= 2021, "NGS 2016-2021", "FTN 2022-2026")
d["qb_s"] = d.passer_id.fillna("unknown") + "_" + d.season.astype(str)


def split(g):
    b, n = g[g.blitz == 1], g[g.blitz == 0]
    e = n.epa.mean() - b.epa.mean()
    se = np.sqrt(b.epa.var() / len(b) + n.epa.var() / len(n))
    return pd.Series({"dropbacks": len(g), "qb_seasons": g.qb_s.nunique(), "blitz_rate": g.blitz.mean(),
                      "epa_blitz": b.epa.mean(), "epa_no_blitz": n.epa.mean(), "edge": e, "ci_low": e - 1.96 * se, "ci_high": e + 1.96 * se,
                      "sack_blitz": b.sack.mean(), "sack_no_blitz": n.sack.mean(),
                      "explosive_blitz": b.explosive.mean(), "explosive_no_blitz": n.explosive.mean(),
                      "scramble_blitz": b.qb_scramble.mean(), "scramble_no_blitz": n.qb_scramble.mean()})


ORDER = ["Pocket passer, quick release", "Pocket passer, holds the ball", "Mobile, quick release", "Mobile, extends plays", "Backup / low volume"]
t = d.groupby("archetype").apply(split, include_groups=False).reindex(ORDER)
t.to_csv(f"{OUT}/blitz_by_archetype.csv")
te = d.groupby(["era", "archetype"]).apply(split, include_groups=False)
te.to_csv(f"{OUT}/blitz_by_archetype_by_era.csv")
d["coarse"] = d.dd.map({
    "1st & 10": "1st down", "1st & <10": "1st down", "1st & 11+": "1st down", "2nd & 1-3": "2nd & 1-6", "2nd & 4-6": "2nd & 1-6",
    "2nd & 7-10": "2nd & 7+", "2nd & 11+": "2nd & 7+", "3rd & 1-2": "3rd & 1-4", "3rd & 3-4": "3rd & 1-4", "3rd & 5-6": "3rd & 5-9",
    "3rd & 7-9": "3rd & 5-9", "3rd & 10-14": "3rd & 10+", "3rd & 15+": "3rd & 10+", "4th & 1-2": "4th down", "4th & 3+": "4th down"})
tc = d.groupby(["archetype", "coarse"]).apply(split, include_groups=False)
tc.to_csv(f"{OUT}/blitz_by_archetype_by_situation.csv")

# ---------- selection: does archetype predict the blitz call, holding situation fixed? ----------
d["sd_bin"] = pd.cut(d.score_differential, [-100, -17, -9, -4, 3, 8, 16, 100]).astype(str)
d["yl_bin"] = pd.cut(d.yardline_100, [0, 10, 20, 40, 60, 80, 100]).astype(str)
d["ctrl"] = d["coarse"].astype(str) + "|" + d["yl_bin"] + "|" + d["sd_bin"] + "|" + d["qtr"].astype(str)
d["def_s"] = d.defteam + d.season.astype(str)
d["off_s"] = d.posteam + d.season.astype(str)
d["off_game"] = d.posteam + "_" + d.game_id
d["qb_s"] = d.passer_id.fillna("unknown") + "_" + d.season.astype(str)
for k in ORDER[1:]:
    d["arch_" + str(ORDER.index(k))] = (d.archetype == k).astype(int)
acols = [f"arch_{i}" for i in range(1, len(ORDER))]
sel = pf.feols(f"blitz ~ {' + '.join(acols)} + ydstogo | def_s + ctrl", data=d, vcov={"CRV1": "game_id"}).tidy()
sel = sel.loc[acols].reset_index()
sel["archetype_vs_pocket_quick"] = [ORDER[int(c.split("_")[1])] for c in sel["Coefficient"]]
sel.to_csv(f"{OUT}/selection_blitz_rate_by_archetype.csv", index=False)

# ---------- robustness of the main effects ----------
COARSE = ["1st down", "2nd & 1-6", "2nd & 7+", "3rd & 1-4", "3rd & 5-9", "3rd & 10+", "4th down"]
for i, c in enumerate(COARSE):
    d[f"b_{i}"] = ((d.coarse == c) & (d.blitz == 1)).astype(int)
bcols = [f"b_{i}" for i in range(len(COARSE))]
specs = {
    "(a) offense-season + defense-season FE": "off_s + def_s + ctrl",
    "(b) + QB-season FE": "off_s + def_s + qb_s + ctrl",
    "(c) offense-game FE (same QB, line, opponent, day)": "off_game + ctrl",
}
res = []
for lab, fe in specs.items():
    m = pf.feols(f"epa ~ {' + '.join(bcols)} + ydstogo | {fe}", data=d, vcov={"CRV1": "game_id"})
    tt = m.tidy()
    for i, c in enumerate(COARSE):
        r = tt.loc[f"b_{i}"]
        res.append({"spec": lab, "situation": c, "blitz_edge": -r["Estimate"], "se": r["Std. Error"], "p_value": r["Pr(>|t|)"]})
    m2 = pf.feols(f"epa ~ blitz + ydstogo | {fe}", data=d, vcov={"CRV1": "game_id"}).tidy().loc["blitz"]
    res.append({"spec": lab, "situation": "All dropbacks", "blitz_edge": -m2["Estimate"], "se": m2["Std. Error"], "p_value": m2["Pr(>|t|)"]})
rob = pd.DataFrame(res)
rob.to_csv(f"{OUT}/robustness_qb_controls.csv", index=False)

# blitz x archetype within offense-game
for i, k in enumerate(ORDER[1:], start=1):
    d[f"bx_{i}"] = d.blitz * (d.archetype == k)
icol = [f"bx_{i}" for i in range(1, len(ORDER))]
m3 = pf.feols(f"epa ~ blitz + {' + '.join(icol)} + ydstogo | off_game + ctrl", data=d, vcov={"CRV1": "game_id"}).tidy()
inter = [{"archetype": ORDER[0] + " (baseline edge)", "blitz_edge_or_change": -m3.loc["blitz", "Estimate"], "se": m3.loc["blitz", "Std. Error"], "p_value": m3.loc["blitz", "Pr(>|t|)"]}]
for i, k in enumerate(ORDER[1:], start=1):
    r = m3.loc[f"bx_{i}"]
    inter.append({"archetype": k, "blitz_edge_or_change": -r["Estimate"], "se": r["Std. Error"], "p_value": r["Pr(>|t|)"]})
pd.DataFrame(inter).to_csv(f"{OUT}/blitz_x_archetype_within_game.csv", index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(cuts.round(3))
print(prof[prof.dropbacks >= 150].groupby("archetype").size())
print(t.round(3))
print(te.round(3)[["dropbacks", "blitz_rate", "edge", "ci_low", "ci_high"]])
print(sel[["archetype_vs_pocket_quick", "Estimate", "Std. Error", "Pr(>|t|)"]].round(4))
print(rob.round(4))
print(pd.DataFrame(inter).round(4))

# ---------- checks on the selection result ----------
# (1) is "defenses blitz mobile QBs more" really about QB quality? control for the QB-season's EPA per dropback
qe = d.groupby("qb_s").epa.mean().rename("qb_epa")
d = d.merge(qe, left_on="qb_s", right_index=True, how="left")
sel2 = pf.feols(f"blitz ~ {' + '.join(acols)} + qb_epa + ydstogo | def_s + ctrl", data=d, vcov={"CRV1": "game_id"}).tidy()
sel2 = sel2.loc[acols + ["qb_epa"]].reset_index()
sel2.to_csv(f"{OUT}/selection_with_qb_quality.csv", index=False)
# (2) archetype from the PRIOR season (so this season's blitzes can't shape the label)
pr = prof[["season", "qb_id", "archetype"]].copy()
pr["season"] = pr.season + 1
pr = pr.rename(columns={"qb_id": "passer_id", "archetype": "arch_prev"})
d = d.merge(pr, on=["season", "passer_id"], how="left")
dl = d[d.arch_prev.notna() & (d.arch_prev != "Backup / low volume")].copy()
for i, k in enumerate(ORDER[1:4], start=1):
    dl[f"ap_{i}"] = (dl.arch_prev == k).astype(int)
    dl[f"bxp_{i}"] = dl.blitz * dl[f"ap_{i}"]
lc = [f"ap_{i}" for i in range(1, 4)]
selp = pf.feols(f"blitz ~ {' + '.join(lc)} + ydstogo | def_s + ctrl", data=dl, vcov={"CRV1": "game_id"}).tidy().loc[lc].reset_index()
selp["archetype_prev_season"] = ORDER[1:4]
selp.to_csv(f"{OUT}/selection_prior_season_archetype.csv", index=False)
tp = dl.groupby("arch_prev").apply(split, include_groups=False).reindex(ORDER[:4])
tp.to_csv(f"{OUT}/blitz_by_prior_season_archetype.csv")
mp = pf.feols(f"epa ~ blitz + {' + '.join('bxp_'+str(i) for i in range(1,4))} + ydstogo | off_game + ctrl", data=dl, vcov={"CRV1": "game_id"}).tidy()
mp.to_csv(f"{OUT}/blitz_x_prior_archetype_within_game.csv")
print("qb_seasons check:"); print(t[["dropbacks","qb_seasons"]])
print(sel2[["Coefficient","Estimate","Std. Error","Pr(>|t|)"]].round(4))
print(selp[["archetype_prev_season","Estimate","Std. Error","Pr(>|t|)"]].round(4))
print(tp.round(3)[["dropbacks","qb_seasons","blitz_rate","edge","ci_low","ci_high"]])
print(mp.round(4))


# ---------- continuous measures instead of labels ----------
# Mobility and time to throw enter as numbers, centered on the archetype cut-offs, so no quarterback can
# switch groups. Units: per 5 points of mobility, per 0.1 s of time to throw. Qualifying QB-seasons only.
MOB_UNIT, TTT_UNIT = 0.05, 0.1
dc = d[d.archetype != "Backup / low volume"].copy()
dc["mob_c"] = (dc.mobility - mob_cut) / MOB_UNIT
dc["ttt_c"] = (dc.ttt - ttt_cut) / TTT_UNIT
dc["b_mob"], dc["b_ttt"] = dc.blitz * dc.mob_c, dc.blitz * dc.ttt_c
cont = []
s1 = pf.feols("blitz ~ mob_c + ttt_c + ydstogo | def_s + ctrl", data=dc, vcov={"CRV1": "game_id"}).tidy()
for term, nm in [("mob_c", "blitz rate per 5 pts mobility"), ("ttt_c", "blitz rate per 0.1 s time to throw")]:
    cont.append({"model": "selection", "term": nm, "estimate": s1.loc[term, "Estimate"], "se": s1.loc[term, "Std. Error"], "p_value": s1.loc[term, "Pr(>|t|)"]})
m4 = pf.feols("epa ~ blitz + b_mob + b_ttt + ydstogo | off_game + ctrl", data=dc, vcov={"CRV1": "game_id"}).tidy()
for term, nm in [("blitz", "edge at both cut-offs"), ("b_mob", "edge change per 5 pts mobility"), ("b_ttt", "edge change per 0.1 s time to throw")]:
    cont.append({"model": "edge, same offense same game", "term": nm, "estimate": -m4.loc[term, "Estimate"], "se": m4.loc[term, "Std. Error"], "p_value": m4.loc[term, "Pr(>|t|)"]})
# previous season's measures, which this season's blitzes cannot move
pv = prof[(prof.dropbacks >= 150) & prof.ttt.notna()][["season", "qb_id", "mobility", "ttt"]].copy()
pv["season"] = pv.season + 1
pv = pv.rename(columns={"qb_id": "passer_id", "mobility": "mob_prev", "ttt": "ttt_prev"})
dp = d.merge(pv, on=["season", "passer_id"], how="inner")
dp["mob_c"] = (dp.mob_prev - mob_cut) / MOB_UNIT
dp["ttt_c"] = (dp.ttt_prev - ttt_cut) / TTT_UNIT
dp["b_mob"], dp["b_ttt"] = dp.blitz * dp.mob_c, dp.blitz * dp.ttt_c
m5 = pf.feols("epa ~ blitz + b_mob + b_ttt + ydstogo | off_game + ctrl", data=dp, vcov={"CRV1": "game_id"}).tidy()
for term, nm in [("blitz", "edge at both cut-offs"), ("b_mob", "edge change per 5 pts mobility"), ("b_ttt", "edge change per 0.1 s time to throw")]:
    cont.append({"model": "edge, previous season's measures", "term": nm, "estimate": -m5.loc[term, "Estimate"], "se": m5.loc[term, "Std. Error"], "p_value": m5.loc[term, "Pr(>|t|)"]})
cont = pd.DataFrame(cont)
cont["dropbacks"] = [len(dc)] * 5 + [len(dp)] * 3
cont.to_csv(f"{OUT}/continuous_qb_models.csv", index=False)
print(flips.round(3))
print(cont.round(4))
