"""Fact-check every number in the paper draft "When to Send Pressure" against the public raw data.

What it does
  1. Downloads the raw nflverse files it needs (play-by-play, FTN charting, participation, Next Gen Stats passing)
     from https://github.com/nflverse/nflverse-data/releases into ./nflverse_data (skipped if already there).
  2. Rebuilds the dropback data set from scratch. This code is written separately from the analysis scripts
     (it shares no code with them) so that a mistake in one is unlikely to be repeated in the other.
  3. Recomputes each number printed in the paper (including the controlled rush-type model in Section 3.4, the one-definition translation in Sections 1.5 and 3.7-3.8, the run-play blitz flag in
     Section 1.6 and the offense's side of the game in Section 5), looks it up by its key in paper_claims.csv,
     formats it the way the paper does, and marks it PASS if the printed text matches exactly.
  4. Checks the example quarterback-season labels named in Section 4.2 (paper_claims_qb_examples.csv).
  5. Writes factcheck_report.csv (one row per number) and prints a summary.

Run:  python factcheck_paper.py [paper_claims.csv] [paper_claims_qb_examples.csv]
Sections 1.6, 5.2 and 5.6 also need the Big Data Bowl 2020 train.csv from Kaggle (set BDB2020_TRAIN to its path; default ./train.csv).
Needs: pandas, numpy, scipy, pyarrow (all preinstalled in Google Colab). Takes about 5-10 minutes.

Data snapshot. The paper uses 2016-2025 plus 2026 games played through November 26, 2026; 2026 quarterback
labels use Weeks 1-11. This script applies the same cut-offs, so later 2026 games do not change the check.
If nflverse later re-releases older play-by-play with a new EPA model, EPA-based numbers may move slightly
while counts and rates should still match.
"""
import os
import sys
import urllib.request

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import cg
from scipy import stats

DATA = os.environ.get("NFL_DATA", "nflverse_data")
CLAIMS_CSV = sys.argv[1] if len(sys.argv) > 1 else "paper_claims.csv"
EXAMPLES_CSV = sys.argv[2] if len(sys.argv) > 2 else "paper_claims_qb_examples.csv"
LAST_GAME_DATE_2026 = "2026-11-26"
BDB2020_TRAIN = os.environ.get("BDB2020_TRAIN", "train.csv")
LAST_COMPLETE_WEEK_2026 = 11
REL = "https://github.com/nflverse/nflverse-data/releases/download"
os.makedirs(DATA, exist_ok=True)


def fetch(tag, name):
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        print("downloading", name)
        urllib.request.urlretrieve(f"{REL}/{tag}/{name}", path)
    return path


# ------------------------------------------------------------------ 1. raw data
PBP_COLS = ["game_id", "play_id", "season", "season_type", "week", "game_date", "posteam", "defteam", "down", "ydstogo",
            "yardline_100", "qtr", "score_differential", "qb_dropback", "qb_scramble", "qb_kneel", "play_type", "epa",
            "first_down", "touchdown", "interception", "fumble_lost", "sack", "yards_gained", "passer_id", "passer", "rusher_id", "wpa", "fixed_drive_result"]
NGS_QB = {"SHOTGUN": "S", "EMPTY": "S", "WILDCAT": "S", "PISTOL": "P", "SINGLEBACK": "U", "I_FORM": "U", "JUMBO": "U"}


def count_tokens(s, wanted):
    """'C;QB;RB;T;TE;WR' -> number of list items in `wanted`."""
    items = s.split(";")
    return sum(items.count(w) for w in wanted)


def off_pers_value(positions, ngs_string):
    if isinstance(positions, str) and positions:
        rb, te, wr = count_tokens(positions, ("RB", "FB")), count_tokens(positions, ("TE",)), count_tokens(positions, ("WR",))
        return None if rb + te + wr == 0 else (rb, te)
    if isinstance(ngs_string, str) and ngs_string:
        parts = {}
        for chunk in ngs_string.split(","):
            bits = chunk.strip().split(" ")
            if len(bits) == 2 and bits[0].isdigit() and bits[1] in ("RB", "TE", "WR", "OL", "DL", "LB", "DB", "QB"):
                parts[bits[1]] = int(bits[0])
        return (parts.get("RB", 0), parts.get("TE", 0)) if parts else None
    return None


def def_dbs_value(positions, ngs_string):
    if isinstance(positions, str) and positions:
        return count_tokens(positions, ("CB", "S", "FS", "SS", "DB"))
    if isinstance(ngs_string, str) and ngs_string:
        for chunk in ngs_string.split(","):
            bits = chunk.strip().split(" ")
            if len(bits) == 2 and bits[1] == "DB" and bits[0].isdigit():
                return int(bits[0])
    return None


pbp_all, plays = {}, []
for season in range(2016, 2027):
    pbp = pd.read_parquet(fetch("pbp", f"play_by_play_{season}.parquet"), columns=PBP_COLS)
    if season == 2026:
        pbp = pbp[pbp.game_date <= LAST_GAME_DATE_2026]
    pbp_all[season] = pbp
    x = pbp[(pbp.qb_dropback == 1) & pbp.epa.notna() & pbp.down.notna() & ~pbp.play_type.isin(["qb_spike", "qb_kneel"])].copy()
    if season <= 2025:
        part = pd.read_parquet(fetch("pbp_participation", f"pbp_participation_{season}.parquet"))
        part = part.rename(columns={"nflverse_game_id": "game_id"}).drop_duplicates(["game_id", "play_id"])
        if "offense_positions" in part.columns:
            op = [off_pers_value(a, None) for a in part.offense_positions]
            dbs = [def_dbs_value(a, None) for a in part.defense_positions]
        else:
            op = [off_pers_value(None, b) for b in part.offense_personnel]
            dbs = [def_dbs_value(None, b) for b in part.defense_personnel]
        part["n_rb"] = [o[0] if o else np.nan for o in op]
        part["n_te"] = [o[1] if o else np.nan for o in op]
        part["dbs"] = [np.nan if v is None else v for v in dbs]
        part = part[["game_id", "play_id", "n_rb", "n_te", "dbs", "number_of_pass_rushers", "offense_formation",
                     "was_pressure", "time_to_throw", "defense_coverage_type", "defense_man_zone_type"]]
        x = x.merge(part, on=["game_id", "play_id"], how="left")
    else:
        for c in ["n_rb", "n_te", "dbs", "number_of_pass_rushers", "was_pressure", "time_to_throw", "defense_coverage_type", "defense_man_zone_type"]:
            x[c] = np.nan
        x["offense_formation"] = None
    if season >= 2022:
        ftn = pd.read_parquet(fetch("ftn_charting", f"ftn_charting_{season}.parquet"),
                              columns=["nflverse_game_id", "nflverse_play_id", "n_pass_rushers", "n_blitzers", "qb_location",
                                       "n_offense_backfield", "is_play_action", "is_screen_pass", "is_rpo"])
        ftn = ftn.rename(columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})
        x = x.merge(ftn, on=["game_id", "play_id"], how="left")
        x["rushers"] = x.n_pass_rushers
        x["qb"] = x.qb_location.where(x.qb_location.isin(["S", "P", "U"]))
        x["is_empty"] = x.n_offense_backfield == 0
    else:
        x["rushers"] = x.number_of_pass_rushers
        x["n_blitzers"] = np.nan
        x["qb"] = x.offense_formation.map(NGS_QB)
        x["is_empty"] = x.offense_formation == "EMPTY"
        x["is_play_action"] = np.nan
        x["is_screen_pass"] = np.nan
        x["is_rpo"] = np.nan
    x["ngs_rushers_2022"] = x.number_of_pass_rushers if season == 2022 else np.nan
    x = x[x.rushers > 0]
    plays.append(x)

d = pd.concat(plays, ignore_index=True)
d["bl"] = d.rushers >= 5
pres = pd.to_numeric(d.was_pressure, errors="coerce").astype(float)
pres[(d.sack == 1) & pres.isna() & (d.season <= 2025)] = 1.0
d["pres"] = pres
d["expl"] = (d.yards_gained >= 20) & (d.sack != 1)
d["fd"] = (d.first_down == 1) | ((d.touchdown == 1) & (d.interception != 1) & (d.fumble_lost != 1))
print("dropbacks rebuilt:", len(d), flush=True)

R = {}


def edge3(g):
    b, n = g.epa[g.bl].to_numpy(), g.epa[~g.bl].to_numpy()
    e = n.mean() - b.mean()
    se = np.sqrt(b.var(ddof=1) / len(b) + n.var(ddof=1) / len(n))
    return e, e - 1.96 * se, e + 1.96 * se


def put_edge(key, g):
    e, lo, hi = edge3(g)
    R[f"{key}.edge"], R[f"{key}.edge.ci_low"], R[f"{key}.edge.ci_high"] = e, lo, hi


def rate(s):
    s = pd.to_numeric(s, errors="coerce").astype(float)
    return s.mean()


# ------------------------------------------------------------------ 2. headline and definitions
R["all.n"] = len(d)
R["all.blitz_rate"] = d.bl.mean()
put_edge("all", d)
t10 = d[d.season <= 2025]
for lab, m in [("blitz", t10.bl), ("no_blitz", ~t10.bl)]:
    g = t10[m]
    R[f"s10.pressure_{lab}"] = g.pres.mean()
    R[f"s10.sack_{lab}"] = rate(g.sack)
    R[f"s10.explosive_{lab}"] = g.expl.mean()
    R[f"s10.first_down_{lab}"] = g.fd.mean()
    R[f"s10.int_{lab}"] = rate(g.interception)
    R[f"s10.ttt_{lab}"] = g[g.sack != 1].time_to_throw.mean()
R["era.ngs.edge"] = edge3(d[d.season <= 2021])[0]
R["era.ftn.edge"] = edge3(d[d.season >= 2022])[0]

y22 = d[(d.season == 2022) & (d.ngs_rushers_2022 > 0)]
ngs_bl = y22.ngs_rushers_2022 >= 5
R["bridge.agreement"] = (ngs_bl == y22.bl).mean()
R["bridge.ngs.blitz_rate"], R["bridge.ftn.blitz_rate"] = ngs_bl.mean(), y22.bl.mean()
R["bridge.ngs.edge"] = edge3(y22.assign(bl=ngs_bl))[0]
R["bridge.ftn.edge"] = edge3(y22)[0]
only = d[(d.season == 2022) & d.ngs_rushers_2022.notna() & (d.ngs_rushers_2022 >= 5) & (d.rushers <= 4)]
R["bridge.ngs_only.n"] = len(only)
R["bridge.ngs_only.blitzer_share"] = (only.n_blitzers > 0).mean()
R["bridge.ngs_only.epa"] = only.epa.mean()

R["formation_all.Under center.edge"] = edge3(d[(d.qb == "U") & ~d.is_empty])[0]
pa = d[d.is_play_action.notna()]
R["feature.Play action.edge"] = edge3(pa[pa.is_play_action.astype(bool)])[0]
scr = d[d.is_screen_pass.notna()]
put_edge("feature.Screen", scr[scr.is_screen_pass.astype(bool)])

r = d[d.season.between(2022, 2025)]
cat = np.where(r.rushers <= 3, "drop8", np.where(r.rushers == 5, "five", np.where(r.rushers >= 6, "six",
               np.where(r.n_blitzers.isna(), "uncharted", np.where(r.n_blitzers > 0, "sim", "std4")))))
for k in ["drop8", "std4", "sim", "five", "six"]:
    R[f"rush_type.{k}.share"] = (cat == k).mean()
    R[f"rush_type.{k}.epa"] = r.epa[cat == k].mean()
for dn in [1, 3, 4]:
    g = r[r.down == dn]
    R[f"drop8_by_down.{dn}"] = (g.rushers <= 3).mean()
cv = d[d.season.between(2023, 2025) & d.defense_coverage_type.notna()]
for n_, m in [("5", cv.rushers == 5), ("6", cv.rushers >= 6)]:
    shares = cv[m].defense_coverage_type.value_counts() / m.sum()
    for c in ["COVER_0", "COVER_1", "COVER_3"]:
        R[f"coverage_mix.{n_}.{c}"] = shares.get(c, 0.0)
cb = cv[(cv.defense_coverage_type != "BLOWN") & cv.bl]
for c in ["COVER_0", "COVER_1"]:
    R[f"coverage_behind_blitz.{c}"] = (cb.defense_coverage_type == c).mean()

# receivers on the field, counted from the listed players
def wr_value(positions, ngs_string):
    """Receivers listed on the field; None when the personnel listing is missing. Two plays list no back, tight end or receiver and count as 0."""
    if isinstance(positions, str) and positions:
        return count_tokens(positions, ("WR",)) if count_tokens(positions, ("WR", "RB", "FB", "TE")) else None
    if isinstance(ngs_string, str) and ngs_string:
        parts = {c.strip().split(" ")[1]: int(c.strip().split(" ")[0]) for c in ngs_string.split(",") if len(c.strip().split(" ")) == 2}
        return parts.get("WR", 0) if "WR" in parts or "RB" in parts or "TE" in parts else None
    return None


wr_lookup = {}
for season in range(2016, 2026):
    part = pd.read_parquet(fetch("pbp_participation", f"pbp_participation_{season}.parquet")).rename(columns={"nflverse_game_id": "game_id"})
    listed = [wr_value(a, None) for a in part.offense_positions] if "offense_positions" in part.columns else [wr_value(None, b) for b in part.offense_personnel]
    for gid, pid, w_ in zip(part.game_id, part.play_id, listed):
        if w_ is not None:
            wr_lookup.setdefault((gid, int(pid)), w_)

# ------------------------------------------------------------------ 3. results by look (2016-2025, personnel and formation known)
S = d[(d.season <= 2025) & d.n_rb.notna() & d.dbs.notna() & d.qb.notna()].copy()
wr = np.array([wr_lookup.get((g, int(p)), np.nan) for g, p in zip(S.game_id, S.play_id)])
assert not np.isnan(wr).any()
S["ocls"] = np.where(wr >= 3, "Spread (3+ WR)", np.where(wr == 2, "Balanced (2 WR)", "Heavy (0-1 WR)"))
S["dcls"] = np.where(S.dbs <= 4, "Base (4 or fewer DB)", np.where(S.dbs == 5, "Nickel (5 DB)", "Dime+ (6+ DB)"))
S["frm"] = np.where(S.is_empty, "Empty backfield", np.where(S.qb == "U", "Under center", "Shotgun/pistol"))


def full_split(key, g, cols):
    R[f"{key}.dropbacks"] = len(g)
    R[f"{key}.blitz_rate"] = g.bl.mean()
    put_edge(key, g)
    for c in cols:
        src = {"epa": g.epa, "pressure": g.pres, "explosive": g.expl.astype(float)}[c]
        R[f"{key}.{c}_blitz"] = src[g.bl].mean()
        R[f"{key}.{c}_no_blitz"] = src[~g.bl].mean()


for k, g in S.groupby("frm"):
    full_split(f"by_formation.{k}", g, ["epa", "pressure", "explosive"])
    R[f"by_formation_era.ngs.{k}.edge"] = edge3(g[g.season <= 2021])[0]
    R[f"by_formation_era.ftn.{k}.edge"] = edge3(g[g.season >= 2022])[0]
for k, g in S.groupby("ocls"):
    full_split(f"by_offense_class.{k}", g, ["epa", "pressure"])
for (k1, k2), g in S.groupby(["ocls", "frm"]):
    full_split(f"class_x_formation.{k1}.{k2}", g, [])
s22 = S[S.season >= 2022]
rt2 = np.where(s22.rushers <= 3, "Drop 8 (3 or fewer)", np.where(s22.rushers == 5, "5-man blitz", np.where(s22.rushers >= 6, "6+ man blitz",
               np.where(s22.n_blitzers > 0, "Simulated pressure", "Standard 4-man"))))
for (f_, t_), g in s22.groupby([s22.frm, rt2]):
    R[f"rush_type_x_formation.{f_}.{t_}.epa"] = g.epa.mean()
    R[f"rush_type_x_formation.{f_}.{t_}.plays"] = len(g)


def cluster_ols(y, X, groups, correction):
    """OLS with cluster-robust standard errors. correction: 'statsmodels' (normal p) or a dict from fe_ols."""
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ (X.T @ y)
    u = y - X @ b
    gcode, G = pd.factorize(groups)[0], len(pd.unique(groups))
    scores = np.zeros((G, X.shape[1]))
    np.add.at(scores, gcode, X * u[:, None])
    V = XtX_inv @ (scores.T @ scores) @ XtX_inv
    N = len(y)
    if correction == "statsmodels":
        V *= G / (G - 1) * (N - 1) / (N - X.shape[1])
        se = np.sqrt(np.diag(V))
        p = 2 * stats.norm.sf(np.abs(b / se))
    else:
        V *= G / (G - 1) * (N - 1) / (N - correction["df_k"])
        se = np.sqrt(np.diag(V))
        p = 2 * stats.t.sf(np.abs(b / se), G - 1)
    LAST["V"], LAST["G"] = V, G
    return b, se, p


LAST = {}


def combo(b, w):
    """Estimate, SE and p (t with G-1 df) for sum(w[i] * b[i]) from the most recent fe_ols fit."""
    w = np.asarray(w + [0.0] * (len(b) - len(w)))
    est, se = float(w @ b), float(np.sqrt(w @ LAST["V"] @ w))
    return est, se, 2 * stats.t.sf(abs(est / se), LAST["G"] - 1)


# joint model: EPA on blitz x (formation, personnel class, defensive package) + down/distance group + season
bins = np.select([S.ydstogo <= 3, S.ydstogo <= 6, S.ydstogo <= 10], ["a", "b", "c"], "d")
S["ddg"] = S.down.astype(int).astype(str) + bins
looks = [("frm", "Under center"), ("frm", "Empty backfield"), ("ocls", "Balanced (2 WR)"), ("ocls", "Heavy (0-1 WR)"),
         ("dcls", "Base (4 or fewer DB)"), ("dcls", "Dime+ (6+ DB)")]
cols, names = [np.ones(len(S)), S.bl.astype(float).to_numpy()], ["const", "blitz"]
for v, lev in looks:
    cols.append((S[v] == lev).astype(float).to_numpy())
    names.append(lev)
for v, lev in looks:
    cols.append(((S[v] == lev) & S.bl).astype(float).to_numpy())
    names.append("x " + lev)
for v in ["ddg", "season"]:
    levels = sorted(S[v].unique())
    for lev in levels[1:]:
        cols.append((S[v] == lev).astype(float).to_numpy())
        names.append(f"{v}={lev}")
b, se, p = cluster_ols(S.epa.to_numpy(), np.column_stack(cols), S.game_id.to_numpy(), "statsmodels")
ix = {n: i for i, n in enumerate(names)}
for lab, nm in [("Baseline: shotgun/pistol, spread, nickel", "blitz")] + [(lev, "x " + lev) for _, lev in looks]:
    i = ix[nm]
    R[f"joint_model.{lab}.edge"], R[f"joint_model.{lab}.se"], R[f"joint_model.{lab}.p"] = -b[i], se[i], p[i]

# ------------------------------------------------------------------ 4. quarterbacks
ARCH = ["Pocket passer, quick release", "Pocket passer, holds the ball", "Mobile, quick release", "Mobile, extends plays", "Backup / low volume"]
prof_rows = []
for season, pbp in pbp_all.items():
    q = pbp if season < 2026 else pbp[pbp.week <= LAST_COMPLETE_WEEK_2026]
    db = q[(q.qb_dropback == 1) & q.passer_id.notna()]
    n_db = db.passer_id.value_counts()
    n_scr = db[db.qb_scramble == 1].passer_id.value_counts()
    qbs = n_db.index[n_db >= 20]
    runs = q[(q.play_type == "run") & (q.qb_scramble != 1) & (q.qb_kneel != 1) & q.rusher_id.isin(qbs)]
    n_run = runs.rusher_id.value_counts()
    names_ = db.drop_duplicates("passer_id").set_index("passer_id").passer
    for pid in set(n_db.index) | set(n_run.index):
        prof_rows.append({"season": season, "pid": pid, "name": names_.get(pid), "dropbacks": n_db.get(pid, 0),
                          "scr": n_scr.get(pid, 0), "runs": n_run.get(pid, 0)})
prof = pd.DataFrame(prof_rows)
prof["mobility"] = (prof.runs + prof.scr) / (prof.dropbacks + prof.runs)

ngs = pd.read_parquet(fetch("nextgen_stats", "ngs_passing.parquet"))
ngs = ngs[ngs.season_type == "REG"]
season_level = ngs[(ngs.week == 0) & (ngs.season < 2026)].set_index(["season", "player_gsis_id"]).avg_time_to_throw
weekly = ngs[(ngs.week > 0) & ((ngs.season < 2026) | (ngs.week <= LAST_COMPLETE_WEEK_2026))]
weekly = weekly.groupby(["season", "player_gsis_id"]).apply(lambda g: np.average(g.avg_time_to_throw, weights=g.attempts), include_groups=False)
ttt = {k: v for k, v in weekly.items()}
ttt.update({k: v for k, v in season_level.items()})
prof["ttt"] = [ttt.get((s, pid), np.nan) for s, pid in zip(prof.season, prof.pid)]
qual = prof[(prof.dropbacks >= 150) & prof.ttt.notna()]
mob_cut = np.percentile(qual.mobility, 70)
ttt_med = np.median(qual.ttt)
R["qb.cut.qualifying_qb_seasons"], R["qb.cut.mobility_70th_pct"], R["qb.cut.ttt_median"] = len(qual), mob_cut, ttt_med
is_mob, is_quick = prof.mobility >= mob_cut, prof.ttt < ttt_med


def arch_of(mob, quick):
    return np.where((prof.dropbacks < 150) | prof.ttt.isna(), ARCH[4],
                    np.where(mob, np.where(quick, ARCH[2], ARCH[3]), np.where(quick, ARCH[0], ARCH[1])))


prof["arch_raw"] = arch_of(is_mob, is_quick)
# buffer: within 1.5 points of the mobility cut or 0.05 s of the time-to-throw cut, a quarterback keeps the side
# he was on in the season just before, if that season also qualified; a second straight season on the other
# side switches him (recomputed here season by season)
ok = ((prof.dropbacks >= 150) & prof.ttt.notna()).to_numpy()
raw_m, raw_q = is_mob.to_numpy().copy(), is_quick.to_numpy().copy()
side_m, side_q = raw_m.copy(), raw_q.copy()
pos = {}
for season in sorted(prof.season.unique()):
    for j in np.flatnonzero((prof.season == season).to_numpy() & ok):
        pid = prof.pid.iat[j]
        k = pos.get((season - 1, pid))
        if k is not None:
            if abs(prof.mobility.iat[j] - mob_cut) < 0.015 and raw_m[j] != side_m[k] and side_m[k] == raw_m[k]:
                side_m[j] = side_m[k]
            if abs(prof.ttt.iat[j] - ttt_med) < 0.05 and raw_q[j] != side_q[k] and side_q[k] == raw_q[k]:
                side_q[j] = side_q[k]
        pos[(season, pid)] = j
prof["arch"] = arch_of(side_m, side_q)
qq = prof[ok].set_index(["pid", "season"])
nx = [(pid, s + 1) for pid, s in qq.index]
has = np.array([i in qq.index for i in nx])
cur = qq[has]
nxt_raw = qq.arch_raw.reindex([i for i, h in zip(nx, has) if h]).to_numpy()
nxt_buf = qq.arch.reindex([i for i, h in zip(nx, has) if h]).to_numpy()
R["qb.flip.pairs"] = int(has.sum())
R["qb.flip.raw"] = float(np.mean(cur.arch_raw.to_numpy() != nxt_raw))
R["qb.flip.buffered"] = float(np.mean(cur.arch.to_numpy() != nxt_buf))
R["qb.flip.held"] = int((qq.arch != qq.arch_raw).sum())
R["qb.buffer.mobility"], R["qb.buffer.ttt"] = 0.015, 0.05  # design constants, printed in 4.2
R["qb.check.tua_2023_ttt"] = prof[(prof.name == "T.Tagovailoa") & (prof.season == 2023)].ttt.iloc[0]

lab = prof.set_index(["season", "pid"]).arch
d["arch"] = [lab.get((s, pid), ARCH[4]) if isinstance(pid, str) else ARCH[4] for s, pid in zip(d.season, d.passer_id)]
d["arch_prev"] = [lab.get((s - 1, pid), None) if isinstance(pid, str) else None for s, pid in zip(d.season, d.passer_id)]
d["qbs"] = d.passer_id.fillna("unknown") + "_" + d.season.astype(str)
for k in ARCH:
    g = d[d.arch == k]
    key = f"qb.arch.{k}"
    R[f"{key}.qb_seasons"], R[f"{key}.dropbacks"], R[f"{key}.blitz_rate"] = g.qbs.nunique(), len(g), g.bl.mean()
    R[f"{key}.epa_blitz"], R[f"{key}.epa_no_blitz"] = g.epa[g.bl].mean(), g.epa[~g.bl].mean()
    put_edge(key, g)
    for c, src in [("sack", g.sack), ("scramble", g.qb_scramble)]:
        R[f"{key}.{c}_blitz"], R[f"{key}.{c}_no_blitz"] = rate(src[g.bl]), rate(src[~g.bl])
    R[f"qb.era.ngs.{k}.edge"] = edge3(g[g.season <= 2021])[0]
    R[f"qb.era.ftn.{k}.edge"] = edge3(g[g.season >= 2022])[0]


def situation(down, togo):
    if down == 1:
        return "1st down"
    if down == 2:
        return "2nd & 1-6" if togo <= 6 else "2nd & 7+"
    if down == 3:
        return "3rd & 1-4" if togo <= 4 else ("3rd & 5-9" if togo <= 9 else "3rd & 10+")
    return "4th down"


def right_closed_bin(x, edges):
    i = np.searchsorted(edges, x, side="left")
    return np.where((i == 0) | (i == len(edges)) | np.isnan(x), -1, i)


d["sit"] = [situation(a, b) for a, b in zip(d.down, d.ydstogo)]
d["cell"] = (d.sit + "|" + right_closed_bin(d.yardline_100.to_numpy(float), [0, 10, 20, 40, 60, 80, 100]).astype(str) + "|"
             + right_closed_bin(d.score_differential.to_numpy(float), [-100, -17, -9, -4, 3, 8, 16, 100]).astype(str) + "|" + d.qtr.astype(str))
d["def_season"] = d.defteam + d.season.astype(str)
d["off_season"] = d.posteam + d.season.astype(str)
d["off_game"] = d.posteam + d.game_id
d["qb_epa"] = d.groupby("qbs").epa.transform("mean")


def fe_ols(frame, y, xcols, fes, cluster="game_id", nested=("off_game",), kept=None):
    """Linear model with absorbed fixed effects (alternating projections), singletons dropped repeatedly,
    and CRV1 standard errors with the fixest/pyfixest small-sample convention:
    df_k = k + (sum of FE levels) - (number of FE - 1) - (levels of FE nested in the cluster) + (number of nested FE)."""
    f = frame[[y] + xcols + fes + [cluster]].dropna()
    while True:
        keep = np.ones(len(f), bool)
        for fe in fes:
            keep &= f.groupby(fe)[fe].transform("size").to_numpy() > 1
        if keep.all():
            break
        f = f[keep]
    M = f[[y] + xcols].to_numpy(dtype=float, copy=True)
    # absorb the fixed effects: project every column on the FE dummies by solving the normal equations
    # with preconditioned conjugate gradients (handles the redundant dummies), then keep the residuals
    blocks, counts = [], []
    for fe in fes:
        codes = pd.factorize(f[fe])[0]
        blocks.append(sp.csr_matrix((np.ones(len(f)), (np.arange(len(f)), codes))))
        counts.append(np.bincount(codes))
    Z = sp.hstack(blocks).tocsr()
    ZtZ = (Z.T @ Z).tocsr()
    pre = sp.diags(1.0 / np.concatenate(counts))
    for j in range(M.shape[1]):
        rhs = Z.T @ M[:, j]
        try:
            g, info = cg(ZtZ, rhs, rtol=1e-12, atol=0.0, maxiter=50000, M=pre)
        except TypeError:  # older scipy
            g, info = cg(ZtZ, rhs, tol=1e-12, atol=0.0, maxiter=50000, M=pre)
        if info:  # a tighter tolerance than rounding allows makes the solver drift, so never use an unconverged fit
            raise RuntimeError(f"fixed effects did not converge: {y} on {xcols}, {fes}")
        M[:, j] -= Z @ g
    yv, X = M[:, 0], M[:, 1:]
    if kept is not None:  # drop regressors that the fixed effects make collinear (as pyfixest does), and report which stayed
        keep_j = []
        for j in range(X.shape[1]):
            cand = keep_j + [j]
            if np.linalg.matrix_rank(X[:, cand], tol=1e-8 * max(1.0, np.abs(X[:, cand]).max())) == len(cand):
                keep_j.append(j)
        X = X[:, keep_j]
        kept.extend(keep_j)
    levels = [f[fe].nunique() for fe in fes]
    nested_fe = [fe for fe in fes if fe in nested]
    k_fe = sum(levels) - (len(fes) - 1 if len(fes) > 1 else 0)
    df_k = X.shape[1] + k_fe - sum(f[fe].nunique() for fe in nested_fe) + len(nested_fe)
    print(f"  model {y} ~ {len(xcols)} terms | {' + '.join(fes)}: {len(f):,} plays", flush=True)
    return cluster_ols(yv, X, f[cluster].to_numpy(), {"df_k": df_k})


for i, k in enumerate(ARCH):
    d[f"a{i}"] = (d.arch == k).astype(float)
A = [f"a{i}" for i in range(1, 5)]
d["blitz01"] = d.bl.astype(float)
b, se, p = fe_ols(d, "blitz01", A + ["ydstogo"], ["def_season", "cell"])
for i, k in enumerate(ARCH[1:]):
    R[f"qb.sel.base.{k}"], R[f"qb.sel.base.{k}.p"] = b[i], p[i]
b, se, p = fe_ols(d, "blitz01", A + ["qb_epa", "ydstogo"], ["def_season", "cell"])
for i, k in enumerate(ARCH[1:]):
    R[f"qb.sel.quality.{k}"], R[f"qb.sel.quality.{k}.p"] = b[i], p[i]
dl = d[d.arch_prev.isin(ARCH[:4])].copy()
for i, k in enumerate(ARCH[:4]):
    dl[f"pa{i}"] = (dl.arch_prev == k).astype(float)
b, se, p = fe_ols(dl, "blitz01", ["pa1", "pa2", "pa3", "ydstogo"], ["def_season", "cell"])
for i, k in enumerate(ARCH[1:4]):
    R[f"qb.sel.prior.{k}"], R[f"qb.sel.prior.{k}.p"] = b[i], p[i]
for k, g in dl.groupby("arch_prev"):
    put_edge(f"qb.prior.{k}", g)

SITS = ["1st down", "2nd & 1-6", "2nd & 7+", "3rd & 1-4", "3rd & 5-9", "3rd & 10+", "4th down"]
for i, s in enumerate(SITS):
    d[f"bs{i}"] = ((d.sit == s) & d.bl).astype(float)
SPECS = {"a": ["off_season", "def_season", "cell"], "b": ["off_season", "def_season", "qbs", "cell"], "c": ["off_game", "cell"]}
for sk, fes in SPECS.items():
    b, se, p = fe_ols(d, "epa", [f"bs{i}" for i in range(7)] + ["ydstogo"], fes)
    for i, s in enumerate(SITS):
        R[f"qb.rob.{sk}.{s}.edge"], R[f"qb.rob.{sk}.{s}.p"] = -b[i], p[i]
    b, se, p = fe_ols(d, "epa", ["blitz01", "ydstogo"], fes)
    R[f"qb.rob.{sk}.All dropbacks.edge"], R[f"qb.rob.{sk}.All dropbacks.p"] = -b[0], p[0]
for i in range(1, 5):
    d[f"bx{i}"] = d.blitz01 * d[f"a{i}"]
b, se, p = fe_ols(d, "epa", ["blitz01"] + [f"bx{i}" for i in range(1, 5)] + ["ydstogo"], ["off_game", "cell"])
for i, k in enumerate(ARCH):
    R[f"qb.within_game.{k}.edge"], R[f"qb.within_game.{k}.se"], R[f"qb.within_game.{k}.p"] = -b[i], se[i], p[i]


# continuous mobility and time to throw (centered on the cut-offs; per 5 points, per 0.1 s), qualifying QB-seasons
mob_map = prof[ok].set_index(["season", "pid"]).mobility
ttt_map = prof[ok].set_index(["season", "pid"]).ttt
keys = list(zip(d.season, d.passer_id))
d["mob_c"] = (np.array([mob_map.get(k, np.nan) for k in keys]) - mob_cut) / 0.05
d["ttt_c"] = (np.array([ttt_map.get(k, np.nan) for k in keys]) - ttt_med) / 0.1
dc = d[d.mob_c.notna() & d.ttt_c.notna()].copy()
R["qb.cont.dropbacks"] = len(dc)
b, se, p = fe_ols(dc, "blitz01", ["mob_c", "ttt_c", "ydstogo"], ["def_season", "cell"])
R["qb.cont.sel.mob"], R["qb.cont.sel.mob.p"], R["qb.cont.sel.ttt"], R["qb.cont.sel.ttt.p"] = b[0], p[0], b[1], p[1]
dc["bm"], dc["bt"] = dc.blitz01 * dc.mob_c, dc.blitz01 * dc.ttt_c
b, se, p = fe_ols(dc, "epa", ["blitz01", "bm", "bt", "ydstogo"], ["off_game", "cell"])
for i, nm in enumerate(["base", "mob", "ttt"]):
    R[f"qb.cont.edge.{nm}"], R[f"qb.cont.edge.{nm}.se"], R[f"qb.cont.edge.{nm}.p"] = -b[i], se[i], p[i]
pkeys = list(zip(d.season - 1, d.passer_id))
d["mob_p"] = (np.array([mob_map.get(k, np.nan) for k in pkeys]) - mob_cut) / 0.05
d["ttt_p"] = (np.array([ttt_map.get(k, np.nan) for k in pkeys]) - ttt_med) / 0.1
dpv = d[d.mob_p.notna() & d.ttt_p.notna()].copy()
R["qb.cont.prev.dropbacks"] = len(dpv)
dpv["bm"], dpv["bt"] = dpv.blitz01 * dpv.mob_p, dpv.blitz01 * dpv.ttt_p
b, se, p = fe_ols(dpv, "epa", ["blitz01", "bm", "bt", "ydstogo"], ["off_game", "cell"])
for i, nm in enumerate(["base", "mob", "ttt"]):
    R[f"qb.cont.prev.{nm}"], R[f"qb.cont.prev.{nm}.p"] = -b[i], p[i]


# ------------------------------------------------------------------ 4b. one blitz definition across eleven seasons
# translate Next Gen Stats rusher counts into the share FTN called a blitz on the 2022 plays both charted
ov = d[(d.season == 2022) & (d.ngs_rushers_2022 > 0)].copy()
ov["n7"] = ov.ngs_rushers_2022.clip(upper=7).astype(int)
share = ov.groupby("n7").bl.mean()
R["def.overlap.plays"] = len(ov)
for n, g in ov.groupby("n7"):
    k = "def.map." + ("7+" if n == 7 else str(n))
    R[f"{k}.plays"], R[f"{k}.p"] = len(g), g.bl.mean()
    R[f"{k}.p_early"], R[f"{k}.p_late"] = g[g.down <= 2].bl.mean(), g[g.down >= 3].bl.mean()
    R[f"{k}.p_w1_9"], R[f"{k}.p_w10"] = g[g.week <= 9].bl.mean(), g[g.week >= 10].bl.mean()
ov["tp"] = ov.n7.map(share)
for k, m in [("early", ov.down <= 2), ("late", ov.down >= 3)]:
    R[f"def.stab.{k}.translated"], R[f"def.stab.{k}.ftn"] = ov[m].tp.mean(), ov[m].bl.mean()
d["bl_f"] = d.bl.astype(float)
d["p_one"] = np.where(d.season <= 2021, d.rushers.clip(upper=7).astype(int).map(share), d.bl_f)
FE3 = ["def_season", "off_season", "cell"]


def put_reg(key, frame, x, fes=FE3, extra=("ydstogo",)):
    b, se, p = fe_ols(frame, "epa", [x] + list(extra), fes)
    R[f"{key}.edge"], R[f"{key}.ci_low"], R[f"{key}.ci_high"], R[f"{key}.p"] = -b[0], -b[0] - 1.96 * se[0], -b[0] + 1.96 * se[0], p[0]
    return -b[0], se[0]


for k, frame, x in [("ngs_charted", d[d.season <= 2021], "bl_f"), ("ngs_translated", d[d.season <= 2021], "p_one"), ("ftn", d[d.season >= 2022], "bl_f"),
                    ("one", d, "p_one"), ("mixed", d, "bl_f")]:
    R[f"def.era.{k}.n"], R[f"def.era.{k}.rate"] = len(frame), frame[x].mean()
    put_reg(f"def.era.{k}", frame, x)
d["p_one_late"] = d.p_one * (d.season >= 2022)
b, se, p = fe_ols(d, "epa", ["p_one", "p_one_late", "ydstogo"], FE3)
R["def.change.edge"], R["def.change.se"], R["def.change.p"] = -b[1], se[1], p[1]
season_rates, season_edges = [], []
for yr, g in d.groupby("season"):
    k = f"def.season.{yr}"
    R[f"{k}.n"], R[f"{k}.rate_charted"], R[f"{k}.rate_one"] = len(g), g.bl_f.mean(), g.p_one.mean()
    e_, _ = put_reg(k, g, "p_one")
    season_rates.append(g.p_one.mean())
    season_edges.append(e_)
R["def.season.corr"] = np.corrcoef(season_rates, season_edges)[0, 1]
for i, s_ in enumerate(SITS):
    d[f"sp{i}"] = (d.sit == s_) * d.p_one
for sk, fes in [("a", ["off_season", "def_season", "cell"]), ("c", ["off_game", "cell"])]:
    b, se, p = fe_ols(d, "epa", [f"sp{i}" for i in range(7)] + ["ydstogo"], fes)
    for i, s_ in enumerate(SITS):
        R[f"def.sit.{sk}.{s_}.edge"], R[f"def.sit.{sk}.{s_}.p"] = -b[i], p[i]
# who-rushes definition, 2022-2025: 5+ rushers, or 4 rushers including a linebacker or defensive back (FTN)
w = d[d.season.between(2022, 2025) & ((d.rushers != 4) | d.n_blitzers.notna())].copy()
w["who"] = ((w.rushers >= 5) | ((w.rushers == 4) & (w.n_blitzers > 0))).astype(float)
for k, x in [("count", "bl_f"), ("who", "who")]:
    R[f"def.who.{k}.n"], R[f"def.who.{k}.rate"] = len(w), w[x].mean()
    b, se, p = fe_ols(w, "epa", [x, "ydstogo"], FE3)
    R[f"def.who.{k}.edge"], R[f"def.who.{k}.p"] = -b[0], p[0]
    for s_ in ["1st down", "3rd & 5-9", "3rd & 10+"]:
        b, se, p = fe_ols(w[w.sit == s_], "epa", [x, "ydstogo"], FE3)
        R[f"def.who.{k}.{s_}.edge"], R[f"def.who.{k}.{s_}.ci_low"], R[f"def.who.{k}.{s_}.ci_high"] = -b[0], -b[0] - 1.96 * se[0], -b[0] + 1.96 * se[0]
# rush types with controls (Section 3.4), same 2022-2025 sample: EPA relative to a standard four-man rush,
# and simulated pressure relative to a five-man blitz (same model with the five-man blitz as the left-out type)
four = w.rushers == 4
w["t_sim"], w["t_std4"] = (four & (w.n_blitzers > 0)).astype(float), (four & (w.n_blitzers == 0)).astype(float)
w["t_five"], w["t_six"], w["t_d8"] = (w.rushers == 5).astype(float), (w.rushers >= 6).astype(float), (w.rushers <= 3).astype(float)
for k in ["sim", "five", "six", "d8"]:
    R[f"rush_model.a.{k}.plays"] = w[f"t_{k}"].sum()
for sk, fes in [("a", FE3), ("c", ["off_game", "cell"])]:
    b, se, p = fe_ols(w, "epa", ["t_sim", "t_five", "t_six", "t_d8", "ydstogo"], fes)
    for i, k in enumerate(["sim", "five", "six", "d8"]):
        R[f"rush_model.{sk}.{k}.epa"], R[f"rush_model.{sk}.{k}.se"], R[f"rush_model.{sk}.{k}.p"] = b[i], se[i], p[i]
b, se, p = fe_ols(w, "epa", ["t_sim", "t_std4", "t_six", "t_d8", "ydstogo"], FE3)
R["rush_model.a.sim_vs_five.epa"], R["rush_model.a.sim_vs_five.se"], R["rush_model.a.sim_vs_five.p"] = b[0], se[0], p[0]


# ------------------------------------------------------------------ 4c. run-play blitz flag (Section 1.6) and the offense's side (Section 5)
def rcell(df):
    df["sit"] = [situation(a, b) for a, b in zip(df.down, df.ydstogo)]
    df["cell"] = (df.sit + "|" + right_closed_bin(df.yardline_100.to_numpy(float), [0, 10, 20, 40, 60, 80, 100]).astype(str) + "|"
                  + right_closed_bin(df.score_differential.to_numpy(float), [-100, -17, -9, -4, 3, 8, 16, 100]).astype(str) + "|" + df.qtr.astype(str))
    df["def_season"] = df.defteam + df.season.astype(str)
    df["off_season"] = df.posteam + df.season.astype(str)
    return df


if os.path.exists(BDB2020_TRAIN):
    t = pd.read_csv(BDB2020_TRAIN, low_memory=False)
    fix = {"ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU"}
    poss, fpos = t.PossessionTeam.replace(fix), t.FieldPosition.replace(fix)
    offense = np.where(t.Team == "home", t.HomeTeamAbbr == poss, t.VisitorTeamAbbr == poss)
    xstd = np.where(t.PlayDirection == "left", 120 - t.X, t.X)
    los = np.where(fpos == poss, 10 + t.YardLine, 110 - t.YardLine)
    dl = t.DefensePersonnel.str.extract(r"(\d+) DL")[0].astype(float)
    offball = t.Position.isin(["ILB", "MLB", "LB", "CB", "SS", "FS", "S", "DB", "SAF"]) | ((t.Position == "OLB") & (dl >= 4))
    t["sent"] = (~offense) & offball & ((xstd - los) <= -1)
    flag = t.groupby(["GameId", "PlayId"]).sent.any().reset_index()
    flag["play_id"] = flag.PlayId - flag.GameId * 10000
    runs = []
    for y in (2017, 2018, 2019):
        pb = pd.read_parquet(fetch("pbp", f"play_by_play_{y}.parquet"),
                             columns=["game_id", "old_game_id", "play_id", "season", "season_type", "posteam", "defteam", "down", "ydstogo",
                                      "yardline_100", "score_differential", "qtr", "epa", "yards_gained"])
        pb["old_game_id"] = pb.old_game_id.astype("int64")
        runs.append(flag.merge(pb, left_on=["GameId", "play_id"], right_on=["old_game_id", "play_id"], how="inner"))
    runs = pd.concat(runs, ignore_index=True)
    runs = runs[runs.down.between(1, 4) & runs.epa.notna()].copy()
    runs["bl"] = runs.sent
    R["runblitz.runs"], R["runblitz.rate"] = len(runs), runs.bl.mean()
    yg = runs.yards_gained
    R["runblitz.by_result.loss"], R["runblitz.by_result.gain4"] = runs[yg <= 0].bl.mean(), runs[yg >= 4].bl.mean()
    pas = d[d.season.between(2017, 2019) & (d.season_type == "REG") & d.game_id.isin(runs.game_id.unique())]
    keep = ["game_id", "season", "posteam", "defteam", "down", "ydstogo", "yardline_100", "score_differential", "qtr", "epa", "bl"]
    G = pd.concat([runs[keep].assign(is_pass=0.0), pas[keep].assign(is_pass=1.0)], ignore_index=True)
    G["bl"] = G.bl.astype(float)
    G = rcell(G)
    G["bxp"] = G.bl * G.is_pass
    R["runblitz.pass_rate"] = G[G.is_pass == 1].bl.mean()
    tr = G.groupby(["def_season", "is_pass"]).bl.mean().unstack()
    R["runblitz.team_corr"], R["runblitz.team_corr.n"] = np.corrcoef(tr[0.0], tr[1.0])[0, 1], len(tr)
    # game-to-game within a defense-season: weighted by runs, defense-season effects, clustered by defense-season
    gm = G.groupby(["game_id", "defteam", "def_season", "is_pass"]).bl.agg(["mean", "size"]).unstack("is_pass").dropna()
    gm.columns = ["rr", "pr", "nr", "np_"]
    gm = gm[(gm.nr >= 10) & (gm.np_ >= 10)].reset_index()
    w = gm.nr.to_numpy(float)
    ds_code = pd.factorize(gm.def_season)[0]
    def wdemean(v):
        num, den = np.bincount(ds_code, w * v), np.bincount(ds_code, w)
        return v - (num / den)[ds_code]
    yv, xv = wdemean(gm.rr.to_numpy(float)), wdemean(gm.pr.to_numpy(float))
    sw = np.sqrt(w)
    b_, se_, p_ = cluster_ols(yv * sw, (xv * sw)[:, None], gm.def_season.to_numpy(), {"df_k": 2})
    R["runblitz.game_slope"], R["runblitz.game_slope.se"], R["runblitz.game_slope.p"], R["runblitz.game_slope.n"] = b_[0], se_[0], p_[0], len(gm)
    for s_ in ["All"] + SITS:
        x = G if s_ == "All" else G[G.sit == s_]
        k = f"off.game.{s_}"
        q, pr = x.is_pass.mean(), x[x.is_pass == 1].bl.mean()
        R[f"{k}.runs"], R[f"{k}.dropbacks"], R[f"{k}.pass_share"] = int((x.is_pass == 0).sum()), int((x.is_pass == 1).sum()), q
        R[f"{k}.run_share"] = 1 - q
        b, se, p = fe_ols(x, "epa", ["bl", "is_pass", "bxp", "ydstogo"], FE3)
        R[f"{k}.edge_run"], _, R[f"{k}.p_run"] = combo(b, [-1.0])
        R[f"{k}.edge_pass"], _, R[f"{k}.p_pass"] = combo(b, [-1.0, 0.0, -1.0])
        R[f"{k}.edge_all"], _, R[f"{k}.p_all"] = combo(b, [-1.0, 0.0, -q])
        R[f"{k}.pass_adv"], _, R[f"{k}.p_pass_adv"] = combo(b, [0.0, 1.0, pr])
        R[f"{k}.break_even"] = -q * R[f"{k}.edge_pass"] / (1 - q)
        R[f"{k}.break_even_cost"] = -R[f"{k}.break_even"]
else:
    print("Big Data Bowl 2020 train.csv not found: Section 1.6, 5.2 and 5.6 run-play numbers will show as not recomputed")

# ------------------------------------------------------------------ 4d. Section 5.6: blitzing by offensive personnel, written separately from personnel_runs.py
PCLS = ["Spread (3+ WR)", "Balanced (2 WR)", "Heavy (0-1 WR)"]
PDOWN = ["1st down", "2nd down", "3rd and 4th down"]


def with_class(frame):
    f = rcell(frame.copy())
    f["wr_on"] = [wr_lookup.get((g, int(p))) for g, p in zip(f.game_id, f.play_id)]
    f = f[f.wr_on.notna()].copy()
    f["pc"] = [PCLS[0] if w >= 3 else (PCLS[1] if w == 2 else PCLS[2]) for w in f.wr_on]
    f["dg"] = [PDOWN[min(int(x), 3) - 1] for x in f.down]
    f["pc_dg"] = f.pc + f.dg
    f["yard"] = f.yardline_100.astype(int).astype(str)
    f["pc_yard"] = f.pc + f.yard
    return f


def class_edges(f, call, y="epa", extra_fe=()):
    """{class: (edge, se, p)} and {class: (edge minus the spread edge, se, p)}."""
    f = f.copy()
    f["yy"] = f[y].astype(float)
    for i, c in enumerate(PCLS):
        f[f"pc{i}"] = np.where(f.pc == c, f[call].astype(float), 0.0)
    b, se, p = fe_ols(f, "yy", ["pc0", "pc1", "pc2", "ydstogo"], FE3 + ["pc_dg"] + list(extra_fe))
    own = {c: (-b[i], se[i], p[i]) for i, c in enumerate(PCLS)}
    gap = {PCLS[1]: combo(b, [1.0, -1.0]), PCLS[2]: combo(b, [1.0, 0.0, -1.0])}
    return own, gap


success_of = pd.concat([pd.read_parquet(fetch("pbp", f"play_by_play_{s}.parquet"), columns=["game_id", "play_id", "success"]) for s in range(2016, 2026)])
PD_ = with_class(d[d.season <= 2025].merge(success_of, on=["game_id", "play_id"], how="left"))
PF_ = PD_[PD_.season >= 2022]
HV = PCLS[2]
own, gap = class_edges(PF_, "bl")
R["pers.diff.epa"], R["pers.diff.epa.p"] = gap[HV][0], gap[HV][2]
_, gs = class_edges(PF_, "bl", "success")
R["pers.diff.success"], R["pers.diff.success.p"] = -gs[HV][0], gs[HV][2]
for nm, col in [("pressure", "pres"), ("conv", "fd")]:
    o, _ = class_edges(PF_[PF_[col].notna()], "bl", col)
    R[f"pers.{nm}.heavy"], R[f"pers.{nm}.spread"] = -o[HV][0], -o[PCLS[0]][0]
for g_ in PDOWN:
    x = PF_[PF_.dg == g_]
    o, _ = class_edges(x, "bl")
    for c in PCLS:
        k = f"pers.down.{g_}.{c}"
        R[f"{k}.edge"], R[f"{k}.p"], R[f"{k}.n"] = o[c][0], o[c][2], int((x.pc == c).sum())
near = PD_[PD_.yardline_100 <= 10]
for era_, x in [("2016-2021", near[near.season <= 2021]), ("2022-2025", near[near.season >= 2022]), ("2016-2025", near)]:
    k = f"pers.near.{era_}"
    o, g = class_edges(x, "p_one", "epa", ["yard"])
    if era_ == "2022-2025":
        near_pass = o
    R[f"{k}.n"], R[f"{k}.blitz_rate"] = int((x.pc == HV).sum()), x[x.pc == HV].p_one.mean()
    R[f"{k}.edge"], R[f"{k}.p"], R[f"{k}.vs_spread"], R[f"{k}.vs_spread.p"] = o[HV][0], o[HV][2], g[HV][0], g[HV][2]
    o, _ = class_edges(x, "p_one", "success", ["yard"])
    R[f"{k}.success"], R[f"{k}.success.p"] = o[HV][0], o[HV][2]
o, _ = class_edges(near[near.season >= 2022], "p_one", "epa", ["yard", "pc_yard"])
R["pers.near.flex.edge"], R["pers.near.flex.p"] = o[HV][0], o[HV][2]
o, _ = class_edges(PF_[PF_.yardline_100 > 10], "bl")
R["pers.outside.edge"], R["pers.outside.p"] = o[HV][0], o[HV][2]
if os.path.exists(BDB2020_TRAIN):
    RN_ = with_class(runs)
    now = []
    for y in range(2022, 2026):
        x = pbp_all[y]
        x = x[(x.play_type == "run") & (x.qb_dropback != 1) & (x.qb_kneel != 1) & x.down.notna() & x.epa.notna()]
        f = pd.read_parquet(fetch("ftn_charting", f"ftn_charting_{y}.parquet"), columns=["nflverse_game_id", "nflverse_play_id", "is_qb_sneak"])
        sneaks = set(zip(f.nflverse_game_id[f.is_qb_sneak == True], f.nflverse_play_id[f.is_qb_sneak == True].astype(int)))  # noqa: E712
        now.append(x[[(g, int(p)) not in sneaks for g, p in zip(x.game_id, x.play_id)]])
    now = with_class(pd.concat(now, ignore_index=True))

    def together(pass_own, run_own, c, n_pass, n_run):
        q = n_pass / (n_pass + n_run)
        e, s = q * pass_own[c][0] + (1 - q) * run_own[c][0], np.sqrt((q * pass_own[c][1]) ** 2 + ((1 - q) * run_own[c][1]) ** 2)
        return q, e, s, -q * pass_own[c][0] / (1 - q)

    ro, _ = class_edges(RN_, "bl")
    res = {}
    for c in PCLS:
        k = f"pers.game.{c}"
        q, e, s, be = res[c] = together(own, ro, c, (PF_.pc == c).sum(), (now.pc == c).sum())
        R[f"{k}.dropbacks"], R[f"{k}.runs"] = int((PF_.pc == c).sum()), int((RN_.pc == c).sum())
        R[f"{k}.blitz_rate"], R[f"{k}.pass_share"] = PF_[PF_.pc == c].bl.mean(), q
        R[f"{k}.edge_pass"], R[f"{k}.p_pass"], R[f"{k}.edge_run"], R[f"{k}.p_run"] = own[c][0], own[c][2], ro[c][0], ro[c][2]
        R[f"{k}.edge_all"], R[f"{k}.p_all"], R[f"{k}.break_even"] = e, 2 * stats.norm.sf(abs(e / s)), be
    gap_all = res[HV][1] - res[PCLS[0]][1]
    R["pers.all.diff"] = gap_all
    R["pers.all.diff.p"] = 2 * stats.norm.sf(abs(gap_all) / np.sqrt(res[HV][2] ** 2 + res[PCLS[0]][2] ** 2))
    R["pers.break_even.heavy"], R["pers.flag_needed"] = res[HV][3], res[HV][3] / ro[HV][0]
    nr, _ = class_edges(RN_[RN_.yardline_100 <= 10], "bl", "epa", ["yard"])
    n_near = ((near.season >= 2022) & (near.pc == HV)).sum()
    q, e, s, be = together(near_pass, nr, HV, n_near, ((now.pc == HV) & (now.yardline_100 <= 10)).sum())
    R["pers.near.pass_share"], R["pers.near.edge_all"], R["pers.near.se_all"], R["pers.near.break_even"] = q, e, s, be
    R["pers.near.edge_run"], R["pers.near.se_run"] = nr[HV][0], nr[HV][1]

# pass designs, 2022-2026
C = d[(d.season >= 2022) & d.is_screen_pass.notna()].copy()
C["design"] = np.where(C.is_screen_pass.astype(bool), "Screen", np.where(C.is_rpo.astype(bool), "RPO pass",
                       np.where(C.is_play_action.astype(bool), "Play action", "Standard dropback")))
C["blf"] = C.bl.astype(float)
DESIGNS = ["Standard dropback", "Play action", "Screen", "RPO pass"]
for i, k_ in enumerate(DESIGNS):
    C[f"ds{i}"] = (C.design == k_).astype(float)
    C[f"bd{i}"] = C.blf * C[f"ds{i}"]
b, se, p = fe_ols(C, "epa", ["bd0", "bd1", "bd2", "bd3", "ds1", "ds2", "ds3", "ydstogo"], FE3)
for i, k_ in enumerate(DESIGNS):
    g = C[C.design == k_]
    k = f"off.design.{k_}"
    R[f"{k}.n"], R[f"{k}.share"], R[f"{k}.blitz_rate"] = len(g), len(g) / len(C), g.blf.mean()
    R[f"{k}.epa_blitz"], R[f"{k}.epa_no_blitz"] = g[g.bl].epa.mean(), g[~g.bl].epa.mean()
    R[f"{k}.edge_simple"] = R[f"{k}.epa_no_blitz"] - R[f"{k}.epa_blitz"]
    R[f"{k}.pressure_blitz"], R[f"{k}.pressure_no_blitz"] = g[g.bl].pres.mean(), g[~g.bl].pres.mean()
    R[f"{k}.edge"], R[f"{k}.p"] = -b[i], p[i]
    R[f"{k}.edge.ci_low"], R[f"{k}.edge.ci_high"] = -b[i] - 1.96 * se[i], -b[i] + 1.96 * se[i]

# anticipation, 2022-2026: tendencies from earlier games of the same season
C["scr"] = (C.design == "Screen").astype(float)
C["pa_"] = (C.design == "Play action").astype(float)
dg = C.groupby(["defteam", "season", "week", "game_id"]).agg(b=("blf", "sum"), n=("blf", "size")).reset_index().sort_values(["defteam", "season", "week"])
dg["prior_n"] = dg.groupby(["defteam", "season"]).n.cumsum() - dg.n
dg["opp_blitz_prior"] = (dg.groupby(["defteam", "season"]).b.cumsum() - dg.b) / dg.prior_n
dg["k"] = dg.groupby(["defteam", "season"]).cumcount()
og = C.groupby(["posteam", "season", "week", "game_id"]).agg(s=("scr", "sum"), a=("pa_", "sum"), n=("scr", "size")).reset_index().sort_values(["posteam", "season", "week"])
og["prior_n"] = og.groupby(["posteam", "season"]).n.cumsum() - og.n
og["off_screen_prior"] = (og.groupby(["posteam", "season"]).s.cumsum() - og.s) / og.prior_n
og["off_pa_prior"] = (og.groupby(["posteam", "season"]).a.cumsum() - og.a) / og.prior_n
og["k"] = og.groupby(["posteam", "season"]).cumcount()
allp = []
for y in range(2022, 2027):
    x = pbp_all[y]
    x = x[x.play_type.isin(["run", "pass"]) & x.down.between(1, 4) & x.posteam.notna()]
    f = pd.read_parquet(fetch("ftn_charting", f"ftn_charting_{y}.parquet"), columns=["nflverse_game_id", "nflverse_play_id", "is_rpo"])
    f = f.rename(columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"}).drop_duplicates(["game_id", "play_id"])
    allp.append(x.merge(f, on=["game_id", "play_id"], how="inner"))
allp = rcell(pd.concat(allp, ignore_index=True))
allp["passed"], allp["rpo"] = allp.qb_dropback.astype(float), allp.is_rpo.astype(float)
A1 = allp.merge(dg[["game_id", "defteam", "opp_blitz_prior", "k"]], on=["game_id", "defteam"])
A1 = A1[A1.k >= 2]
C = rcell(C)
A2 = C.merge(dg[["game_id", "defteam", "opp_blitz_prior", "k"]], on=["game_id", "defteam"])
A2 = A2[A2.k >= 2]
A3 = C.merge(og[["game_id", "posteam", "off_screen_prior", "off_pa_prior", "k"]], on=["game_id", "posteam"])
A3 = A3[A3.k >= 2]
R["off.ant.blitz_sd"] = A2.opp_blitz_prior.std()
for key, frame, yv_, xv_, fes in [("pass", A1, "passed", "opp_blitz_prior", ["off_season", "cell"]), ("rpo", A1, "rpo", "opp_blitz_prior", ["off_season", "cell"]),
                                  ("screen", A2, "scr", "opp_blitz_prior", ["off_season", "cell"]), ("pa", A2, "pa_", "opp_blitz_prior", ["off_season", "cell"]),
                                  ("def_screen", A3, "blf", "off_screen_prior", ["def_season", "cell"]), ("def_pa", A3, "blf", "off_pa_prior", ["def_season", "cell"])]:
    b, se, p = fe_ols(frame, yv_, [xv_], fes)
    R[f"off.ant.{key}.n"], R[f"off.ant.{key}.base"] = len(frame), frame[yv_].mean()
    R[f"off.ant.{key}.effect"], R[f"off.ant.{key}.p"] = b[0] * 0.10, p[0]

# man or zone behind the call, 2023-2025 (FTN labels sacks and scrambles; earlier Next Gen Stats labels do not)
E = d[d.season.between(2023, 2025) & d.defense_man_zone_type.isin(["MAN_COVERAGE", "ZONE_COVERAGE"])].copy()
E["man"] = (E.defense_man_zone_type == "MAN_COVERAGE").astype(float)
E["blf"] = E.bl.astype(float)
E["call"] = np.where(E.bl, "Blitz, ", "No blitz, ") + np.where(E.man == 1, "man", "zone")
MZ = ["No blitz, zone", "No blitz, man", "Blitz, zone", "Blitz, man"]
for i, k_ in enumerate(MZ[1:]):
    E[f"mz{i}"] = (E.call == k_).astype(float)
b, se, p = fe_ols(E, "epa", ["mz0", "mz1", "mz2", "ydstogo"], FE3)
for i, k_ in enumerate(MZ):
    g = E[E.call == k_]
    k = f"off.mz.{k_}"
    R[f"{k}.n"], R[f"{k}.share"], R[f"{k}.epa"] = len(g), len(g) / len(E), g.epa.mean()
    R[f"{k}.pressure"], R[f"{k}.sack"], R[f"{k}.explosive"] = g.pres.mean(), g.sack.mean(), g.expl.mean()
    if i > 0:
        R[f"{k}.adj"], R[f"{k}.p"] = b[i - 1], p[i - 1]
E["bman"], E["bzone"] = E.blf * E.man, E.blf * (1 - E.man)
b, se, p = fe_ols(E, "epa", ["bman", "bzone", "man", "ydstogo"], FE3)
R["off.cov.Man.edge"], R["off.cov.Man.p"], R["off.cov.Zone.edge"], R["off.cov.Zone.p"] = -b[0], p[0], -b[1], p[1]
R["off.cov.Man.blitz_rate"], R["off.cov.Zone.blitz_rate"] = E[E.man == 1].blf.mean(), E[E.man == 0].blf.mean()

# ------------------------------------------------------------------ 4f. Section 4.7 and Section 6: further equilibrium tests, written separately from equilibrium_tests.py
def logit_fit(X, y, lam=1e-6, iters=60):
    """Logistic regression by Newton-Raphson (IRLS) with an intercept and the same tiny ridge penalty as an
    unregularized fit (lam on the slopes), returning the coefficient vector (intercept first)."""
    Z = np.column_stack([np.ones(len(X)), X])
    beta = np.zeros(Z.shape[1])
    pen = np.full(Z.shape[1], lam)
    pen[0] = 0.0
    for _ in range(iters):
        eta = np.clip(Z @ beta, -35, 35)
        mu = 1 / (1 + np.exp(-eta))
        W = mu * (1 - mu)
        grad = Z.T @ (y - mu) - pen * beta
        H_ = (Z * W[:, None]).T @ Z + np.diag(pen)
        step = np.linalg.solve(H_, grad)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta


def logit_pred(beta, X):
    return 1 / (1 + np.exp(-np.clip(beta[0] + X @ beta[1:], -35, 35)))


def auc(y, s):
    """Area under the ROC curve as the Mann-Whitney probability that a random blitz outranks a random non-blitz."""
    r = stats.rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def onehot(frame, cols):
    """Dummy columns for each category except the first in sorted order (missing values are a category)."""
    out = []
    for c in cols:
        v = frame[c].astype(object).where(frame[c].notna(), "~missing").astype(str).to_numpy()
        levels = sorted(set(v))
        for lv in levels[1:]:
            out.append((v == lv).astype(float))
    return np.column_stack(out)


MAIN_PERS = {"11", "12", "21", "13", "10", "22", "20"}
pers = pd.Series([f"{int(r)}{int(t)}" if pd.notna(r) and pd.notna(t) else None for r, t in zip(d.n_rb, d.n_te)], index=d.index)
d["pers_grp"] = np.where(pers.isna(), None, np.where(pers.isin(MAIN_PERS), pers, "other"))
QBN = {"S": "Shotgun", "U": "Under center", "P": "Pistol"}
qbn = d.qb.map(QBN)
d["form_lab"] = np.where(d.is_empty == True, "Empty", qbn)  # noqa: E712  (every empty-backfield alignment is one group)
d["yl6"] = right_closed_bin(d.yardline_100.to_numpy(float), [0, 10, 20, 40, 60, 80, 100])
d["sd7"] = right_closed_bin(d.score_differential.to_numpy(float), [-100, -17, -9, -4, 3, 8, 16, 100])
d = d.sort_values(["game_id", "defteam", "play_id"]).reset_index(drop=True)
d["def_game"] = d.defteam + "_" + d.game_id
d["lag_bl"] = d.groupby("def_game").bl_f.shift()
d["lag_epa"] = d.groupby("def_game").epa.shift()
d["expl_f"], d["fd_f"] = d.expl.astype(float), d.fd.astype(float)

# 6.1 third down side by side (same offense, same game; one blitz term per situation)
for yv, nm in [("fd_f", "conv"), ("sack", "sack"), ("expl_f", "explosive")]:
    b, se, p = fe_ols(d, yv, [f"sp{i}" for i in range(7)] + ["ydstogo"], ["off_game", "cell"])
    for i, s_ in enumerate(SITS):
        if s_.startswith("3rd"):
            R[f"eq.third.{s_}.{nm}"], R[f"eq.third.{s_}.{nm}.p"] = b[i], p[i]
for s_ in ["3rd & 1-4", "3rd & 5-9", "3rd & 10+"]:
    g = d[d.sit == s_]
    R[f"eq.third.{s_}.n"], R[f"eq.third.{s_}.conv_rate"] = len(g), g.fd_f.mean()

# 6.2 serial correlation of each provider's own calls
for k, era in [("ngs", d.season <= 2021), ("ftn", d.season >= 2022)]:
    full = d[era].copy()
    g = full[full.lag_bl.notna()].copy()
    b, se, p = fe_ols(g, "bl_f", ["lag_bl", "ydstogo"], ["def_season", "cell"])
    R[f"eq.serial.{k}.ds"], R[f"eq.serial.{k}.ds.p"] = b[0], p[0]
    g["lag_won"] = g.lag_bl * (g.lag_epa < 0)
    b, se, p = fe_ols(g, "bl_f", ["lag_bl", "lag_won", "ydstogo"], ["def_season", "cell"])
    R[f"eq.serial.{k}.won"], R[f"eq.serial.{k}.won.p"] = b[1], p[1]
    b, se, p = fe_ols(g, "bl_f", ["lag_bl", "ydstogo"], ["def_game", "cell"], nested=("off_game", "def_game"))
    within, within_se = b[0], se[0]
    # placebo: the same 20 random shuffles (seed 2026, defense-games in sorted order, plays in game order)
    rng = np.random.default_rng(2026)
    keys, inv = np.unique(full.def_game.to_numpy(), return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(keys) + 1))
    vals = full.bl_f.to_numpy()
    est = []
    for _ in range(20):
        sh = vals.copy()
        for j in range(len(keys)):
            idx = order[bounds[j]:bounds[j + 1]]
            sh[idx] = rng.permutation(vals[idx])
        f_ = full.assign(bl_s=sh)
        f_["lag_s"] = f_.groupby("def_game").bl_s.shift()
        f_ = f_[f_.lag_s.notna()]
        est.append(fe_ols(f_, "bl_s", ["lag_s", "ydstogo"], ["def_game", "cell"], nested=("off_game", "def_game"))[0][0])
    R[f"eq.serial.{k}.within"], R[f"eq.serial.{k}.placebo"] = within, np.mean(est)
    R[f"eq.serial.{k}.z"] = (within - np.mean(est)) / within_se

CATS = ["sit", "yl6", "sd7", "qtr", "pers_grp", "form_lab"]


def loo_rate(frame):
    """The defense's blitz rate in its other games that season."""
    s_ = frame.groupby("def_season").bl_f.transform("sum") - frame.groupby(["def_season", "game_id"]).bl_f.transform("sum")
    n_ = frame.groupby("def_season").bl_f.transform("size") - frame.groupby(["def_season", "game_id"]).bl_f.transform("size")
    return (s_ / n_).fillna(frame.bl_f.mean())


# 6.2 pre-snap model of the FTN call, 2022-2025, each season predicted from the other three
F = d[d.season.between(2022, 2025) & d.lag_bl.notna()].copy()
F["loo"] = loo_rate(F)
XF = np.column_stack([onehot(F, CATS), F.ydstogo.clip(upper=20), F.loo, F.lag_bl])
yF = F.bl_f.to_numpy()
ph = np.zeros(len(F))
for yr in range(2022, 2026):
    te = (F.season == yr).to_numpy()
    ph[te] = logit_pred(logit_fit(XF[~te], yF[~te]), XF[te])
F["ph"] = ph
R["eq.pred.n"], R["eq.pred.auc"], R["eq.pred.auc_rate"] = len(F), auc(yF, ph), auc(yF, F.loo.to_numpy())
F["phc"] = (F.ph - F.ph.mean()) / 0.10
F["bxp"] = F.bl_f * F.phc
b, se, p = fe_ols(F, "epa", ["bl_f", "bxp", "phc", "ydstogo"], ["off_game", "cell"])
R["eq.pred.slope"], R["eq.pred.slope.p"] = -b[1], p[1]
q1, q2 = np.quantile(F.ph, [1 / 3, 2 / 3])
for lab, m in [("least", F.ph <= q1), ("middle", (F.ph > q1) & (F.ph <= q2)), ("most", F.ph > q2)]:
    g = F[m]
    b, se, p = fe_ols(g, "epa", ["bl_f", "ydstogo"], ["off_game", "cell"])
    R[f"eq.pred.{lab}.n"], R[f"eq.pred.{lab}.rate"], R[f"eq.pred.{lab}.edge"], R[f"eq.pred.{lab}.se"] = len(g), g.bl_f.mean(), -b[0], se[0]

# 6.3 out of sample: pick situation-by-score cells on 2016-2023, check on 2024-2026
d["sstate"] = np.where(d.score_differential <= -9, "T", np.where(d.score_differential >= 9, "L", "W"))
d["ocell"] = d.sit + "/" + d.sstate
TR, TE = d[d.season <= 2023], d[d.season >= 2024]
cell_rows = []
for c, g in TR.groupby("ocell"):
    if len(g) < 1000:
        continue
    b, se, p = fe_ols(g, "epa", ["p_one", "ydstogo"], FE3)
    gt = TE[TE.ocell == c]
    te_edge = -fe_ols(gt, "epa", ["p_one", "ydstogo"], FE3)[0][0] if len(gt) >= 300 else np.nan
    cell_rows.append((c, -b[0], p[0], te_edge))
cdf = pd.DataFrame(cell_rows, columns=["c", "tr", "p", "te"])
pick = set(cdf[(cdf.tr > 0) & (cdf.p < 0.10)].c)
R["eq.oos.cells"], R["eq.oos.picked"] = len(cdf), len(pick)
R["eq.oos.train_edge"] = cdf[cdf.c.isin(pick)].tr.iloc[0]
T2 = TE[TE.ocell.isin(set(cdf.c))].copy()
T2["inp"] = T2.ocell.isin(pick).astype(float)
T2["bp_"] = T2.p_one * T2.inp
b, se, p = fe_ols(T2[T2.inp == 1], "epa", ["p_one", "ydstogo"], FE3)
R["eq.oos.test_edge"], R["eq.oos.test_edge.ci_low"], R["eq.oos.test_edge.ci_high"] = -b[0], -b[0] - 1.96 * se[0], -b[0] + 1.96 * se[0]
R["eq.oos.test_n"] = int((T2.inp == 1).sum())
R["eq.oos.test_other"] = -fe_ols(T2[T2.inp == 0], "epa", ["p_one", "ydstogo"], FE3)[0][0]
R["eq.oos.diff.p"] = fe_ols(T2, "epa", ["p_one", "bp_", "ydstogo"], FE3)[2][1]
TRc = TR[TR.ocell.isin(set(cdf.c))]
R["eq.oos.rate_train_picked"], R["eq.oos.rate_test_picked"] = TRc[TRc.ocell.isin(pick)].p_one.mean(), T2[T2.inp == 1].p_one.mean()
R["eq.oos.rate_train_other"], R["eq.oos.rate_test_other"] = TRc[~TRc.ocell.isin(pick)].p_one.mean(), T2[T2.inp == 0].p_one.mean()
ok_ = cdf.te.notna()
R["eq.oos.cells_tested"] = int(ok_.sum())
R["eq.oos.corr"] = stats.pearsonr(cdf.tr[ok_], cdf.te[ok_])[0]
R["eq.oos.rank_corr"] = stats.spearmanr(cdf.tr[ok_], cdf.te[ok_])[0]

# 6.4 win probability, 4th quarter within 8 points
LT = d[(d.qtr == 4) & (d.score_differential.abs() <= 8) & d.wpa.notna()].copy()
LT["st"] = np.where(LT.score_differential > 0, "trails", np.where(LT.score_differential < 0, "leads", "tied"))
for k, g in [("all", LT), ("trails", LT[LT.st == "trails"]), ("tied", LT[LT.st == "tied"]), ("leads", LT[LT.st == "leads"])]:
    bw, sw, pw_ = fe_ols(g, "wpa", ["p_one", "ydstogo"], FE3)
    be, s_e, pe = fe_ols(g, "epa", ["p_one", "ydstogo"], FE3)
    R[f"eq.wp.{k}.n"], R[f"eq.wp.{k}.rate"] = len(g), g.p_one.mean()
    R[f"eq.wp.{k}.wpa"], R[f"eq.wp.{k}.wpa.p"] = -100 * bw[0], pw_[0]
    R[f"eq.wp.{k}.epa"], R[f"eq.wp.{k}.epa.p"] = -be[0], pe[0]
LT["bl_lead"], LT["bl_tied"] = LT.p_one * (LT.st == "leads"), LT.p_one * (LT.st == "tied")
R["eq.wp.lead_vs_trail.p"] = fe_ols(LT, "wpa", ["p_one", "bl_lead", "bl_tied", "ydstogo"], FE3)[2][1]

# 4.7 propensity weighting, 2016-2025, calls as charted
PW = d[d.season <= 2025].copy()
PW["lag_f"] = PW.lag_bl.fillna(PW.groupby("def_season").bl_f.transform("mean"))
PW["loo"] = loo_rate(PW)
PW["era22"] = (PW.season >= 2022).astype(int)
XP = np.column_stack([onehot(PW, CATS + ["era22"]), PW.ydstogo.clip(upper=20), PW.loo, PW.lag_f])
yP = PW.bl_f.to_numpy()
ps_ = logit_pred(logit_fit(XP, yP), XP)
R["eq.ps.n"], R["eq.ps.auc"] = len(PW), auc(yP, ps_)
keep = (ps_ >= 0.02) & (ps_ <= 0.98)
K = PW[keep].assign(ps=ps_[keep])
K["w"] = np.where(K.bl_f == 1, 1 / K.ps, 1 / (1 - K.ps))
B1, B0 = K[K.bl_f == 1], K[K.bl_f == 0]
R["eq.ps.edge"] = (B0.epa * B0.w).sum() / B0.w.sum() - (B1.epa * B1.w).sum() / B1.w.sum()
R["eq.ps.raw"] = B0.epa.mean() - B1.epa.mean()
# weighted least squares of EPA on the call, CRV1 by game (G/(G-1) * (n-1)/(n-k))
Kd = K[K.epa.notna()]
Xw = np.column_stack([np.ones(len(Kd)), Kd.bl_f])
wv, yv = Kd.w.to_numpy(), Kd.epa.to_numpy()
XtWX = (Xw * wv[:, None]).T @ Xw
bw = np.linalg.solve(XtWX, (Xw * wv[:, None]).T @ yv)
u = (Xw * (wv * (yv - Xw @ bw))[:, None])
gcodes = pd.factorize(Kd.game_id)[0]
Sg = np.zeros((gcodes.max() + 1, 2))
np.add.at(Sg, gcodes, u)
Gn, nn = gcodes.max() + 1, len(Kd)
Ainv = np.linalg.inv(XtWX)
Vc = Ainv @ (Sg.T @ Sg) @ Ainv * Gn / (Gn - 1) * (nn - 1) / (nn - 2)
R["eq.ps.se"] = np.sqrt(Vc[1, 1])
R["eq.ps.p"] = 2 * stats.t.sf(abs(bw[1] / R["eq.ps.se"]), Gn - 1)


def std_diff(col, weighted):
    a_, c_ = K[K.bl_f == 1], K[K.bl_f == 0]
    ma = (a_[col] * a_.w).sum() / a_.w.sum() if weighted else a_[col].mean()
    mc = (c_[col] * c_.w).sum() / c_.w.sum() if weighted else c_[col].mean()
    return (ma - mc) / np.sqrt((a_[col].var() + c_[col].var()) / 2)


R["eq.ps.smd_def.before"], R["eq.ps.smd_def.after"] = std_diff("loo", False), std_diff("loo", True)

# Appendix A
R["data.games"], R["data.reg.n"], R["data.post.n"] = d.game_id.nunique(), (d.season_type == "REG").sum(), (d.season_type == "POST").sum()
for yr, g in d.groupby("season"):
    R[f"data.season.{yr}.games"], R[f"data.season.{yr}.reg"], R[f"data.season.{yr}.post"] = g.game_id.nunique(), (g.season_type == "REG").sum(), (g.season_type == "POST").sum()


# ------------------------------------------------------------------ 4g. Section 7 decision matrix (situation x QB archetype), written separately from decision_matrix.py
def dm_fit(frame):
    """Cell blitz terms (situation x archetype) and situation blitz terms, each in its own model; returns one row per cell."""
    frame = frame.copy()
    cols, keys = [], []
    for i, s_ in enumerate(SITS):
        for j, a_ in enumerate(ARCH):
            m = ((frame.sit == s_) & (frame.arch == a_)).to_numpy()
            if m.sum() > 1 and frame.p_one[m].std() > 0:
                frame[f"dc{i}_{j}"] = m * frame.p_one
                cols.append(f"dc{i}_{j}")
                keys.append((s_, a_))
    kj = []
    bc, sc_, pc_ = fe_ols(frame, "epa", cols + ["ydstogo"], FE3, kept=kj)
    keys = [keys[j] for j in kj if j < len(keys)]
    scols = []
    for i, s_ in enumerate(SITS):
        if (frame.sit == s_).any():
            frame[f"dsit{i}"] = (frame.sit == s_) * frame.p_one
            scols.append((s_, f"dsit{i}"))
    ks = []
    bs, ss, ps = fe_ols(frame, "epa", [c for _, c in scols] + ["ydstogo"], FE3, kept=ks)
    sedge = {scols[j][0]: -bs[n] for n, j in enumerate(ks) if j < len(scols)}  # a filter can leave a situation with no usable blitz term
    out = []
    for n, (s_, a_) in enumerate(keys):
        m = (frame.sit == s_) & (frame.arch == a_)
        out.append({"s": s_, "a": a_, "edge": -bc[n], "se": sc_[n], "p": pc_[n], "sit_edge": sedge.get(s_, np.nan), "eb": frame.p_one[m].sum()})
    return pd.DataFrame(out)


def dsl(dev, se):
    """DerSimonian-Laird between-cell variance."""
    w = 1 / se ** 2
    mu = (w * dev).sum() / w.sum()
    Q = (w * (dev - mu) ** 2).sum()
    return max(0.0, (Q - (len(dev) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))


DMm = dm_fit(d[d.season >= 2022])  # the matrix uses 2022-2026, where FTN charted every play
t2 = dsl(DMm.edge - DMm.sit_edge, DMm.se)
DMm["w"] = t2 / (t2 + DMm.se ** 2)
DMm["shr"] = DMm.w * DMm.edge + (1 - DMm.w) * DMm.sit_edge
mm_ = len(DMm)
rk = DMm.p.rank(method="first").astype(int)
qv = np.ones(mm_)
srt_i = np.argsort(DMm.p.to_numpy(), kind="mergesort")
running = 1.0
for pos in range(mm_ - 1, -1, -1):
    idx = srt_i[pos]
    running = min(running, DMm.p.iloc[idx] * mm_ / (pos + 1))
    qv[idx] = running
DMm["q"] = qv
R["dm.tau"] = np.sqrt(t2)
for r in DMm.itertuples():
    R[f"dm.{r.s}.{r.a}.edge"], R[f"dm.{r.s}.{r.a}.se"] = r.edge, r.se
for s_, g in DMm.groupby("s"):
    assert t2 > 0 or np.ptp(g.shr) < 1e-12  # with no between-cell variance every cell equals its situation's edge
    R[f"dm.{s_}.shrunk"] = g.shr.iloc[0]
R["dm.firm"] = int(((DMm.q < 0.10) & (DMm.eb >= 150)).sum())
# filtered matrices: departures of filtered cells from the main matrix's own cell edge, pooled
main_edge = {(r.s, r.a): r.edge for r in DMm.itertuples()}
form_grp = np.where(d.form_lab == "Empty", "E", np.where(d.form_lab == "Under center", "U", np.where(d.form_lab.isin(["Shotgun", "Pistol"]), "S", "-")))
score_grp = np.where(d.score_differential <= -9, "T", np.where(d.score_differential >= 9, "L", "W"))
devs, ses = [], []
for fo in ["All", "U", "S", "E"]:
    for sc in ["All", "T", "W", "L"]:
        if fo == "All" and sc == "All":
            continue
        m = ((form_grp == fo) | (fo == "All")) & ((score_grp == sc) | (sc == "All"))
        g = dm_fit(d[m & (d.season >= 2022)])
        devs += list(g.edge - [main_edge[(a, b_)] for a, b_ in zip(g.s, g.a)])
        ses += list(g.se)
R["dm.tau_f"] = np.sqrt(dsl(np.array(devs), np.array(ses)))

# ------------------------------------------------------------------ 4h. the lead sample, 2022-2026 on FTN's own calls, written separately from lead_sample.py
FT = d[d.season >= 2022].copy()
FT["succ_f"] = (FT.epa > 0).astype(float)
CELL2, GAME2 = FE3, ["off_game", "cell"]

# provider check: the effect of a blitz on the 2022 plays both charted, FTN's call vs the translated count
CK = FT[(FT.season == 2022) & (FT.ngs_rushers_2022 > 0)].copy()
CK["n7"] = CK.ngs_rushers_2022.clip(upper=7).astype(int)
CK["tr"] = CK.n7.map(CK.groupby("n7").bl_f.mean())
Zc = sp.hstack([sp.csr_matrix((np.ones(len(CK)), (np.arange(len(CK)), pd.factorize(CK[c])[0]))) for c in CELL2] + [sp.csr_matrix(CK[["ydstogo"]].to_numpy(float))]).tocsr()
ZZ = (Zc.T @ Zc).toarray()
ZZp = np.linalg.pinv(ZZ, hermitian=True)


def leftover(v):
    """What remains of a column after the fixed effects and yards to go are taken out (every play kept)."""
    return v - Zc @ (ZZp @ (Zc.T @ v))


rF, rT = leftover(CK.bl_f.to_numpy()), leftover(CK.tr.to_numpy())
gk = pd.Series(CK.game_id.to_numpy())
for nm, col in [("sack", "sack"), ("success", "succ_f"), ("epa", "epa"), ("explosive", "expl_f")]:
    ry = leftover(CK[col].to_numpy(float))
    bF, bT = rF @ ry / (rF @ rF), rT @ ry / (rT @ rT)
    # each game's contribution to the difference between the two slopes
    part = rT * (ry - bT * rT) / (rT @ rT) - rF * (ry - bF * rF) / (rF @ rF)
    by_game = pd.Series(part).groupby(gk).sum()
    sg = np.sqrt((by_game ** 2).sum() * len(by_game) / (len(by_game) - 1))
    k = f"lead.check.{nm}"
    R[f"{k}.ftn"], R[f"{k}.ngs"], R[f"{k}.gap"], R[f"{k}.ci_low"], R[f"{k}.ci_high"] = bF, bT, bT - bF, bT - bF - 1.96 * sg, bT - bF + 1.96 * sg
for lab, m in [("std", (CK.rushers == 4) & (CK.n_blitzers == 0)), ("blitz", CK.rushers >= 5)]:
    for lab2, m2 in [("ngs5", CK.ngs_rushers_2022 >= 5), ("ngs4", CK.ngs_rushers_2022 <= 4)]:
        R[f"lead.dis.{lab}.{lab2}.sack"], R[f"lead.dis.{lab}.{lab2}.n"] = CK[m & m2].sack.mean(), int((m & m2).sum())
f25 = FT[FT.season <= 2025]
R["lead.s25.sack_blitz"], R["lead.s25.sack_no_blitz"] = f25[f25.bl].sack.mean(), f25[~f25.bl].sack.mean()

# situations and third down
SPT = [f"bs{i}" for i in range(7)]
for sk, fes in [("a", CELL2), ("c", GAME2)]:
    b, se, p = fe_ols(FT, "epa", SPT + ["ydstogo"], fes)
    for i, s_ in enumerate(SITS):
        R[f"lead.sit.{sk}.{s_}.edge"], R[f"lead.sit.{sk}.{s_}.p"] = -b[i], p[i]
for yv, nm in [("fd_f", "conv"), ("sack", "sack"), ("expl_f", "explosive")]:
    b, se, p = fe_ols(FT, yv, SPT + ["ydstogo"], GAME2)
    for i, s_ in enumerate(SITS):
        R[f"lead.sit.c.{s_}.{nm}"], R[f"lead.sit.c.{s_}.{nm}.p"] = b[i], p[i]
R["lead.up.third_long.sack"], R["lead.up.first_down.conv"] = R["lead.sit.c.3rd & 10+.sack"], R["lead.sit.c.1st down.conv"]  # the same effects, printed without a sign
for s_, g in FT.groupby("sit"):
    R[f"lead.sit.{s_}.n"], R[f"lead.sit.{s_}.conv_rate"] = len(g), g.fd_f.mean()

# win probability, 4th quarter within 8 points
L2 = LT[LT.season >= 2022].copy()
for k, g in [("all", L2), ("trails", L2[L2.st == "trails"]), ("tied", L2[L2.st == "tied"]), ("leads", L2[L2.st == "leads"])]:
    bw_, _, pw2 = fe_ols(g, "wpa", ["bl_f", "ydstogo"], CELL2)
    be_, _, pe2 = fe_ols(g, "epa", ["bl_f", "ydstogo"], CELL2)
    R[f"lead.wp.{k}.n"], R[f"lead.wp.{k}.rate"] = len(g), g.bl_f.mean()
    R[f"lead.wp.{k}.wpa"], R[f"lead.wp.{k}.wpa.p"], R[f"lead.wp.{k}.epa"], R[f"lead.wp.{k}.epa.p"] = -100 * bw_[0], pw2[0], -be_[0], pe2[0]
R["lead.wp.lead_vs_trail.p"] = fe_ols(L2, "wpa", ["bl_f", "bl_lead", "bl_tied", "ydstogo"], CELL2)[2][1]

# propensity weighting, 2022-2025
P2 = FT[FT.season <= 2025].copy()
P2["lag_f"] = P2.lag_bl.fillna(P2.groupby("def_season").bl_f.transform("mean"))
P2["loo"] = loo_rate(P2)
X2 = np.column_stack([onehot(P2, CATS), P2.ydstogo.clip(upper=20), P2.loo, P2.lag_f])
s2 = logit_pred(logit_fit(X2, P2.bl_f.to_numpy()), X2)
ok2 = (s2 >= 0.02) & (s2 <= 0.98)
P2, s2 = P2[ok2], s2[ok2]
t2_, e2_ = P2.bl_f.to_numpy(), P2.epa.to_numpy()
w2 = np.where(t2_ == 1, 1 / s2, 1 / (1 - s2))
m1, m0 = np.average(e2_[t2_ == 1], weights=w2[t2_ == 1]), np.average(e2_[t2_ == 0], weights=w2[t2_ == 0])
inf2 = np.where(t2_ == 1, w2 * (e2_ - m1) / w2[t2_ == 1].sum(), -w2 * (e2_ - m0) / w2[t2_ == 0].sum())
bg2 = pd.Series(inf2).groupby(P2.game_id.to_numpy()).sum()
G2, n2 = len(bg2), len(P2)
R["lead.ps.n"], R["lead.ps.edge"], R["lead.ps.raw"] = int(ok2.size), m0 - m1, e2_[t2_ == 0].mean() - e2_[t2_ == 1].mean()
R["lead.ps.se"] = np.sqrt((bg2 ** 2).sum() * G2 / (G2 - 1) * (n2 - 1) / (n2 - 2))
R["lead.ps.p"] = 2 * stats.t.sf(abs(R["lead.ps.edge"] / R["lead.ps.se"]), G2 - 1)

# joint look model, 2022-2025
S2 = S[S.season >= 2022]
cols2 = [np.ones(len(S2)), S2.bl.astype(float).to_numpy()]
cols2 += [(S2[v] == lev).astype(float).to_numpy() for v, lev in looks]
cols2 += [((S2[v] == lev) & S2.bl).astype(float).to_numpy() for v, lev in looks]
cols2 += [(S2[v] == lev).astype(float).to_numpy() for v in ["ddg", "season"] for lev in sorted(S2[v].unique())[1:]]
b, se, p = cluster_ols(S2.epa.to_numpy(), np.column_stack(cols2), S2.game_id.to_numpy(), "statsmodels")
for i, lab in [(1, "Baseline: shotgun/pistol, spread, nickel")] + [(2 + len(looks) + n, lev) for n, (_, lev) in enumerate(looks)]:
    R[f"lead.joint.{lab}.edge"], R[f"lead.joint.{lab}.se"], R[f"lead.joint.{lab}.p"] = -b[i], se[i], p[i]

# quarterback controls, archetypes and slopes
for sk, fes in SPECS.items():
    b, se, p = fe_ols(FT, "epa", ["bl_f", "ydstogo"], fes)
    R[f"lead.qb.{sk}.edge"], R[f"lead.qb.{sk}.p"] = -b[0], p[0]
b, se, p = fe_ols(FT, "epa", ["bl_f"] + [f"bx{i}" for i in range(1, 5)] + ["ydstogo"], GAME2)
for i, k in enumerate(ARCH):
    R[f"lead.qb.{k}.edge"], R[f"lead.qb.{k}.se"], R[f"lead.qb.{k}.p"] = -b[i], se[i], p[i]
C2 = FT[FT.mob_c.notna() & FT.ttt_c.notna()].copy()
C2["bm"], C2["bt"] = C2.bl_f * C2.mob_c, C2.bl_f * C2.ttt_c
b, se, p = fe_ols(C2, "epa", ["bl_f", "bm", "bt", "ydstogo"], GAME2)
for i, k in [(1, "mob"), (2, "ttt")]:
    R[f"lead.qb.{k}.edge"], R[f"lead.qb.{k}.se"], R[f"lead.qb.{k}.p"] = -b[i], se[i], p[i]

# 6.5 many comparisons over the subgroup tests, from the p-values recomputed above
MCK = ([f"lead.sit.c.{s_}.p" for s_ in SITS] + [k for k in R if k.startswith("lead.joint.") and k.endswith(".p")]
       + [f"rush_model.a.{k}.p" for k in ["sim", "five", "six", "d8"]] + [f"off.design.{k}.p" for k in DESIGNS]
       + [f"lead.qb.{k}.p" for k in ARCH] + ["lead.qb.mob.p", "lead.qb.ttt.p"])
pv = [(R[k], k) for k in MCK]
m_ = len(pv)
srt = sorted(pv)
bhq, holm = {}, {}
run = 1.0
for i in range(m_ - 1, -1, -1):  # step-up: q_i = min over j >= i of p_j * m / j
    run = min(run, srt[i][0] * m_ / (i + 1))
    bhq[srt[i][1]] = run
run = 0.0
for i in range(m_):  # step-down: max over j <= i of p_j * (m - j + 1)
    run = max(run, min(1.0, srt[i][0] * (m_ - i)))
    holm[srt[i][1]] = run
R["eq.mc.m"], R["eq.mc.raw05"] = m_, sum(p_ < 0.05 for p_, _ in pv)
R["eq.mc.bh10"], R["eq.mc.bh05"], R["eq.mc.holm05"] = sum(v < 0.10 for v in bhq.values()), sum(v < 0.05 for v in bhq.values()), sum(v < 0.05 for v in holm.values())
for k in MCK:
    R[f"eq.mc.q.{k}"], R[f"eq.mc.holm.{k}"] = bhq[k], holm[k]



# ------------------------------------------------------------------ 4j. Sections 8 and 9, what a team can use, written separately from team_value.py
b, se, p = fe_ols(FT, "epa", ["bl_f", "ydstogo"], CELL2)
faced = len(FT) / len(FT[["game_id", "defteam"]].drop_duplicates())
R["team.value.dropbacks"], R["team.value.more"] = faced, faced / 10
R["team.value.game"], R["team.value.season"] = -b[0] * faced / 10, -b[0] * faced / 10 * 17
R["team.value.ci_low"], R["team.value.ci_high"] = (-b[0] - 1.96 * se[0]) * faced / 10, (-b[0] + 1.96 * se[0]) * faced / 10
for yv, nm in [("sack", "sack"), ("expl_f", "explosive"), ("fd_f", "conv")]:
    R[f"team.trade.{nm}"] = fe_ols(FT, yv, ["bl_f", "ydstogo"], CELL2)[0][0]
for s_, g in FT.groupby("sit"):
    R[f"team.sit.{s_}.rate"] = g.bl.mean()
b, se, p = fe_ols(FT, "epa", SPT + ["ydstogo"], GAME2)
for i, s_ in enumerate(SITS):
    R[f"lead.sit.c.{s_}.ci_low"], R[f"lead.sit.c.{s_}.ci_high"] = -b[i] - 1.96 * se[i], -b[i] + 1.96 * se[i]

# do blitz splits repeat? EPA with offense, defense, cell and yards to go taken out (every play kept)
Zt = sp.hstack([sp.csr_matrix((np.ones(len(FT)), (np.arange(len(FT)), pd.factorize(FT[c])[0]))) for c in CELL2] + [sp.csr_matrix(FT[["ydstogo"]].to_numpy(float))]).tocsr()
coef_t = np.linalg.lstsq((Zt.T @ Zt).toarray(), Zt.T @ FT.epa.to_numpy(float), rcond=1e-11)[0]
FT["adj"] = FT.epa.to_numpy(float) - Zt @ coef_t


def unit_gains(frame, unit, need):
    """{(unit, season): (gain from blitzing, sampling variance)} for units with at least `need` blitzes."""
    out = {}
    for key, g in frame.groupby([unit, "season"]):
        y1, y0 = g.adj[g.bl].to_numpy(), g.adj[~g.bl].to_numpy()
        if len(y1) >= need and len(y0) > 1:
            out[key] = (y0.mean() - y1.mean(), y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
    return out


def put_corr(key, pairs):
    x, y = np.array(pairs, float).T
    r_ = np.corrcoef(x, y)[0, 1]
    half = 1.96 / np.sqrt(len(x) - 3)
    R[key], R[key + ".n"] = r_, len(x)
    R[key + ".ci_low"], R[key + ".ci_high"] = np.tanh(np.arctanh(r_) - half), np.tanh(np.arctanh(r_) + half)


def cochran(gv, tau):
    w = 1 / (gv[:, 1] + tau ** 2)
    return (w * gv[:, 0] ** 2).sum() - (w * gv[:, 0]).sum() ** 2 / w.sum()


for lab, unit in [("Defenses", "defteam"), ("Offenses", "posteam"), ("Quarterbacks", "passer_id")]:
    g = FT[FT[unit].notna()]
    rt_ = {k: v.bl.mean() for k, v in g.groupby([unit, "season"]) if len(v) >= 200}
    put_corr(f"team.rep.{lab}.rate_year", [(v, rt_[(u, y + 1)]) for (u, y), v in rt_.items() if (u, y + 1) in rt_])
    ga = unit_gains(g, unit, 60)
    put_corr(f"team.rep.{lab}.gain_year", [(v[0], ga[(u, y + 1)][0]) for (u, y), v in ga.items() if (u, y + 1) in ga])
    odd, even = unit_gains(g[g.week % 2 == 1], unit, 30), unit_gains(g[g.week % 2 == 0], unit, 30)
    put_corr(f"team.rep.{lab}.gain_half", [(odd[k][0], even[k][0]) for k in odd if k in even])
    gv = np.array(list(ga.values()))
    R[f"team.spread.{lab}.p"] = stats.chi2.sf(cochran(gv, 0), len(gv) - 1)
    lo_, hi_, target = 0.0, 1.0, stats.chi2.ppf(0.025, len(gv) - 1)
    for _ in range(80):  # bisection: the spread at which Q falls to the lower end of its 95% range
        mid = (lo_ + hi_) / 2
        lo_, hi_ = (mid, hi_) if cochran(gv, mid) > target else (lo_, mid)
    R[f"team.spread.{lab}.high"], R[f"team.spread.{lab}.share"] = lo_, lo_ ** 2 / (lo_ ** 2 + gv[:, 1].mean())
qh = {}
for key, g in FT[FT.passer_id.notna()].groupby(["passer_id", "season"]):
    cells_ = [g.epa[(g.bl == v) & (g.week % 2 == h_)] for v in (True, False) for h_ in (1, 0)]
    if min(len(c) for c in cells_) >= 30:
        qh[key] = [c.mean() for c in cells_]  # blitz odd, blitz even, other odd, other even
qh = np.array(list(qh.values()))
R["team.qb.blitz"] = np.corrcoef(qh[:, 0], qh[:, 1])[0, 1]
R["team.qb.other"] = (np.corrcoef(qh[:, 2], qh[:, 1])[0, 1] + np.corrcoef(qh[:, 3], qh[:, 0])[0, 1]) / 2

# simulated pressure, 2022-2025
T5 = FT[FT.season <= 2025].copy()
four_ = T5.rushers == 4
T5["k_sim"], T5["k_std"] = (four_ & (T5.n_blitzers > 0)).astype(float), (four_ & ~(T5.n_blitzers > 0)).astype(float)
T5["k_five"], T5["k_six"], T5["k_d8"] = (T5.rushers == 5).astype(float), (T5.rushers >= 6).astype(float), (T5.rushers <= 3).astype(float)
RTS = ["k_sim", "k_five", "k_six", "k_d8", "ydstogo"]
for yv, nm in [("pres", "pressure"), ("sack", "sack"), ("fd_f", "conv"), ("expl_f", "explosive"), ("succ_f", "success"), ("epa", "epa")]:
    if nm != "epa":
        b, se, p = fe_ols(T5, yv, RTS, CELL2)
        R[f"team.sim.sim.{nm}"], R[f"team.sim.sim.{nm}.p"], R[f"team.sim.five.{nm}"], R[f"team.sim.five.{nm}.p"] = b[0], p[0], b[1], p[1]
    b, se, p = fe_ols(T5, yv, ["k_sim", "k_std", "k_six", "k_d8", "ydstogo"], CELL2)
    R[f"team.simfive.{nm}"], R[f"team.simfive.{nm}.p"] = b[0], p[0]
by_team = T5.groupby("defteam").k_sim.sum().sort_values()
R["team.sim.plays"], R["team.sim.top5_share"], R["team.sim.share"] = T5.k_sim.sum(), by_team.iloc[-5:].sum() / T5.k_sim.sum(), T5.k_sim.mean()
N5 = T5[~T5.defteam.isin(by_team.index[-5:])]
R["team.sim.no5.pressure"] = fe_ols(N5, "pres", RTS, CELL2)[0][0]
b, se, p = fe_ols(N5, "epa", RTS, CELL2)
R["team.sim.no5.epa"], R["team.sim.no5.epa.p"] = b[0], p[0]
R["team.sim.2023.epa"] = fe_ols(T5[T5.season == 2023], "epa", RTS, CELL2)[0][0]

# how drives end
fdr = FT.fixed_drive_result
FT["end_td"] = (fdr == "Touchdown").astype(float)
FT["end_net"] = 7.0 * (fdr == "Touchdown") + 3.0 * (fdr == "Field goal") - 7.0 * (fdr == "Opp touchdown") - 2.0 * (fdr == "Safety")
FT["yard"] = FT.yardline_100.astype(int)
for yv, nm in [("end_td", "td"), ("end_net", "net")]:
    b, se, p = fe_ols(FT, yv, ["bl_f", "ydstogo"], CELL2 + ["yard"])
    R[f"team.drive.All.{nm}"], R[f"team.drive.All.{nm}.p"] = b[0], p[0]
    b, se, p = fe_ols(FT, yv, SPT + ["ydstogo"], CELL2 + ["yard"])
    for i, s_ in enumerate(SITS):
        R[f"team.drive.{s_}.{nm}"], R[f"team.drive.{s_}.{nm}.p"] = b[i], p[i]
R["team.drive.up.all"], R["team.drive.up.first"] = R["team.drive.All.td"], R["team.drive.1st down.td"]

# opponents: quality and front measured in the other games of the season, on plays without a blitz
for nm, unit, meas, outs in [("off", "off_season", "epa", ["epa", "sack"]), ("front", "def_season", "pres", ["epa"])]:
    nb_ = T5[~T5.bl & T5[meas].notna()]
    tot_, cnt_ = nb_.groupby(unit)[meas].sum(), nb_.groupby(unit)[meas].count()
    gs_, gc_ = nb_.groupby([unit, "game_id"])[meas].sum(), nb_.groupby([unit, "game_id"])[meas].count()
    ug = pd.MultiIndex.from_frame(T5[[unit, "game_id"]])
    val = (T5[unit].map(tot_).to_numpy() - gs_.reindex(ug).fillna(0).to_numpy()) / (T5[unit].map(cnt_).to_numpy() - gc_.reindex(ug).fillna(0).to_numpy())
    g = T5.assign(mv=val)
    g = g[g.mv.notna()]
    one = g.groupby(["game_id", "defteam"]).mv.first()
    g = g.assign(mv=(g.mv - one.mean()) / one.std())
    g["bmv"] = g.bl_f * g.mv
    for yv in outs:
        b, se, p = fe_ols(g, yv, ["bl_f", "bmv", "mv", "ydstogo"], CELL2)
        R[f"team.opp.{nm}.{yv}"], R[f"team.opp.{nm}.{yv}.p"] = (-b[1] if yv == "sack" else b[1]), p[1]


# ------------------------------------------------------------------ 5. compare with the paper
def e3(x):
    s = f"{x:+.3f}"
    if s in ("+0.000", "-0.000"):
        return "0.000"
    return s.replace("+", "") if x < 0 else s


FMT = {"pct1": lambda x: f"{100 * x:.1f}%", "pct0": lambda x: f"{100 * x:.0f}%", "e3": e3, "f3": lambda x: f"{x:.3f}",
       "f2": lambda x: f"{x:.2f}", "f1": lambda x: f"{x:.1f}", "int": lambda x: f"{int(round(x)):,}", "pval": lambda x: "<0.001" if x < 0.001 else f"{x:.3f}",
       "pts1": lambda x: f"{100 * x:+.1f}" if round(100 * x, 1) else "0.0", "up1": lambda x: f"{100 * x:.1f}", "less3": lambda x: f"{-x:.3f}"}
for k_ in ["edge", "ci_low", "ci_high"]:  # the abstract prints these edges without a sign, as "N fewer expected points"
    R[f"abs.one.{k_}"] = R[f"def.era.one.{k_}"]
    R[f"abs.ftn.{k_}"] = R[f"def.era.ftn.{k_}"]
for k_ in ["rush_model.a.sim", "rush_model.a.five", "rush_model.a.sim_vs_five"]:  # the same estimates, printed as "N fewer"
    R[f"{k_}.fewer"] = R[f"{k_}.epa"]
claims = pd.read_csv(CLAIMS_CSV, dtype={"printed": str})
out = []
for c in claims.itertuples():
    got = R.get(c.key, np.nan)
    shown = FMT[c.fmt](got) if pd.notna(got) else "not recomputed"
    out.append({"section": c.section, "key": c.key, "paper_says": c.printed, "recomputed": shown,
                "status": "PASS" if shown == c.printed else "FAIL", "paper_value": c.value, "recomputed_value": got})
rep = pd.DataFrame(out)
ex = pd.read_csv(EXAMPLES_CSV)
best = prof.sort_values("dropbacks").drop_duplicates(["season", "name"], keep="last").set_index(["season", "name"]).arch
for e in ex.itertuples():
    got = best.get((e.season, e.qb_name), "missing")
    rep.loc[len(rep)] = {"section": "4. Quarterback controls (examples)", "key": f"label.{e.qb_name}.{e.season}", "paper_says": e.archetype,
                         "recomputed": got, "status": "PASS" if got == e.archetype else "FAIL", "paper_value": np.nan, "recomputed_value": np.nan}
rep.to_csv("factcheck_report.csv", index=False)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 70)
print("\n", rep.groupby(["section", "status"]).size().unstack(fill_value=0))
bad = rep[rep.status != "PASS"]
print(f"\n{(rep.status == 'PASS').sum()} of {len(rep)} numbers and labels match the paper exactly.")
if len(bad):
    print("\nMismatches (look at paper_value vs recomputed_value: a last-digit rounding difference is not an error in substance):")
    print(bad[["key", "paper_says", "recomputed", "paper_value", "recomputed_value"]].to_string(index=False))

# ------------------------------------------------------------------ 6. outside checks (published by others; expect close, not exact)
print("\nOutside checks against published figures (close agreement expected, not exact: charting gets revised and samples differ)")
FTN_PUBLISHED = {  # FTN, "2024 Blitz Rates: The Blitz is Back!", https://ftnfantasy.com/?p=157159 (regular season, 5+ rushers)
    2024: {"DET": 37.1, "MIN": 38.8, "NYG": 32.4, "KC": 34.4, "JAX": 16.3, "GB": 18.6, "NYJ": 27.6, "ARI": 24.2},
    2023: {"DET": 29.9, "MIN": 50.7, "NYG": 48.8, "KC": 26.4, "JAX": 27.7, "GB": 26.0, "NYJ": 16.4, "ARI": 15.1}}
reg = d[d.season_type == "REG"]
rows = []
for yr, teams in FTN_PUBLISHED.items():
    for tm, pub in teams.items():
        ours = 100 * reg[(reg.season == yr) & (reg.defteam == tm)].bl.mean()
        rows.append({"season": yr, "team": tm, "FTN published %": pub, "this data %": round(ours, 1), "difference (pts)": round(ours - pub, 1)})
print(pd.DataFrame(rows).to_string(index=False))
print(f"Tua Tagovailoa 2023 Next Gen Stats time to throw: {R['qb.check.tua_2023_ttt']:.2f} s "
      "(ESPN: 2.36 s, fastest in the NFL; https://global.espn.com/nfl/story/_/id/39493805/four-ways-dolphins-qb-tua-tagovailoa-improve-2024)")
