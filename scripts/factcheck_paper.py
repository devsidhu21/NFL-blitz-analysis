"""Fact-check every number in the paper draft "When to Send Pressure" against the public raw data.

What it does
  1. Downloads the raw nflverse files it needs (play-by-play, FTN charting, participation, Next Gen Stats passing)
     from https://github.com/nflverse/nflverse-data/releases into ./nflverse_data (skipped if already there).
  2. Rebuilds the dropback data set from scratch. This code is written separately from the analysis scripts
     (it shares no code with them) so that a mistake in one is unlikely to be repeated in the other.
  3. Recomputes each number printed in the paper (including the one-definition translation in Sections 1.5 and 3.7-3.8), looks it up by its key in paper_claims.csv,
     formats it the way the paper does, and marks it PASS if the printed text matches exactly.
  4. Checks the example quarterback-season labels named in Section 4.2 (paper_claims_qb_examples.csv).
  5. Writes factcheck_report.csv (one row per number) and prints a summary.

Run:  python factcheck_paper.py [paper_claims.csv] [paper_claims_qb_examples.csv]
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
            "first_down", "touchdown", "interception", "fumble_lost", "sack", "yards_gained", "passer_id", "passer", "rusher_id"]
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
                     "was_pressure", "time_to_throw", "defense_coverage_type"]]
        x = x.merge(part, on=["game_id", "play_id"], how="left")
    else:
        for c in ["n_rb", "n_te", "dbs", "number_of_pass_rushers", "was_pressure", "time_to_throw", "defense_coverage_type"]:
            x[c] = np.nan
        x["offense_formation"] = None
    if season >= 2022:
        ftn = pd.read_parquet(fetch("ftn_charting", f"ftn_charting_{season}.parquet"),
                              columns=["nflverse_game_id", "nflverse_play_id", "n_pass_rushers", "n_blitzers", "qb_location",
                                       "n_offense_backfield", "is_play_action", "is_screen_pass"])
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

# ------------------------------------------------------------------ 3. results by look (2016-2025, personnel and formation known)
S = d[(d.season <= 2025) & d.n_rb.notna() & d.dbs.notna() & d.qb.notna()].copy()
wr = 5 - S.n_rb - S.n_te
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
    return b, se, p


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
prof["arch"] = np.where((prof.dropbacks < 150) | prof.ttt.isna(), ARCH[4],
                        np.where(is_mob, np.where(is_quick, ARCH[2], ARCH[3]), np.where(is_quick, ARCH[0], ARCH[1])))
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


def fe_ols(frame, y, xcols, fes, cluster="game_id", nested=("off_game",)):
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
            g, info = cg(ZtZ, rhs, rtol=1e-14, atol=0.0, maxiter=50000, M=pre)
        except TypeError:  # older scipy
            g, info = cg(ZtZ, rhs, tol=1e-14, atol=0.0, maxiter=50000, M=pre)
        M[:, j] -= Z @ g
    yv, X = M[:, 0], M[:, 1:]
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


# ------------------------------------------------------------------ 5. compare with the paper
def e3(x):
    s = f"{x:+.3f}"
    return s.replace("+", "") if x < 0 else s


FMT = {"pct1": lambda x: f"{100 * x:.1f}%", "pct0": lambda x: f"{100 * x:.0f}%", "e3": e3, "f3": lambda x: f"{x:.3f}",
       "f2": lambda x: f"{x:.2f}", "int": lambda x: f"{int(round(x)):,}", "pval": lambda x: "<0.001" if x < 0.001 else f"{x:.3f}",
       "pts1": lambda x: f"{100 * x:+.1f}"}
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
