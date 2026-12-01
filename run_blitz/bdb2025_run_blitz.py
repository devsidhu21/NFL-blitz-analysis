# %% [markdown]
# # Finding blitzes on run plays with Big Data Bowl tracking data
#
# **Why.** Public charting (FTN, Next Gen Stats participation) records blitzes only on pass plays. A defense calls its blitz before the snap,
# without knowing whether the offense will run or pass, so the payoff that matters is over *all* plays.
#
# **Approach.** On pass plays, PFF labels every defender who rushed (`wasInitialPassRusher`). A model learns to predict that label from
# information a defender shows **before he can react to the play**: where he lines up, how he moves just before the snap, and his first
# tenth of a second after it. Human reaction time is about 0.2 s, so nothing in that window can be a response to run or pass. The same model is
# then applied to run plays to estimate how many defenders were sent, and from that the probability the defense called a 5+ rusher blitz,
# the paper's definition.
#
# **Why not just "who ran at the line"?** On one real game tested earlier, linebackers on run plays started toward the line within 0.3 s,
# as fast as blitzers. After about 0.2 s, movement mostly reflects the defense reading the play, not the call.
#
# **Checks built in.**
# 1. Out-of-sample accuracy on pass plays, grouped by game so no game is in both training and testing.
# 2. The same accuracy on **play-action** passes, where defenders see a run fake: if the model holds up there, run-like action is not fooling it.
# 3. Blitz rates on runs vs passes in the same down and distance should be similar, because both sides call plays before the snap.
# 4. The window can be widened (0 to 0.5 s) to show how much later movement would distort the run estimates.
# 5. The blitz effect on **pass** plays is estimated twice, with PFF's true count and with the model's probability.
#    If the two agree, the same method can be trusted on runs.
#
# **How to run.** On Kaggle: competition page → Code → New Notebook → File → Import Notebook → this file → Run All.
# Locally: set the `BDB_DIR` environment variable (or edit the first code cell) to the folder with `plays.csv` and the tracking files.
# About 10-20 minutes, mostly reading the nine tracking files.
#
# **Output.** `bdb_run_blitz_results.zip`: one row per play with the estimated number of rushers and blitz probability, plus every table below.

# %%
import glob
import os
import zipfile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)
CANDIDATES = [os.environ.get("BDB_DIR", ""), "/kaggle/input/nfl-big-data-bowl-2025", "nfl-big-data-bowl-2025", "."]
DATA_DIR = next((p for p in CANDIDATES if p and os.path.exists(os.path.join(p, "plays.csv"))), None)
assert DATA_DIR, "Could not find plays.csv: set BDB_DIR to the folder that holds the Big Data Bowl 2025 files"
OUT_DIR = os.environ.get("OUT_DIR", "/kaggle/working" if os.path.exists("/kaggle/working") else ".")
FPS = 10
READ_FRAMES = 1          # frames after the snap the model may use (1 = 0.1 s). Change only after reading check 4d.
PRE_FRAMES = 5           # frames before the snap kept for pre-snap movement (0.5 s)
MAX_FRAMES = 5           # frames after the snap kept, for the window check
BOX_DEPTH, BOX_WIDTH = 8.0, 5.0   # a defender is "in the box" if within 8 yards of the line and 5 yards of the ball laterally
print("data:", DATA_DIR, "| output:", OUT_DIR)


def as_bool(s):
    return s.astype(str).str.strip().str.upper().isin(["TRUE", "1", "1.0", "Y", "YES"])


plays = pd.read_csv(f"{DATA_DIR}/plays.csv")
plays["dropback"] = as_bool(plays.isDropback)
plays["play_action"] = as_bool(plays.playAction)
plays["nullified"] = plays.playNullifiedByPenalty.astype(str).str.upper().eq("Y")
plays["kneel"] = pd.to_numeric(plays.qbKneel, errors="coerce").fillna(0) > 0
plays["spike"] = as_bool(plays.qbSpike)
plays["epa"] = pd.to_numeric(plays.expectedPointsAdded, errors="coerce")
plays["success"] = (plays.epa > 0).astype(float)


def situation(down, togo):
    if down == 1:
        return "1st down"
    if down == 2:
        return "2nd & 1-6" if togo <= 6 else "2nd & 7+"
    if down == 3:
        return "3rd & 1-4" if togo <= 4 else ("3rd & 5-9" if togo <= 9 else "3rd & 10+")
    return "4th down"


SITS = ["1st down", "2nd & 1-6", "2nd & 7+", "3rd & 1-4", "3rd & 5-9", "3rd & 10+", "4th down"]
plays["situation"] = [situation(d, t) for d, t in zip(plays.down, plays.yardsToGo)]
pp = pd.read_csv(f"{DATA_DIR}/player_play.csv", usecols=["gameId", "playId", "nflId", "wasInitialPassRusher"])
players = pd.read_csv(f"{DATA_DIR}/players.csv", usecols=["nflId", "position"])
GROUP = {"DE": "DL", "DT": "DL", "NT": "DL", "OLB": "LB", "ILB": "LB", "MLB": "LB", "LB": "LB", "CB": "DB", "SS": "DB", "FS": "DB", "DB": "DB"}
players["group"] = players.position.map(GROUP).fillna("other")
print(f"{len(plays):,} plays: {plays.dropback.sum():,} dropbacks, {(~plays.dropback).sum():,} other")

# %% [markdown]
# ## 1. Defender features
# Coordinates are flipped so the offense moves toward larger x. The line of scrimmage is the ball at the snap.
# Per defender: depth off the ball at the snap, lateral distance from the ball, speed toward the line over the last 0.1 s and 0.5 s before the snap,
# tracked speed at the snap, position group, and yards moved toward the line in the first `k` frames after the snap (only `READ_FRAMES` of these are used).

# %%
DEF_TEAM = plays.set_index(["gameId", "playId"]).defensiveTeam


def defender_frames(path):
    cols = ["gameId", "playId", "nflId", "frameId", "frameType", "club", "playDirection", "x", "y", "s", "event"]
    t = pd.read_csv(path, usecols=cols)
    snap = t.loc[t.frameType == "SNAP"].groupby(["gameId", "playId"]).frameId.min()
    alt = t.loc[t.event == "ball_snap"].groupby(["gameId", "playId"]).frameId.min()
    snap = snap.combine_first(alt).rename("snap_frame")
    t = t.join(snap, on=["gameId", "playId"], how="inner")
    t["k"] = t.frameId - t.snap_frame
    t = t[(t.k >= -PRE_FRAMES) & (t.k <= MAX_FRAMES)].copy()
    left = t.playDirection == "left"
    t["x"] = np.where(left, 120.0 - t.x, t.x)
    t["y"] = np.where(left, 160 / 3 - t.y, t.y)
    ball = t[(t.club == "football") & (t.k == 0)].groupby(["gameId", "playId"])[["x", "y"]].first().rename(columns={"x": "los", "y": "ball_y"})
    t = t.join(ball, on=["gameId", "playId"], how="inner").join(DEF_TEAM, on=["gameId", "playId"], how="inner")
    t = t[t.club == t.defensiveTeam]
    t["depth"] = t.x - t.los
    idx = ["gameId", "playId", "nflId"]
    dep = t.set_index(idx + ["k"]).depth.unstack("k")
    dep.columns = [f"d{int(c)}" for c in dep.columns]
    at = t[t.k == 0].set_index(idx)
    dep["lat0"] = (at.y - at.ball_y).abs()
    dep["s0"] = at.s
    print(f"  {os.path.basename(path)}: {dep.index.droplevel(2).nunique():,} plays")
    return dep


files = sorted(glob.glob(f"{DATA_DIR}/tracking_week_*.csv"))
assert files, "no tracking_week_*.csv files found"
F = pd.concat([defender_frames(f) for f in files]).reset_index()
F = F[F.d0.notna()].copy()
F["depth0"] = F.d0
F["v_pre1"] = (F["d-1"] - F.d0) * FPS
F["v_pre5"] = (F[f"d-{PRE_FRAMES}"] - F.d0) * FPS / PRE_FRAMES
for k in range(1, MAX_FRAMES + 1):
    F[f"adv_{k}"] = F.d0 - F[f"d{k}"]
F["in_box"] = (F.depth0 <= BOX_DEPTH) & (F.lat0 <= BOX_WIDTH)
F = (F.merge(pp, on=["gameId", "playId", "nflId"], how="left").merge(players[["nflId", "group"]], on="nflId", how="left")
      .merge(plays[["gameId", "playId", "dropback", "play_action", "nullified", "kneel", "spike", "situation"]], on=["gameId", "playId"]))
F = F[~F.nullified & ~F.kneel & ~F.spike].copy()
for g in ["DL", "LB", "DB"]:
    F[f"is_{g}"] = (F.group == g).astype(float)
print(f"{len(F):,} defender-plays")
print(F.groupby("group").depth0.median().round(1).to_dict())


def feature_cols(read_frames):
    base = ["depth0", "lat0", "v_pre1", "v_pre5", "s0", "is_DL", "is_LB", "is_DB"]
    return base + [f"adv_{k}" for k in range(1, read_frames + 1)]


# %% [markdown]
# ## 2. Train the rusher model on pass plays (out-of-sample by game)

# %%
train = F[F.dropback & F.wasInitialPassRusher.notna()].copy()
train["y"] = (train.wasInitialPassRusher == 1).astype(int)
print(f"training rows: {len(train):,} defenders on {train.groupby(['gameId', 'playId']).ngroups:,} dropbacks; rusher share {train.y.mean():.1%}")


def oof_predict(df, cols, n_splits=5):
    out = np.zeros(len(df))
    for tr, te in GroupKFold(n_splits=n_splits).split(df, df.y, df.gameId):
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(df.iloc[tr][cols], df.iloc[tr].y)
        out[te] = m.predict_proba(df.iloc[te][cols])[:, 1]
    return out


def p_at_least(probs, n=5):
    """Probability that at least n of these independent defenders rush (Poisson-binomial)."""
    dist = np.zeros(len(probs) + 1)
    dist[0] = 1.0
    for p in probs:
        dist[1:] = dist[1:] * (1 - p) + dist[:-1] * p
        dist[0] *= (1 - p)
    return dist[n:].sum()


def play_level(df, pcol):
    g = df.groupby(["gameId", "playId"])
    out = g.agg(expected_rushers=(pcol, "sum"), n_defenders=(pcol, "size"), box=("in_box", "sum")).reset_index()
    out["p_blitz"] = g[pcol].apply(lambda s: p_at_least(s.to_numpy())).to_numpy()
    if "y" in df:
        out["true_rushers"] = g.y.sum().to_numpy()
    return out


def evaluate(pl, label):
    truth = pl.true_rushers >= 5
    pred = pl.p_blitz >= 0.5
    return {"plays": label, "n": len(pl), "true_blitz_rate": truth.mean(), "mean_p_blitz": pl.p_blitz.mean(), "predicted_blitz_rate": pred.mean(),
            "blitz_accuracy": (pred == truth).mean(), "blitz_AUC": roc_auc_score(truth, pl.p_blitz) if truth.nunique() > 1 else np.nan,
            "rusher_count_error": (pl.expected_rushers - pl.true_rushers).abs().mean()}


cols = feature_cols(READ_FRAMES)
train["p"] = oof_predict(train, cols)
print(f"Player-level AUC (out of sample): {roc_auc_score(train.y, train.p):.3f}")
pl_pass = play_level(train, "p").merge(plays[["gameId", "playId", "play_action", "situation", "offenseFormation", "defensiveTeam", "epa", "success"]],
                                       on=["gameId", "playId"])
acc = pd.DataFrame([evaluate(pl_pass, "All dropbacks"), evaluate(pl_pass[pl_pass.play_action], "Play action"),
                    evaluate(pl_pass[~pl_pass.play_action], "No play action")])
print(acc.round(3).to_string(index=False))

# %% [markdown]
# **Is the blitz probability calibrated?** Within each band of predicted probability, the share of plays that really had 5+ rushers
# should be close to the band's average prediction.

# %%
pl_pass["band"] = pd.cut(pl_pass.p_blitz, [0, .1, .2, .3, .5, .7, .9, 1.0], include_lowest=True)
calib = pl_pass.groupby("band", observed=True).agg(plays=("p_blitz", "size"), mean_predicted=("p_blitz", "mean"),
                                                   actual_5plus=("true_rushers", lambda s: (s >= 5).mean())).reset_index()
calib["band"] = calib.band.astype(str)
print(calib.round(3).to_string(index=False))

# %% [markdown]
# ## 3. Apply to run plays

# %%
final = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(train[cols], train.y)
runs_f = F[~F.dropback].copy()
runs_f["p"] = final.predict_proba(runs_f[cols])[:, 1]
pl_run = play_level(runs_f, "p").merge(plays[["gameId", "playId", "play_action", "situation", "offenseFormation", "defensiveTeam", "epa", "success"]],
                                       on=["gameId", "playId"])
pl_run["play_type"], pl_pass["play_type"] = "Run", "Pass (dropback)"
print(pd.concat([pl_pass, pl_run]).groupby("play_type").agg(plays=("p_blitz", "size"), mean_p_blitz=("p_blitz", "mean"),
                                                         expected_rushers=("expected_rushers", "mean"), box=("box", "mean")).round(3))

# %% [markdown]
# ## 4. Checks
# **4a. Blitz rates on runs vs passes in the same situation.** Both teams call their plays before the snap, so these should be close.
# A run rate well above the pass rate would mean the model is mistaking run defense for blitzes.

# %%
both = pd.concat([pl_pass, pl_run])
rate = both.pivot_table(index="situation", columns="play_type", values="p_blitz", aggfunc="mean").reindex(SITS)
rate["Pass, PFF truth"] = pl_pass.assign(t=pl_pass.true_rushers >= 5).groupby("situation").t.mean().reindex(SITS)
rate["plays: runs"] = pl_run.groupby("situation").size().reindex(SITS)
rate["plays: passes"] = pl_pass.groupby("situation").size().reindex(SITS)
print(rate.round(3))

# %% [markdown]
# **4b. How much does the window matter?** The model is retrained with 0 to 5 frames after the snap. Accuracy on play-action passes shows
# what the extra frames add; the run-minus-pass blitz rate shows how much later movement inflates the run estimate.

# %%
win = []
for r in [0, 1, 2, 3, 5]:
    c = feature_cols(r)
    tmp = train[["gameId", "playId", "y", "in_box"] + c].copy()
    tmp["p"] = oof_predict(tmp, c)
    pl_t = play_level(tmp, "p").merge(plays[["gameId", "playId", "play_action"]], on=["gameId", "playId"])
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tmp[c], tmp.y)
    rr = runs_f[["gameId", "playId", "in_box"] + c].copy()
    rr["p"] = m.predict_proba(rr[c])[:, 1]
    pr = play_level(rr, "p")
    e_all, e_pa = evaluate(pl_t, "all"), evaluate(pl_t[pl_t.play_action], "pa")
    win.append({"seconds_after_snap_used": r / FPS, "player_AUC": roc_auc_score(tmp.y, tmp.p), "blitz_AUC_all": e_all["blitz_AUC"],
                "blitz_AUC_play_action": e_pa["blitz_AUC"], "mean_p_blitz_passes": pl_t.p_blitz.mean(), "mean_p_blitz_runs": pr.p_blitz.mean(),
                "run_minus_pass": pr.p_blitz.mean() - pl_t.p_blitz.mean()})
win = pd.DataFrame(win)
print(f"(model in use: {READ_FRAMES / FPS:.1f} s after the snap)")
print(win.round(3).to_string(index=False))

# %% [markdown]
# **4c. What drives the prediction?** Average prediction by position group and alignment, passes vs runs.

# %%
tr_ = train.assign(play_type="Pass (dropback)")
ru_ = runs_f.assign(play_type="Run", y=np.nan)
drivers = pd.concat([tr_, ru_]).assign(depth_band=lambda x: pd.cut(x.depth0, [-5, 2, 5, 8, 30], labels=["on the line (<2 yd)", "2-5 yd", "5-8 yd", "8+ yd"]))
drivers = drivers.groupby(["play_type", "group", "depth_band"], observed=True).agg(defenders=("p", "size"), mean_p_rush=("p", "mean"),
                                                                                 true_rush_rate=("y", "mean")).reset_index()
print(drivers.round(3).to_string(index=False))

# %% [markdown]
# ## 5. Blitz vs no blitz on runs and on all plays
# **5a. Simple split.** A play counts as a blitz if its blitz probability is at least 0.5. Edge = EPA when not blitzing minus EPA when
# blitzing (positive favors the defense). Success = EPA above zero.

# %%
def split(g, flag):
    b, n = g[g[flag]], g[~g[flag]]
    e = n.epa.mean() - b.epa.mean()
    se = np.sqrt(b.epa.var() / len(b) + n.epa.var() / len(n)) if len(b) > 1 and len(n) > 1 else np.nan
    sr = n.success.mean() - b.success.mean()
    return pd.Series({"plays": len(g), "run_share": g.is_run.mean(), "blitz_rate": g[flag].mean(), "epa_blitz": b.epa.mean(),
                      "epa_no_blitz": n.epa.mean(), "edge_epa": e, "ci_low": e - 1.96 * se, "ci_high": e + 1.96 * se,
                      "success_blitz": b.success.mean(), "success_no_blitz": n.success.mean(), "edge_success": sr})


both["blitz_pred"] = both.p_blitz >= 0.5
both["is_run"] = both.play_type == "Run"
both = both[both.epa.notna()]
runs_sit = both[both.play_type == "Run"].groupby("situation").apply(split, "blitz_pred", include_groups=False).reindex(SITS)
all_sit = both.groupby("situation").apply(split, "blitz_pred", include_groups=False).reindex(SITS)
by_type = both.groupby("play_type").apply(split, "blitz_pred", include_groups=False)
print("By play type:\n", by_type.round(3))
print("\nRuns by situation:\n", runs_sit.round(3))
print("\nAll plays by situation:\n", all_sit.round(3))

# %% [markdown]
# **5b. Regression estimate (preferred).** EPA is regressed on the blitz **probability**, with controls for the number of defenders in the box
# (crowding the line helps against the run whether or not anyone blitzes), situation, offensive formation and defense; standard errors clustered by game.
# Using a calibrated probability in place of the unobserved blitz call gives an unbiased slope in a linear model ("regression calibration").
# **Validation:** on pass plays the same regression is run with PFF's true 5+ rusher indicator. If the two pass estimates agree, the run estimate is credible.

# %%
import statsmodels.formula.api as smf


def reg(df, xvar, label):
    d = df.dropna(subset=["epa", "offenseFormation"]).copy()
    m = smf.ols(f"epa ~ {xvar} + box + C(situation) + C(offenseFormation) + C(defensiveTeam)", data=d).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d.gameId)[0]})
    return {"sample": label, "blitz measure": xvar, "plays": len(d), "blitz_edge": -m.params[xvar], "se": m.bse[xvar], "p_value": m.pvalues[xvar]}


both["true_blitz"] = (both.true_rushers >= 5).astype(float)
P_ = both[both.play_type != "Run"]
R_ = both[both.play_type == "Run"]
regs = pd.DataFrame([
    reg(P_, "true_blitz", "Passes: PFF true 5+ rushers"),
    reg(P_, "p_blitz", "Passes: model probability (validation)"),
    reg(R_, "p_blitz", "Runs: model probability"),
    reg(both, "p_blitz", "All plays: model probability"),
    reg(both[both.situation == "1st down"], "p_blitz", "All plays, 1st down"),
    reg(both[both.situation.isin(["2nd & 1-6", "2nd & 7+"])], "p_blitz", "All plays, 2nd down"),
    reg(R_[R_.situation == "1st down"], "p_blitz", "Runs, 1st down"),
])
print(regs.round(4).to_string(index=False))

# %% [markdown]
# ## 6. Optional cross-check against FTN charting (needs internet: Kaggle Settings → Internet on)
# FTN's 5+ rusher count on the same 2022 dropbacks vs PFF's count and the model.

# %%
ftn_check = None
try:
    base = "https://github.com/nflverse/nflverse-data/releases/download"
    pbp = pd.read_parquet(f"{base}/pbp/play_by_play_2022.parquet", columns=["game_id", "old_game_id"])
    ftn = pd.read_parquet(f"{base}/ftn_charting/ftn_charting_2022.parquet", columns=["nflverse_game_id", "nflverse_play_id", "n_pass_rushers"])
    ids = pbp.drop_duplicates("game_id")
    ids["gameId"] = pd.to_numeric(ids.old_game_id)
    ftn = ftn.merge(ids, left_on="nflverse_game_id", right_on="game_id").rename(columns={"nflverse_play_id": "playId"})
    x = pl_pass.merge(ftn[["gameId", "playId", "n_pass_rushers"]], on=["gameId", "playId"])
    ftn_check = pd.DataFrame([{"matched dropbacks": len(x), "FTN 5+ rate": (x.n_pass_rushers >= 5).mean(), "PFF 5+ rate": (x.true_rushers >= 5).mean(),
                               "FTN vs PFF agreement": ((x.n_pass_rushers >= 5) == (x.true_rushers >= 5)).mean(),
                               "model vs FTN agreement": ((x.p_blitz >= 0.5) == (x.n_pass_rushers >= 5)).mean()}])
    print(ftn_check.round(3).to_string(index=False))
except Exception as e:
    print("FTN cross-check skipped:", type(e).__name__, str(e)[:120])

# %% [markdown]
# ## 7. Save everything
# Download `bdb_run_blitz_results.zip` (on Kaggle: Output panel) and upload it to the **nfl blitz analysis** Drive folder or attach it in chat.

# %%
labels = both[["gameId", "playId", "play_type", "play_action", "situation", "offenseFormation", "defensiveTeam", "box", "expected_rushers",
               "p_blitz", "blitz_pred", "true_rushers", "epa", "success"]]
tables = {"play_labels.csv": labels, "accuracy_on_passes.csv": acc, "calibration.csv": calib, "check_rates_runs_vs_passes.csv": rate.reset_index(),
          "check_window.csv": win, "prediction_by_position_and_depth.csv": drivers, "edge_by_play_type.csv": by_type.reset_index(),
          "edge_runs_by_situation.csv": runs_sit.reset_index(), "edge_all_plays_by_situation.csv": all_sit.reset_index(), "regressions.csv": regs}
if ftn_check is not None:
    tables["check_vs_ftn.csv"] = ftn_check
zpath = os.path.join(OUT_DIR, "bdb_run_blitz_results.zip")
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for name, df in tables.items():
        z.writestr(name, df.to_csv(index=False))
    z.writestr("settings.txt", f"READ_FRAMES={READ_FRAMES} PRE_FRAMES={PRE_FRAMES} BOX={BOX_DEPTH}x{BOX_WIDTH} features={cols}\n")
print("saved", zpath, "with", len(tables) + 1, "files")
