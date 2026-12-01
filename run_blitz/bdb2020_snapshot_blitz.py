"""Big Data Bowl 2020 (run plays 2017-2019, one frame at the handoff): flag defenders who are already at or past the line of scrimmage.
A linebacker or defensive back there about a second after the snap almost certainly attacked at the snap; a linebacker reading the run
is usually still 2-4 yards off the ball. Checks: (1) defenses' run-blitz rates should track their pass blitz rates (pre-snap call);
(2) on the one public full-tracking game (KC at NE, 2017), compare with each defender's full path."""
import os as _os, sys as _sys  # noqa: E402
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'scripts'))
from config import DATA as _DATA, OUT as _OUT, BDB2020 as _BDB2020, LAST_GAME_DATE_2026  # noqa: E402
import numpy as np, pandas as pd
_os.makedirs(f"{_OUT}/bdb2020", exist_ok=True)
t = pd.read_csv(f"{_BDB2020}/train.csv", low_memory=False)
FIX = {"ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU"}
for c in ["PossessionTeam", "FieldPosition"]:
    t[c] = t[c].replace(FIX)
t["off_team"] = t.PossessionTeam
t["def_team"] = np.where(t.PossessionTeam == t.HomeTeamAbbr, t.VisitorTeamAbbr, t.HomeTeamAbbr)
t["is_off"] = np.where(t.Team == "home", t.HomeTeamAbbr == t.PossessionTeam, t.VisitorTeamAbbr == t.PossessionTeam)
left = t.PlayDirection == "left"
t["x"] = np.where(left, 120 - t.X, t.X)
t["los"] = np.where(t.FieldPosition == t.PossessionTeam, 10 + t.YardLine, 110 - t.YardLine)
t["dir_std"] = np.where(left, (t.Dir + 180) % 360, t.Dir)
t["vx"] = t.S * np.sin(np.deg2rad(t.dir_std))          # positive = toward the defense's end; negative = toward the offense backfield
t["depth"] = t.x - t.los                                  # defender's yards past the line on his own side (negative = in the backfield)
d = t[~t.is_off].copy()
n_dl = d.DefensePersonnel.str.extract(r"(\d+) DL")[0].astype(float)
d["off_ball_group"] = d.Position.isin(["ILB", "MLB", "LB", "CB", "SS", "FS", "S", "DB", "SAF"]) | ((d.Position == "OLB") & (n_dl >= 4))
print("defenders per play:", d.groupby("PlayId").size().value_counts().head(2).to_dict())
print("depth at handoff by position (median):", d.groupby("Position").depth.median().round(1).sort_values().to_dict())
for thr in [0.0, 0.5, 1.0]:
    d[f"att_{thr}"] = d.off_ball_group & (d.depth <= thr)
pl = d.groupby("PlayId").agg(GameId=("GameId", "first"), season=("Season", "first"), def_team=("def_team", "first"), down=("Down", "first"),
                              dist=("Distance", "first"), box=("DefendersInTheBox", "first"), yards=("Yards", "first"),
                              a0=("att_0.0", "sum"), a05=("att_0.5", "sum"), a1=("att_1.0", "sum")).reset_index()
for c in ["a0", "a05", "a1"]:
    pl[f"blitz_{c}"] = pl[c] >= 1
print("run-blitz rate by threshold:", {c: round(pl[f"blitz_{c}"].mean(), 3) for c in ["a0", "a05", "a1"]})
pl.to_csv(f"{_OUT}/bdb2020/run_play_flags.csv", index=False)

# (1) construct check: defense-season run-blitz rate vs pass blitz rate (NGS 5+ rushers) in the same seasons
db = pd.read_parquet(f"{_DATA}/dropbacks_2016_2026.parquet", columns=["season", "defteam", "down", "blitz"])
db = db[db.season.between(2017, 2019)]
pass_rate = db.groupby(["season", "defteam"]).blitz.mean().rename("pass_blitz_rate")
pass_rate_e = db[db.down <= 2].groupby(["season", "defteam"]).blitz.mean().rename("pass_blitz_rate_early")
for c in ["a0", "a05", "a1"]:
    rr = pl.groupby(["season", "def_team"])[f"blitz_{c}"].mean().rename("run_rate")
    rre = pl[pl.down <= 2].groupby(["season", "def_team"])[f"blitz_{c}"].mean().rename("run_rate_early")
    x = pd.concat([rr, rre], axis=1).join(pass_rate, on=None if False else None) if False else pd.concat([rr, rre], axis=1)
    x.index.names = ["season", "defteam"]
    x = x.join(pass_rate).join(pass_rate_e).dropna()
    print(f"threshold {c}: {len(x)} defense-seasons | corr(run rate, pass rate) = {x.run_rate.corr(x.pass_blitz_rate):.2f} | early downs {x.run_rate_early.corr(x.pass_blitz_rate_early):.2f}")
x.to_csv(f"{_OUT}/bdb2020/team_rates.csv")
