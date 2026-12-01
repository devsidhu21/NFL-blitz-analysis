"""Simulated Big Data Bowl 2025 files (same file names and columns) to test the run-blitz notebook end to end.

Planted behaviour: the blitz call is made before the snap, independent of run/pass. Blitzing linebackers attack at 6 yd/s from the snap.
Non-blitzing linebackers drop on passes, step toward the line for 0.4 s on play action (bite on the fake) and fill toward the line on runs
after a 0.3 s read. A good rule should recover blitzers with a ~0.5 s window and a ~1.5-2.5 yard threshold.
"""
import os
import sys

import numpy as np
import pandas as pd

out = sys.argv[1] if len(sys.argv) > 1 else "fake_bdb"
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(7)
N_GAMES, PLAYS_PER_GAME, SNAP, N_FRAMES = 12, 60, 15, 40
teams = ["KC", "BUF", "DAL", "PHI", "SF", "MIA", "CIN", "BAL"]
games, plays, pp, trk, players, planted = [], [], [], [], {}, []
pid_counter = [40000]


def new_player(pos):
    pid_counter[0] += 1
    players[pid_counter[0]] = pos
    return pid_counter[0]


for g in range(N_GAMES):
    gid = 2022090800 + g
    home, away = rng.choice(teams, 2, replace=False)
    games.append({"gameId": gid, "season": 2022, "week": 1 + g % 9, "gameDate": "09/08/2022", "gameTimeEastern": "20:20:00",
                  "homeTeamAbbr": home, "visitorTeamAbbr": away, "homeFinalScore": 24, "visitorFinalScore": 20})
    roster = {t: {"DL": [new_player(p) for p in ["DE", "DT", "DT", "DE"]], "LB": [new_player(p) for p in ["OLB", "ILB", "OLB"]],
                  "DB": [new_player(p) for p in ["CB", "CB", "SS", "FS"]], "OFF": [new_player(p) for p in ["QB", "RB", "WR", "WR", "WR", "TE", "T", "G", "C", "G", "T"]]}
              for t in [home, away]}
    for i in range(PLAYS_PER_GAME):
        play_id = 50 + 25 * i
        off_t, def_t = (home, away) if i % 2 == 0 else (away, home)
        down = int(rng.choice([1, 2, 3, 4], p=[0.42, 0.32, 0.22, 0.04]))
        togo = int(rng.integers(1, 15))
        dropback = rng.random() < (0.45 if down == 1 else 0.6 if down == 2 else 0.85)
        pa = dropback and rng.random() < 0.25
        blitz = rng.random() < 0.3
        planted.append({"gameId": 2022090800 + g, "playId": 50 + 25 * i, "planted_blitz": blitz, "dropback": dropback})
        n_blitzers = int(rng.choice([1, 2], p=[0.7, 0.3])) if blitz else 0
        los = float(rng.uniform(25, 95))
        direction = rng.choice(["left", "right"])
        epa = rng.normal(0.0 + (0.05 if (blitz and not dropback) else 0) - (0.03 if (blitz and dropback) else 0), 1.2)
        plays.append({"gameId": gid, "playId": play_id, "playDescription": "sim", "quarter": 1 + i // 15, "down": down, "yardsToGo": togo,
                      "possessionTeam": off_t, "defensiveTeam": def_t, "yardlineSide": off_t, "yardlineNumber": 30, "gameClock": "10:00",
                      "preSnapHomeScore": 0, "preSnapVisitorScore": 0, "playNullifiedByPenalty": "N", "absoluteYardlineNumber": los,
                      "preSnapHomeTeamWinProbability": 0.5, "preSnapVisitorTeamWinProbability": 0.5, "expectedPoints": 1.5,
                      "offenseFormation": rng.choice(["SHOTGUN", "SINGLEBACK", "EMPTY", "I_FORM"]), "receiverAlignment": "3x1",
                      "playClockAtSnap": 5, "passResult": "C" if dropback else np.nan, "passLength": np.nan, "targetX": np.nan, "targetY": np.nan,
                      "playAction": "TRUE" if pa else "FALSE", "dropbackType": np.nan, "dropbackDistance": np.nan, "passLocationType": np.nan,
                      "timeToThrow": np.nan, "timeInTackleBox": np.nan, "timeToSack": np.nan, "passTippedAtLine": np.nan, "unblockedPressure": np.nan,
                      "qbSpike": np.nan, "qbKneel": 0, "qbSneak": 0, "rushLocationType": np.nan, "penaltyYards": np.nan, "prePenaltyYardsGained": 4,
                      "yardsGained": 4, "homeTeamWinProbabilityAdded": 0, "visitorTeamWinProbilityAdded": 0, "expectedPointsAdded": epa,
                      "isDropback": "TRUE" if dropback else "FALSE", "pff_runConceptPrimary": np.nan, "pff_runConceptSecondary": np.nan,
                      "pff_runPassOption": 0, "pff_passCoverage": np.nan, "pff_manZone": np.nan})
        frames = np.arange(1, N_FRAMES + 1)
        k = frames - SNAP
        t_after = np.clip(k, 0, None) / 10.0
        blitzers = set(rng.choice(roster[def_t]["LB"], n_blitzers, replace=False)) if blitz else set()

        def add(nid, depth_path, club, lat=0.0):
            x_norm = los + depth_path
            x = 120 - x_norm if direction == "left" else x_norm
            yv = 26.65 + lat
            yv = 160 / 3 - yv if direction == "left" else yv
            sp = np.abs(np.diff(depth_path, prepend=depth_path[0])) * 10
            for f, xv, s_ in zip(frames, x, sp):
                trk.append((gid, play_id, nid, f, "BEFORE_SNAP" if f < SNAP else "SNAP" if f == SNAP else "AFTER_SNAP", club, direction, round(float(xv), 2),
                            "ball_snap" if f == SNAP else ("line_set" if f == 3 else np.nan), round(float(yv), 2), round(float(s_), 2)))

        add(np.nan, np.zeros(len(frames)), "football", lat=0.0)
        for nid in roster[off_t]["OFF"]:
            add(nid, np.full(len(frames), -1.5), off_t)
        for j, nid in enumerate(roster[def_t]["DL"]):
            d0 = rng.uniform(0.6, 1.4)
            path = d0 - (2.5 if dropback else 0.6) * t_after + rng.normal(0, 0.05, len(frames))
            add(nid, path, def_t, lat=[-3, -1, 1, 3][j])
            if dropback:
                pp.append({"gameId": gid, "playId": play_id, "nflId": nid, "teamAbbr": def_t, "wasInitialPassRusher": 1})
        for j, nid in enumerate(roster[def_t]["LB"]):
            d0 = rng.uniform(3.5, 6.0)
            creep = np.where(k < 0, -0.05 * k, 0)                                                # 0.5 yd/s toward the line before the snap
            if nid in blitzers:
                path = d0 + (creep if rng.random() < 0.7 else 0) - 6.0 * t_after                # usually creeps, then attacks at the snap
            elif not dropback:
                path = d0 - 4.0 * np.clip(t_after - 0.3, 0, None)                               # reads 0.3 s, then fills toward the line
            elif pa:
                path = d0 - 2.0 * np.minimum(t_after, 0.4) + 3.0 * np.clip(t_after - 0.4, 0, None)  # bites on the fake, then drops
            else:
                path = d0 + 3.5 * t_after                                                        # drops into coverage
            if nid not in blitzers and rng.random() < 0.2:
                path = path + creep                                                              # disguise: shows blitz, then does not come
            add(nid, path + rng.normal(0, 0.05, len(frames)), def_t, lat=[-4, 0, 4][j])
            if dropback:
                pp.append({"gameId": gid, "playId": play_id, "nflId": nid, "teamAbbr": def_t, "wasInitialPassRusher": int(nid in blitzers)})
        for j, nid in enumerate(roster[def_t]["DB"]):
            d0 = rng.uniform(6, 13)
            add(nid, d0 + (3.0 if dropback else -1.0) * t_after + rng.normal(0, 0.05, len(frames)), def_t, lat=[-12, 12, -5, 5][j])
            if dropback:
                pp.append({"gameId": gid, "playId": play_id, "nflId": nid, "teamAbbr": def_t, "wasInitialPassRusher": 0})

pd.DataFrame(games).to_csv(f"{out}/games.csv", index=False)
pd.DataFrame(plays).to_csv(f"{out}/plays.csv", index=False)
pd.DataFrame([{"nflId": k, "height": "6-2", "weight": 230, "birthDate": "1998-01-01", "collegeName": "X", "position": v, "displayName": f"P{k}"}
              for k, v in players.items()]).to_csv(f"{out}/players.csv", index=False)
pp_df = pd.DataFrame(pp)
pp_df.to_csv(f"{out}/player_play.csv", index=False)
t = pd.DataFrame(trk, columns=["gameId", "playId", "nflId", "frameId", "frameType", "club", "playDirection", "x", "event", "y", "s"])
for c, v in [("displayName", "sim"), ("time", "2022-09-08 20:20:00"), ("jerseyNumber", 0), ("a", 0.0), ("dis", 0.0), ("o", 0.0), ("dir", 0.0)]:
    t[c] = v
half = t.gameId < 2022090806
t[half].to_csv(f"{out}/tracking_week_1.csv", index=False)
t[~half].to_csv(f"{out}/tracking_week_2.csv", index=False)
pd.DataFrame(planted).to_csv(f"{out}/../planted_truth.csv", index=False)
print("plays", len(plays), "tracking rows", len(t))
