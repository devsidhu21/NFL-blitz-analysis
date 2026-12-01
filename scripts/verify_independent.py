"""Independent re-computation of the numbers quoted in the 'nfl blitz research' doc.

Written separately from build_dataset.py / analyze_blitz.py: it re-reads the raw nflverse files,
re-applies the filters from scratch, and compares results with the CSVs the doc was built from.
Prints PASS/FAIL per check, plus values for claims made in prose.
"""
from config import DATA as _DATA, OUT as _OUT, BDB2020 as _BDB2020, LAST_GAME_DATE_2026  # noqa: E402
import numpy as np
import pandas as pd

D = _DATA
O = _OUT
fails = []


def check(name, got, want, tol):
    ok = (pd.isna(got) and pd.isna(want)) or abs(got - want) <= tol
    if not ok:
        fails.append(name)
    print(f"{'PASS' if ok else 'FAIL'} {name}: recomputed={got:.4f} doc={want:.4f}")


NGS_FORM = {"SHOTGUN": "S", "PISTOL": "P", "EMPTY": "S", "WILDCAT": "S", "SINGLEBACK": "U", "I_FORM": "U", "JUMBO": "U"}
frames = []
for y in range(2016, 2027):
    p = pd.read_parquet(f"{D}/play_by_play_{y}.parquet", columns=[
        "game_id", "play_id", "season", "season_type", "week", "posteam", "defteam", "down", "ydstogo",
        "yardline_100", "goal_to_go", "qb_dropback", "play_type", "epa", "success", "first_down", "touchdown",
        "interception", "fumble_lost", "sack", "game_date"])
    if y == 2026 and LAST_GAME_DATE_2026:
        p = p[p.game_date <= LAST_GAME_DATE_2026]
    m = p[(p.qb_dropback == 1) & p.epa.notna() & p.down.notna() & ~p.play_type.isin(["qb_spike", "qb_kneel"])]
    if y >= 2022:
        f = pd.read_parquet(f"{D}/ftn_charting_{y}.parquet", columns=[
            "nflverse_game_id", "nflverse_play_id", "n_pass_rushers", "n_blitzers", "qb_location",
            "n_offense_backfield", "is_play_action", "is_screen_pass"])
        f = f.rename(columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})
        m = m.merge(f, on=["game_id", "play_id"], how="left")
    if y <= 2025:
        pt = pd.read_parquet(f"{D}/pbp_participation_{y}.parquet")
        pt = pt.rename(columns={"nflverse_game_id": "game_id"})
        if "offense_positions" in pt.columns:
            def pers(s):
                if not isinstance(s, str):
                    return None
                l = s.split(";")
                return f"{l.count('RB') + l.count('FB')}{l.count('TE')}"
            pt["pers"] = pt.offense_positions.map(pers)
        else:
            def pers2(s):
                if not isinstance(s, str):
                    return None
                rb = te = 0
                for part in s.split(","):
                    part = part.strip()
                    if part.endswith(" RB"):
                        rb = int(part.split()[0])
                    if part.endswith(" TE"):
                        te = int(part.split()[0])
                return f"{rb}{te}"
            pt["pers"] = pt.offense_personnel.map(pers2)
        cols = ["game_id", "play_id", "pers", "was_pressure", "number_of_pass_rushers", "offense_formation"]
        m = m.merge(pt[cols].drop_duplicates(["game_id", "play_id"]), on=["game_id", "play_id"], how="left")
    if y <= 2021:
        m["n_pass_rushers"] = m["number_of_pass_rushers"]
        m["qb_location"] = m["offense_formation"].map(NGS_FORM)
        m["n_offense_backfield"] = np.where(m["offense_formation"] == "EMPTY", 0, 1)
        m["n_blitzers"] = np.nan
        m["is_play_action"] = np.nan
        m["is_screen_pass"] = np.nan
    if "was_pressure" not in m.columns:
        m["was_pressure"] = np.nan
    m["press"] = m["was_pressure"].astype(float)
    m.loc[(m.sack == 1) & m.press.isna() & (m.season <= 2025), "press"] = 1.0
    m = m[m.n_pass_rushers > 0]
    frames.append(m)
d = pd.concat(frames, ignore_index=True)
d["B"] = d.n_pass_rushers >= 5
d["conv"] = ((d.first_down == 1) | ((d.touchdown == 1) & (d.interception != 1) & (d.fumble_lost != 1))).astype(int)


def edge(g):
    return g[~g.B].epa.mean() - g[g.B].epa.mean()


print("== Totals")
st0 = pd.read_csv(f"{O}/league_by_season.csv")
check("total dropbacks", len(d), st0.dropbacks.sum(), 0)
print("overall blitz rate", round(d.B.mean(), 4), "| EPA vs blitz", round(d[d.B].epa.mean(), 4), "| vs no blitz", round(d[~d.B].epa.mean(), 4))

print("== League by down & distance")
dd = pd.read_csv(f"{O}/league_by_down_distance.csv").set_index("dd")


def bucket(dn, t):
    if dn == 1:
        return "1st & 10" if t == 10 else ("1st & 11+" if t > 10 else "1st & <10")
    if dn == 2:
        return "2nd & 1-3" if t <= 3 else "2nd & 4-6" if t <= 6 else "2nd & 7-10" if t <= 10 else "2nd & 11+"
    if dn == 3:
        return ("3rd & 1-2" if t <= 2 else "3rd & 3-4" if t <= 4 else "3rd & 5-6" if t <= 6 else
                "3rd & 7-9" if t <= 9 else "3rd & 10-14" if t <= 14 else "3rd & 15+")
    return "4th & 1-2" if t <= 2 else "4th & 3+"


d["bk"] = [bucket(a, b) for a, b in zip(d.down, d.ydstogo)]
for k, g in d.groupby("bk"):
    row = dd.loc[k]
    check(f"{k} n", len(g), row.dropbacks, 0)
    check(f"{k} blitz rate", g.B.mean(), row.blitz_rate, 1e-6)
    check(f"{k} edge", edge(g), row.blitz_edge, 1e-6)
    check(f"{k} 1st-down rate vs blitz", g[g.B].conv.mean(), row.first_down_rate_blitz, 1e-6)
    check(f"{k} sack rate vs blitz", g[g.B].sack.mean(), row.sack_rate_blitz, 1e-6)

print("== Season trend")
st = pd.read_csv(f"{O}/league_by_season.csv").set_index("season")
for s, g in d.groupby("season"):
    check(f"{s} blitz rate", g.B.mean(), st.loc[s].blitz_rate, 1e-6)
    check(f"{s} edge", edge(g), st.loc[s].blitz_edge, 1e-6)

print("== 3rd down by yards to go")
t3 = pd.read_csv(f"{O}/third_down_by_yards_to_go.csv").set_index("ydstogo")
for y, g in d[(d.down == 3) & (d.ydstogo <= 15)].groupby("ydstogo"):
    check(f"3rd & {y} blitz rate", g.B.mean(), t3.loc[y].blitz_rate, 1e-6)
    check(f"3rd & {y} conv vs blitz", g[g.B].conv.mean(), t3.loc[y].first_down_rate_blitz, 1e-6)
    check(f"3rd & {y} conv vs no blitz", g[~g.B].conv.mean(), t3.loc[y].first_down_rate_no_blitz, 1e-6)

print("== Rush types 2022-2025")
r = d[(d.season >= 2022) & (d.season <= 2025)].copy()
r["rt"] = np.select([r.n_pass_rushers <= 3, (r.n_pass_rushers == 4) & (r.n_blitzers > 0), r.n_pass_rushers == 4,
                     r.n_pass_rushers == 5], ["drop8", "sim", "std4", "five"], "six")
rt = pd.read_csv(f"{O}/rush_type_overall.csv").set_index("rush_type")
for k, lab in [("sim", "4 w/ blitzer (sim pressure)"), ("std4", "4-man (standard)"), ("five", "5-man blitz"), ("six", "6+ man blitz")]:
    g = r[r.rt == k]
    check(f"{lab} EPA", g.epa.mean(), rt.loc[lab].epa, 1e-6)
    check(f"{lab} pressure", g.press.mean(), rt.loc[lab].pressure_rate, 1e-6)
print("sim-pressure share by season:", r.groupby("season").apply(lambda g: (g.rt == "sim").mean(), include_groups=False).round(3).to_dict())

print("== Personnel (RB+FB counted as backs), 2016-2025")
r = d[d.season <= 2025].copy()
pe = pd.read_csv(f"{O}/offense_personnel.csv")
pe["off_pers_grp"] = pe.off_pers_grp.astype(str)
pe = pe.set_index("off_pers_grp")
for k in ["11", "12", "13", "21", "22"]:
    g = r[r.pers == k]
    check(f"personnel {k} blitz rate", g.B.mean(), pe.loc[k].blitz_rate, 1e-6)
    check(f"personnel {k} edge", edge(g), pe.loc[k].blitz_edge, 1e-6)

print("== Formation / features")
fo = pd.read_csv(f"{O}/formation.csv").set_index("formation2")
uc = d[(d.qb_location == "U") & (d.n_offense_backfield != 0)]
print("== Eras")
era = pd.read_csv(f"{O}/league_by_situation_by_era.csv")
for e, lo, hi in [("NGS 2016-2021", 2016, 2021), ("FTN 2022-2026", 2022, 2026)]:
    g = d[d.season.between(lo, hi)]
    check(f"{e} dropbacks", len(g), era[era.era == e].dropbacks.sum(), 0)
print("== Formation (2016-2026)")
check("under center blitz rate", uc.B.mean(), fo.loc["Under center"].blitz_rate, 1e-6)
check("under center edge", edge(uc), fo.loc["Under center"].blitz_edge, 1e-6)
fe = pd.read_csv(f"{O}/presnap_features.csv")
pa = fe[(fe.feature == "Play action") & (fe.value == "Yes")].iloc[0]
sc = fe[(fe.feature == "Screen") & (fe.value == "Yes")].iloc[0]
check("play action edge", edge(d[d.is_play_action == True]), pa.blitz_edge, 1e-6)
check("screen edge", edge(d[d.is_screen_pass == True]), sc.blitz_edge, 1e-6)

print("== Team tables")
ts = pd.read_csv(f"{O}/team_summary_wide.csv")
for s in [2017, 2019, 2021, 2025, 2026]:
    for team in ["MIN", "SEA", "CIN", "TB", "BAL"]:
        g = d[(d.season == s) & (d.defteam == team)]
        row = ts[(ts.season == s) & (ts.defteam == team)].iloc[0]
        check(f"{s} {team} blitz rate", g.B.mean(), row.blitz_rate, 1e-6)
        check(f"{s} {team} edge", edge(g), row.blitz_edge, 1e-6)

print("== Claims in prose")
lt10 = d[d.bk == "1st & <10"]
print("share of 1st & <10 dropbacks that are goal-to-go:", round((lt10.goal_to_go == 1).mean(), 3))
print("share under center by personnel (2016-2025):", r.groupby("pers").apply(lambda g: (g.qb_location == "U").mean(), include_groups=False).loc[["11", "12", "13", "21", "22"]].round(3).to_dict())
print("== Bridge 2022: NGS vs FTN")
b22 = d[(d.season == 2022) & (d.number_of_pass_rushers > 0)]
print("2022 blitz agreement", round(((b22.number_of_pass_rushers >= 5) == b22.B).mean(), 3), "| NGS rate", round((b22.number_of_pass_rushers >= 5).mean(), 3), "| FTN rate", round(b22.B.mean(), 3))
for s in [2025, 2026]:
    g = d[d.season == s]
    cnt = g[g.B].groupby("defteam").size()
    ses = []
    for t, gg in g.groupby("defteam"):
        b, n = gg[gg.B].epa, gg[~gg.B].epa
        ses.append(np.sqrt(b.var() / len(b) + n.var() / len(n)))
    print(f"{s}: blitzes per team min/max", cnt.min(), cnt.max(), "| edge SE min/max", round(min(ses), 3), round(max(ses), 3))
tc = pd.read_csv(f"{O}/team_season_by_coarse_bucket.csv")
full = tc.groupby(["season", "coarse"]).shrink_weight.max()
print("season x situation cells where every team shrinks fully to league value:", int((full == 0).sum()), "of", len(full))
print("\nFAILED CHECKS:", fails if fails else "none")
