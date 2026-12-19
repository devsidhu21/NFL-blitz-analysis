"""Generate the paper draft (abstract, definitions, theory, results by offensive look) as HTML for Google Docs.

All numbers are read from the analysis outputs or computed here from the dropback file.
"""
from config import DATA as _DATA, OUT as _OUT, BDB2020 as _BDB2020, LAST_GAME_DATE_2026  # noqa: E402
import html
import sys
import numpy as np
import pandas as pd

OUT = _OUT
P = f"{OUT}/paper"
SHEET_URL = sys.argv[1] if len(sys.argv) > 1 else "#"
NOTES_URL = sys.argv[2] if len(sys.argv) > 2 else "#"
FACTLOG_URL = sys.argv[3] if len(sys.argv) > 3 else "#"

d = pd.read_parquet(f"{_DATA}/dropbacks_2016_2026.parquet")


def _e3(x):
    s = f"{x:+.3f}"
    if s in ("+0.000", "-0.000"):
        return "0.000"
    return s.replace("+", "") if x < 0 else s


FMT = {
    "pct1": lambda x: f"{100 * x:.1f}%",
    "pct0": lambda x: f"{100 * x:.0f}%",
    "e3": _e3,
    "f3": lambda x: f"{x:.3f}",
    "f2": lambda x: f"{x:.2f}",
    "int": lambda x: f"{int(round(x)):,}",
    "pval": lambda p: "<0.001" if p < 0.001 else f"{p:.3f}",
    "pts1": lambda x: f"{100 * x:+.1f}",
    "less3": lambda x: f"{-x:.3f}",  # an EPA difference printed as "N fewer": the registered value keeps its sign
}
CLAIMS = {}
SECTION = ["Abstract"]


def V(key, val, fmt):
    """Format a number for the paper and record it, so the fact-check script can recompute it by key."""
    out = FMT[fmt](val)
    if key in CLAIMS and CLAIMS[key]["printed"] != out:
        raise ValueError(f"{key} printed two ways: {CLAIMS[key]['printed']} vs {out}")
    CLAIMS.setdefault(key, {"key": key, "section": SECTION[0], "fmt": fmt, "value": float(val), "printed": out})
    return out


def pct(key, x, k=1):
    return V(key, x, "pct1" if k == 1 else "pct0")


def e3(key, x):
    return V(key, x, "e3")


def f3(key, x):
    return V(key, x, "f3")


def ci(key, lo, hi):
    return f"{e3(key + '.ci_low', lo)} to {e3(key + '.ci_high', hi)}"


def a(t, u):
    return f"<a href='{u}'>{html.escape(t)}</a>"


def table(headers, rows):
    h = "<table border='1' cellpadding='3' style='border-collapse:collapse;font-size:9pt'><tr>"
    h += "".join(f"<th style='background:#f3f3f3'>{html.escape(c)}</th>" for c in headers) + "</tr>"
    for r in rows:
        h += "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>"
    return h + "</table>"


def edge_ci(g):
    b, n = g[g.blitz == 1].epa, g[g.blitz == 0].epa
    e = n.mean() - b.mean()
    se = np.sqrt(b.var() / len(b) + n.var() / len(n))
    return e, e - 1.96 * se, e + 1.96 * se


# ---------- numbers ----------
N = len(d)
BR = d.blitz.mean()
E, ELO, EHI = edge_ci(d)
s10 = d[d.season <= 2025]
B, NB = s10[s10.blitz == 1], s10[s10.blitz == 0]
pres_b, pres_n = B.pressure.mean(), NB.pressure.mean()
sack_b, sack_n = B.sack.mean(), NB.sack.mean()
exp_b, exp_n = B.explosive.mean(), NB.explosive.mean()
ttt_b, ttt_n = B[B.sack == 0].time_to_throw.mean(), NB[NB.sack == 0].time_to_throw.mean()
int_b, int_n = B.interception.mean(), NB.interception.mean()
conv_b, conv_n = B.conv.mean(), NB.conv.mean()

bridge = pd.read_csv(f"{OUT}/bridge_2022_ngs_vs_ftn.csv")
br_all = bridge[bridge.coarse == "All dropbacks"].set_index("coding")
agree = bridge.agreement_with_other_coding.iloc[0]
ngs_era = d[d.season <= 2021]
ftn_era = d[d.season >= 2022]
e_ngs = edge_ci(ngs_era)
e_ftn = edge_ci(ftn_era)

form = pd.read_csv(f"{OUT}/formation.csv").set_index("formation2")
feat = pd.read_csv(f"{OUT}/presnap_features.csv")
fy = lambda k: feat[(feat.feature == k) & (feat.value == "Yes")].iloc[0]
rt = pd.read_csv(f"{OUT}/rush_type_overall.csv").set_index("rush_type")
cov = pd.read_csv(f"{OUT}/coverage_behind_rush.csv")
covb = cov[cov.blitz == "Blitz (5+)"].set_index("coverage")

pf = pd.read_csv(f"{P}/by_formation.csv").set_index("form")
pfe = pd.read_csv(f"{P}/by_formation_by_era.csv").set_index(["era", "form"])
po = pd.read_csv(f"{P}/by_offense_class.csv").set_index("off_cls")
pox = pd.read_csv(f"{P}/offense_x_formation.csv").set_index(["off_cls", "form"])
prf = pd.read_csv(f"{P}/rush_type_by_formation.csv").set_index(["form", "rt"])
jm = pd.read_csv(f"{P}/joint_model.csv").set_index("look")

# 2022 plays NGS counts as a blitz but FTN counts as four or fewer
b22 = d[(d.season == 2022) & d.ngs_rushers.notna()]
ngs_only = b22[(b22.ngs_rushers >= 5) & (b22.rushers <= 4)]
ngs_only_n, ngs_only_epa = len(ngs_only), ngs_only.epa.mean()
ngs_only_blitzer = (ngs_only.n_blitzers > 0).mean()

# quarterback tables (qb_archetypes.py)
Q = f"{OUT}/qb"
ARCH = ["Pocket passer, quick release", "Pocket passer, holds the ball", "Mobile, quick release", "Mobile, extends plays", "Backup / low volume"]
qcut = pd.read_csv(f"{Q}/archetype_cutoffs.csv").iloc[0]
qa = pd.read_csv(f"{Q}/blitz_by_archetype.csv").set_index("archetype")
qe = pd.read_csv(f"{Q}/blitz_by_archetype_by_era.csv").set_index(["era", "archetype"])
qsel = pd.read_csv(f"{Q}/selection_blitz_rate_by_archetype.csv").set_index("archetype_vs_pocket_quick")
qselq = pd.read_csv(f"{Q}/selection_with_qb_quality.csv").set_index("Coefficient")
qselq.index = [ARCH[int(c.split("_")[1])] if c.startswith("arch_") else c for c in qselq.index]
qselp = pd.read_csv(f"{Q}/selection_prior_season_archetype.csv").set_index("archetype_prev_season")
qrob = pd.read_csv(f"{Q}/robustness_qb_controls.csv").set_index(["spec", "situation"])
qint = pd.read_csv(f"{Q}/blitz_x_archetype_within_game.csv")
qint["archetype"] = qint.archetype.str.replace(" (baseline edge)", "", regex=False)
qint = qint.set_index("archetype")
qprior = pd.read_csv(f"{Q}/blitz_by_prior_season_archetype.csv").set_index("arch_prev")
qprof = pd.read_csv(f"{Q}/qb_season_profiles.csv")
qflip = pd.read_csv(f"{Q}/archetype_flip_rates.csv").iloc[0]
qcont = pd.read_csv(f"{Q}/continuous_qb_models.csv").set_index(["model", "term"])
SPECS = list(dict.fromkeys(qrob.index.get_level_values(0)))
SPEC_SHORT = {SPECS[0]: "a", SPECS[1]: "b", SPECS[2]: "c"}
SITS = ["All dropbacks", "1st down", "2nd & 1-6", "2nd & 7+", "3rd & 1-4", "3rd & 5-9", "3rd & 10+", "4th down"]

# one definition across eleven seasons (harmonize_definitions.py)
DF = f"{OUT}/definitions"
dmap = pd.read_csv(f"{DF}/translation_table.csv", dtype={"ngs_rushers": str})
dstab = pd.read_csv(f"{DF}/translation_stability.csv").set_index("plays")
deras = pd.read_csv(f"{DF}/eras_one_definition.csv")
ERA_KEYS = ["ngs_charted", "ngs_translated", "ftn", "one", "mixed"]
deras["key"] = ERA_KEYS
deras = deras.set_index("key")
dchg = pd.read_csv(f"{DF}/era_change_test.csv").iloc[0]
dseas = pd.read_csv(f"{DF}/season_trend_one_definition.csv").set_index("season")
dsit = pd.read_csv(f"{DF}/situations_one_definition.csv")
dsit["spec"] = np.where(dsit.controls.str.startswith("Same"), "c", "a")
dsit = dsit.set_index(["spec", "situation"])
dwho = pd.read_csv(f"{DF}/who_rushes_check.csv")
dwho["key"] = ["count", "who"]
dwho = dwho.set_index("key")
rtm = pd.read_csv(f"{DF}/rush_type_model.csv")
rtm["key"] = rtm.term.map({"rt_sim": "sim", "rt_five": "five", "rt_six": "six", "rt_d8": "d8", "rt_std4": "std4"})
rtm = rtm.set_index(["spec", "baseline", "key"])


def rtx(spec, k, base="Standard 4-man"):
    return rtm.loc[(spec, base, k)]
season_corr = float(np.corrcoef(dseas.blitz_rate_one_definition, dseas.edge)[0, 1])

# the offense's side of the game (offense_response.py)
OFD = f"{OUT}/offense"
osit = pd.read_csv(f"{OFD}/run_flag_vs_pass_blitz_by_situation.csv").set_index("situation")
oval = pd.read_csv(f"{OFD}/run_flag_validity.csv")
ores = pd.read_csv(f"{OFD}/run_flag_by_result.csv").set_index("result")
ogame = pd.read_csv(f"{OFD}/game_matrix_2017_2019.csv").set_index("situation")
odes = pd.read_csv(f"{OFD}/pass_designs_2022_2026.csv").set_index("design")
oant = pd.read_csv(f"{OFD}/anticipation_2022_2026.csv")
oant["key"] = ["pass", "rpo", "screen", "pa", "def_screen", "def_pa"]
oant = oant.set_index("key")
omz = pd.read_csv(f"{OFD}/man_zone_calls_2023_2025.csv").set_index("call")
ocov = pd.read_csv(f"{OFD}/blitz_edge_by_coverage_2023_2025.csv").set_index("coverage")
GSITS = ["All", "1st down", "2nd & 1-6", "2nd & 7+", "3rd & 1-4", "3rd & 5-9", "3rd & 10+", "4th down"]
DESIGNS = ["Standard dropback", "Play action", "Screen", "RPO pass"]
MZ = ["No blitz, zone", "No blitz, man", "Blitz, zone", "Blitz, man"]

# example QB-seasons named in the text: (passer name in play-by-play, seasons, archetype)
EXAMPLES = [("T.Brady", range(2016, 2023), ARCH[0]), ("D.Brees", range(2016, 2021), ARCH[0]), ("T.Tagovailoa", range(2020, 2026), ARCH[0]),
            ("P.Mahomes", range(2018, 2026), ARCH[1]), ("C.Stroud", range(2023, 2027), ARCH[1]), ("K.Murray", range(2019, 2024), ARCH[2]),
            ("L.Jackson", range(2018, 2026), ARCH[3]), ("J.Allen", range(2018, 2027), ARCH[3])]
for nm, yrs, arch in EXAMPLES:
    got = qprof[(qprof.qb_name == nm) & qprof.season.isin(list(yrs))]
    assert len(got) == len(yrs) and (got.archetype == arch).all(), (nm, got[["season", "archetype"]])
EX_ROWS = [{"qb_name": nm, "season": y, "archetype": arch} for nm, yrs, arch in EXAMPLES for y in yrs]

SRC = {
    "opta": "https://theanalyst.com/articles/nfl-blitz-rate-minnesota-vikings-brian-flores",
    "ftn": "https://ftnfantasy.com/?p=157159",
    "pff_def": "https://www.pff.com/team-blitzing/",
    "sis": "https://www.sportsinfosolutions.com/2024/10/31/brian-flores-the-bogeyman",
    "pff_lee": "https://www.pff.com/news/nfl-how-nfl-defenses-attacked-five-man-protections-2021",
    "brown11": "https://grantland.com/features/beating-blitz/",
    "bowen14": "https://bleacherreport.com/articles/2102559-nfl-101-breaking-down-the-basics-of-the-zone-blitz",
    "cover0": "https://scoutingacademy.com/itp-glossary-cover-0/",
    "seth": "https://wsb.wharton.upenn.edu/wp-content/uploads/2023/12/Seth_2023_A.pdf",
    "sharp21": "https://www.sharpfootballanalysis.com/?p=44407",
    "defector": "https://defector.com/blitzing-is-more-common-because-formations-are-becoming-tighter",
    "kl": "https://www.nber.org/papers/w15347",
    "clg": "https://www.aeaweb.org/articles?id=10.1257/00028280260344678",
    "bundrick": "https://atu.edu/business/jbao/spring2024/01%20Bundrick.pdf",
    "nflreadr_part": "https://nflreadr.nflverse.com/reference/load_participation.html",
    "nflreadr_ftn": "https://rdrr.io/cran/nflreadr/man/load_ftn_charting.html",
    "ngs_dict": "https://nflreadr.nflverse.com/articles/dictionary_nextgen_stats.html",
    "ngs_data": "https://github.com/nflverse/nflverse-data/releases/tag/nextgen_stats",
    "espn_tua": "https://global.espn.com/nfl/story/_/id/39493805/four-ways-dolphins-qb-tua-tagovailoa-improve-2024",
}

H = []
H.append("<h1>When to Send Pressure: The Game Theory of Blitzing in the NFL by Down, Distance, Personnel, Formation and Quarterback</h1>")
H.append("<p><i>Working draft, December 19, 2026. This draft covers the abstract, definitions, theory, results by offensive look, one blitz definition across all eleven seasons, controls for the quarterback, blitzes on run plays, and the offense's side of the game. "
         "Data, further equilibrium tests, and the decision tool will follow. Numbers come from the "
         f"{a('nfl blitz data tables', SHEET_URL)} and are checked in the {a('nfl blitz fact-check log', FACTLOG_URL)}; see the {a('nfl blitz research', NOTES_URL)} notes for full tables. "
         "Every number in this draft is listed, with how to recompute it, in the fact-check notebook described in the log.</i></p>")

# ---------- Abstract ----------
SECTION[0] = "Abstract"
H.append("<h2>Abstract</h2>")
H.append(
    "<p>On every passing down, a defensive coordinator decides whether to blitz, sending five or more pass rushers, or to rush four or fewer and keep more defenders in coverage, "
    "without knowing what the offense has called. Game theory predicts that if both sides play optimally, the defense will mix its calls so that blitzing and not blitzing give up the same expected points in each situation. "
    f"We test that prediction on {V('all.n', N, 'int')} NFL dropbacks from 2016 through November 26, 2026, using play-level pass-rusher counts from NFL Next Gen Stats (2016-2021) and FTN Data (2022-2026), with Next Gen Stats' counts translated onto FTN's definition using the 2022 season both providers charted. "
    f"On that one definition, defenses blitzed on {pct('def.era.one.rate', deras.loc['one'].blitz_rate)} of dropbacks. With controls for offense, defense, field position, score and quarter, blitzes gave up fewer expected points than non-blitzes: "
    f"the blitz edge is {e3('def.era.one.edge', deras.loc['one'].edge)} EPA per dropback (95% CI {e3('def.era.one.ci_low', deras.loc['one'].ci_low)} to {e3('def.era.one.ci_high', deras.loc['one'].ci_high)}), "
    "a small edge concentrated on first down and on third down with ten or more yards to go. "
    f"Among the common offensive looks, blitzing paid most when the quarterback was under center (edge {e3('formation_all.Under center.edge', form.loc['Under center'].blitz_edge)} EPA per play) and against play action ({e3('feature.Play action.edge', fy('Play action').blitz_edge)}), and least against screens ({e3('feature.Screen.edge', fy('Screen').blitz_edge)}). "
    f"Simulated pressures, four-man rushes that include a linebacker or defensive back, allowed {e3('rush_type.sim.epa', rt.loc['4 w/ blitzer (sim pressure)'].epa)} EPA per dropback in 2022-2025, "
    f"against {e3('rush_type.std4.epa', rt.loc['4-man (standard)'].epa)} for standard four-man rushes and {e3('rush_type.five.epa', rt.loc['5-man blitz'].epa)} for five-man blitzes, while matching the five-man blitz's pressure rate. "
    f"With controls for offense, defense and situation, simulated pressures gave up {V('rush_model.a.sim.fewer', rtx('a', 'sim').epa_vs_baseline, 'less3')} fewer EPA per dropback than standard four-man rushes, against {V('rush_model.a.five.fewer', rtx('a', 'five').epa_vs_baseline, 'less3')} fewer for five-man blitzes: "
    "in these seasons, which players rushed mattered at least as much as how many, though the simulated-pressure and five-man estimates do not differ significantly. "
    f"Blitzes push outcomes toward both extremes: in 2016-2025, pressure rose from {pct('s10.pressure_no_blitz', pres_n)} to {pct('s10.pressure_blitz', pres_b)} of dropbacks and sacks from {pct('s10.sack_no_blitz', sack_n)} to {pct('s10.sack_blitz', sack_b)}, but plays of 20+ yards also rose, from {pct('s10.explosive_no_blitz', exp_n)} to {pct('s10.explosive_blitz', exp_b)}. "
    f"Defenses also choose whom to blitz: in the same situation, they blitzed mobile quarterbacks who extend plays {V('qb.sel.base.Mobile, extends plays', qsel.loc['Mobile, extends plays'].Estimate, 'pts1')} percentage points more often than quick-release pocket passers. "
    f"The blitz edge survives controls for the specific quarterback-season and for the same offense in the same game (on the as-charted counts, {e3('qb.rob.c.All dropbacks.edge', qrob.loc[(SPECS[2], 'All dropbacks')].blitz_edge)} EPA per dropback). "
    f"On the one definition, blitz rates were about {pct('def.era.ngs_translated.rate', deras.loc['ngs_translated'].blitz_rate)} from 2016 to 2021 "
    f"and {pct('def.season.2022.rate_one', dseas.loc[2022].blitz_rate_one_definition)} in 2022 before rising to {pct('def.season.2026.rate_one', dseas.loc[2026].blitz_rate_one_definition)} in 2026, "
    f"and the edge was smaller in 2022-2026 than in 2016-2021 ({e3('def.era.ftn.edge', deras.loc['ftn'].edge)} vs {e3('def.era.ngs_translated.edge', deras.loc['ngs_translated'].edge)}), though not significantly so. "
    f"Counting four-man rushes that include a linebacker or defensive back as blitzes, as PFF does, leaves the edge positive ({e3('def.who.who.edge', dwho.loc['who'].edge_all)} in 2022-2025). "
    f"Offenses respond to defenses' tendencies the way the payoffs predict: against defenses that had blitzed 10 percentage points more often in earlier games, they called more screens "
    f"({V('off.ant.screen.effect', oant.loc['screen'].effect_per_10_points, 'pts1')} percentage points), the one design that does better against a blitz than against no blitz, "
    f"and less play action ({V('off.ant.pa.effect', oant.loc['pa'].effect_per_10_points, 'pts1')} points), the common design that blitzes hurt most. "
    "On run plays, which public charting does not cover, a tracking-based flag cannot yet separate the blitz call from the play's result, so its estimates are reported as upper bounds. "
    "Judged by expected points alone, defenses blitz slightly less often than an equilibrium would predict, though the gap is small; "
    "because blitzes also widen the spread of outcomes, part of it may reflect defenses weighing more than expected points.</p>")

# ---------- 1. Definitions ----------
SECTION[0] = "1. Definitions"
H.append("<h2>1. Definitions</h2>")
H.append("<h3>1.1 Blitz and no blitz</h3>")
H.append("<p>A <b>blitz</b> is a dropback on which the defense rushes five or more players at the quarterback. <b>No blitz</b> means rushing four or fewer and dropping seven or more into coverage. "
         f"This is the count-based definition used by FTN's published team blitz rates ({a('FTN', SRC['ftn'])}) and treated as \"extra pressure\" by Opta ({a('Opta Analyst', SRC['opta'])}). "
         f"Some charting services define a blitz by who rushes rather than how many: in PFF's charting, an inside linebacker rushing in place of an outside linebacker counts as a blitz even in a four-man rush ({a('PFF', SRC['pff_def'])}). "
         "This paper uses the count definition and treats \"who rushes\" separately through the rush types in 1.2.</p>")
H.append(f"<p>Rusher counts come from two charting providers. NFL Next Gen Stats (tracking-based) covers 2016-2022, used here through 2021 with 2022 as the overlap season, and FTN Data (charted by hand) covers 2022-2026 ({a('nflreadr documentation', SRC['nflreadr_part'])}; {a('FTN license', SRC['nflreadr_ftn'])}). "
         f"On the 2022 plays both charted, they agree on blitz versus no blitz {pct('bridge.agreement', agree)} of the time, but Next Gen Stats calls {pct('bridge.ngs.blitz_rate', br_all.loc['NGS definition'].blitz_rate)} of dropbacks blitzes and FTN {pct('bridge.ftn.blitz_rate', br_all.loc['FTN definition'].blitz_rate)}. "
         f"Most of the gap is plays Next Gen Stats counts as five rushers and FTN as four: {V('bridge.ngs_only.n', ngs_only_n, 'int')} plays, {pct('bridge.ngs_only.blitzer_share', ngs_only_blitzer, 0)} of which FTN charted with a linebacker or defensive back rushing (a simulated pressure). "
         f"Those plays held offenses to {e3('bridge.ngs_only.epa', ngs_only_epa)} EPA per dropback, so the choice of definition moves the measured value of blitzing. "
         f"On those same plays, Next Gen Stats' count shows a blitz edge of {e3('bridge.ngs.edge', br_all.loc['NGS definition'].blitz_edge)} and FTN's {e3('bridge.ftn.edge', br_all.loc['FTN definition'].blitz_edge)}. "
         "The main analysis uses Next Gen Stats for 2016-2021 and FTN for 2022-2026; Section 1.5 translates the earlier seasons onto FTN's definition so all eleven can be compared on one footing.</p>")
H.append("<h3>1.2 Rush types</h3>")
c23 = d[d.season.between(2023, 2025) & d.coverage.notna()]
cov5 = c23[c23.rushers == 5].coverage.value_counts(normalize=True)
cov6 = c23[c23.rushers >= 6].coverage.value_counts(normalize=True)
r25 = d[d.season.between(2022, 2025)]
d8 = (r25.rushers <= 3).groupby(r25.down).mean()
rows = [
    ["Drop eight", "3 or fewer rushers", f"Maximum coverage; most common on 3rd and 4th down ({pct('drop8_by_down.3', d8.loc[3])} and {pct('drop8_by_down.4', d8.loc[4])} of dropbacks vs {pct('drop8_by_down.1', d8.loc[1])} on 1st)", pct('rush_type.drop8.share', rt.loc['3 or fewer (drop 8)'].share)],
    ["Standard four", "4 rushers, all from traditional rush positions", "The default call", pct('rush_type.std4.share', rt.loc['4-man (standard)'].share)],
    ["Simulated pressure", "4 rushers including at least one linebacker or DB (FTN's blitzer count)", "Brings a non-traditional rusher but rushes only four, keeping seven in coverage", pct('rush_type.sim.share', rt.loc['4 w/ blitzer (sim pressure)'].share)],
    ["Five-man blitz", "5 rushers", f"Most often Cover 1 behind it ({pct('coverage_mix.5.COVER_1', cov5.loc['COVER_1'], 0)}) or a three-deep fire zone ({pct('coverage_mix.5.COVER_3', cov5.loc['COVER_3'], 0)} Cover 3), 2023-2025", pct('rush_type.five.share', rt.loc['5-man blitz'].share)],
    ["Six-plus blitz", "6 or more rushers", f"Heavy pressure; Cover 1 ({pct('coverage_mix.6.COVER_1', cov6.loc['COVER_1'], 0)}) or Cover 0 with no deep safety ({pct('coverage_mix.6.COVER_0', cov6.loc['COVER_0'], 0)}), 2023-2025", pct('rush_type.six.share', rt.loc['6+ man blitz'].share)],
]
H.append(table(["Rush type", "Definition", "Typical purpose", "Share of dropbacks, 2022-2025"], rows))
H.append(f"<p>A simulated pressure brings a non-traditional rusher in exchange for dropping a traditional one ({a('Sports Info Solutions', SRC['sis'])}). "
         f"A fire zone rushes five with three deep and three underneath defenders behind it ({a('Bowen 2014', SRC['bowen14'])}). "
         f"Cover 0 is man coverage with no deep defender, usually behind a rush of six or more ({a('The Scouting Academy', SRC['cover0'])}). "
         "Rush types that depend on who rushes (simulated pressure) can only be identified in FTN's 2022-2025 charting.</p>")
H.append("<h3>1.3 Offensive, defensive and quarterback looks</h3><ul>"
         "<li><b>Offensive personnel class</b>, by wide receivers on the field: spread (3 or more WR), balanced (2 WR, as in 12 or 21 personnel), heavy (0-1 WR, as in 13 or 22). Fullbacks count as backs.</li>"
         "<li><b>Formation</b>: shotgun or pistol; under center; empty backfield (no back next to or behind the quarterback).</li>"
         "<li><b>Play design</b>: play action, screens and run-pass options (RPOs), charted by FTN from 2022.</li>"
         "<li><b>Defensive package</b>, by defensive backs on the field: base (4 or fewer), nickel (5), dime or more (6+).</li>"
         "<li><b>Quarterback archetype</b>, by season: pocket passer or mobile, and quick release or holds the ball (defined in 4.2).</li></ul>")
H.append("<h3>1.4 How payoffs are measured</h3>")
H.append("<p>The main payoff is expected points added (EPA) per dropback from the offense's point of view, so lower is better for the defense. "
         "The <b>blitz edge</b> is EPA allowed when not blitzing minus EPA allowed when blitzing: a positive edge means blitzing gave up fewer expected points. "
         "Secondary payoffs are success rate (EPA above zero), first-down rate (first down or touchdown on the play), pressure rate, sack rate, explosive-play rate (20+ yards) and time to throw.</p>")

H.append("<h3>1.5 Putting both providers on one definition</h3>")
H.append(f"<p>A result pooled across 2016-2026 mixes two definitions unless one provider is translated into the other. On the {V('def.overlap.plays', dmap.plays.sum(), 'int')} dropbacks of 2022 that both charted, "
         "the share that FTN called a blitz can be measured for each Next Gen Stats rusher count (table below). Every 2016-2021 play is given that share as its probability of being a blitz under FTN's count; "
         "2022-2026 plays use FTN's call directly. Blitz effects are then estimated with this probability in place of the yes/no call, which gives an unbiased slope in a linear model if the probability is right on average (regression calibration). "
         f"The translation is stable within 2022: it reproduces FTN's blitz rate on 1st and 2nd down ({pct('def.stab.early.translated', dstab.loc['1st-2nd down'].translated_rate)} vs {pct('def.stab.early.ftn', dstab.loc['1st-2nd down'].ftn_blitz_rate)}), "
         f"on 3rd and 4th down ({pct('def.stab.late.translated', dstab.loc['3rd-4th down'].translated_rate)} vs {pct('def.stab.late.ftn', dstab.loc['3rd-4th down'].ftn_blitz_rate)}), and in each half of the season. "
         "It rests on two assumptions: the providers disagreed in 2016-2021 the way they did in 2022, and the Next Gen Stats count is related to outcomes only through the blitz call it implies.</p>")
rows = []
for r in dmap.itertuples():
    k = f"def.map.{r.ngs_rushers}"
    rows.append([r.ngs_rushers, V(f"{k}.plays", r.plays, "int"), pct(f"{k}.p", r.p_ftn_blitz), pct(f"{k}.p_early", r.p_early_downs), pct(f"{k}.p_late", r.p_late_downs),
                 pct(f"{k}.p_w1_9", r.p_weeks_1_9), pct(f"{k}.p_w10", r.p_weeks_10_plus)])
H.append(table(["Next Gen Stats rushers", "2022 plays", "Share FTN called a blitz (5+)", "1st-2nd down", "3rd-4th down", "Weeks 1-9", "Weeks 10+"], rows))

H.append("<h3>1.6 Blitzes on run plays</h3>")
H.append("<p>The defense calls a blitz before the snap without knowing whether the offense will run or pass, so a blitz on a run play is the same call as on a pass play: "
         "five or more defenders sent at the line at the snap. Public charting counts rushers only on dropbacks, so on runs the call has to be inferred from player tracking. We use two criteria.</p>")
_ga = osit.loc["All"]
H.append(f"<p><b>Rule 1: the handoff snapshot.</b> Big Data Bowl 2020 has one tracking frame per run, at the handoff, for {V('runblitz.runs', _ga.runs, 'int')} runs from 2017-2019. "
         "A run is flagged as a blitz if any off-ball defender (inside linebackers, defensive backs, and outside linebackers when the defense has four or more down linemen) "
         "is at least one yard into the offensive backfield at the handoff: <i>run blitz = 1 if, for some off-ball defender, his position minus the line of scrimmage is at least one yard on the offense's side at the handoff.</i> "
         f"It flags {pct('runblitz.rate', _ga.run_flag_rate)} of runs, against a pass-blitz rate of {pct('runblitz.pass_rate', _ga.pass_blitz_rate)} on dropbacks in the same games.</p>")
_vt, _vg = oval.iloc[0], oval.iloc[1]
H.append("<p>Two checks show the flag partly measures the call. Across defense-seasons, run-flag rates and pass-blitz rates move together "
         f"(correlation {V('runblitz.team_corr', _vt.estimate, 'f2')} across {V('runblitz.team_corr.n', _vt.n, 'int')} defense-seasons). "
         f"Within a defense's season, in games where it blitzed more on passes it was also flagged more on runs: {V('runblitz.game_slope', _vg.estimate, 'f2')} points of run-flag rate per point of pass-blitz rate "
         f"(standard error {V('runblitz.game_slope.se', _vg.se, 'f2')}, p {V('runblitz.game_slope.p', _vg.p_value, 'pval')}, {V('runblitz.game_slope.n', _vg.n, 'int')} defense-games). "
         "That is what a flag that picks up the pre-snap game plan should show, though the slope is well short of one-for-one. "
         f"The flag also partly measures the result: it fires on {pct('runblitz.by_result.loss', ores.loc['0 or fewer yards'].flag_rate)} of runs that gained no yards against "
         f"{pct('runblitz.by_result.gain4', ores.loc['4+ yards'].flag_rate)} of runs that gained four or more, because a defender who is unblocked or beats his block ends up in the backfield whether or not he was sent. "
         "It also misses blitzers who were blocked at the line. Estimates that use it therefore overstate how well blitzes do against runs and are reported as upper bounds (Section 5.2).</p>")
H.append("<p><b>Rule 2: a pre-reaction model.</b> Reaction time is roughly 0.2 seconds, so where a defender lines up, how he moves just before the snap and his first tenth of a second after it cannot be a response to run or pass. "
         "On pass plays, where rushers are labeled, a model learns to predict from those features whether each defender rushed. Applied to a run, it gives each defender's probability of having been sent, "
         "and the probability of a blitz is the chance that five or more were sent: <i>P(blitz) = P(sum of rushers is 5 or more)</i>, computed from the individual probabilities (a Poisson-binomial sum). "
         "That probability enters the regressions in place of a yes/no call, as in Section 1.5. Rule 2 matches the paper's definition and avoids Rule 1's outcome problem, but it needs full tracking with frames before the snap. "
         "The code is written and tested on synthetic data; the Big Data Bowl 2025 release it was built for, like the 2024 release, has been withdrawn, so Rule 2 has no data yet. Section 5.6 lists how both rules will be validated.</p>")

# ---------- 2. Theory ----------
SECTION[0] = "2. Theory"
H.append("<h2>2. The theory: why blitz, and why not</h2>")
H.append("<h3>2.1 What a blitz buys</h3><ul>")
H.append(f"<li><b>Numbers against the protection.</b> Offenses used five-man pass protection more than 70% of the time in every season from 2018 through 2021 ({a('PFF, Lee 2022', SRC['pff_lee'])}). "
         f"Against six defenders on the line, the usual answer is a half slide, in which the center slides toward the player most likely to become a fifth rusher; that leaves one defender unblocked, and the quarterback must throw hot, usually to an underneath route ({a('PFF, Lee 2022', SRC['pff_lee'])}). "
         "A blitz forces that choice: keep more players in to block, or get the ball out before the free rusher arrives.</li>")
H.append(f"<li><b>Less time to throw.</b> Quarterbacks released the ball in {V('s10.ttt_blitz', ttt_b, 'f2')} seconds against blitzes and {V('s10.ttt_no_blitz', ttt_n, 'f2')} seconds otherwise (2016-2025, excluding sacks).</li>")
H.append(f"<li><b>More pressure and more sacks.</b> Pressure rose from {pct('s10.pressure_no_blitz', pres_n)} to {pct('s10.pressure_blitz', pres_b)} of dropbacks and sacks from {pct('s10.sack_no_blitz', sack_n)} to {pct('s10.sack_blitz', sack_b)}. "
         f"Sacks are where most of pressure's value lies: hurries and hits lower offensive EPA only slightly, while a sack lowers it sharply ({a('Seth 2023', SRC['seth'])}).</li>")
H.append(f"<li><b>Confusion.</b> Disguise before the snap aims to confuse the offense's protection call, such as which way the line slides ({a('Bowen 2014', SRC['bowen14'])}). "
         "Simulated pressures aim for the same confusion while rushing only four. "
         f"In a creeper, an off-ball defender becomes the fourth rusher and a defender who lined up on the line drops into coverage, so linemen the offense slid toward a threat end up blocking no one ({a('PFF, Lee 2022', SRC['pff_lee'])}). "
         "A creeper differs from a delayed blitz, which adds a late fifth rusher and is a blitz under this paper's definition.</li></ul>")
H.append("<h3>2.2 What a blitz costs</h3><ul>")
H.append(f"<li><b>One fewer defender in coverage.</b> Cover 1, man coverage with one deep safety, was the most common coverage behind blitzes: in 2023-2025 it was behind {pct('coverage_behind_blitz.COVER_1', covb.loc['COVER_1'].share_within_rush, 0)} of blitzes and Cover 0, with no deep safety, behind {pct('coverage_behind_blitz.COVER_0', covb.loc['COVER_0'].share_within_rush, 0)}. "
         f"Fire zones instead rush five and keep three deep and three underneath defenders in zone coverage ({a('Bowen 2014', SRC['bowen14'])}).</li>")
H.append(f"<li><b>Hot throws and checks at the line.</b> When the protection cannot block every rusher, the quarterback throws hot, usually to an underneath route ({a('PFF, Lee 2022', SRC['pff_lee'])}). "
         f"Quarterbacks also change the play or protection once they see the pressure coming: Tom Brady kept three receivers in to block against an all-out Jets blitz so his line could slide toward the overload, and Peyton Manning checked to a receiver screen against a Dolphins pressure look ({a('Brown 2011', SRC['brown11'])}).</li>")
H.append(f"<li><b>Explosive plays.</b> Plays of 20+ yards rose from {pct('s10.explosive_no_blitz', exp_n)} to {pct('s10.explosive_blitz', exp_b)} of dropbacks against blitzes, and the offense gained a first down on the play more often ({pct('s10.first_down_blitz', conv_b)} vs {pct('s10.first_down_no_blitz', conv_n)}).</li>")
H.append(f"<li><b>Offensive counters.</b> Screens are designed to let the rush through and throw behind it; against screens the blitz edge was {e3('feature.Screen.edge', fy('Screen').blitz_edge)} (95% CI {ci('feature.Screen.edge', fy('Screen').edge_ci_low, fy('Screen').edge_ci_high)}, 2022-2026). "
         f"After controls for situation and team, the screen edge is smaller and no longer significant (Section 5.3). Defenses also tend to avoid blitzing quarterbacks who release the ball quickly ({a('Sharp Football Analysis', SRC['sharp21'])}; Section 4.3 finds the same).</li></ul>")
H.append("<h3>2.3 The game</h3>")
H.append(f"<p>The blitz call is a simultaneous-move game. If a defense blitzes predictably, the offense calls blitz-beaters (screens, hot routes, max protection) and the blitz stops paying; if it never blitzes, the offense can hold the ball for deeper routes. "
         f"In a mixed-strategy equilibrium the defense blitzes at the rate that leaves it indifferent between blitzing and not, situation by situation. That indifference is testable: it is the same logic used to test penalty-kick directions ({a('Chiappori, Levitt and Groseclose 2002', SRC['clg'])}) and NFL run/pass calls ({a('Kovash and Levitt 2009', SRC['kl'])}). "
         "The situations that matter are the ones the defense can see before it calls the play: down, distance, field position, score, offensive personnel and formation, and who the quarterback is. "
         f"Coaches group these into call-sheet categories, and grouping makes near-equilibrium play achievable in practice ({a('Bundrick 2024', SRC['bundrick'])}). "
         "Because a blitz widens the spread of outcomes, the right blitz rate also depends on game state: a trailing defense gains from added variance, a leading one does not.</p>")
H.append("<h3>2.4 What theory predicts by situation, offensive look and quarterback</h3>")
rows = [
    ["Third and long (10+ yards to go)", "The offense needs a throw past the line to gain, which takes longer to develop, so an extra rusher has more time to get home; but a blitz leaves fewer defenders to tackle the receiver short of the line to gain, the usual reason to drop more into coverage.", "Ambiguous: blitzing pays if pressure arrives before the deeper route opens"],
    ["Under center, play action", "The quarterback turns his back on the fake and takes a longer drop, so routes develop later and an extra rusher has time to arrive.", "Blitzing pays"],
    ["Shotgun, spread (3+ WR)", "Quick drops and more receivers to cover, which favor the offense; but at most one back to pick up an extra rusher, which favors the blitz.", "Ambiguous: the two forces pull in opposite directions"],
    ["Empty backfield", "Five receivers and no back to pick up a rusher, but the quarterback expects pressure and has quick answers built in.", "Standard blitzes struggle; disguised pressure better"],
    ["Heavy personnel (0-1 WR)", "Tight ends and backs stay in to block, so extra rushers are more likely to be picked up, which favors the offense; but fewer routes to cover, which favors the blitz.", "Blitzing pays less"],
    ["Screens", "Built to let rushers through and throw behind them.", "Blitzing loses"],
    ["Quick-release pocket passer", "The ball is out before an extra rusher arrives, often to the area the blitzer left.", "Blitzing pays least"],
    ["Pocket passer who holds the ball", "Longer-developing reads give an unblocked rusher time to get home.", "Blitzing pays more, with explosive-play risk"],
    ["Mobile quarterback", "Can escape the free rusher, and a blitz leaves fewer defenders to rally to a scramble.", "Blitzing risky unless the rush keeps him in the pocket"],
]
H.append(table(["Offensive look", "Mechanism", "Prediction"], rows))

# ---------- 3. Results by look ----------
SECTION[0] = "3. Results by offensive look"
H.append("<h2>3. What blitzing does against each offensive look</h2>")
H.append("<p>2016-2025 regular season and playoffs unless noted (personnel and formation data end with the 2025 season). Edge = EPA when not blitzing minus EPA when blitzing; a positive edge means blitzing gave up fewer expected points.</p>")
H.append("<h3>3.1 By formation</h3>")
rows = []
for k in ["Shotgun/pistol", "Under center", "Empty backfield"]:
    x = pf.loc[k]
    ng = pfe.loc[("NGS 2016-2021", k)]
    ft = pfe.loc[("FTN 2022-2025", k)]
    key = f"by_formation.{k}"
    rows.append([k, V(f"{key}.dropbacks", x.dropbacks, "int"), pct(f"{key}.blitz_rate", x.blitz_rate), f3(f"{key}.epa_blitz", x.epa_blitz), f3(f"{key}.epa_no_blitz", x.epa_no_blitz),
                 e3(f"{key}.edge", x.edge), ci(f"{key}.edge", x.ci_low, x.ci_high), e3(f"by_formation_era.ngs.{k}.edge", ng.edge), e3(f"by_formation_era.ftn.{k}.edge", ft.edge),
                 f"{pct(key + '.pressure_blitz', x.pressure_blitz, 0)} / {pct(key + '.pressure_no_blitz', x.pressure_no_blitz, 0)}",
                 f"{pct(key + '.explosive_blitz', x.explosive_blitz)} / {pct(key + '.explosive_no_blitz', x.explosive_no_blitz)}"])
H.append(table(["Formation", "Dropbacks", "Blitz rate", "EPA vs blitz", "EPA vs no blitz", "Blitz edge", "95% CI", "Edge, 2016-21", "Edge, 2022-25", "Pressure (B / N)", "Explosive (B / N)"], rows))
uc = pf.loc["Under center"]
H.append(f"<p>Blitzing the quarterback under center paid in both charting eras ({e3('by_formation_era.ngs.Under center.edge', pfe.loc[('NGS 2016-2021', 'Under center')].edge)} and {e3('by_formation_era.ftn.Under center.edge', pfe.loc[('FTN 2022-2025', 'Under center')].edge)}), and defenses already blitz those looks most ({pct('by_formation.Under center.blitz_rate', uc.blitz_rate)}). "
         f"Opta reports the same pattern for 2026 (42.7% blitz rate under center vs 31.5% in shotgun; {a('Opta Analyst', SRC['opta'])}). "
         f"Against empty formations the edge flips between eras ({e3('by_formation_era.ngs.Empty backfield.edge', pfe.loc[('NGS 2016-2021', 'Empty backfield')].edge)} then {e3('by_formation_era.ftn.Empty backfield.edge', pfe.loc[('FTN 2022-2025', 'Empty backfield')].edge)}), so it is not a stable result.</p>")
H.append("<h3>3.2 By offensive personnel class</h3>")
rows = []
for k in ["Spread (3+ WR)", "Balanced (2 WR)", "Heavy (0-1 WR)"]:
    x = po.loc[k]
    key = f"by_offense_class.{k}"
    rows.append([k, V(f"{key}.dropbacks", x.dropbacks, "int"), pct(f"{key}.blitz_rate", x.blitz_rate), f3(f"{key}.epa_blitz", x.epa_blitz), f3(f"{key}.epa_no_blitz", x.epa_no_blitz),
                 e3(f"{key}.edge", x.edge), ci(f"{key}.edge", x.ci_low, x.ci_high), f"{pct(key + '.pressure_blitz', x.pressure_blitz, 0)} / {pct(key + '.pressure_no_blitz', x.pressure_no_blitz, 0)}"])
H.append(table(["Personnel class", "Dropbacks", "Blitz rate", "EPA vs blitz", "EPA vs no blitz", "Blitz edge", "95% CI", "Pressure (B / N)"], rows))
H.append("<h3>3.3 Personnel class by formation</h3>")
rows = []
for oc in ["Spread (3+ WR)", "Balanced (2 WR)", "Heavy (0-1 WR)"]:
    for fm in ["Shotgun/pistol", "Under center", "Empty backfield"]:
        x = pox.loc[(oc, fm)]
        key = f"class_x_formation.{oc}.{fm}"
        rows.append([oc, fm, V(f"{key}.dropbacks", x.dropbacks, "int"), pct(f"{key}.blitz_rate", x.blitz_rate), e3(f"{key}.edge", x.edge), ci(f"{key}.edge", x.ci_low, x.ci_high)])
H.append(table(["Personnel class", "Formation", "Dropbacks", "Blitz rate", "Blitz edge", "95% CI"], rows))
H.append("<h3>3.4 Which kind of pressure works against which formation (2022-2025)</h3>")
order = ["Standard 4-man", "Simulated pressure", "5-man blitz", "6+ man blitz", "Drop 8 (3 or fewer)"]
rows = []
for fm in ["Shotgun/pistol", "Under center", "Empty backfield"]:
    row = [fm]
    for r in order:
        x = prf.loc[(fm, r)]
        row.append(f"{f3(f'rush_type_x_formation.{fm}.{r}.epa', x.epa)} ({V(f'rush_type_x_formation.{fm}.{r}.plays', x.plays, 'int')})")
    rows.append(row)
H.append(table(["Formation", "Standard four", "Simulated pressure", "Five-man", "Six-plus", "Drop eight"], rows))
H.append(f"<p>EPA per dropback allowed, with play counts in parentheses. Against empty formations, simulated pressure was the best call ({f3('rush_type_x_formation.Empty backfield.Simulated pressure.epa', prf.loc[('Empty backfield', 'Simulated pressure')].epa)}) and the five-man blitz the worst ({f3('rush_type_x_formation.Empty backfield.5-man blitz.epa', prf.loc[('Empty backfield', '5-man blitz')].epa)}), "
         "which fits the prediction that disguised pressure works better against a quarterback expecting the blitz. "
         f"Against under-center dropbacks, true blitzes did better than simulated pressure (six-plus {f3('rush_type_x_formation.Under center.6+ man blitz.epa', prf.loc[('Under center', '6+ man blitz')].epa)}, five-man {f3('rush_type_x_formation.Under center.5-man blitz.epa', prf.loc[('Under center', '5-man blitz')].epa)}, simulated {f3('rush_type_x_formation.Under center.Simulated pressure.epa', prf.loc[('Under center', 'Simulated pressure')].epa)}): there, the extra body seems to matter more than the disguise. "
         "Several cells have only a few hundred plays.</p>")
H.append(f"<p>These are raw averages. The table below holds offense, defense and situation fixed, with the same controls and the same {V('def.who.count.n', dwho.loc['count'].dropbacks, 'int')} dropbacks as Section 3.8, "
         "and compares each rush type with a standard four-man rush; a negative number means fewer expected points allowed. "
         "FTN records which players rushed, not what the defense showed before the snap, so this measures who rushes rather than disguise itself.</p>")
RT_LAB = [("sim", "Simulated pressure"), ("five", "Five-man blitz"), ("six", "Six-plus blitz"), ("d8", "Drop eight")]
rows = []
for k, lab in RT_LAB:
    cells = [lab, V(f"rush_model.a.{k}.plays", rtx('a', k).plays, "int")]
    for sp in ["a", "c"]:
        x = rtx(sp, k)
        cells.append(f"{e3(f'rush_model.{sp}.{k}.epa', x.epa_vs_baseline)} ({f3(f'rush_model.{sp}.{k}.se', x.se)}, {V(f'rush_model.{sp}.{k}.p', x.p_value, 'pval')})")
    rows.append(cells)
H.append(table(["Rush type, 2022-2025", "Dropbacks", "EPA vs standard four: offense- and defense-season (SE, p)", "Same offense, same game (SE, p)"], rows))
_sf = rtx("a", "sim", "5-man blitz")
H.append(f"<p>Simulated pressure is the only rush type that did significantly better than a standard four-man rush ({e3('rush_model.a.sim.epa', rtx('a', 'sim').epa_vs_baseline)}, p = {V('rush_model.a.sim.p', rtx('a', 'sim').p_value, 'pval')}). "
         f"Compared with a five-man blitz it gave up {V('rush_model.a.sim_vs_five.fewer', _sf.epa_vs_baseline, 'less3')} fewer EPA per dropback (standard error {f3('rush_model.a.sim_vs_five.se', _sf.se)}, p = {V('rush_model.a.sim_vs_five.p', _sf.p_value, 'pval')}). "
         "So in these four seasons who rushed mattered at least as much as how many, but the data cannot say that simulated pressure beat the five-man blitz.</p>")
H.append("<h3>3.5 Holding the looks fixed together</h3>")
H.append("<p>Personnel, formation and defensive package overlap: heavier personnel lines up under center far more often, and base defenses blitz more. "
         "A regression of EPA on a blitz indicator interacted with all three, controlling for down and distance and season (standard errors clustered by game), separates them. "
         "Each row is the change in the blitz edge relative to the baseline look.</p>")
rows = []
for k in ["Baseline: shotgun/pistol, spread, nickel", "Under center", "Empty backfield", "Balanced (2 WR)", "Heavy (0-1 WR)", "Base (4 or fewer DB)", "Dime+ (6+ DB)"]:
    x = jm.loc[k]
    rows.append([k, e3(f"joint_model.{k}.edge", x.extra_blitz_edge), f3(f"joint_model.{k}.se", x.se), V(f"joint_model.{k}.p", x.p_value, "pval")])
H.append(table(["Look", "Blitz edge (baseline) or change in edge", "SE", "p"], rows))
H.append(f"<p>Once the looks are modeled together, the baseline edge ({e3('joint_model.Baseline: shotgun/pistol, spread, nickel.edge', jm.loc['Baseline: shotgun/pistol, spread, nickel'].extra_blitz_edge)}) is the only clearly significant term. "
         f"Under center changes it by {e3('joint_model.Under center.edge', jm.loc['Under center'].extra_blitz_edge)} and heavy personnel by {e3('joint_model.Heavy (0-1 WR).edge', jm.loc['Heavy (0-1 WR)'].extra_blitz_edge)} (p = {V('joint_model.Heavy (0-1 WR).p', jm.loc['Heavy (0-1 WR)'].p_value, 'pval')}), both in the predicted direction but short of 5% significance. "
         "Defensive package adds little once offense and formation are known. "
         "The baseline look, spread personnel in shotgun, is the one for which Section 2.4 saw forces pulling both ways; the data come down on the side of blitzing.</p>")

H.append("<h3>3.6 The trade-off in one table</h3>")
rows = [["Pressure rate", pct('s10.pressure_blitz', pres_b), pct('s10.pressure_no_blitz', pres_n)], ["Sack rate", pct('s10.sack_blitz', sack_b), pct('s10.sack_no_blitz', sack_n)],
        ["Explosive play (20+ yds)", pct('s10.explosive_blitz', exp_b), pct('s10.explosive_no_blitz', exp_n)],
        ["First down or TD on the play", pct('s10.first_down_blitz', conv_b), pct('s10.first_down_no_blitz', conv_n)], ["Interception rate", pct('s10.int_blitz', int_b), pct('s10.int_no_blitz', int_n)],
        ["Time to throw (s, excludes sacks)", V('s10.ttt_blitz', ttt_b, 'f2'), V('s10.ttt_no_blitz', ttt_n, 'f2')]]
H.append(table(["2016-2025 dropbacks", "Blitz", "No blitz"], rows))
H.append("<p>Blitzes trade a higher chance of a drive-ending sack for a higher chance of a drive-extending completion. The interception rate barely moves.</p>")

H.append("<h3>3.7 One definition across eleven seasons</h3>")
H.append("<p>The headline results re-estimated with every season on FTN's definition (Section 1.5). All models include offense-season, defense-season and situation fixed effects "
         "(down-and-distance group by field position, score margin and quarter) and yards to go, with standard errors clustered by game.</p>")
ERA_LAB = {"ngs_charted": "2016-2021, Next Gen Stats count", "ngs_translated": "2016-2021, translated to FTN's count", "ftn": "2022-2026, FTN's count",
           "one": "2016-2026, one definition (FTN's)", "mixed": "2016-2026, as charted (mixed)"}
rows = []
for k in ERA_KEYS:
    x = deras.loc[k]
    rows.append([ERA_LAB[k], V(f"def.era.{k}.n", x.dropbacks, "int"), pct(f"def.era.{k}.rate", x.blitz_rate), e3(f"def.era.{k}.edge", x.edge),
                 f"{e3(f'def.era.{k}.ci_low', x.ci_low)} to {e3(f'def.era.{k}.ci_high', x.ci_high)}", V(f"def.era.{k}.p", x.p_value, "pval")])
H.append(table(["Sample and definition", "Dropbacks", "Blitz rate", "Blitz edge", "95% CI", "p"], rows))
H.append(f"<p>On one definition the eleven-season edge is {e3('def.era.one.edge', deras.loc['one'].edge)}, close to the mixed-definition {e3('def.era.mixed.edge', deras.loc['mixed'].edge)}, so the main finding does not depend on how the two providers count. "
         f"As charted, without the translation, defenses blitzed on {pct('all.blitz_rate', BR)} of dropbacks, and the simple difference in means, with no controls, is {f3('all.edge', E)} fewer expected points per dropback for blitzes "
         f"(95% CI {f3('all.edge.ci_low', ELO)} to {f3('all.edge.ci_high', EHI)}). The abstract leads with the one-definition figures because the as-charted rate mixes Next Gen Stats' higher count for 2016-2021 with FTN's for 2022-2026. "
         f"The edge was larger in 2016-2021 than in 2022-2026, but in a model that estimates both at once the change ({e3('def.change.edge', dchg.change_in_edge_2022_2026)}, standard error {f3('def.change.se', dchg.se_change)}) "
         f"is not statistically significant (p = {V('def.change.p', dchg.p_change, 'pval')}).</p>")
rows = []
for yr, x in dseas.iterrows():
    k = f"def.season.{yr}"
    rows.append([str(yr) + (" (through Nov. 26)" if yr == 2026 else ""), x.source, V(f"{k}.n", x.dropbacks, "int"), pct(f"{k}.rate_charted", x.blitz_rate_as_charted),
                 pct(f"{k}.rate_one", x.blitz_rate_one_definition), e3(f"{k}.edge", x.edge), f"{e3(f'{k}.ci_low', x.ci_low)} to {e3(f'{k}.ci_high', x.ci_high)}"])
H.append(table(["Season", "Rusher counts from", "Dropbacks", "Blitz rate as charted", "Blitz rate, one definition", "Blitz edge", "95% CI"], rows))
H.append(f"<p>On one definition, blitz rates held at about 20-22% from 2016 through 2022 and then rose: {pct('def.season.2023.rate_one', dseas.loc[2023].blitz_rate_one_definition)} in 2023, "
         f"{pct('def.season.2024.rate_one', dseas.loc[2024].blitz_rate_one_definition)} in 2024, {pct('def.season.2025.rate_one', dseas.loc[2025].blitz_rate_one_definition)} in 2025 and "
         f"{pct('def.season.2026.rate_one', dseas.loc[2026].blitz_rate_one_definition)} in 2026 so far. The drop between 2021 and 2022 in the charted series is a change of provider, not of strategy. "
         f"Single-season edges are too noisy to show a trend, and they are not lower in the seasons with more blitzing (correlation {V('def.season.corr', season_corr, 'f2')} across the eleven seasons), "
         "so these data neither show nor rule out defenses closing the gap as they blitz more.</p>")
rows = []
for sit_ in ["1st down", "2nd & 1-6", "2nd & 7+", "3rd & 1-4", "3rd & 5-9", "3rd & 10+", "4th down"]:
    cells = [sit_]
    for sp in ["a", "c"]:
        x = dsit.loc[(sp, sit_)]
        cells.append(f"{e3(f'def.sit.{sp}.{sit_}.edge', x.edge)} ({V(f'def.sit.{sp}.{sit_}.p', x.p_value, 'pval')})")
    rows.append(cells)
H.append(table(["Situation, one definition, 2016-2026", "Offense- and defense-season (p)", "Same offense, same game (p)"], rows))
H.append(f"<p>First down ({e3('def.sit.c.1st down.edge', dsit.loc[('c', '1st down')].edge)} in the same-game version) and third and 10 or more "
         f"({e3('def.sit.c.3rd & 10+.edge', dsit.loc[('c', '3rd & 10+')].edge)}) remain significant on one definition; third and 5-9 does not "
         f"(p = {V('def.sit.c.3rd & 5-9.p', dsit.loc[('c', '3rd & 5-9')].p_value, 'pval')}).</p>")
H.append("<h3>3.8 Counting who rushes instead of how many</h3>")
H.append(f"<p>Some charting services and coaches call a four-man rush that includes a linebacker or defensive back a blitz. FTN charts who rushes for 2022-2025, so the main estimate can be repeated "
         f"under that definition on the same {V('def.who.count.n', dwho.loc['count'].dropbacks, 'int')} dropbacks (four-man rushes without a charted blitzer count are left out). Same controls as 3.7.</p>")
rows = []
WHO_LAB = {"count": "Count: 5+ rushers", "who": "Who rushes: 5+, or 4 including a linebacker or DB"}
for k in ["count", "who"]:
    x = dwho.loc[k]
    cells = [WHO_LAB[k], pct(f"def.who.{k}.rate", x.blitz_rate), f"{e3(f'def.who.{k}.edge', x.edge_all)} ({V(f'def.who.{k}.p', x.p_all, 'pval')})"]
    for sit_ in ["1st down", "3rd & 5-9", "3rd & 10+"]:
        e_, se_ = x[f"edge_{sit_}"], x[f"se_{sit_}"]
        cells.append(f"{e3(f'def.who.{k}.{sit_}.edge', e_)} ({e3(f'def.who.{k}.{sit_}.ci_low', e_ - 1.96 * se_)} to {e3(f'def.who.{k}.{sit_}.ci_high', e_ + 1.96 * se_)})")
    rows.append(cells)
H.append(table(["Definition, 2022-2025", "Blitz rate", "Blitz edge (p)", "1st down (95% CI)", "3rd & 5-9 (95% CI)", "3rd & 10+ (95% CI)"], rows))
H.append(f"<p>Under the who-rushes definition the blitz rate rises from {pct('def.who.count.rate', dwho.loc['count'].blitz_rate)} to {pct('def.who.who.rate', dwho.loc['who'].blitz_rate)} "
         f"and the edge from {e3('def.who.count.edge', dwho.loc['count'].edge_all)} to {e3('def.who.who.edge', dwho.loc['who'].edge_all)}, because simulated pressures did well (Section 3.4). "
         "The conclusion that blitzing carries a small positive edge does not depend on the definition. In these four seasons alone, though, the situation estimates are imprecise under either definition: "
         f"the third-and-10-or-more edge is {e3('def.who.count.3rd & 10+.edge', dwho.loc['count']['edge_3rd & 10+'])}, with a confidence interval wide enough to include both zero and the pooled estimate, "
         "so the pooled third-and-long result rests mainly on 2016-2021.</p>")

# ---------- 4. Quarterback ----------
SECTION[0] = "4. Quarterback controls"
H.append("<h2>4. Who the quarterback is: selection and quarterback controls</h2>")
H.append("<h3>4.1 Why the quarterback matters for the estimate</h3>")
H.append("<p>Defensive coordinators decide whether to blitz knowing who the quarterback is. If they blitz the quarterbacks they expect to beat and avoid the ones who punish pressure, "
         "a simple comparison of blitzes and non-blitzes mixes the value of blitzing with the quality of the quarterbacks that were blitzed. "
         "This section measures that selection and then removes it in three ways: by quarterback archetype, by comparing plays against the same quarterback in the same season, and by comparing plays from the same offense in the same game.</p>")
H.append("<h3>4.2 Quarterback archetypes</h3>")
H.append(f"<p>Each quarterback-season gets two measures. <b>Mobility</b> is the share of his plays (dropbacks plus designed quarterback runs) that end with him running: scrambles plus designed runs, from nflverse play-by-play, regular season and playoffs, kneel-downs excluded. "
         f"<b>Release speed</b> is his Next Gen Stats average time to throw: time from snap to throw on pass attempts, sacks excluded ({a('NGS data dictionary', SRC['ngs_dict'])}; {a('nflverse Next Gen Stats', SRC['ngs_data'])}), regular season. "
         f"Among the {V('qb.cut.qualifying_qb_seasons', qcut.qualifying_qb_seasons, 'int')} quarterback-seasons with 150 or more dropbacks, a quarterback is <b>mobile</b> if his mobility is in the top 30% (at least {pct('qb.cut.mobility_70th_pct', qcut.mobility_cut_70th_pct)} of plays) "
         f"and has a <b>quick release</b> if his time to throw is below the median ({V('qb.cut.ttt_median', qcut.time_to_throw_median, 'f2')} seconds). Quarterback-seasons under 150 dropbacks, and the few dropbacks with no passer recorded, form a backup / low-volume group. "
         "Labels are assigned season by season, so a quarterback can change groups. 2026 labels use Weeks 1-11, the complete weeks when the data were pulled.</p>")
H.append(f"<p>Fixed cut-offs make quarterbacks who sit near a line switch groups from one season to the next on small changes: "
         f"across the {V('qb.flip.pairs', qflip.consecutive_pairs, 'int')} pairs of back-to-back qualifying seasons, {pct('qb.flip.raw', qflip.flip_rate_raw)} of labels changed. "
         f"To keep that noise out of the groups, a quarterback whose mobility is within {pct('qb.buffer.mobility', qflip.buffer_mobility)} of plays of the mobility cut-off, or whose time to throw is within {V('qb.buffer.ttt', qflip.buffer_ttt_s, 'f2')} seconds of the median, "
         f"keeps the side of that line he was on the season before (when that season also qualified). "
         f"If his numbers put him on the other side of the line for a second straight season, he switches, so a quarterback whose style has really shifted is not held on his old side. "
         "Outside those bands the label always follows the season's own numbers. "
         f"The buffer uses only earlier seasons and holds any label for at most one season. It changes {V('qb.flip.held', qflip.seasons_held_by_buffer, 'int')} quarterback-season labels and lowers the share that change from one season to the next to {pct('qb.flip.buffered', qflip.flip_rate_buffered)}. "
         "Section 4.6 also drops the groups altogether and uses mobility and time to throw as continuous measures, which no cut-off can affect.</p>")
H.append("<p>The labels match how these quarterbacks are usually described. Tom Brady (2016-2022), Drew Brees (2016-2020) and Tua Tagovailoa (2020-2025) are quick-release pocket passers in every season; "
         "Patrick Mahomes (2018-2025) and C.J. Stroud (2023-2026) are pocket passers who hold the ball; Kyler Murray (2019-2023) is mobile with a quick release; "
         "Lamar Jackson (2018-2025) and Josh Allen (2018-2026) are mobile quarterbacks who extend plays. "
         f"As an outside check on the release-speed input, Next Gen Stats' 2023 time to throw for Tagovailoa in our data, {V('qb.check.tua_2023_ttt', qprof[(qprof.qb_name == 'T.Tagovailoa') & (qprof.season == 2023)].ttt.iloc[0], 'f2')} seconds, matches the fastest-in-the-league figure ESPN reported ({a('ESPN', SRC['espn_tua'])}).</p>")
H.append("<h3>4.3 Do defenses blitz some quarterbacks more?</h3>")
H.append("<p>A linear probability model of the blitz call on archetype, with fixed effects for the defense-season and for the situation (down-and-distance group by field position, score margin and quarter), compares blitz rates in the same situation against the same defense's other opponents. "
         "Each cell is the extra blitz rate, in percentage points, relative to quick-release pocket passers, with the p-value in parentheses (standard errors clustered by game).</p>")
rows = []
for k in ARCH[1:]:
    r0 = qsel.loc[k]
    r1 = qselq.loc[k]
    base = f"{V(f'qb.sel.base.{k}', r0.Estimate, 'pts1')} ({V(f'qb.sel.base.{k}.p', r0['Pr(>|t|)'], 'pval')})"
    qual = f"{V(f'qb.sel.quality.{k}', r1.Estimate, 'pts1')} ({V(f'qb.sel.quality.{k}.p', r1['Pr(>|t|)'], 'pval')})"
    if k in qselp.index:
        r2 = qselp.loc[k]
        prior = f"{V(f'qb.sel.prior.{k}', r2.Estimate, 'pts1')} ({V(f'qb.sel.prior.{k}.p', r2['Pr(>|t|)'], 'pval')})"
    else:
        prior = "n/a"
    rows.append([k, base, qual, prior])
H.append(table(["Archetype (vs quick-release pocket passer)", "Same situation and defense", "+ quarterback's season EPA per dropback", "Using last season's archetype"], rows))
H.append(f"<p>Defenses blitz mobile quarterbacks more, not less: {V('qb.sel.base.Mobile, extends plays', qsel.loc['Mobile, extends plays'].Estimate, 'pts1')} points for those who extend plays and {V('qb.sel.base.Mobile, quick release', qsel.loc['Mobile, quick release'].Estimate, 'pts1')} for those with a quick release. "
         f"That is not a disguised quality effect: adding the quarterback's own EPA per dropback for the season leaves the mobile gap at {V('qb.sel.quality.Mobile, extends plays', qselq.loc['Mobile, extends plays'].Estimate, 'pts1')} points, "
         f"while the backup gap shrinks from {V('qb.sel.base.Backup / low volume', qsel.loc['Backup / low volume'].Estimate, 'pts1')} to {V('qb.sel.quality.Backup / low volume', qselq.loc['Backup / low volume'].Estimate, 'pts1')}, consistent with defenses also blitzing weaker passers. "
         "Labeling each quarterback by his previous season, which this season's blitzes cannot influence, gives the same ordering. "
         "Quick-release pocket passers are blitzed least, as Sharp Football Analysis reported in 2021.</p>")
H.append("<h3>4.4 Blitz results by archetype</h3>")
rows = []
for k in ARCH:
    x = qa.loc[k]
    key = f"qb.arch.{k}"
    rows.append([k, V(f"{key}.qb_seasons", x.qb_seasons, "int"), V(f"{key}.dropbacks", x.dropbacks, "int"), pct(f"{key}.blitz_rate", x.blitz_rate),
                 f3(f"{key}.epa_blitz", x.epa_blitz), f3(f"{key}.epa_no_blitz", x.epa_no_blitz), e3(f"{key}.edge", x.edge), ci(f"{key}.edge", x.ci_low, x.ci_high),
                 e3(f"qb.era.ngs.{k}.edge", qe.loc[("NGS 2016-2021", k)].edge), e3(f"qb.era.ftn.{k}.edge", qe.loc[("FTN 2022-2026", k)].edge),
                 f"{pct(key + '.sack_blitz', x.sack_blitz)} / {pct(key + '.sack_no_blitz', x.sack_no_blitz)}",
                 f"{pct(key + '.scramble_blitz', x.scramble_blitz)} / {pct(key + '.scramble_no_blitz', x.scramble_no_blitz)}"])
H.append(table(["Archetype", "QB-seasons", "Dropbacks", "Blitz rate", "EPA vs blitz", "EPA vs no blitz", "Blitz edge", "95% CI", "Edge, 2016-21", "Edge, 2022-26", "Sack (B / N)", "Scramble (B / N)"], rows))
me = qa.loc["Mobile, extends plays"]
ph = qa.loc["Pocket passer, holds the ball"]
H.append(f"<p>2016 through November 26, 2026. The edge is smallest against quick-release pocket passers ({e3('qb.arch.Pocket passer, quick release.edge', qa.loc['Pocket passer, quick release'].edge)}), as theory predicts, "
         f"and about {e3('qb.arch.Mobile, extends plays.edge', me.edge)} against every other group of starters; the intervals for pocket passers who hold the ball ({ci('qb.arch.Pocket passer, holds the ball.edge', ph.ci_low, ph.ci_high)}) "
         f"and for mobile quarterbacks who extend plays ({ci('qb.arch.Mobile, extends plays.edge', me.ci_low, me.ci_high)}) exclude zero. "
         f"That runs against the worry that a free rusher simply gets escaped: against every archetype, blitzes lowered the scramble rate (for play-extenders, from {pct('qb.arch.Mobile, extends plays.scramble_no_blitz', me.scramble_no_blitz)} to {pct('qb.arch.Mobile, extends plays.scramble_blitz', me.scramble_blitz)}) "
         f"and raised the sack rate (from {pct('qb.arch.Mobile, extends plays.sack_no_blitz', me.sack_no_blitz)} to {pct('qb.arch.Mobile, extends plays.sack_blitz', me.sack_blitz)}). "
         f"The archetype pattern is mostly a 2016-2021 result: in the FTN seasons the edges shrink, and none of the five is distinguishable from zero.</p>")
H.append("<h3>4.5 Does the blitz edge survive quarterback controls?</h3>")
H.append("<p>Each column re-estimates the blitz edge by situation with stronger controls for who is on the field. All three include the situation fixed effects from 4.3 and yards to go. "
         "(a) adds offense-season and defense-season fixed effects; (b) adds a fixed effect for the specific quarterback in that season; "
         "(c) replaces them with a fixed effect for the offense in that game, so blitzes are compared with non-blitzes against the same quarterback, line, play-caller and opponent on the same day. "
         "Cells show the edge with the p-value in parentheses (standard errors clustered by game).</p>")
rows = []
for sit in SITS:
    row = [sit]
    for sp in SPECS:
        x = qrob.loc[(sp, sit)]
        k = f"qb.rob.{SPEC_SHORT[sp]}.{sit}"
        row.append(f"{e3(k + '.edge', x.blitz_edge)} ({V(k + '.p', x.p_value, 'pval')})")
    rows.append(row)
H.append(table(["Situation", "(a) Offense- and defense-season", "(b) + quarterback-season", "(c) Same offense, same game"], rows))
H.append(f"<p>The edge barely moves: overall it is {e3('qb.rob.a.All dropbacks.edge', qrob.loc[(SPECS[0], 'All dropbacks')].blitz_edge)}, {e3('qb.rob.b.All dropbacks.edge', qrob.loc[(SPECS[1], 'All dropbacks')].blitz_edge)} and {e3('qb.rob.c.All dropbacks.edge', qrob.loc[(SPECS[2], 'All dropbacks')].blitz_edge)} across the three versions. "
         f"First down ({e3('qb.rob.c.1st down.edge', qrob.loc[(SPECS[2], '1st down')].blitz_edge)} in the strictest version) and third and 10 or more ({e3('qb.rob.c.3rd & 10+.edge', qrob.loc[(SPECS[2], '3rd & 10+')].blitz_edge)}) stay significant in all three; "
         f"third and 5-9 stays borderline (p = {V('qb.rob.c.3rd & 5-9.p', qrob.loc[(SPECS[2], '3rd & 5-9')].p_value, 'pval')} in the strictest version). "
         f"With these finer controls, the estimates are a little larger than the simple overall edge ({f3('all.edge', E)}). "
         "So the main finding is not an artifact of which quarterbacks defenses chose to blitz.</p>")
H.append("<h3>4.6 Does the edge differ by archetype?</h3>")
rows = []
for k in ARCH:
    x = qint.loc[k]
    p_ = qprior.loc[k] if k in qprior.index else None
    lab = "Baseline edge" if k == ARCH[0] else "Change vs quick-release pocket passer"
    prior = f"{e3(f'qb.prior.{k}.edge', p_.edge)} ({ci(f'qb.prior.{k}.edge', p_.ci_low, p_.ci_high)})" if p_ is not None else "n/a"
    rows.append([k, lab, e3(f"qb.within_game.{k}.edge", x.blitz_edge_or_change), f3(f"qb.within_game.{k}.se", x.se), V(f"qb.within_game.{k}.p", x.p_value, "pval"), prior])
H.append(table(["Archetype", "Within-game term", "Estimate", "SE", "p", "Edge using last season's label (95% CI)"], rows))
H.append("<p>Within the same offense and game, none of the differences between archetypes is statistically significant, although every point estimate says blitzing paid more against the other groups than against quick-release pocket passers. "
         "Labeling quarterbacks by their previous season also gives the smallest edge against quick-release pocket passers.</p>")
_n_same = qcont.loc[("edge, same offense same game", "edge at both cut-offs")].dropbacks
_n_prev = qcont.loc[("edge, previous season's measures", "edge at both cut-offs")].dropbacks
H.append("<p>Groups depend on where the cut-offs are drawn. The table below drops them: mobility and time to throw enter as continuous measures, centered on the two cut-offs, "
         "so the baseline row is the edge against a quarterback who sits on both lines. The same-game version uses the same fixed effects as the archetype model above; the previous-season version uses each quarterback's measures from the season before, which this season's blitzes cannot move. "
         f"Qualifying quarterback-seasons only ({V('qb.cont.dropbacks', _n_same, 'int')} and {V('qb.cont.prev.dropbacks', _n_prev, 'int')} dropbacks).</p>")
CT = [("edge at both cut-offs", "base", "Blitz edge at both cut-offs"), ("edge change per 5 pts mobility", "mob", "Change per 5 more points of mobility"),
      ("edge change per 0.1 s time to throw", "ttt", "Change per 0.1 s more time to throw")]
rows = []
for term, k, lab in CT:
    x = qcont.loc[("edge, same offense same game", term)]
    y = qcont.loc[("edge, previous season's measures", term)]
    rows.append([lab, f"{e3(f'qb.cont.edge.{k}', x.estimate)} ({f3(f'qb.cont.edge.{k}.se', x.se)})", V(f"qb.cont.edge.{k}.p", x.p_value, "pval"),
                 f"{e3(f'qb.cont.prev.{k}', y.estimate)} ({V(f'qb.cont.prev.{k}.p', y.p_value, 'pval')})"])
H.append(table(["Term", "Same offense, same game (SE)", "p", "Previous season's measures (p)"], rows))
_sm, _st = qcont.loc[("selection", "blitz rate per 5 pts mobility")], qcont.loc[("selection", "blitz rate per 0.1 s time to throw")]
H.append(f"<p>Both slopes point the way theory expects, with blitzing paying more against quarterbacks who run more and who hold the ball longer, but neither is statistically significant "
         f"(p = {V('qb.cont.edge.mob.p', qcont.loc[('edge, same offense same game', 'edge change per 5 pts mobility')].p_value, 'pval')} and {V('qb.cont.edge.ttt.p', qcont.loc[('edge, same offense same game', 'edge change per 0.1 s time to throw')].p_value, 'pval')}). "
         f"The selection result does not depend on the groups either: in the same situation against the same defense, blitz rates rise {V('qb.cont.sel.mob', _sm.estimate, 'pts1')} points for every 5 points of mobility (p {V('qb.cont.sel.mob.p', _sm.p_value, 'pval')}) "
         f"and {V('qb.cont.sel.ttt', _st.estimate, 'pts1')} points for every 0.1 s of time to throw (p {V('qb.cont.sel.ttt.p', _st.p_value, 'pval')}). "
         "The honest reading is suggestive: blitzing appears to pay a little more against quarterbacks who run or hold the ball, and defenses already lean that way, but not by enough to separate from noise.</p>")
H.append("<h3>4.7 Limits</h3><ul>"
         f"<li>The mobile, quick-release group is small ({V('qb.arch.Mobile, quick release.qb_seasons', qa.loc['Mobile, quick release'].qb_seasons, 'int')} quarterback-seasons).</li>"
         "<li>Time to throw is partly caused by being blitzed, which is why the previous-season labels and measures are reported alongside.</li>"
         "<li>The group results move with the labels of quarterbacks near the cut-offs (the buffer in 4.2 moves some group edges noticeably), so the continuous estimates in 4.6 are the firmer test.</li>"
         "<li>Play-by-play has no flag for quarterback sneaks, so sneaks count as designed runs; that nudges short-yardage sneak specialists toward the mobile group.</li>"
         "<li>A further check is to model each play's probability of a blitz and reweight plays so blitzes and non-blitzes look alike before comparing them (propensity weighting).</li></ul>")

SECTION[0] = "5. The offense's side of the game"
H.append("<h2>5. The offense's side of the game</h2>")
H.append("<h3>5.1 The game</h3>")
H.append("<p>Sections 3 and 4 hold the offense's call fixed and ask whether blitzing paid. In the game, the offense also chooses, and both sides call plays before the snap without seeing the other's call. "
         "The offense chooses run or pass and, on a pass, a design: a standard dropback, play action, a screen, or a run-pass option thrown as a pass (RPO pass). "
         "The defense chooses blitz or no blitz, and with it man or zone coverage. Each side's best call depends on how often the other makes each of its calls. "
         "Blitzing pays over all plays only if what it gains against passes outweighs what it may lose against runs, weighted by how often the offense passes in that situation; "
         "passing pays more than running only after accounting for how often the defense blitzes. In a mixed-strategy equilibrium each side is indifferent among the calls it uses. "
         "This section measures the payoff in each cell of that game and asks whether each side's calls respond to the other's tendencies. "
         "Quick passes are not treated as a separate design: no charting flags a quick pass before the snap, and time to throw is partly caused by the blitz itself.</p>")
_g = ogame.loc["All"]
H.append("<h3>5.2 Run or pass against blitz or no blitz (2017-2019)</h3>")
H.append("<p>Runs come from Big Data Bowl 2020 with Rule 1's flag (Section 1.6); dropbacks from the same regular-season games use Next Gen Stats' rusher count. "
         "One model per situation fits EPA on blitz, pass and their interaction, with offense-season, defense-season and situation-cell fixed effects and yards to go, standard errors clustered by game. "
         "The all-plays edge weights the run and pass edges by how often offenses actually passed in that situation. The break-even run edge is how badly blitzes would have to do against runs for the all-plays edge to be zero. "
         "The offense's gain from passing is the EPA advantage of passing over running at the defense's actual blitz rate. Edges are from the defense's point of view; the gain from passing is from the offense's.</p>")
rows = []
for s_ in GSITS:
    x = ogame.loc[s_]
    k = f"off.game.{s_}"
    rows.append([s_ if s_ != "All" else "All situations", V(f"{k}.runs", x.n_run_blitz + x.n_run_no, "int"), V(f"{k}.dropbacks", x.n_pass_blitz + x.n_pass_no, "int"),
                 pct(f"{k}.pass_share", x.pass_share), f"{e3(f'{k}.edge_pass', x.edge_pass)} ({V(f'{k}.p_pass', x.p_pass, 'pval')})",
                 f"{e3(f'{k}.edge_run', x.edge_run)} ({V(f'{k}.p_run', x.p_run, 'pval')})", f"{e3(f'{k}.edge_all', x.edge_all)} ({V(f'{k}.p_all', x.p_all, 'pval')})",
                 e3(f"{k}.break_even", x.break_even_run_edge), f"{e3(f'{k}.pass_adv', x.pass_advantage)} ({V(f'{k}.p_pass_adv', x.p_pass_adv, 'pval')})"])
H.append(table(["Situation", "Runs", "Dropbacks", "Pass share", "Blitz edge on passes (p)", "Blitz edge on runs, upper bound (p)", "All plays, upper bound (p)",
                "Break-even edge on runs", "Offense's gain from passing (p)"], rows))
_s2 = ogame.loc["2nd & 1-6"]
_s1 = ogame.loc["1st down"]
_s34 = ogame.loc["3rd & 1-4"]
H.append(f"<p>Over all situations in these seasons, the blitz edge was {e3('off.game.All.edge_pass', _g.edge_pass)} on passes (p = {V('off.game.All.p_pass', _g.p_pass, 'pval')}) "
         f"and, by Rule 1, {e3('off.game.All.edge_run', _g.edge_run)} on runs. Weighted by the offense's {pct('off.game.All.pass_share', _g.pass_share)} pass share, the all-plays edge is "
         f"{e3('off.game.All.edge_all', _g.edge_all)} (p {V('off.game.All.p_all', _g.p_all, 'pval')}), an upper bound. Because Rule 1 overstates blitz success against runs, the useful number is the break-even: "
         f"blitzing would stop paying over all plays only if blitzes cost the defense more than {f3('off.game.All.break_even_cost', -_g.break_even_run_edge)} expected points per run. "
         f"The strongest case is second and 1-6, where the edge holds on both runs and passes ({e3('off.game.2nd & 1-6.edge_run', _s2.edge_run)} and {e3('off.game.2nd & 1-6.edge_pass', _s2.edge_pass)}; "
         f"all plays {e3('off.game.2nd & 1-6.edge_all', _s2.edge_all)}, p = {V('off.game.2nd & 1-6.p_all', _s2.p_all, 'pval')}). "
         f"In these three seasons the first-down pass edge is small ({e3('off.game.1st down.edge_pass', _s1.edge_pass)}, p = {V('off.game.1st down.p_pass', _s1.p_pass, 'pval')}), smaller than over 2016-2026 (Section 3.7).</p>")
H.append(f"<p>On the offense's side, the gain from passing over running was {e3('off.game.All.pass_adv', _g.pass_advantage)} expected points per play at the defense's actual blitz rate, "
         f"and passing was ahead in every situation except third and 1-4, where running did about as well ({e3('off.game.3rd & 1-4.pass_adv', _s34.pass_advantage)}, p = {V('off.game.3rd & 1-4.p_pass_adv', _s34.p_pass_adv, 'pval')}). "
         f"Offenses still ran on {pct('off.game.All.run_share', 1 - _g.pass_share)} of these plays. Neither side is indifferent between its calls: judged by EPA alone, offenses run too often, the pattern Kovash and Levitt found for 2001-2005, "
         "and defenses blitz too little unless blitzes do much worse against runs than Rule 1 suggests. "
         "EPA leaves out some of what each call buys (running uses clock and protects a lead, and sets up play action), so this tests EPA-maximizing play, not every coach's objective.</p>")
H.append("<h3>5.3 Pass designs against blitz and no blitz (2022-2026)</h3>")
H.append("<p>Designs are mutually exclusive: screens first, then RPO passes, then play action, then standard dropbacks. "
         "Simple edges are differences in means, as in Section 3; adjusted edges come from one model with an edge for each design, the usual fixed effects and yards to go, standard errors clustered by game.</p>")
rows = []
for k_ in DESIGNS:
    x = odes.loc[k_]
    k = f"off.design.{k_}"
    rows.append([k_, V(f"{k}.n", x.dropbacks, "int"), pct(f"{k}.share", x.share), pct(f"{k}.blitz_rate", x.blitz_rate), e3(f"{k}.epa_blitz", x.epa_blitz),
                 e3(f"{k}.epa_no_blitz", x.epa_no_blitz), f"{pct(f'{k}.pressure_blitz', x.pressure_blitz, 0)} / {pct(f'{k}.pressure_no_blitz', x.pressure_no_blitz, 0)}",
                 e3(f"{k}.edge_simple", x.epa_no_blitz - x.epa_blitz), f"{e3(f'{k}.edge', x.edge)} ({ci(f'{k}.edge', x.ci_low, x.ci_high)})", V(f"{k}.p", x.p_value, "pval")])
H.append(table(["Design", "Dropbacks", "Share", "Blitz rate faced", "EPA vs blitz", "EPA vs no blitz", "Pressure (B / N)", "Blitz edge, simple", "Blitz edge, adjusted (95% CI)", "p"], rows))
_dp, _dr, _ds, _dd = odes.loc["Play action"], odes.loc["RPO pass"], odes.loc["Screen"], odes.loc["Standard dropback"]
H.append(f"<p>Defenses blitzed play action ({pct('off.design.Play action.blitz_rate', _dp.blitz_rate)}) and RPO passes ({pct('off.design.RPO pass.blitz_rate', _dr.blitz_rate)}) more than standard dropbacks "
         f"({pct('off.design.Standard dropback.blitz_rate', _dd.blitz_rate)}), partly because play action is used more under center and on early downs, where defenses blitz more. "
         f"Blitzing paid most against RPO passes ({e3('off.design.RPO pass.edge', _dr.edge)}, p = {V('off.design.RPO pass.p', _dr.p_value, 'pval')}, but only {V('off.design.RPO pass.n', _dr.dropbacks, 'int')} dropbacks) "
         f"and play action ({e3('off.design.Play action.edge', _dp.edge)}, p = {V('off.design.Play action.p', _dp.p_value, 'pval')}), and least against screens "
         f"({e3('off.design.Screen.edge', _ds.edge)}, 95% CI {ci('off.design.Screen.edge', _ds.ci_low, _ds.ci_high)}). "
         f"From the offense's side, a screen is the one design that gained against a blitz: it averaged {e3('off.design.Screen.epa_blitz', _ds.epa_blitz)} EPA against a blitz and "
         f"{e3('off.design.Screen.epa_no_blitz', _ds.epa_no_blitz)} against no blitz, while every other design did worse against a blitz. "
         "That is what a blitz-beater looks like: a design that is poor on average and good exactly when the defense sends extra rushers. "
         "Section 3's play-action and screen figures are simple comparisons on FTN's overlapping flags, so they differ slightly from the simple edges here.</p>")
H.append("<h3>5.4 Do offenses and defenses anticipate each other? (2022-2026)</h3>")
H.append("<p>Each team's tendency is measured from its earlier games that season, from its third game on, so it is information both sides had before kickoff. "
         "Each row is a linear probability model with offense-season (or, for the defense's call, defense-season) and situation-cell fixed effects, standard errors clustered by game. "
         "Effects are per 10 percentage points of the opponent's earlier rate; across games, opponents' earlier blitz rates have a standard deviation of "
         f"{pct('off.ant.blitz_sd', oant.loc['screen'].tendency_sd)}.</p>")
ANT_LAB = {"pass": "Offense passes (all plays)", "rpo": "Offense calls an RPO (all plays)", "screen": "Offense calls a screen (dropbacks)", "pa": "Offense calls play action (dropbacks)",
           "def_screen": "Defense blitzes, by offense's earlier screen rate (dropbacks)", "def_pa": "Defense blitzes, by offense's earlier play-action rate (dropbacks)"}
rows = []
for k_ in ANT_LAB:
    x = oant.loc[k_]
    k = f"off.ant.{k_}"
    rows.append([ANT_LAB[k_], V(f"{k}.n", x.plays, "int"), pct(f"{k}.base", x.mean_outcome), V(f"{k}.effect", x.effect_per_10_points, "pts1"), V(f"{k}.p", x.p_value, "pval")])
H.append(table(["Call", "Plays", "Base rate", "Change per 10 points of the opponent's earlier rate (percentage points)", "p"], rows))
_a = oant
H.append(f"<p>Against defenses that had blitzed 10 points more often, offenses moved the way the payoffs in 5.3 favor: they called more screens ({V('off.ant.screen.effect', _a.loc['screen'].effect_per_10_points, 'pts1')} points; "
         f"base rate {pct('off.ant.screen.base', _a.loc['screen'].mean_outcome)}, p = {V('off.ant.screen.p', _a.loc['screen'].p_value, 'pval')}) and less play action ({V('off.ant.pa.effect', _a.loc['pa'].effect_per_10_points, 'pts1')} points; "
         f"base rate {pct('off.ant.pa.base', _a.loc['pa'].mean_outcome)}, p {V('off.ant.pa.p', _a.loc['pa'].p_value, 'pval')}). They also passed more often overall ({V('off.ant.pass.effect', _a.loc['pass'].effect_per_10_points, 'pts1')} points, "
         f"p = {V('off.ant.pass.p', _a.loc['pass'].p_value, 'pval')}). RPO calls did not change (p = {V('off.ant.rpo.p', _a.loc['rpo'].p_value, 'pval')}). "
         f"Defenses leaned toward blitzing offenses that had used more play action ({V('off.ant.def_pa.effect', _a.loc['def_pa'].effect_per_10_points, 'pts1')} points per 10, p = {V('off.ant.def_pa.p', _a.loc['def_pa'].p_value, 'pval')}) "
         f"and did not blitz less against offenses that had screened more (p = {V('off.ant.def_screen.p', _a.loc['def_screen'].p_value, 'pval')}). "
         "The responses are small next to the base rates, which fits teams reacting partly to tendencies but mostly to game plans these data do not see.</p>")
H.append("<h3>5.5 Man or zone behind the call (2023-2025)</h3>")
H.append("<p>Coverage is chosen in the same pre-snap call as the blitz, so the defense's call can be split four ways. Before 2023, Next Gen Stats coverage labels are missing on every sack and scramble, "
         "which would hide much of what a blitz achieves, so this uses FTN's 2023-2025 charting, which labels nearly every dropback. Adjusted EPA is relative to rushing four or fewer in zone, the most common call, with the usual fixed effects.</p>")
rows = []
for k_ in MZ:
    x = omz.loc[k_]
    k = f"off.mz.{k_}"
    adj = "baseline" if k_ == MZ[0] else f"{e3(f'{k}.adj', x.epa_vs_no_blitz_zone)} ({V(f'{k}.p', x.p_value, 'pval')})"
    rows.append([k_, V(f"{k}.n", x.dropbacks, "int"), pct(f"{k}.share", x.share), e3(f"{k}.epa", x.epa), pct(f"{k}.pressure", x.pressure), pct(f"{k}.sack", x.sack), pct(f"{k}.explosive", x.explosive), adj])
H.append(table(["Defense's call", "Dropbacks", "Share", "EPA", "Pressure", "Sack", "Explosive (20+)", "EPA vs no blitz zone, adjusted (p)"], rows))
H.append(f"<p>The blitz edge is about the same behind man ({e3('off.cov.Man.edge', ocov.loc['Man'].edge)}, p = {V('off.cov.Man.p', ocov.loc['Man'].p_value, 'pval')}) and zone "
         f"({e3('off.cov.Zone.edge', ocov.loc['Zone'].edge)}, p = {V('off.cov.Zone.p', ocov.loc['Zone'].p_value, 'pval')}), and no call differs significantly from rushing four in zone after adjustment. "
         f"Defenses blitz far more often behind man coverage ({pct('off.cov.Man.blitz_rate', ocov.loc['Man'].blitz_rate)} of man snaps vs {pct('off.cov.Zone.blitz_rate', ocov.loc['Zone'].blitz_rate)} of zone snaps). "
         "So coverage describes how a blitz is built more than whether it pays, and adding it as a third dimension of the game would split the samples without changing the conclusion. "
         "The data tables split each pass design by these four calls; for screens and RPO passes the cells hold under 1,000 plays each, too few to separate.</p>")
H.append("<h3>5.6 Limits and next steps</h3><ul>"
         "<li>Rule 1 overstates how well blitzes do against runs, so every run and all-plays estimate in 5.2 is an upper bound; the break-even figures do not depend on it.</li>"
         "<li>Runs (2017-2019) and pass designs (2022-2026) come from different seasons. Putting runs and pass designs in one game for the same season needs full tracking (Rule 2).</li>"
         "<li>Tendencies from earlier games are only part of what each side expects; scouting and game plans are not in the data.</li>"
         "<li>EPA is the payoff throughout. It does not value clock, the spread of outcomes, or how one call sets up another.</li>"
         "<li><b>Validating Rule 1.</b> Chart a random sample of 300-500 early-down runs from All-22 film (were five or more defenders sent at the snap?) and measure how often the flag agrees.</li>"
         "<li><b>Running Rule 2.</b> Rule 2 needs full tracking, including frames before the snap, from a release licensed for this use. The Big Data Bowl 2024 and 2025 releases have been withdrawn, "
         "and copies re-uploaded by others are not used. Until such data exist, the run-play estimates stay Rule 1's upper bounds; when they do, Rule 2 can be trained on pass plays and compared with Rule 1 on the same runs.</li></ul>")

SECTION[0] = "Sources"
H.append("<h2>Sources cited in this draft</h2><ul>")
for lab, key in [("Opta Analyst, Matt Becker (Nov 11, 2026)", "opta"), ("FTN, 2024 Blitz Rates: The Blitz is Back!", "ftn"), ("PFF, team blitzing signature stats", "pff_def"),
                 ("Sports Info Solutions, Brad Beatson, Brian Flores The Bogeyman (Oct 31, 2024)", "sis"),
                 ("PFF, Diante Lee, How NFL defenses attacked five-man protections in 2021 (Feb 25, 2022)", "pff_lee"),
                 ("Grantland, Chris B. Brown, NFL Strategy: Beating the Blitz (Sep 20, 2011)", "brown11"),
                 ("Bleacher Report, Matt Bowen, NFL 101: Breaking Down the Basics of the Zone Blitz (June 2014)", "bowen14"),
                 ("The Scouting Academy, ITP Glossary: Cover 0 (Dan Hatman, Sep 23, 2015)", "cover0"), ("Seth (2023), expected sack model", "seth"),
                 ("Sharp Football Analysis, Dan Pizzuta (Oct 22, 2021)", "sharp21"),
                 ("Kovash and Levitt (2009), NBER WP 15347", "kl"), ("Chiappori, Levitt and Groseclose (2002), AER", "clg"), ("Bundrick (2024), Mixed Strategy and The Money Down", "bundrick"),
                 ("nflreadr: participation data sources and license", "nflreadr_part"), ("nflreadr: FTN charting license", "nflreadr_ftn"),
                 ("nflreadr: Next Gen Stats data dictionary", "ngs_dict"), ("nflverse: Next Gen Stats data release", "ngs_data"),
                 ("ESPN, Four ways Tua Tagovailoa can improve in 2024 (2.36-second time to throw)", "espn_tua")]:
    H.append(f"<li>{a(lab, SRC[key])}</li>")
H.append("</ul>")

open(f"{OUT}/paper_draft.html", "w").write("<html><head><meta charset='utf-8'></head><body style='font-family:Arial;font-size:11pt'>" + "\n".join(H).replace("<0.001", "&lt;0.001") + "</body></html>")
cl = pd.DataFrame(list(CLAIMS.values()))
cl.to_csv(f"{OUT}/paper_claims.csv", index=False)
pd.DataFrame(EX_ROWS).to_csv(f"{OUT}/paper_claims_qb_examples.csv", index=False)
print("ok", len(cl), "numbers registered;", len(EX_ROWS), "example QB-season labels")
