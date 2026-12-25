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
    "f1": lambda x: f"{x:.1f}",
    "int": lambda x: f"{int(round(x)):,}",
    "pval": lambda p: "<0.001" if p < 0.001 else f"{p:.3f}",
    "pts1": lambda x: f"{100 * x:+.1f}" if round(100 * x, 1) else "0.0",
    "up1": lambda x: f"{100 * x:.1f}",  # a rise in points, printed without its sign ("raised by 4.5 points")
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

# further equilibrium tests, win probability and propensity weighting (equilibrium_tests.py)
EQ = f"{OUT}/eq"
eq3 = pd.read_csv(f"{EQ}/third_down_side_by_side.csv").set_index(["situation", "outcome"])
eqs = pd.read_csv(f"{EQ}/serial_correlation.csv")
eqs["key"] = ["ngs", "ftn"]
eqs = eqs.set_index("key")
eqp = pd.read_csv(f"{EQ}/predictability.csv").iloc[0]
eqt = pd.read_csv(f"{EQ}/predictability_terciles.csv").set_index("group")
eqo = pd.read_csv(f"{EQ}/out_of_sample.csv").iloc[0]
eqoc = pd.read_csv(f"{EQ}/out_of_sample_cells.csv")
eqw = pd.read_csv(f"{EQ}/win_probability.csv")
eqw["key"] = ["all", "trails", "tied", "leads"]
eqw = eqw.set_index("key")
eqpw = pd.read_csv(f"{EQ}/propensity_weighting.csv").iloc[0]

# the lead sample, 2022-2026 on FTN's own counts (lead_sample.py)
LD = f"{OUT}/lead"
lchk = pd.read_csv(f"{LD}/provider_check_2022.csv").set_index("outcome")
ldis = pd.read_csv(f"{LD}/provider_disagreements_2022.csv").set_index(["ftn_call", "ngs_5plus"])
lsit = pd.read_csv(f"{LD}/situations.csv").set_index(["spec", "situation", "outcome"])
lwp = pd.read_csv(f"{LD}/win_probability.csv").set_index("key")
lps = pd.read_csv(f"{LD}/propensity_weighting.csv").iloc[0]
ljm = pd.read_csv(f"{LD}/joint_model.csv").set_index("look")
lqb = pd.read_csv(f"{LD}/quarterback.csv").set_index(["model", "term"])

# what a team can use (team_value.py)
TV = f"{OUT}/team"
tval = pd.read_csv(f"{TV}/rate_value.csv").iloc[0]
trep = pd.read_csv(f"{TV}/repeatability.csv").set_index(["unit", "measure"])
tsp = pd.read_csv(f"{TV}/true_spread.csv").set_index("unit")
tsim = pd.read_csv(f"{TV}/simulated_pressure.csv").set_index(["outcome", "sample", "term", "versus"])
tuse = pd.read_csv(f"{TV}/simulated_pressure_users.csv").iloc[0]
tsit = pd.read_csv(f"{TV}/situation_rates.csv").set_index("situation")
LV = pd.read_csv(f"{TV}/trade.csv").set_index("outcome")
tdrv = pd.read_csv(f"{TV}/drive_points.csv").set_index(["situation", "outcome"])
topp = pd.read_csv(f"{TV}/opponents.csv").set_index(["moderator", "outcome"])

# the offense's side of the game (offense_response.py)
OFD = f"{OUT}/offense"
osit = pd.read_csv(f"{OFD}/run_flag_vs_pass_blitz_by_situation.csv").set_index("situation")
oval = pd.read_csv(f"{OFD}/run_flag_validity.csv")
ores = pd.read_csv(f"{OFD}/run_flag_by_result.csv").set_index("result")
ogame = pd.read_csv(f"{OFD}/game_matrix_2017_2019.csv").set_index("situation")
PRD = f"{OUT}/personnel"
prgame = pd.read_csv(f"{PRD}/all_plays_by_class.csv").set_index("cls")
prhs = pd.read_csv(f"{PRD}/all_plays_heavy_vs_spread.csv").iloc[0]
prpass = pd.read_csv(f"{PRD}/pass_edge_by_class.csv").set_index("cls")
prdown = pd.read_csv(f"{PRD}/pass_edge_by_class_and_down.csv").set_index(["down_grp", "cls"])
prout = pd.read_csv(f"{PRD}/pass_outcomes_by_class.csv").set_index(["outcome", "cls"])
prnear = pd.read_csv(f"{PRD}/inside_10_by_class.csv").set_index(["era", "outcome", "cls"])
prnear_all = pd.read_csv(f"{PRD}/inside_10_all_plays.csv").set_index("cls")
prrun = pd.read_csv(f"{PRD}/run_flag_edge_by_class.csv").set_index("cls")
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
    "mq26": "https://www.matchquarters.com/p/early-down-run-pressures-simulated-blitz-thresholds-saints-buccaneers-patriots",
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
H.append("<p><i>Working draft, December 25, 2026. This draft covers the abstract, definitions, theory, results by offensive look, one blitz definition across all eleven seasons, controls for the quarterback with propensity weighting, blitzes on run plays, the offense's side of the game, further equilibrium tests, a decision matrix for the play caller, what a team can use, a conclusion and the data. "
         "New in this draft: Section 8 on what a team can use, the conclusion in Section 9 and an abstract that leads with both. Numbers come from the "
         f"{a('nfl blitz data tables', SHEET_URL)} and are checked in the {a('nfl blitz fact-check log', FACTLOG_URL)}; see the {a('nfl blitz research', NOTES_URL)} notes for full tables. "
         "Every number in this draft is listed, with how to recompute it, in the fact-check notebook described in the log.</i></p>")

# ---------- Abstract ----------
SECTION[0] = "Abstract"
H.append("<h2>Abstract</h2>")
_ld, _one = deras.loc["ftn"], deras.loc["one"]
_l10 = lsit.loc[("c", "3rd & 10+", "sack")]
assert (lsit.xs("epa", level=2).p_value > 0.05).all() and lps.p_value > 0.05
_sims = {y: tsim.loc[(y, "all", "sim", "four")] for y in ["pressure", "sack", "conv", "explosive", "success", "epa"]}
_fives = {y: tsim.loc[(y, "all", "five", "four")] for y in _sims}
assert _sims["conv"].p > 0.05 and _sims["explosive"].p > 0.05 and _fives["conv"].p < 0.05 and _fives["explosive"].p < 0.05 and tsim.loc[("pressure", "all", "sim", "five")].p > 0.05
assert (trep.xs("gain_year", level=1).r < 0).all() and (trep.xs("rate_year", level=1).ci_low > 0).all()
_dall = tdrv.loc[("All", "td")]
assert _dall.effect > 0 and _dall.p < 0.05
H.append(
    "<p>On every passing down, a defensive coordinator decides whether to blitz (send five or more pass rushers) without knowing the offense's call. "
    f"We study {V('def.era.ftn.n', _ld.dropbacks, 'int')} NFL dropbacks from 2022 through November 26, 2026, all charted by one provider (FTN), with 2016-2021 as support. "
    "How often a defense blitzes turns out to be a small lever. "
    f"With controls for offense, defense, field position, score and quarter, blitzes gave up {V('abs.ftn.edge', _ld.edge, 'f3')} fewer expected points per dropback than other rushes "
    f"(95% CI {V('abs.ftn.ci_low', _ld.ci_low, 'f3')} to {V('abs.ftn.ci_high', _ld.ci_high, 'f3')}), so raising the blitz rate by 10 points would be worth about {V('team.value.game', tval.points_per_game, 'f2')} points a game. "
    f"Nor do blitz results repeat. A defense's blitz rate carries over from one season to the next (correlation {V('team.rep.Defenses.rate_year', trep.loc[('Defenses', 'rate_year')].r, 'f2')}), but its gain from blitzing does not "
    f"({V('team.rep.Defenses.gain_year', trep.loc[('Defenses', 'gain_year')].r, 'f2')}), and neither does a quarterback's drop against the blitz ({V('team.rep.Quarterbacks.gain_year', trep.loc[('Quarterbacks', 'gain_year')].r, 'f2')}). "
    "Whether who rushes matters more than how many is an open question. In 2022-2025, simulated pressures, four-man rushes that include a linebacker or defensive back, raised the pressure rate as much as five-man blitzes did, "
    "without a clear rise in first downs or 20-yard plays, but whether they save points is not settled. "
    f"On third and 10 or more, blitzes raised the sack rate by {V('lead.up.third_long.sack', _l10.blitz_effect, 'up1')} points without lowering conversions. "
    "By expected points, defenses blitz slightly less than equilibrium predicts, but no down-and-distance situation is significant on its own, "
    f"and drives with a blitz ended in touchdowns {V('team.drive.up.all', _dall.effect, 'up1')} points more often (p = {V('team.drive.All.td.p', _dall.p, 'pval')}). "
    "A blitz is a trade more than an advantage. The evidence does not support blitzing more across the board, and it leaves open which rush to send and when.</p>")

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
         "The headline results use FTN's 2022-2026 charting alone. Section 1.5 translates the 2016-2021 counts onto FTN's definition so the older seasons can serve as support, and tests whether that translation holds.</p>")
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
         "<li><b>Offensive personnel class</b>, by wide receivers on the field: spread (3 or more WR), balanced (2 WR, as in 12 or 21 personnel), heavy (0-1 WR, as in 13 or 22). Fullbacks count as backs. Receivers are counted from the players listed on the field, so a sixth offensive lineman does not count as a receiver.</li>"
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
         "It rests on two assumptions: the providers disagreed in 2016-2021 the way they did in 2022, and the Next Gen Stats count is related to outcomes only through the blitz call it implies. The first cannot be tested. The second can, and it fails.</p>")
rows = []
for r in dmap.itertuples():
    k = f"def.map.{r.ngs_rushers}"
    rows.append([r.ngs_rushers, V(f"{k}.plays", r.plays, "int"), pct(f"{k}.p", r.p_ftn_blitz), pct(f"{k}.p_early", r.p_early_downs), pct(f"{k}.p_late", r.p_late_downs),
                 pct(f"{k}.p_w1_9", r.p_weeks_1_9), pct(f"{k}.p_w10", r.p_weeks_10_plus)])
H.append(table(["Next Gen Stats rushers", "2022 plays", "Share FTN called a blitz (5+)", "1st-2nd down", "3rd-4th down", "Weeks 1-9", "Weeks 10+"], rows))

H.append("<p><b>Testing the translation.</b> If the second assumption held, the translated count and FTN's own call would show the same effect of a blitz on the same 2022 plays. "
         "The table fits the main model (Section 3.7) twice on those plays, once with each measure. The gap's interval is clustered by game and accounts for both estimates using the same plays.</p>")
rows = []
for y, lab, f_ in [("sack", "Sack rate, points", "pts1"), ("success", "Success rate, points", "pts1"), ("explosive", "Plays of 20+ yards, points", "pts1"), ("epa", "EPA per dropback", "e3")]:
    x = lchk.loc[y]
    rows.append([lab, V(f"lead.check.{y}.ftn", x.effect_ftn, f_), V(f"lead.check.{y}.ngs", x.effect_ngs_translated, f_), V(f"lead.check.{y}.gap", x.gap, f_),
                 f"{V(f'lead.check.{y}.ci_low', x.ci_low, f_)} to {V(f'lead.check.{y}.ci_high', x.ci_high, f_)}"])
H.append(table(["Effect of a blitz on the offense, 2022", "FTN's call", "Translated Next Gen Stats count", "Gap", "95% CI of the gap"], rows))
_s0, _s1x = ldis.loc[("FTN: standard four", False)], ldis.loc[("FTN: standard four", True)]
_b0, _b1x = ldis.loc[("FTN: blitz", False)], ldis.loc[("FTN: blitz", True)]
assert all(lchk.loc[y].ci_low * lchk.loc[y].ci_high > 0 for y in ["sack", "success", "explosive"]) and lchk.loc["epa"].ci_low < 0 < lchk.loc["epa"].ci_high
H.append(f"<p>The translated count makes a blitz look much better at producing sacks and failed plays than FTN's call does. The gaps for sacks, success rate and big plays exclude zero; the gap in EPA has the same sign but could be noise. "
         f"The disagreements follow the result of the play. When FTN charted a standard four-man rush, the sack rate was {pct('lead.dis.std.ngs4.sack', _s0.sack)} if Next Gen Stats counted four or fewer rushers and {pct('lead.dis.std.ngs5.sack', _s1x.sack)} if it counted five or more ({V('lead.dis.std.ngs5.n', _s1x.plays, 'int')} plays). "
         f"When FTN charted a blitz, it was {pct('lead.dis.blitz.ngs5.sack', _b1x.sack)} if Next Gen Stats agreed and {pct('lead.dis.blitz.ngs4.sack', _b0.sack)} if it did not ({V('lead.dis.blitz.ngs4.n', _b0.plays, 'int')} plays). "
         "One possible reason is that a tracking-based count picks up defenders who join the rush late, once the quarterback holds the ball; these data cannot show which provider is right. "
         "Either way, a count that partly records the result overstates what the call achieved. The headline, third-down, late-game and decision-matrix results therefore use FTN's 2022-2026 calls alone, and results that include 2016-2021 are reported as support and may be too favorable to the blitz.</p>")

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
         "The code is written and tested on synthetic data; the Big Data Bowl 2025 release it was built for, like the 2024 release, has been withdrawn, so Rule 2 has no data yet. Section 5.7 lists how both rules will be validated.</p>")

# ---------- 2. Theory ----------
SECTION[0] = "2. Theory"
H.append("<h2>2. The theory: why blitz, and why not</h2>")
H.append("<h3>2.1 What a blitz buys</h3><ul>")
H.append(f"<li><b>Numbers against the protection.</b> Offenses used five-man pass protection more than 70% of the time in every season from 2018 through 2021 ({a('PFF, Lee 2022', SRC['pff_lee'])}). "
         f"Against six defenders on the line, the usual answer is a half slide, in which the center slides toward the player most likely to become a fifth rusher; that leaves one defender unblocked, and the quarterback must throw hot, usually to an underneath route ({a('PFF, Lee 2022', SRC['pff_lee'])}). "
         "A blitz forces that choice: keep more players in to block, or get the ball out before the free rusher arrives.</li>")
H.append(f"<li><b>Less time to throw.</b> Quarterbacks released the ball in {V('s10.ttt_blitz', ttt_b, 'f2')} seconds against blitzes and {V('s10.ttt_no_blitz', ttt_n, 'f2')} seconds otherwise (2016-2025, excluding sacks).</li>")
H.append(f"<li><b>More pressure and more sacks.</b> Pressure rose from {pct('s10.pressure_no_blitz', pres_n)} to {pct('s10.pressure_blitz', pres_b)} of dropbacks and sacks from {pct('s10.sack_no_blitz', sack_n)} to {pct('s10.sack_blitz', sack_b)} (2016-2025; on FTN's 2022-2025 calls alone, from {pct('lead.s25.sack_no_blitz', r25[r25.blitz == 0].sack.mean())} to {pct('lead.s25.sack_blitz', r25[r25.blitz == 1].sack.mean())}, Section 3.6). "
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
H.append("<p>Sections 3.1-3.3, 3.5 and 3.6 pool each provider's own counts across both eras to keep the smaller looks readable. Because the 2016-2021 counts partly record the play's result (Section 1.5), pooled edges may be too high; where 2022-2025 figures are shown beside them, those are the safer guide. Sections 3.4 and 3.8 use FTN only.</p>")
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
    z = ljm.loc[k]
    rows.append([k, e3(f"joint_model.{k}.edge", x.extra_blitz_edge), f3(f"joint_model.{k}.se", x.se), V(f"joint_model.{k}.p", x.p_value, "pval"),
                 f"{e3(f'lead.joint.{k}.edge', z.extra_blitz_edge)} ({f3(f'lead.joint.{k}.se', z.se)})", V(f"lead.joint.{k}.p", z.p_value, "pval")])
H.append(table(["Look", "Blitz edge (baseline) or change in edge, 2016-2025", "SE", "p", "2022-2025 only (SE)", "p, 2022-2025"], rows))
H.append(f"<p>Once the looks are modeled together on the pooled data, the baseline edge ({e3('joint_model.Baseline: shotgun/pistol, spread, nickel.edge', jm.loc['Baseline: shotgun/pistol, spread, nickel'].extra_blitz_edge)}) is the only clearly significant term. "
         f"Under center changes it by {e3('joint_model.Under center.edge', jm.loc['Under center'].extra_blitz_edge)} and heavy personnel by {e3('joint_model.Heavy (0-1 WR).edge', jm.loc['Heavy (0-1 WR)'].extra_blitz_edge)} (p = {V('joint_model.Heavy (0-1 WR).p', jm.loc['Heavy (0-1 WR)'].p_value, 'pval')}), both in the predicted direction but short of 5% significance. "
         "Defensive package adds little once offense and formation are known. "
         "The baseline look, spread personnel in shotgun, is the one for which Section 2.4 saw forces pulling both ways; the pooled data come down on the side of blitzing.</p>")
_je, _jh, _jb = ljm.loc["Empty backfield"], ljm.loc["Heavy (0-1 WR)"], ljm.loc["Baseline: shotgun/pistol, spread, nickel"]
assert _je.p_value < 0.05 and _jh.p_value > 0.05 and _jb.p_value > 0.05
H.append(f"<p>On 2022-2025 alone the baseline edge is similar in size ({e3('lead.joint.Baseline: shotgun/pistol, spread, nickel.edge', _jb.extra_blitz_edge)}) but no longer significant (p = {V('lead.joint.Baseline: shotgun/pistol, spread, nickel.p', _jb.p_value, 'pval')}). "
         f"Blitzing an empty backfield did worse ({e3('lead.joint.Empty backfield.edge', _je.extra_blitz_edge)}, p = {V('lead.joint.Empty backfield.p', _je.p_value, 'pval')}), as Section 2.4 predicts, and heavy personnel points the same way as in the pooled data ({e3('lead.joint.Heavy (0-1 WR).edge', _jh.extra_blitz_edge)}, p = {V('lead.joint.Heavy (0-1 WR).p', _jh.p_value, 'pval')}).</p>")

H.append("<h3>3.6 The trade-off in one table</h3>")
rows = [["Pressure rate", pct('s10.pressure_blitz', pres_b), pct('s10.pressure_no_blitz', pres_n)], ["Sack rate", pct('s10.sack_blitz', sack_b), pct('s10.sack_no_blitz', sack_n)],
        ["Explosive play (20+ yds)", pct('s10.explosive_blitz', exp_b), pct('s10.explosive_no_blitz', exp_n)],
        ["First down or TD on the play", pct('s10.first_down_blitz', conv_b), pct('s10.first_down_no_blitz', conv_n)], ["Interception rate", pct('s10.int_blitz', int_b), pct('s10.int_no_blitz', int_n)],
        ["Time to throw (s, excludes sacks)", V('s10.ttt_blitz', ttt_b, 'f2'), V('s10.ttt_no_blitz', ttt_n, 'f2')]]
H.append(table(["2016-2025 dropbacks", "Blitz", "No blitz"], rows))
H.append("<p>Blitzes trade a higher chance of a drive-ending sack for a higher chance of a drive-extending completion. The interception rate barely moves. "
         f"The 2016-2021 counts overstate the sack gap (Section 1.5): on FTN's 2022-2025 calls alone, the sack rate rises from {pct('lead.s25.sack_no_blitz', r25[r25.blitz == 0].sack.mean())} to {pct('lead.s25.sack_blitz', r25[r25.blitz == 1].sack.mean())}.</p>")

H.append("<h3>3.7 The headline estimate, and the eleven-season comparison</h3>")
H.append("<p>The headline uses 2022-2026, where FTN charted every play. The other rows add or isolate 2016-2021 as support. All models include offense-season, defense-season and situation fixed effects "
         "(down-and-distance group by field position, score margin and quarter) and yards to go, with standard errors clustered by game.</p>")
ERA_LAB = {"ngs_charted": "2016-2021, Next Gen Stats count", "ngs_translated": "2016-2021, translated to FTN's count", "ftn": "2022-2026, FTN's count",
           "one": "2016-2026, one definition (FTN's)", "mixed": "2016-2026, as charted (mixed)"}
rows = []
for k in ["ftn", "ngs_charted", "ngs_translated", "one", "mixed"]:
    x = deras.loc[k]
    rows.append([ERA_LAB[k], V(f"def.era.{k}.n", x.dropbacks, "int"), pct(f"def.era.{k}.rate", x.blitz_rate), e3(f"def.era.{k}.edge", x.edge),
                 f"{e3(f'def.era.{k}.ci_low', x.ci_low)} to {e3(f'def.era.{k}.ci_high', x.ci_high)}", V(f"def.era.{k}.p", x.p_value, "pval")])
H.append(table(["Sample and definition", "Dropbacks", "Blitz rate", "Blitz edge", "95% CI", "p"], rows))
_l = deras.loc["ftn"]
assert 0 < _l.ci_low and _l.p_value < 0.05
H.append(f"<p>On FTN's 2022-2026 calls, blitzes gave up {f3('abs.ftn.edge', _l.edge)} fewer expected points per dropback (p = {V('def.era.ftn.p', _l.p_value, 'pval')}). The interval only just excludes zero, so this is modest evidence for a small edge. "
         f"The estimate is stable to stronger controls: {e3('lead.qb.b.edge', lqb.loc[('overall_b', 'edge')].edge)} with quarterback-season effects and {e3('lead.qb.c.edge', lqb.loc[('overall_c', 'edge')].edge)} (p = {V('lead.qb.c.p', lqb.loc[('overall_c', 'edge')].p_value, 'pval')}) against the same offense in the same game.</p>")
H.append(f"<p>Adding 2016-2021 on one definition raises the edge to {e3('def.era.one.edge', deras.loc['one'].edge)}, and mixing the two providers' own counts gives {e3('def.era.mixed.edge', deras.loc['mixed'].edge)}. "
         f"As charted, defenses blitzed on {pct('all.blitz_rate', BR)} of all {V('all.n', N, 'int')} dropbacks, and the simple difference in means, with no controls, is {f3('all.edge', E)} fewer expected points for blitzes "
         f"(95% CI {f3('all.edge.ci_low', ELO)} to {f3('all.edge.ci_high', EHI)}). All of these agree in sign with the headline, but their intervals leave out the error found in Section 1.5, so they look more certain than they are. "
         f"The edge was larger in 2016-2021 than in 2022-2026; in a model that estimates both at once the change ({e3('def.change.edge', dchg.change_in_edge_2022_2026)}, standard error {f3('def.change.se', dchg.se_change)}) "
         f"is not statistically significant (p = {V('def.change.p', dchg.p_change, 'pval')}), and part of it may come from the change of provider.</p>")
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
         "so these data neither show nor rule out defenses closing the gap as they blitz more. The 2016-2021 edges carry the caution of Section 1.5.</p>")
rows = []
for sit_ in ["1st down", "2nd & 1-6", "2nd & 7+", "3rd & 1-4", "3rd & 5-9", "3rd & 10+", "4th down"]:
    cells = [sit_]
    for sp in ["a", "c"]:
        x = lsit.loc[(sp, sit_, "epa")]
        cells.append(f"{e3(f'lead.sit.{sp}.{sit_}.edge', -x.blitz_effect)} ({V(f'lead.sit.{sp}.{sit_}.p', x.p_value, 'pval')})")
    x = dsit.loc[("c", sit_)]
    cells.append(f"{e3(f'def.sit.c.{sit_}.edge', x.edge)} ({V(f'def.sit.c.{sit_}.p', x.p_value, 'pval')})")
    rows.append(cells)
H.append(table(["Situation", "2022-2026: offense- and defense-season (p)", "2022-2026: same offense, same game (p)", "Support, 2016-2026 translated: same offense, same game (p)"], rows))
_f1, _f10 = lsit.loc[("c", "1st down", "epa")], lsit.loc[("c", "3rd & 10+", "epa")]
H.append(f"<p>On 2022-2026 no single situation is significant. First down ({e3('lead.sit.c.1st down.edge', -_f1.blitz_effect)}, p = {V('lead.sit.c.1st down.p', _f1.p_value, 'pval')}) and third and 10 or more "
         f"({e3('lead.sit.c.3rd & 10+.edge', -_f10.blitz_effect)}, p = {V('lead.sit.c.3rd & 10+.p', _f10.p_value, 'pval')}) are positive, and both are significant when 2016-2021 is added "
         f"({e3('def.sit.c.1st down.edge', dsit.loc[('c', '1st down')].edge)} and {e3('def.sit.c.3rd & 10+.edge', dsit.loc[('c', '3rd & 10+')].edge)}), but that extra support comes from the seasons whose counts partly record the result. "
         "The situations where blitzing pays most are therefore a lead to follow, not an established finding.</p>")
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
         "The sign of the edge does not depend on the definition. In these four seasons alone, though, the situation estimates are imprecise under either definition: "
         f"the third-and-10-or-more edge is {e3('def.who.count.3rd & 10+.edge', dwho.loc['count']['edge_3rd & 10+'])}, with a confidence interval wide enough to include both zero and the pooled estimate, "
         "so the pooled third-and-long result rests mainly on 2016-2021.</p>")

# ---------- 4. Quarterback ----------
SECTION[0] = "4. Quarterback controls"
H.append("<h2>4. Who the quarterback is: selection and quarterback controls</h2>")
H.append("<h3>4.1 Why the quarterback matters for the estimate</h3>")
H.append("<p>Defensive coordinators decide whether to blitz knowing who the quarterback is. If they blitz the quarterbacks they expect to beat and avoid the ones who punish pressure, "
         "a simple comparison of blitzes and non-blitzes mixes the value of blitzing with the quality of the quarterbacks that were blitzed. "
         "The tables pool each provider's own counts, 2016-2026, so the archetype groups are large enough to compare; the main estimates are then repeated on 2022-2026, for the reason given in Section 1.5. "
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
         f"and {e3('qb.arch.Mobile, quick release.edge', qa.loc['Mobile, quick release'].edge)} to {e3('qb.arch.Mobile, extends plays.edge', me.edge)} against the other groups of starters; the intervals for pocket passers who hold the ball ({ci('qb.arch.Pocket passer, holds the ball.edge', ph.ci_low, ph.ci_high)}) "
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
H.append(f"<p>On the pooled data the edge barely moves: overall it is {e3('qb.rob.a.All dropbacks.edge', qrob.loc[(SPECS[0], 'All dropbacks')].blitz_edge)}, {e3('qb.rob.b.All dropbacks.edge', qrob.loc[(SPECS[1], 'All dropbacks')].blitz_edge)} and {e3('qb.rob.c.All dropbacks.edge', qrob.loc[(SPECS[2], 'All dropbacks')].blitz_edge)} across the three versions. "
         f"First down ({e3('qb.rob.c.1st down.edge', qrob.loc[(SPECS[2], '1st down')].blitz_edge)} in the strictest version) and third and 10 or more ({e3('qb.rob.c.3rd & 10+.edge', qrob.loc[(SPECS[2], '3rd & 10+')].blitz_edge)}) stay significant in all three; "
         f"third and 5-9 stays borderline (p = {V('qb.rob.c.3rd & 5-9.p', qrob.loc[(SPECS[2], '3rd & 5-9')].p_value, 'pval')} in the strictest version). "
         f"With these finer controls, the estimates are a little larger than the simple overall edge ({f3('all.edge', E)}). "
         f"On 2022-2026 alone the overall edge is just as stable: {e3('lead.qb.a.edge', lqb.loc[('overall_a', 'edge')].edge)}, {e3('lead.qb.b.edge', lqb.loc[('overall_b', 'edge')].edge)} and {e3('lead.qb.c.edge', lqb.loc[('overall_c', 'edge')].edge)}. "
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
_qa = lqb.loc["archetype"]
assert (_qa.p_value > 0.05).all() and (lqb.loc["continuous"].p_value[["mob", "ttt"]] > 0.05).all()
rows = [[k, "Baseline edge" if k == ARCH[0] else "Change vs quick-release pocket passer", e3(f"lead.qb.{k}.edge", _qa.loc[k].edge), f3(f"lead.qb.{k}.se", _qa.loc[k].se), V(f"lead.qb.{k}.p", _qa.loc[k].p_value, "pval")] for k in ARCH]
rows += [[lab, "Slope", e3(f"lead.qb.{k}.edge", lqb.loc[("continuous", k)].edge), f3(f"lead.qb.{k}.se", lqb.loc[("continuous", k)].se), V(f"lead.qb.{k}.p", lqb.loc[("continuous", k)].p_value, "pval")]
         for k, lab in [("mob", "Per 5 more points of mobility"), ("ttt", "Per 0.1 s more time to throw")]]
H.append("<p>The same two models on 2022-2026 alone show even less: no archetype differs from quick-release pocket passers, and both slopes are close to zero.</p>")
H.append(table(["2022-2026, same offense, same game", "Term", "Estimate", "SE", "p"], rows))
H.append("<h3>4.7 Propensity weighting: comparing blitzes and non-blitzes that looked alike before the snap</h3>")
H.append(f"<p>The fixed-effects models compare blitzes and non-blitzes within the same situation cell, offense and defense. Propensity weighting checks the same result a different way. "
         f"A logistic model gives each 2016-2025 dropback ({V('eq.ps.n', eqpw.dropbacks, 'int')} plays, blitz as charted by each provider) a probability of being a blitz from what both sides could see before the snap: "
         "down-and-distance group, yards to go, field position, score margin, quarter, offensive personnel group, formation, the provider era, the defense's blitz rate in its other games that season, "
         "and whether it blitzed on its previous dropback of the game. "
         f"The model separates blitzes from non-blitzes only moderately well (area under the ROC curve {V('eq.ps.auc', eqpw.auc, 'f3')}, where 0.5 is a coin flip), so the two groups overlap widely and no play needed trimming "
         f"for an extreme probability (below 2% or above 98%). Each play is then weighted by one over the probability of the call it got, so the weighted blitzes and non-blitzes have the same pre-snap profile. "
         f"Weighting brings the defense's blitz tendency into balance: the standardized difference between blitzes and non-blitzes falls from {V('eq.ps.smd_def.before', eqpw.smd_def_rate_before, 'f2')} to {V('eq.ps.smd_def.after', eqpw.smd_def_rate_after, 'f2')}.</p>")
H.append(f"<p>The weighted blitz edge is {e3('eq.ps.edge', eqpw.weighted_edge)} EPA per dropback (standard error {f3('eq.ps.se', eqpw.weighted_se)}, clustered by game; p {V('eq.ps.p', eqpw.weighted_p, 'pval')}), "
         f"against an unweighted difference of {e3('eq.ps.raw', eqpw.raw_edge_kept)} on the same plays. "
         "So the pooled edge does not come from defenses saving blitzes for situations or opponents where any call would have gone well; if anything, adjusting for the pre-snap profile makes it a little larger. "
         f"On the {V('lead.ps.n', lps.dropbacks, 'int')} dropbacks of 2022-2025 alone, the weighted edge is {e3('lead.ps.edge', lps.edge)} (standard error {f3('lead.ps.se', lps.se)}, p = {V('lead.ps.p', lps.p_value, 'pval')}), against an unweighted {e3('lead.ps.raw', lps.raw_edge)}: "
         "close to the headline in size, but not significant by itself. "
         "Like the fixed-effects models, weighting can only balance what is measured: the offense's actual play call and a defense's game plan are not in it.</p>")
H.append("<h3>4.8 Limits</h3><ul>"
         f"<li>The mobile, quick-release group is small ({V('qb.arch.Mobile, quick release.qb_seasons', qa.loc['Mobile, quick release'].qb_seasons, 'int')} quarterback-seasons).</li>"
         "<li>Time to throw is partly caused by being blitzed, which is why the previous-season labels and measures are reported alongside.</li>"
         "<li>The group results move with the labels of quarterbacks near the cut-offs (the buffer in 4.2 moves some group edges noticeably), so the continuous estimates in 4.6 are the firmer test.</li>"
         "<li>Play-by-play has no flag for quarterback sneaks, so sneaks count as designed runs; that nudges short-yardage sneak specialists toward the mobile group.</li></ul>")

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
         f"In these three seasons the first-down pass edge is small ({e3('off.game.1st down.edge_pass', _s1.edge_pass)}, p = {V('off.game.1st down.p_pass', _s1.p_pass, 'pval')}), close to the 2022-2026 estimate ({e3('lead.sit.c.1st down.edge', -_f1.blitz_effect)}) and smaller than the pooled 2016-2026 one ({e3('def.sit.c.1st down.edge', dsit.loc[('c', '1st down')].edge)}; Section 3.7).</p>")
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
H.append("<h3>5.6 Blitzing by offensive personnel, runs included</h3>")
CLS = ["Spread (3+ WR)", "Balanced (2 WR)", "Heavy (0-1 WR)"]
SP_, HV_ = CLS[0], CLS[2]
H.append("<p>Section 3.2 found no gain from blitzing heavy personnel on passes. But offenses in heavy personnel mostly run, and the defense calls the blitz before it knows which is coming, so the pass result alone cannot say whether to blitz. "
         "This section puts the two together. Passes are 2022-2025 dropbacks with FTN's count (2026 personnel is not published yet). Runs are 2017-2019 with Rule 1's flag, so the run and all-plays edges are upper bounds, as in 5.2, and they assume blitzes did as well against runs in 2022-2025 as in 2017-2019. "
         "Each edge comes from a model with offense-season, defense-season, situation-cell and personnel-by-down effects and yards to go, standard errors clustered by game; the pass share is from 2022-2025, without quarterback sneaks.</p>")
rows = []
for c_ in CLS:
    x, k = prgame.loc[c_], f"pers.game.{c_}"
    rows.append([c_, V(f"{k}.dropbacks", x.dropbacks, "int"), pct(f"{k}.blitz_rate", x.blitz_rate), pct(f"{k}.pass_share", x.pass_share),
                 f"{e3(f'{k}.edge_pass', x.edge_pass)} ({V(f'{k}.p_pass', x.p_pass, 'pval')})", V(f"{k}.runs", x.runs, "int"),
                 f"{e3(f'{k}.edge_run', x.edge_run)} ({V(f'{k}.p_run', x.p_run, 'pval')})", f"{e3(f'{k}.edge_all', x.edge_all)} ({V(f'{k}.p_all', x.p_all, 'pval')})",
                 e3(f"{k}.break_even", x.break_even_run)])
H.append(table(["Personnel", "Dropbacks, 2022-25", "Blitz rate on dropbacks", "Pass share", "Blitz edge on passes (p)", "Runs, 2017-19", "Blitz edge on runs, upper bound (p)",
                "All plays, upper bound (p)", "Break-even edge on runs"], rows))
_hp, _hs = prpass.loc[HV_], prout.loc[("success", HV_)]
H.append(f"<p><b>On passes, blitzing looks worse against heavy personnel than against spread.</b> The edge is {V('pers.diff.epa', _hp.vs_spread, 'less3')} lower (p = {V('pers.diff.epa.p', _hp.vs_spread_p, 'pval')}) in EPA and "
         f"{V('pers.diff.success', -_hs.vs_spread, 'up1')} points lower in success rate (p = {V('pers.diff.success.p', _hs.vs_spread_p, 'pval')}), yet defenses blitz heavy personnel nearly twice as often. "
         f"The reason is not the one Section 2.4 gives. Extra blockers did not stop the rush: a blitz raised pressure by {V('pers.pressure.heavy', -prout.loc[('pressure', HV_)].edge, 'up1')} points against heavy personnel and "
         f"{V('pers.pressure.spread', -prout.loc[('pressure', SP_)].edge, 'up1')} against spread. It also gave up {V('pers.conv.heavy', -prout.loc[('conv', HV_)].edge, 'up1')} points more first downs and touchdowns against heavy personnel, "
         f"against {V('pers.conv.spread', -prout.loc[('conv', SP_)].edge, 'up1')} against spread.</p>")
H.append(f"<p><b>With runs counted, that gap is not established.</b> Offenses in heavy personnel pass on only {pct('pers.game.Heavy (0-1 WR).pass_share', prgame.loc[HV_].pass_share)} of plays, and Rule 1's run edge is largest there "
         f"({e3('pers.game.Heavy (0-1 WR).edge_run', prgame.loc[HV_].edge_run)}, against {e3('pers.game.Spread (3+ WR).edge_run', prgame.loc[SP_].edge_run)} for spread). The all-plays upper bound is no lower for heavy personnel than for spread "
         f"(difference {e3('pers.all.diff', prhs.heavy_minus_spread)}, p = {V('pers.all.diff.p', prhs.p, 'pval')}). The break-even is the safer guide: a blitz against heavy personnel pays over all plays only if it saves at least "
         f"{f3('pers.break_even.heavy', prgame.loc[HV_].break_even_run)} expected points per run, which is {pct('pers.flag_needed', prhs.flag_share_needed, 0)} of what Rule 1 shows. So against heavy personnel a blitz is a bet on the run. Against spread and balanced personnel "
         "the point estimates on passes are positive, so a blitz there does not need to help against the run to break even.</p>")
rows = []
for g_ in ["1st down", "2nd down", "3rd and 4th down"]:
    r_ = [g_]
    for c_ in CLS:
        x, k = prdown.loc[(g_, c_)], f"pers.down.{g_}.{c_}"
        r_.append(f"{e3(f'{k}.edge', x.edge)} ({V(f'{k}.p', x.p, 'pval')}; {V(f'{k}.n', x.plays, 'int')})")
    rows.append(r_)
H.append("<p>Blitz edge on passes by down, 2022-2025 (p; dropbacks):</p>")
H.append(table(["Down"] + CLS, rows))
H.append("<p>By down, only the second-down loss against heavy personnel falls below 0.05, and one of nine cells at that level would not survive a correction for nine tests. The heavy cells on third and fourth down are too small to read.</p>")
rows = []
for era_ in ["2016-2021", "2022-2025", "2016-2025"]:
    x, y_, k = prnear.loc[(era_, "epa", HV_)], prnear.loc[(era_, "success", HV_)], f"pers.near.{era_}"
    rows.append([era_ + (" (translated calls)" if era_ == "2016-2021" else ""), V(f"{k}.n", x.plays, "int"), pct(f"{k}.blitz_rate", x.blitz_rate),
                 f"{e3(f'{k}.edge', x.edge)} ({V(f'{k}.p', x.p, 'pval')})", f"{e3(f'{k}.vs_spread', x.vs_spread)} ({V(f'{k}.vs_spread.p', x.vs_spread_p, 'pval')})",
                 f"{V(f'{k}.success', y_.edge, 'pts1')} ({V(f'{k}.success.p', y_.p, 'pval')})"])
_no, _nf = prnear.loc[("2022-2025", "epa, outside the 10", HV_)], prnear.loc[("2022-2025", "epa, class-by-yard-line effects", HV_)]
_na = prnear_all.loc[HV_]
H.append("<p><b>The loss is concentrated inside the 10-yard line.</b> These models add an effect for the exact yard line. Heavy personnel, passes only:</p>")
H.append(table(["Seasons", "Dropbacks", "Blitz rate", "Blitz edge, EPA (p)", "Difference from spread (p)", "Blitz edge, success rate in points (p)"], rows))
H.append(f"<p>Outside the 10, the 2022-2025 edge against heavy personnel is {e3('pers.outside.edge', _no.edge)} (p = {V('pers.outside.p', _no.p, 'pval')}). Inside it, the loss appears in both charting eras, and the older counts, if anything, flatter the blitz (Section 1.5). "
         f"It is still a result found by looking: the 10-yard line was chosen after seeing the data, and giving each personnel class its own yard-line effects cuts the 2022-2025 estimate to {e3('pers.near.flex.edge', _nf.edge)} (p = {V('pers.near.flex.p', _nf.p, 'pval')}). "
         f"Runs matter here too. Offenses in heavy personnel pass on {pct('pers.near.pass_share', _na.pass_share)} of plays inside the 10, and a blitz would have to save {f3('pers.near.break_even', _na.break_even_run)} points per run to break even; "
         f"Rule 1's upper bound is {f3('pers.near.edge_run', _na.edge_run)} (standard error {f3('pers.near.se_run', _na.se_run)}). The all-plays upper bound is {e3('pers.near.edge_all', _na.edge_all)} (standard error {f3('pers.near.se_all', _na.se_all)}), so over all plays the answer is open.</p>")
H.append("<p><b>What a staff can use.</b> Near the goal line against one receiver or none, sending five or more has been costly when the offense throws, so the call rests on expecting a run. If that holds, this is where a pass tell is worth the most. "
         "Elsewhere on the field, these data do not show that personnel alone is a reason to change the blitz rate.</p>")
H.append("<h3>5.7 Limits and next steps</h3><ul>"
         "<li>Rule 1 overstates how well blitzes do against runs, so every run and all-plays estimate in 5.2 is an upper bound; the break-even figures do not depend on Rule 1.</li>"
         "<li>The pass edges in 5.2 use Next Gen Stats' 2017-2019 counts, which partly record the play's result (Section 1.5), so they may be too high as well, and the break-even figures, which are built from them, would then be too generous to the blitz.</li>"
         "<li>Runs (2017-2019) and pass designs (2022-2026) come from different seasons. Putting runs and pass designs in one game for the same season needs full tracking (Rule 2).</li>"
         "<li>Tendencies from earlier games are only part of what each side expects; scouting and game plans are not in the data.</li>"
         "<li>EPA is the payoff throughout. It does not value clock, the spread of outcomes, or how one call sets up another.</li>"
         "<li><b>Validating Rule 1.</b> Chart a random sample of 300-500 early-down runs from All-22 film (were five or more defenders sent at the snap?) and measure how often the flag agrees.</li>"
         "<li><b>Running Rule 2.</b> Rule 2 needs full tracking, including frames before the snap, from a release licensed for this use. The Big Data Bowl 2024 and 2025 releases have been withdrawn, "
         "and copies re-uploaded by others are not used. Until such data exist, the run-play estimates stay Rule 1's upper bounds; when they do, Rule 2 can be trained on pass plays and compared with Rule 1 on the same runs.</li></ul>")

SECTION[0] = "6. Further equilibrium tests"
H.append("<h2>6. Further equilibrium tests</h2>")
H.append("<p>Sections 3-5 ask whether blitzing and not blitzing gave up the same expected points. This section asks four further questions that the theory also answers: "
         "whether the third-down edge holds up when the payoff is moving the chains rather than expected points; whether defenses' calls are unpredictable, as a mixed strategy should be; "
         "whether the situations where blitzing paid in the past kept paying; and whether the picture changes when the payoff is win probability late in close games. "
         "It ends by asking how many of the paper's subgroup results would survive a correction for running many tests. "
         "Sections 6.1, 6.4 and 6.5 use FTN's 2022-2026 calls; 6.2 uses each provider in its own seasons; 6.3 needs the longer sample. Every model has situation-cell fixed effects and yards to go, with standard errors clustered by game.</p>")

H.append("<h3>6.1 Third down: expected points, conversions, sacks and big plays side by side</h3>")
H.append("<p>On third down the payoff that matters most to a coaching staff is whether the offense converts. One model per outcome, fit on all dropbacks with a separate blitz term for each situation "
         "and the same offense in the same game held fixed, gives the effect of a blitz on each outcome in 2022-2026.</p>")
rows = []
for s_ in ["3rd & 1-4", "3rd & 5-9", "3rd & 10+"]:
    ep = lsit.loc[("c", s_, "epa")]
    cells_ = [s_, V(f"lead.sit.{s_}.n", ep.dropbacks, "int"), pct(f"lead.sit.{s_}.conv_rate", lsit.loc[("c", s_, "conv")]["mean"]),
              f"{e3(f'lead.sit.c.{s_}.edge', -ep.blitz_effect)} ({V(f'lead.sit.c.{s_}.p', ep.p_value, 'pval')})"]
    for y in ["conv", "sack", "explosive"]:
        x = lsit.loc[("c", s_, y)]
        cells_.append(f"{V(f'lead.sit.c.{s_}.{y}', x.blitz_effect, 'pts1')} ({V(f'lead.sit.c.{s_}.{y}.p', x.p_value, 'pval')})")
    rows.append(cells_)
H.append(table(["Situation", "Dropbacks", "Conversion rate", "Blitz edge, EPA (p)", "Conversion rate with a blitz, pts (p)", "Sack rate with a blitz, pts (p)", "Explosive-play rate with a blitz, pts (p)"], rows))
_c10, _s10, _e10 = (lsit.loc[("c", "3rd & 10+", y)] for y in ["conv", "sack", "epa"])
_c1 = lsit.loc[("c", "1st down", "conv")]
assert _s10.p_value < 0.001 and all(lsit.loc[("c", s_, "conv")].p_value > 0.05 for s_ in ["3rd & 1-4", "3rd & 5-9", "3rd & 10+"]) and _c1.p_value < 0.001
H.append(f"<p>On third and 10 or more, a blitz raises the sack rate by {V('lead.up.third_long.sack', _s10.blitz_effect, 'up1')} points (p {V('lead.sit.c.3rd & 10+.sack.p', _s10.p_value, 'pval')}) but changes the conversion rate by only {V('lead.sit.c.3rd & 10+.conv', _c10.blitz_effect, 'pts1')} points (p = {V('lead.sit.c.3rd & 10+.conv.p', _c10.p_value, 'pval')}). "
         f"The EPA edge there is positive but not significant ({e3('lead.sit.c.3rd & 10+.edge', -_e10.blitz_effect)}, p = {V('lead.sit.c.3rd & 10+.p', _e10.p_value, 'pval')}). "
         "Whatever a third-and-long blitz gains is therefore in the quality of the stop (a sack instead of a completion short of the sticks), not in getting off the field more often. "
         "On no third-down distance does a blitz significantly lower the conversion rate; a staff that values only the conversion would see no difference between blitzing and not. "
         f"On first down the trade runs the other way: blitzes bring more sacks but also raise the chance of a first down or touchdown on the play by {V('lead.up.first_down.conv', _c1.blitz_effect, 'up1')} points (p {V('lead.sit.c.1st down.conv.p', _c1.p_value, 'pval')}).</p>")
H.append(f"<p>Adding the translated 2016-2021 counts makes the third-and-10-or-more edge larger and significant ({e3('def.sit.c.3rd & 10+.edge', dsit.loc[('c', '3rd & 10+')].edge)}, p = {V('def.sit.c.3rd & 10+.p', dsit.loc[('c', '3rd & 10+')].p_value, 'pval')}) and the sack effect larger too ({V('eq.third.3rd & 10+.sack', eq3.loc[('3rd & 10+', 'sack')].blitz_effect, 'pts1')} points). "
         "Sacks are the outcome on which those counts overstate a blitz most (Section 1.5), so earlier drafts' claim of a significant third-and-long edge is withdrawn.</p>")

H.append("<h3>6.2 Are blitz calls unpredictable?</h3>")
_sn, _sf = eqs.loc["ngs"], eqs.loc["ftn"]
H.append("<p>In a mixed-strategy equilibrium the defense's call should be unpredictable to the offense beyond what the situation already tells it: in particular, whether a defense blitzed on its last dropback "
         "should not predict whether it blitzes now (Kovash and Levitt, 2009, test the same idea for NFL run-pass calls and MLB pitches). "
         "Each provider's own calls are used here, in their own seasons, so that the translation of Section 1.5 cannot create or hide a pattern.</p>")
H.append(f"<p>Comparing defenses with themselves in the same season and situation, a blitz on the previous dropback raised the chance of a blitz on the next by {V('eq.serial.ngs.ds', _sn.after_blitz_minus_after_no_blitz, 'pts1')} percentage points "
         f"in 2016-2021 and {V('eq.serial.ftn.ds', _sf.after_blitz_minus_after_no_blitz, 'pts1')} points in 2022-2026 (p {V('eq.serial.ngs.ds.p', _sn.p_value, 'pval')} and {V('eq.serial.ftn.ds.p', _sf.p_value, 'pval')}). "
         "Part of that is the game plan, since a defense that plans to blitz a given opponent will blitz on consecutive plays. "
         "Holding the defense's game fixed removes the game plan but biases a lag estimate downward, because each game has only so many blitzes to place. "
         f"The within-game estimates are {e3('eq.serial.ngs.within', _sn.within_game)} and {e3('eq.serial.ftn.within', _sf.within_game)}; "
         f"shuffling each defense's calls at random within its games, which removes any true pattern, gives {e3('eq.serial.ngs.placebo', _sn.within_game_placebo)} and {e3('eq.serial.ftn.placebo', _sf.within_game_placebo)} "
         f"(average of 20 shuffles). The real estimates sit above the shuffled ones by {V('eq.serial.ngs.z', _sn.within_game_z_vs_placebo, 'f2')} and {V('eq.serial.ftn.z', _sf.within_game_z_vs_placebo, 'f2')} standard errors, "
         "so blitz calls do cluster within games beyond the game plan. "
         f"They also cluster after success: a blitz whose play held the offense to negative EPA was followed by another blitz {V('eq.serial.ngs.won', _sn.extra_if_last_blitz_won, 'pts1')} points more often in 2016-2021 "
         f"(p {V('eq.serial.ngs.won.p', _sn.p_extra, 'pval')}) and {V('eq.serial.ftn.won', _sf.extra_if_last_blitz_won, 'pts1')} points in 2022-2026 (p = {V('eq.serial.ftn.won.p', _sf.p_extra, 'pval')}).</p>")
H.append(f"<p>Clustering is not costly unless offenses can exploit it. A pre-snap model of the call on 2022-2025 FTN calls ({V('eq.pred.n', eqp.dropbacks, 'int')} dropbacks; down-and-distance group, yards to go, field position, score, quarter, "
         "personnel, formation, the defense's blitz rate in its other games and its previous call; each season predicted from a model fit on the other three) "
         f"has an area under the ROC curve of {V('eq.pred.auc', eqp.auc_model, 'f3')}, against {V('eq.pred.auc_rate', eqp.auc_defense_rate_only, 'f3')} for the defense's blitz rate alone. "
         "If offenses read predictable blitzes, those blitzes should pay less. They do not: the blitz edge changes by "
         f"{e3('eq.pred.slope', eqp.edge_change_per_10pts_predicted)} EPA for every 10 points of predicted blitz probability (p = {V('eq.pred.slope.p', eqp.p_change, 'pval')}), "
         "and by thirds of predicted probability it is no larger where blitzes were least expected:</p>")
rows = []
for k_, lab in [("Least predictable third", "least"), ("Middle third", "middle"), ("Most predictable third", "most")]:
    x = eqt.loc[k_]
    rows.append([k_, V(f"eq.pred.{lab}.n", x.dropbacks, "int"), pct(f"eq.pred.{lab}.rate", x.blitz_rate), f"{e3(f'eq.pred.{lab}.edge', x.edge)} ({f3(f'eq.pred.{lab}.se', x.se)})"])
H.append(table(["Plays by predicted blitz probability", "Dropbacks", "Blitz rate", "Blitz edge, EPA (SE)"], rows))
H.append("<p>So defenses' calls are somewhat predictable and they streak, which departs from the textbook mixed strategy, but in these data the offense did not turn that predictability into expected points. "
         "Kovash and Levitt (2009) found the opposite departure in NFL offenses' run-pass calls: negative serial correlation, or too much switching. Defenses' blitz calls streak instead.</p>")

H.append("<h3>6.3 Out of sample: did the situations where blitzing paid keep paying?</h3>")
H.append(f"<p>A positive edge chosen after looking at many situations will tend to shrink in new data. To test that, the {V('eq.oos.cells', eqo.cells, 'int')} situation-by-score cells "
         "with at least 1,000 dropbacks in 2016-2023 (seven down-and-distance groups by offense trailing by 9+, within 8, or leading by 9+) were scored on 2016-2023 alone, "
         "and a cell was picked if its edge there was positive with p below 0.10. The picks were then checked on 2024-2026, which played no part in choosing them. "
         f"Only {V('eq.oos.picked', eqo.picked_cells, 'int')} cell passed, first down with the score within 8 points. "
         f"On 2024-2026 its edge was {e3('eq.oos.test_edge', eqo.test_edge_picked)} EPA per dropback (95% CI {ci('eq.oos.test_edge', eqo.test_ci_low_picked, eqo.test_ci_high_picked)}; "
         f"{V('eq.oos.test_n', eqo.test_dropbacks_picked, 'int')} dropbacks), about half its 2016-2023 size ({e3('eq.oos.train_edge', eqoc[eqoc.picked].train_edge.iloc[0])}), and no longer separable from zero "
         f"or from the other cells ({e3('eq.oos.test_other', eqo.test_edge_other)}; difference p = {V('eq.oos.diff.p', eqo.test_difference_p, 'pval')}). "
         f"Across all {V('eq.oos.cells_tested', eqo.cells_with_test_edge, 'int')} cells, the 2016-2023 and 2024-2026 edges are correlated ({V('eq.oos.corr', eqo.train_test_correlation, 'f2')}; rank correlation {V('eq.oos.rank_corr', eqo.train_test_rank_correlation, 'f2')}), "
         "so the ordering of situations carries over even though the size of the edge shrinks, as expected after selection. "
         "The cells were picked mostly on the older counts, which may have inflated the 2016-2023 edge; the 2024-2026 test uses FTN's calls only, so it does not share that problem.</p>")
H.append(f"<p>Defenses did not wait for the test: from 2016-2023 to 2024-2026, blitz rates rose in the picked cell ({pct('eq.oos.rate_train_picked', eqo.train_rate_picked)} to {pct('eq.oos.rate_test_picked', eqo.test_rate_picked)}) "
         f"and in the others ({pct('eq.oos.rate_train_other', eqo.train_rate_other)} to {pct('eq.oos.rate_test_other', eqo.test_rate_other)}). "
         "A shrinking edge alongside rising blitz rates is what the theory predicts as defenses move toward indifference, though with three seasons of test data the shrinkage cannot be told apart from noise, or from the change of provider.</p>")

H.append("<h3>6.4 Win probability late in close games</h3>")
H.append("<p>Expected points treat a 3-point swing the same in the first quarter and the last two minutes. Win probability added (WPA, from the nflverse win-probability model) weighs each play by how much it moved the game. "
         "The sample is fourth-quarter dropbacks of 2022-2026 with the score within 8 points, with offense-season, defense-season and situation-cell fixed effects.</p>")
rows = []
for k_, lab in [("all", "All 4th-quarter dropbacks within 8"), ("trails", "Defense trails"), ("tied", "Tied"), ("leads", "Defense leads")]:
    x = lwp.loc[k_]
    rows.append([lab, V(f"lead.wp.{k_}.n", x.dropbacks, "int"), pct(f"lead.wp.{k_}.rate", x.blitz_rate), f"{V(f'lead.wp.{k_}.wpa', 100 * x.wpa_edge, 'f2')} ({V(f'lead.wp.{k_}.wpa.p', x.wpa_p, 'pval')})",
                 f"{e3(f'lead.wp.{k_}.epa', x.epa_edge)} ({V(f'lead.wp.{k_}.epa.p', x.epa_p, 'pval')})"])
H.append(table(["4th quarter, score within 8", "Dropbacks", "Blitz rate", "Blitz edge, win probability points per dropback (p)", "Blitz edge, EPA (p)"], rows))
_wt, _wa = lwp.loc["trails"], lwp.loc["all"]
assert (lwp.wpa_p > 0.05).all() and (lwp.epa_p > 0.05).all() and lwp.blitz_rate.idxmax() == "trails" and lwp.wpa_edge.idxmax() == "trails"
H.append(f"<p>Late in close games the blitz edge in win probability is small ({V('lead.wp.all.wpa', 100 * _wa.wpa_edge, 'f2')} points of win probability per dropback) and not significant, overall or in any row. "
         f"Defenses that trailed blitzed most ({pct('lead.wp.trails.rate', _wt.blitz_rate)}) and had the largest estimated gain ({V('lead.wp.trails.wpa', 100 * _wt.wpa_edge, 'f2')} points, p = {V('lead.wp.trails.wpa.p', _wt.wpa_p, 'pval')}), "
         "the direction theory predicts for the side that needs variance, but the gap between trailing and leading defenses is not significant "
         f"(p = {V('lead.wp.lead_vs_trail.p', _wa.lead_vs_trail_p, 'pval')}). "
         "Win probability does not reverse the expected-points picture: late in close games, blitzing paid about as well as not blitzing.</p>")

# many comparisons: Benjamini-Hochberg and Holm over the paper's subgroup tests of the blitz edge
MC_FAMILY = ([f"lead.sit.c.{s_}.p" for s_ in SITS[1:]] + [f"lead.joint.{k}.p" for k in jm.index] + [f"rush_model.a.{k}.p" for k in ["sim", "five", "six", "d8"]]
             + [f"off.design.{k}.p" for k in DESIGNS] + [f"lead.qb.{k}.p" for k in ARCH] + ["lead.qb.mob.p", "lead.qb.ttt.p"])
MC_LAB = {**{f"lead.sit.c.{s_}.p": f"{s_} (3.7)" for s_ in SITS[1:]}, **{f"lead.joint.{k}.p": f"{k} (3.5)" for k in jm.index},
          **{f"rush_model.a.{k}.p": f"{lab} vs standard 4-man (3.4)" for k, lab in [("sim", "Simulated pressure"), ("five", "5-man blitz"), ("six", "6+ man blitz"), ("d8", "3 or fewer (drop 8)")]},
          **{f"off.design.{k}.p": f"{k} (5.3)" for k in DESIGNS}, **{f"lead.qb.{k}.p": f"{k} (4.6)" for k in ARCH},
          "lead.qb.mob.p": "Mobility slope (4.6)", "lead.qb.ttt.p": "Time-to-throw slope (4.6)"}
assert all(k in CLAIMS for k in MC_FAMILY), [k for k in MC_FAMILY if k not in CLAIMS]
_pv = np.array([CLAIMS[k]["value"] for k in MC_FAMILY])
_m = len(_pv)
_o = np.argsort(_pv, kind="mergesort")
_bh = np.empty(_m)
_bh[_o] = np.minimum.accumulate((_pv[_o] * _m / np.arange(1, _m + 1))[::-1])[::-1].clip(max=1)
_ho = np.empty(_m)
_ho[_o] = np.maximum.accumulate(_pv[_o] * (_m - np.arange(_m))).clip(max=1)
SECTION[0] = "6. Further equilibrium tests"
H.append("<h3>6.5 Many comparisons</h3>")
H.append(f"<p>The paper reports the blitz edge for many subgroups: {V('eq.mc.m', _m, 'int')} tests across down and distance (Section 3.7, same-game version), the joint look model (3.5), rush types (3.4), "
         "quarterback groups and slopes (4.6) and pass designs (5.3), all on FTN's calls. With that many tests, about one in twenty would reach p &lt; 0.05 by chance even if no subgroup differed. "
         f"{V('eq.mc.raw05', (_pv < 0.05).sum(), 'int')} of the {_m} do. Two standard corrections are reported: the Benjamini-Hochberg false discovery rate (q), "
         "which controls the expected share of false findings among those called significant, and the stricter Holm correction, which controls the chance of any false finding. "
         f"Tests passing each correction: {V('eq.mc.bh10', (_bh < 0.10).sum(), 'int')} at a 10% false discovery rate, {V('eq.mc.bh05', (_bh < 0.05).sum(), 'int')} at 5%, and {V('eq.mc.holm05', (_ho < 0.05).sum(), 'int')} under Holm at 5%. "
         "The tests with p below 0.10 before correction:</p>")
rows = []
for i in _o:
    if _pv[i] >= 0.10:
        break
    k = MC_FAMILY[i]
    rows.append([MC_LAB[k], CLAIMS[k]["printed"], V(f"eq.mc.q.{k}", _bh[i], "f3"), V(f"eq.mc.holm.{k}", _ho[i], "f3")])
H.append(table(["Test (section)", "p", "Benjamini-Hochberg q", "Holm-adjusted p"], rows))
assert (_bh < 0.10).sum() == 0 and (_ho < 0.05).sum() == 0 and set(np.array(MC_FAMILY)[_pv < 0.05]) == {"off.design.RPO pass.p", "rush_model.a.sim.p", "off.design.Play action.p", "lead.joint.Empty backfield.p"}
H.append(f"<p>The overall blitz edge (Section 3.7) is the paper's headline test, not a subgroup, and is not part of this family (p = {V('def.era.ftn.p', deras.loc['ftn'].p_value, 'pval')} on its own). "
         "No subgroup result passes either correction. The strongest are blitzes against RPO passes, simulated pressure against a standard four-man rush, blitzes against play action, and the poor return from blitzing empty backfields. "
         "They are best read as where the evidence points rather than as established effects. "
         "The sack effects in 6.1, which follow mechanically from sending more rushers, are not included, and neither are the tests in Sections 5.6 and 8, which were run later and are labeled exploratory there.</p>")

H.append("<h3>6.6 What the further tests add</h3><ul>"
         "<li>On third and long, a blitz brings more sacks but no fewer conversions, and its edge in expected points is positive but not established.</li>"
         "<li>Blitz calls are somewhat predictable and cluster within games, which departs from a textbook mixed strategy, but predictable blitzes paid no less, so offenses did not exploit it.</li>"
         "<li>The one situation picked on 2016-2023 kept a positive edge in 2024-2026 at about half the size, while defenses blitzed more everywhere: the pattern expected as play moves toward equilibrium.</li>"
         "<li>Late in close games, blitzing paid about as well as not blitzing in win probability.</li>"
         "<li>The overall edge is small and only just significant, and no single subgroup difference is established on its own; the subgroup results show where the evidence points.</li></ul>")

SECTION[0] = "7. Decision matrix"
DM = pd.read_csv(f"{OUT}/decision/matrix_long.csv")
dmm = DM[(DM.formation == "All") & (DM.score == "All")].set_index(["situation", "archetype"])
dmf = DM[~((DM.formation == "All") & (DM.score == "All"))]
H.append("<h2>7. A decision matrix for the play caller</h2>")
H.append("<p>The results so far answer whether blitzing paid on average and in broad groups. A defensive coordinator needs one answer per call: in this situation, against this quarterback, lean blitz or not? "
         "The matrix below crosses the seven down-and-distance situations with the five quarterback archetypes of Section 4.2. "
         f"One model on the {V('def.era.ftn.n', deras.loc['ftn'].dropbacks, 'int')} dropbacks of 2022-2026 gives each of the 35 cells its own blitz term (FTN's calls; offense-season, defense-season and situation-cell fixed effects; yards to go; standard errors clustered by game). "
         "Because many cells are thin, each cell's edge is pulled toward its situation's edge in proportion to its noise (empirical Bayes): "
         f"the spread of true cell edges around their situation is estimated at {V('dm.tau', np.sqrt(dmm.tau2.iloc[0]), 'f3')} EPA per dropback (DerSimonian-Laird). At zero, the data show no difference between quarterback types beyond noise, so every cell takes its situation's edge. "
         "The lean is blitz if the stabilized edge is above +0.02 EPA per dropback, don't blitz if below -0.02, and mix in between. "
         "A blitz lean becomes a mix where drives with a blitz ended in touchdowns more often at the 5% level (Section 8.4). "
         "A lean is marked firm (*) only if the cell's own p-value passes a 10% Benjamini-Hochberg false discovery rate across the 35 cells. "
         "The threshold of 0.02, about the size of the overall edge, is a judgment call; the interactive version shows every cell's numbers so a reader can apply another.</p>")
SHORTA = ["Pocket, quick release", "Pocket, holds the ball", "Mobile, quick release", "Mobile, extends plays", "Backup / low volume"]
assert dmm.tau2.iloc[0] == 0 and (dmm.certainty != "Firm").all()
rows = []
for s_ in SITS[1:]:
    g_ = dmm.xs(s_, level=0)
    cells_ = [s_, f"{g_.lean.iloc[0]} {e3(f'dm.{s_}.shrunk', g_.shrunk_edge.iloc[0])}"]
    for a_ in ARCH:
        x = g_.loc[a_]
        cells_.append(f"{e3(f'dm.{s_}.{a_}.edge', x.edge)} ({f3(f'dm.{s_}.{a_}.se', x.se)}){' †' if x.certainty == 'Too few plays' else ''}")
    rows.append(cells_)
H.append(table(["Situation", "Lean and stabilized edge, every quarterback type"] + [f"{x}: own edge (SE)" for x in SHORTA], rows))
_nf = int((dmm.certainty == "Firm").sum())
_lean = dmm.lean.groupby(level=0).first()
assert set(_lean[_lean == "Blitz"].index) == {"2nd & 1-6", "3rd & 10+", "4th down"} and (_lean != "Don't blitz").all() and set(dmm[dmm.drive_conflict].index.get_level_values(0)) == {"1st down"}
H.append(f"<p>† marks a cell with fewer than 150 blitzes. {V('dm.firm', _nf, 'int')} of the 35 cells are firm. The matrix leans blitz on second and 1-6, third and 10 or more, and fourth down, and is a mix elsewhere; second and 1-6 sits barely above the 0.02 line. "
         "First down does too, but it is a mix because of the drive check: drives with a first-down blitz ended in touchdowns more often (Section 8.4), so the two measures disagree. "
         "None of these situation edges is significant on its own (Section 3.7), and the fourth-down edge rests on few plays. "
         "Backups have the highest own edge in most rows, which is worth following up, but the differences between quarterback types are no larger than chance would produce. "
         "The matrix therefore gives no reason to make a different call for each type of quarterback. "
         "An earlier version built on all eleven seasons leaned blitz in most cells and marked three as firm; those leans relied on the 2016-2021 counts and are withdrawn.</p>")
H.append(f"<p>The {a('interactive version', 'https://claude.ai/artifact/EH6sFDu15CphstfQco25jN')} uses the same 2022-2026 data and shows every cell's edge, confidence interval, sack, pressure, big-play and conversion rates. It also filters by the offense's formation (under center, shotgun or pistol, empty) and by score (offense trailing by 9+, within 8, leading by 9+). "
         "Each filtered cell is pulled toward the main matrix's stabilized cell, with the spread of true departures estimated once over all filtered cells. "
         f"That spread is {V('dm.tau_f', np.sqrt(dmf.tau2.iloc[0]), 'f3')}: no formation or score filter moves cells by more than noise would, so the filtered views show each look's own numbers while the leans stay with the main matrix.</p>")

SECTION[0] = "8. What a team can use"
H.append("<h2>8. What a team can use</h2>")
H.append("<p>This section turns the results into questions a staff or front office faces: how much the blitz rate is worth, whether to trust blitz splits, whom to send, and which opponents to blitz. "
         "It uses FTN's 2022-2026 calls. These analyses were chosen after the main results were known, so they are exploratory: read them as leads, not established effects.</p>")

H.append("<h3>8.1 Blitz rate is a small lever</h3>")
H.append(f"<p>A defense faces {V('team.value.dropbacks', tval.dropbacks_per_game, 'f1')} dropbacks a game, so raising its blitz rate by 10 points means {V('team.value.more', tval.more_blitzes, 'f1')} more blitzes. "
         f"At the headline edge that is worth {V('team.value.game', tval.points_per_game, 'f2')} expected points a game (95% CI {V('team.value.ci_low', tval.ci_low, 'f2')} to {V('team.value.ci_high', tval.ci_high, 'f2')}), "
         f"or {V('team.value.season', tval.points_17_games, 'f1')} points over 17 games. The figure is generous, because it assumes offenses would not adjust. A defense that wants to change its results will not do it with the blitz rate alone.</p>")

H.append("<h3>8.2 Blitz splits do not repeat</h3>")
H.append("<p>Game plans and broadcasts lean on splits: how a defense does when it blitzes, how a quarterback does against the blitz. A split is useful only if it carries over to the next game. "
         "The table adjusts EPA for the offense, the defense and the situation, takes each unit's gain from blitzing, and asks whether it repeats from one season to the next and between the odd and even weeks of the same season "
         "(at least 60 blitzes a season, or 30 in each half). Blitz rates are shown for comparison (at least 200 dropbacks).</p>")
rows = []
for u_ in ["Defenses", "Offenses", "Quarterbacks"]:
    cells_ = [u_]
    for m_ in ["rate_year", "gain_year", "gain_half"]:
        x, k = trep.loc[(u_, m_)], f"team.rep.{u_}.{m_}"
        cells_.append(f"{V(k, x.r, 'f2')} ({V(k + '.ci_low', x.ci_low, 'f2')} to {V(k + '.ci_high', x.ci_high, 'f2')}; {V(k + '.n', x.n, 'int')})")
    rows.append(cells_)
H.append(table(["Correlation (95% CI; pairs)", "Blitz rate, season to season", "Gain from blitzing, season to season", "Gain from blitzing, odd vs even weeks"], rows))
assert (tsp.q_p > 0.5).all() and (tsp.sd_true_low == 0).all()
_qb, _df = tsp.loc["Quarterbacks"], tsp.loc["Defenses"]
H.append(f"<p>How often a unit blitzes, or is blitzed, is a habit. How much it gains is not a trait these data can detect. One season's gains spread out no more than chance alone would spread them "
         f"(test for real differences: p = {V('team.spread.Defenses.p', _df.q_p, 'pval')} for defenses, {V('team.spread.Quarterbacks.p', _qb.q_p, 'pval')} for quarterbacks). "
         f"Small real differences could still be hidden: the data allow a standard deviation of up to {f3('team.spread.Defenses.high', _df.sd_true_high)} EPA per dropback between defenses and {f3('team.spread.Quarterbacks.high', _qb.sd_true_high)} between quarterbacks. "
         f"Even at that upper limit, no more than {pct('team.spread.Quarterbacks.share', _qb.max_signal_share, 0)} of the variation in quarterbacks' one-season splits would be real. "
         "The season-to-season correlation for quarterbacks is negative and its interval excludes zero; there is no football reason for a split to reverse, so we read it as chance.</p>")
_bb, _bo = trep.loc[("Quarterbacks", "blitz_from_blitz")], trep.loc[("Quarterbacks", "blitz_from_other")]
assert _bo.r > _bb.r
H.append(f"<p>For scouting a quarterback, overall play is the better guide. In the same quarterback-seasons, EPA against the blitz in one half of the weeks correlated {V('team.qb.other', _bo.r, 'f2')} with EPA on all other dropbacks in the other half, "
         f"and only {V('team.qb.blitz', _bb.r, 'f2')} with EPA against the blitz. Quarterbacks who play well against the blitz are mostly quarterbacks who play well.</p>")

H.append("<h3>8.3 Whom to send: simulated pressure and the five-man blitz</h3>")
H.append("<p>Section 3.4 compared rush types on expected points. This table uses the same model and the same 2022-2025 dropbacks for the outcomes a coach watches. Each entry is the change against a standard four-man rush (p).</p>")
rows = []
for y, lab in [("pressure", "Pressure rate, points"), ("sack", "Sack rate, points"), ("conv", "First down or touchdown, points"), ("explosive", "Plays of 20+ yards, points"), ("success", "Success rate, points"), ("epa", "EPA per dropback")]:
    cells_ = [lab]
    for t_ in ["sim", "five"]:
        x = tsim.loc[(y, "all", t_, "four")]
        k = f"rush_model.a.{t_}" if y == "epa" else f"team.sim.{t_}.{y}"
        cells_.append(f"{e3(k + '.epa', x.effect) if y == 'epa' else V(k, x.effect, 'pts1')} ({V(k + '.p', x.p, 'pval')})")
    x = tsim.loc[(y, "all", "sim", "five")]
    cells_.append(f"{V(f'team.simfive.{y}', x.effect, 'e3' if y == 'epa' else 'pts1')} ({V(f'team.simfive.{y}.p', x.p, 'pval')})")
    rows.append(cells_)
H.append(table(["Outcome", "Simulated pressure vs standard four", "Five-man blitz vs standard four", "Simulated pressure vs five-man blitz"], rows))
_nt = tsim.loc[("epa", "without top five", "sim", "four")]
_np = tsim.loc[("pressure", "without top five", "sim", "four")]
_y23 = tsim.loc[("epa", "2023", "sim", "four")]
H.append("<p>Both pressures got to the quarterback about equally often. The five-man blitz paid for it with more first downs and more big plays; the simulated pressure showed no clear rise in either, which is what keeping seven in coverage is meant to do. "
         "For a coordinator who wants pressure without giving up a coverage defender, this is a lead worth testing.</p>")
H.append(f"<p>Four cautions keep it a lead. First, five defenses ({html.escape(tuse.top_five)}) ran {pct('team.sim.top5_share', tuse.top_five_share, 0)} of the {V('team.sim.plays', tuse.plays, 'int')} simulated pressures. Without them the pressure gain holds "
         f"({V('team.sim.no5.pressure', _np.effect, 'pts1')} points), but the EPA gain falls to {e3('team.sim.no5.epa', _nt.effect)} and is not significant (p = {V('team.sim.no5.epa.p', _nt.p, 'pval')}). "
         f"Second, the EPA gain was near zero in 2023 ({e3('team.sim.2023.epa', _y23.effect)}). Third, how many simulated pressures there are depends on who charts them: FTN marks {pct('team.sim.share', tuse.share)} of dropbacks, while {a('MatchQuarters', SRC['mq26'])} reports 14% to 20% of early-down plays for 2021-2025, so a film check is needed. "
         "Fourth, FTN's 2026 file does not mark which players blitzed on four-man rushes, so this season cannot test it.</p>")

H.append("<h3>8.4 Points on the drive</h3>")
H.append("<p>EPA scores one play. A coach is judged on how drives end. The table asks whether drives on which the defense blitzed ended differently, from the same situation and the same yard line: did the drive end in a touchdown, "
         "and how many net points did it produce (touchdown 7, field goal 3, minus defensive touchdowns and safeties)?</p>")
rows = []
for s_ in ["All"] + SITS[1:]:
    td_, nt_ = tdrv.loc[(s_, "td")], tdrv.loc[(s_, "net")]
    rows.append([("All dropbacks" if s_ == "All" else s_), f"{V(f'team.drive.{s_}.td', td_.effect, 'pts1')} ({V(f'team.drive.{s_}.td.p', td_.p, 'pval')})", f"{e3(f'team.drive.{s_}.net', nt_.effect)} ({V(f'team.drive.{s_}.net.p', nt_.p, 'pval')})"])
H.append(table(["Situation", "Drive ends in a touchdown, points (p)", "Net points on the drive (p)"], rows))
_a, _f, _s2 = tdrv.loc[("All", "td")], tdrv.loc[("1st down", "td")], tdrv.loc[("2nd & 1-6", "td")]
assert _a.effect > 0 and _a.p < 0.05 and _f.effect > 0 and _f.p < 0.05 and _s2.p > 0.05 and tdrv.loc[("All", "net")].p > 0.05
H.append(f"<p>The drive results do not back up the small EPA edge. After a blitz, drives ended in touchdowns {V('team.drive.up.all', _a.effect, 'up1')} points more often overall (p = {V('team.drive.All.td.p', _a.p, 'pval')}) and "
         f"{V('team.drive.up.first', _f.effect, 'up1')} points more often on first down (p = {V('team.drive.1st down.td.p', _f.p, 'pval')}); second and 1-6 points the same way (p = {V('team.drive.2nd & 1-6.td.p', _s2.p, 'pval')}). Net points lean the same way but are not significant. "
         "One reading is that blitzes trade sacks for first downs and big plays (Section 6.1), and first downs keep drives alive in ways one play's expected points only partly capture. "
         "Another is that defenses blitz on drives that are already going badly in ways the controls miss. These data cannot separate the two. "
         "Until they can, the first-down blitz should not be recommended, and the overall edge should be read with that doubt attached.</p>")

H.append("<h3>8.5 Which opponents to blitz</h3>")
_oq, _os, _fr = topp.loc[("off_quality", "epa")], topp.loc[("off_quality", "sack")], topp.loc[("own_front", "epa")]
assert _oq.effect_per_sd > 0 and _os.effect_per_sd < 0 and _os.p < 0.001 and _fr.p > 0.05
H.append(f"<p><b>Better offenses gave less to the blitz.</b> Measuring each offense by its EPA against ordinary rushes in its other games (2022-2025), the blitz edge fell by {f3('team.opp.off.epa', _oq.effect_per_sd)} EPA for each standard deviation of offense quality (p = {V('team.opp.off.epa.p', _oq.p, 'pval')}), "
         f"and the sack gain fell by {V('team.opp.off.sack', -_os.effect_per_sd, 'up1')} points (p {V('team.opp.off.sack.p', _os.p, 'pval')}). The sack result is the firmer one. "
         f"<b>A weak four-man rush was not a reason to blitz.</b> Defenses that got less pressure from ordinary rushes in their other games did not gain more by blitzing (p = {V('team.opp.front.epa.p', _fr.p, 'pval')}).</p>")

SECTION[0] = "9. Conclusion"
H.append("<h2>9. Conclusion: what this means for a defense</h2>")
_all = {y: LV.loc[y] for y in ["sack", "explosive", "conv"]}
H.append(f"<p>NFL defenses blitz at close to the rate game theory predicts. By expected points they blitz slightly too little, but the gap is small, it is only just significant, and the way drives end does not confirm it. "
         "The blitz rate is not where a defense will find points.</p>")
H.append(f"<p>A blitz is a trade, not a free gain. It raised the sack rate by {V('team.trade.sack', _all['sack'].effect, 'up1')} points, plays of 20 or more yards by {V('team.trade.explosive', _all['explosive'].effect, 'up1')} and first downs or touchdowns by {V('team.trade.conv', _all['conv'].effect, 'up1')}. "
         f"On third and 10 or more it raised sacks by {V('lead.up.third_long.sack', _l10.blitz_effect, 'up1')} points without changing how often the offense converted. The time to blitz is when a sack is worth more than the risk of a first down or a big play. Blitzing more often will not make a defense much better, and last season's blitz results do not show who should.</p>")
H.append("<p>Four points for a staff:</p><ul>"
         "<li><b>Do not build a plan on blitz splits.</b> Neither a defense's gain from blitzing nor a quarterback's drop against it carried over. How well a quarterback plays overall says more about how the blitz will go.</li>"
         "<li><b>Treat who rushes as an open question.</b> Simulated pressures matched the five-man blitz's pressure rate without a clear cost in first downs or big plays, but whether they save points is not settled (Section 8.3). A club can test it on film and in its own data.</li>"
         "<li><b>Predictability was not punished.</b> Defenses blitz in streaks and a simple model partly anticipates the call, yet expected blitzes paid no less than surprising ones.</li>"
         "<li><b>Be careful near the goal line.</b> Inside the 10 against heavy personnel, blitzes were costly when the offense passed, so the call there is a bet on the run (Section 5.6).</li></ul>")
rows = []
for s_ in SITS[1:]:
    x, sk_, cv_ = (lsit.loc[("c", s_, y)] for y in ["epa", "sack", "conv"])
    k = f"lead.sit.c.{s_}"
    rows.append([s_, pct(f"team.sit.{s_}.rate", tsit.loc[s_].blitz_rate), f"{e3(k + '.edge', -x.blitz_effect)} ({ci(k, -x.blitz_effect - 1.96 * x.se, -x.blitz_effect + 1.96 * x.se)})",
                 V(k + ".sack", sk_.blitz_effect, "pts1"), V(k + ".conv", cv_.blitz_effect, "pts1"), V(f"team.drive.{s_}.td", tdrv.loc[(s_, "td")].effect, "pts1"), _lean[s_]])
H.append("<p>The table puts each situation's evidence in one place. A positive edge favors the blitz. The other columns show the change with a blitz, in percentage points.</p>")
H.append(table(["Situation", "Blitz rate now", "Edge per dropback, EPA (95% CI)", "Sacks", "First downs or touchdowns", "Drive ends in a touchdown", "Call sheet lean"], rows))
assert all(lsit.loc[("c", s_, "epa")].p_value > 0.05 for s_ in SITS[1:])
H.append("<p>No situation's edge is statistically significant, so no lean is a rule. Third and 10 or more has the best case, because its gain in sacks is well established. The fourth-down lean rests on few plays, and second and 1-6 sits at the threshold.</p>")
H.append("<p>These are league averages from public charting. They do not see disguise, coverage rotation, protection calls or who won each matchup. A club has that information, and the most useful next step is to run the same tests on it: "
         "does your own gain from blitzing repeat, and do your simulated pressures hold their coverage? "
         f"Three tests on the games played after November 26, 2026 were fixed before anyone looked at them ({a('criteria', 'https://github.com/devsidhu21/NFL-blitz-analysis/blob/main/docs/fresh_games_test.md')}) and will be reported whatever they show.</p>")

SECTION[0] = "Appendix A. Data"
H.append("<h2>Appendix A. Data and sample construction</h2>")
_reg, _post = (d.season_type == "REG").sum(), (d.season_type == "POST").sum()
H.append("<p><b>Sources.</b> Play-by-play, expected points (EPA) and win probability (WPA) come from nflverse's play-by-play release. "
         "Pass-rusher counts come from nflverse's participation data, which is from NFL Next Gen Stats through 2022, for 2016-2021 (and for 2022 in the overlap of Section 1.5), and from FTN Data's charting, distributed by nflverse, for 2022-2026. "
         "Pressure, play-level time to throw, personnel and coverage come from the same participation data (Next Gen Stats through 2022, FTN from 2023; nflverse releases each season's file after the playoffs). "
         "Quarterback time to throw for the archetypes (Section 4.2) comes from Next Gen Stats' passing data. "
         "Run plays in Sections 1.6 and 5.2 use Big Data Bowl 2020 player tracking (2017-2019). Licenses for each source are linked in the sources list. "
         "No data from PFF and no copies of withdrawn Big Data Bowl releases are used.</p>")
H.append(f"<p><b>Sample.</b> Every quarterback dropback (nflverse's dropback flag, which includes sacks and scrambles) with a down and an EPA value, excluding spikes and kneel-downs, "
         f"with a pass-rusher count above zero from the provider of that season: {V('all.n', N, 'int')} dropbacks in {V('data.games', d.game_id.nunique(), 'int')} games, "
         f"{V('data.reg.n', _reg, 'int')} in the regular season and {V('data.post.n', _post, 'int')} in the playoffs. "
         "Seasons 2016-2025 are complete; 2026 includes games through November 26, 2026, and 2026 quarterback labels use Weeks 1-11. "
         f"For 2016-2021 the rusher count is Next Gen Stats' ({V('def.era.ngs_charted.n', deras.loc['ngs_charted'].dropbacks, 'int')} dropbacks); for 2022-2026 it is FTN's. "
         f"In 2022 both providers charted the same plays ({V('def.overlap.plays', dmap.plays.sum(), 'int')} dropbacks with both counts), which is what Section 1.5 uses to translate one onto the other and to test the translation. The headline sample is the 2022-2026 part.</p>")
rows = []
for yr, g in d.groupby("season"):
    rows.append([str(yr) + (" (through Nov. 26)" if yr == 2026 else ""), "Next Gen Stats" if yr <= 2021 else "FTN", V(f"data.season.{yr}.games", g.game_id.nunique(), "int"),
                 V(f"data.season.{yr}.reg", (g.season_type == "REG").sum(), "int"), V(f"data.season.{yr}.post", (g.season_type == "POST").sum(), "int"), V(f"def.season.{yr}.n", len(g), "int")])
H.append(table(["Season", "Rusher counts from", "Games", "Regular-season dropbacks", "Playoff dropbacks", "All dropbacks"], rows))
H.append("<p><b>Fields and where each is available.</b> Blitz (5+ rushers), the one-definition blitz probability, formation (quarterback alignment and empty backfield), EPA and win probability: all seasons. "
         "Pressure and offensive personnel: 2016-2025, from participation data, which had not been released for 2026 at the snapshot. "
         "Simulated pressure (a four-man rush including a linebacker or defensive back), 2022-2025, and play action, screens and RPOs: 2022-2026, all from FTN. Man or zone coverage: 2023-2025 (Section 5.5).</p>")
H.append("<p><b>Models.</b> Unless a section says otherwise, blitz effects are linear models of the outcome on the blitz call (or the one-definition probability) and yards to go, "
         "with fixed effects for the offense-season, the defense-season and a situation cell (down-and-distance group by field position, score margin and quarter), or for the offense's game and the cell, "
         "and standard errors clustered by game. Each printed number is recomputed from the raw nflverse files by an independently written script and listed in the fact-check log.</p>")


SECTION[0] = "Sources"
H.append("<h2>Sources cited in this draft</h2><ul>")
for lab, key in [("Opta Analyst, Matt Becker (Nov 11, 2026)", "opta"), ("FTN, 2024 Blitz Rates: The Blitz is Back!", "ftn"), ("PFF, team blitzing signature stats", "pff_def"),
                 ("Sports Info Solutions, Brad Beatson, Brian Flores The Bogeyman (Oct 31, 2024)", "sis"),
                 ("PFF, Diante Lee, How NFL defenses attacked five-man protections in 2021 (Feb 25, 2022)", "pff_lee"),
                 ("Grantland, Chris B. Brown, NFL Strategy: Beating the Blitz (Sep 20, 2011)", "brown11"),
                 ("Bleacher Report, Matt Bowen, NFL 101: Breaking Down the Basics of the Zone Blitz (June 2014)", "bowen14"),
                 ("The Scouting Academy, ITP Glossary: Cover 0 (Dan Hatman, Sep 23, 2015)", "cover0"), ("Seth (2023), expected sack model", "seth"),
                 ("Sharp Football Analysis, Dan Pizzuta (Oct 22, 2021)", "sharp21"),
                 ("MatchQuarters, Cody Alexander, on early-down simulated pressures (June 22, 2026)", "mq26"), ("Kovash and Levitt (2009), NBER WP 15347", "kl"), ("Chiappori, Levitt and Groseclose (2002), AER", "clg"), ("Bundrick (2024), Mixed Strategy and The Money Down", "bundrick"),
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
