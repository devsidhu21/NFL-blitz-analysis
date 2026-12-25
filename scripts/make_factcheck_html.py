"""Generate the 'nfl blitz fact-check log' HTML (claims, sources, verification status)."""
from config import DATA as _DATA, OUT as _OUT, BDB2020 as _BDB2020, LAST_GAME_DATE_2026  # noqa: E402
import csv
import html
import sys

SHEET_URL = sys.argv[1]
NOTEBOOK_URL = sys.argv[2] if len(sys.argv) > 2 else "#"
FOLDER_URL = "https://drive.google.com/drive/folders/1zdfazSlFIFJuynVBgDBMYPQ3sct4Fwhk"
OUT = f"{_OUT}/factcheck_log.html"

# Fact-check counts come from factcheck_paper.py's last report, so the log cannot drift from the actual run.
# Run factcheck_paper.py (it writes out/factcheck_report.csv) before this script.
with open(f"{_OUT}/factcheck_report.csv", newline="") as f:
    _rep = list(csv.DictReader(f))
_is_label = [r["key"].startswith("label.") for r in _rep]
N_NUM = sum(not x for x in _is_label)
N_LAB = sum(_is_label)
N_ALL = len(_rep)
P_NUM = sum(r["status"] == "PASS" for r, x in zip(_rep, _is_label) if not x)
P_LAB = sum(r["status"] == "PASS" for r, x in zip(_rep, _is_label) if x)
P_ALL = P_NUM + P_LAB
FC_ALL = f"{P_ALL:,} of {N_ALL:,}"


def a(t, u):
    return f"<a href='{u}'>{html.escape(t)}</a>"


def table(headers, rows):
    h = "<table border='1' cellpadding='3' style='border-collapse:collapse;font-size:9pt'><tr>"
    h += "".join(f"<th style='background:#f3f3f3'>{html.escape(c)}</th>" for c in headers) + "</tr>"
    for r in rows:
        h += "<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
    return h + "</table>"


E = html.escape
H = ["<h1>nfl blitz fact-check log</h1>",
     "<p><i>Companion to the nfl blitz research doc, the nfl blitz paper draft and the nfl blitz data tables sheet in the "
     f"{a('nfl blitz analysis', FOLDER_URL)} folder. Checked November 28, 2026. Use it to check any number or claim yourself: "
     "every row gives the link and what to look for.</i></p>"]

H.append("<h2>How to fact-check everything yourself (fastest path)</h2><ol>"
         f"<li><b>Every number in the paper draft (about 10 minutes, no setup).</b> Open the {a('nfl blitz paper fact-check notebook', NOTEBOOK_URL)} (it opens in Google Colab; sign in with your Google account) and choose Runtime, then Run all. "
         f"It downloads the raw public data, rebuilds the data set with code written separately from the analysis, recomputes all {N_NUM:,} numbers in the paper plus the {N_LAB} quarterback-season labels in Section 4.2, and marks each PASS or FAIL. For the run-play numbers (Sections 1.6, 5.2 and 5.6) it also needs the Big Data Bowl 2020 train.csv from Kaggle. "
         f"Last run December 25, 2026: {FC_ALL} PASS. A lookup cell lets you pull up any single number.</li>"
         "<li><b>Outside sources (about 30 minutes).</b> Work down the Published statistics and Academic citations tables below. Each row gives the link, the exact claim, and what was found. Start with the figures the paper quotes as numbers: Opta (42.7% vs 31.5%), FTN team blitz rates, and ESPN's 2.36-second time to throw.</li>"
         "<li><b>Comparisons with other people's data.</b> The notebook also prints FTN's published 2023 and 2024 team blitz rates next to ours (all eight teams within 0.4 points in 2024; within 1.4 in 2023) and checks the Next Gen Stats time-to-throw input against ESPN.</li>"
         "<li><b>Research notes and data sheet.</b> verify_independent.py (in the folder) recomputes 217 values in the research notes from the raw files: 217 of 217 matched on November 28, 2026. It needs the analysis tables, so run build_dataset.py and analyze_blitz.py first.</li>"
         "<li><b>Judgment calls (not checkable by code).</b> Decide whether you agree with: a blitz = 5+ rushers (PFF counts by who rushes instead); leading with FTN's 2022-2026 counts and using Next Gen Stats' 2016-2021 counts only as support; sacks counted as pressures where the pressure field is blank; the quarterback archetype cut-offs (top 30% mobility, median time to throw, 150 dropbacks); and the situation controls in the regressions.</li></ol>"
         "<p>One limit to keep in mind: the analysis and the checking code were both written by Claude. The check catches coding and data-handling errors, not a misunderstanding shared by both, which is what steps 2 and 5 are for. "
         "For a fully independent check, ask someone else to rebuild two headline numbers (the 25.6% blitz rate and the +0.021 edge for 2022-2026) from the raw files with their own code, using the file list and filters in the notebook.</p>")

H.append("<h2>Summary</h2><ul>"
         "<li><b>Data numbers:</b> a second script, written separately from the analysis (verify_independent.py), re-read the raw nflverse files and recomputed 217 values quoted in the docs, across all 11 seasons. All 217 matched. Prose claims that were not table values were measured directly; in the earlier 5-season version five of them were wrong or overstated, and they were corrected (list below).</li>"
         "<li><b>Published statistics:</b> 24 articles and data pages re-opened. 19 matched as written. Five needed corrections: one wrong season, two descriptions that went beyond what the source says, one missing season label, and one inference of ours that read as the source's claim.</li>"
         "<li><b>Academic citations:</b> 14 checked. Eight had incomplete or wrong bibliographic details (author names, titles, journal or pages), now fixed. The findings attributed to each paper matched. One source (Burke 2008) could not be opened because the archive site did not respond; its details come from a Cornell course blog that cites it.</li>"
         "<li><b>Replication:</b> an independent analysis in your Drive (groundwork_report.md, folder \"NFL Blitz Game Theory Research\") reproduced the main league-wide numbers to within about 0.01 EPA per play. It differs on two-back personnel; the collaboration notes doc explains why (fullbacks).</li>"
         f"<li><b>Paper draft:</b> every number printed in the paper, including Section 4 on quarterbacks, Sections 1.5, 3.7 and 3.8 on one blitz definition across all eleven seasons, Section 1.6 on blitzes on run plays, Section 5 on the offense's side of the game, Section 4.7 on propensity weighting, Section 6 on further equilibrium tests, Section 7's decision matrix, Section 8 on what a team can use, the conclusion's table and Appendix A on the data, is recomputed by factcheck_paper.py from the raw files: {FC_ALL} ({P_NUM:,} numbers and {P_LAB} labels) matched exactly at printed precision, including regression standard errors and p-values.</li>"
         "<li><b>Files:</b> earlier versions were moved to Drive trash after being superseded, or renamed \"ok to delete\" where Drive did not allow it. Use the files in the folder.</li></ul>")

H.append("<h2>What changed in the December 25 version (what a team can use, and a conclusion)</h2><ul>"
         "<li><b>New sections.</b> Section 8: what a higher blitz rate is worth (8.1), whether blitz splits repeat (8.2), simulated pressure against the five-man blitz on six outcomes (8.3), how drives end after a blitz (8.4) and which opponents to blitz (8.5). Section 9: the conclusion. The abstract now leads with them.</li>"
         "<li><b>First down on the call sheet is now a mix.</b> Its edge in expected points is just above the 0.02 line, but drives with a first-down blitz ended in touchdowns 1.4 points more often (p = 0.017). The rule in Section 7 is general: a blitz lean becomes a mix wherever that drive check goes the other way at the 5% level.</li>"
         "<li><b>A doubt about the headline.</b> Over all situations, drives with a blitz ended in touchdowns 0.9 points more often (p = 0.017), which the +0.021 edge in expected points would not lead you to expect. Section 8.4 and the abstract report it.</li>"
         "<li><b>Who rushes is left open.</b> The abstract and the conclusion no longer say that who rushes may matter more than how many. Simulated pressure raised pressure as much as a five-man blitz, but its gain in expected points is not significant without the five teams that use it most and was near zero in 2023.</li>"
         "<li><b>How the new numbers are checked.</b> factcheck_paper.py refits every model from the raw files with its own code. It takes the fixed effects out by least squares rather than with the analysis package, rebuilds each unit's gain from blitzing and its correlations, and finds the limits on real differences by bisection.</li></ul>")
H.append("<h2>Personnel grouping corrected (December 25, 2026)</h2><ul>"
         "<li><b>The problem.</b> Section 3 inferred wide receivers as five minus backs and tight ends. A play with a sixth offensive lineman was therefore put in too light a class. Receivers are now counted from the players listed on the field.</li>"
         "<li><b>What moved.</b> Heavy personnel (0-1 WR) grows from 7,448 to 8,681 dropbacks, and its simple edge goes from -0.030 to -0.021. Spread personnel under center goes from +0.061 to +0.046, and its interval now includes zero (-0.004 to +0.096). "
         "Balanced personnel under center goes from +0.050 to +0.065. In the pooled look model, heavy personnel's change goes from -0.072 (p = 0.053) to -0.057 (p = 0.118).</li>"
         "<li><b>What did not.</b> The headline, the abstract and the decision matrix do not use personnel classes. No subgroup test in Section 6.5 changes its conclusion.</li></ul>")
H.append("<h2>What changed in the December 23 version (leading with 2022-2026)</h2><ul>"
         "<li><b>The problem.</b> Section 1.5 translates Next Gen Stats' 2016-2021 rusher counts onto FTN's definition. That works only if the count relates to outcomes through the blitz call alone. On the 2022 plays both providers charted, it does not: the translated count gives a sack effect of +6.4 points against +1.6 for FTN's own call, and the gaps for sacks, success rate and 20+ yard plays exclude zero. The check is now a table in Section 1.5.</li>"
         "<li><b>What now uses 2022-2026 only.</b> The abstract's headline (+0.021, 95% CI 0.001 to 0.041, in place of +0.031), the situation table (3.7), third down (6.1), win probability (6.4), many comparisons (6.5) and the decision matrix (7). Sections 3.5, 4.6 and 4.7 show 2022-2025 or 2022-2026 beside the pooled results.</li>"
         "<li><b>Claims withdrawn.</b> Significant edges on first down and on third and 10 or more (now +0.017, p = 0.223, and +0.066, p = 0.124); a significant late-game edge for trailing defenses (p = 0.072); the three firm decision-matrix cells (now none).</li>"
         "<li><b>What did not change.</b> The sign of the overall edge, simulated pressure (0.055 fewer points than a standard four-man rush, 2022-2025), the pass-design results (2022-2026) and the predictability results.</li>"
         "<li><b>How the new numbers are checked.</b> factcheck_paper.py refits every new model from the raw files with its own fixed-effects code. The interval for the gap between providers is rebuilt from each game's contribution to the difference between the two slopes, with the fixed effects removed by direct projection rather than by the analysis package.</li></ul>")
H.append("<h2>What changed in the December 19 version (further equilibrium tests, propensity weighting, the decision matrix and the data appendix)</h2><ul>"
         "<li><b>New sections.</b> 4.7 propensity weighting; 6.1 third down with conversion, sacks and big plays beside EPA; 6.2 serial correlation and predictability of blitz calls; 6.3 out of sample (cells picked on 2016-2023, checked on 2024-2026); 6.4 win probability late in close games; 6.5 Benjamini-Hochberg and Holm corrections over the paper's 29 subgroup tests; Appendix A on the data. Old 4.7 Limits is now 4.8.</li>"
         "<li><b>How the new numbers are checked.</b> The logistic models (4.7, 6.2) are refit in factcheck_paper.py with its own Newton-Raphson routine and its own rebuild of every input (personnel group, formation, the defense's blitz rate in its other games, its previous call); predicted probabilities agree with the analysis to within 0.0000002. "
         "Areas under the ROC curve are recomputed with the Mann-Whitney formula; the weighted regression's clustered standard error is computed by hand. Benjamini-Hochberg q-values and Holm-adjusted p-values are recomputed from the fact-check's own p-values.</li>"
         "<li><b>One check that is not independent.</b> The shuffled placebo in 6.2 uses random shuffles. The fact-check repeats the same 20 shuffles (same seed, same order of defense-games and plays) with its own code, so it confirms the arithmetic, not that another set of shuffles gives the same average; the 20-shuffle average has a standard error of about 0.001, and a run with a different seed (7) moved it by 0.001 (2016-2021) and 0.002 (2022-2026), which would shift the reported z-scores (4.88 and 6.49) by under 0.6.</li>"
         "<li><b>Decision matrix (Section 7).</b> The fact-check refits the 35-cell model and the situation model with its own fixed-effects code, recomputes the DerSimonian-Laird spread, the shrunk edges and the Benjamini-Hochberg q-values, and refits all 15 filtered matrices (formation by score) for the pooled spread of filtered departures. Where the fixed effects make a thin filtered cell collinear, both the analysis and the check drop it.</li>"
         "<li><b>Fixes found while checking.</b> The first version of the analysis fit its logistic models with a solver that stopped before full convergence, and under pandas 3 a missing personnel or formation value was silently pooled with the baseline category. Both were fixed before any number was printed: the analysis now fits by iteratively reweighted least squares to a tight tolerance and treats a missing look as its own category, with every empty-backfield alignment pooled as one formation group.</li></ul>")

H.append("<h2>What changed in this version (one blitz definition, sources, run plays and the offense's side, November 30 to December 2, 2026)</h2>")
dv = [
    ("New: blitzes on run plays (Section 1.6)", "Run-play blitzes were discussed only in the research notes and the limitations document.",
     "The paper defines a run-play blitz as the same pre-snap call as on a pass (5+ sent) and sets out two rules. Rule 1 (Big Data Bowl 2020 handoff snapshot, 2017-2019): any off-ball defender 1+ yard into the backfield at the handoff; flags 19.7% of 31,007 runs. Checks: run-flag and pass-blitz rates correlate 0.35 across 96 defense-seasons, and move together game to game within a defense's season (0.17, p <0.001); the flag fires on 26.1% of runs that gained no yards vs 18.3% of runs that gained 4+, so estimates using it are upper bounds. Rule 2 (pre-reaction model) is written but needs full tracking; the Big Data Bowl 2024 and 2025 releases have been withdrawn.",
     "Paper Section 1.6; notebook runblitz.* keys (needs Big Data Bowl 2020 train.csv)"),
    ("New: the offense's side of the game (Section 5)", "Results held the offense's call fixed.",
     "Run or pass x blitz or no blitz by situation (2017-2019); pass designs (standard dropback, play action, screen, RPO pass, 2022-2026); whether offenses and defenses respond to each other's earlier-game tendencies (2022-2026); man vs zone behind the call (2023-2025). Code: offense_response.py.",
     "Paper Section 5; Off tabs in the sheet; notebook off.* keys"),
    ("Man vs zone uses 2023-2025 only", "n/a (new analysis).",
     "Next Gen Stats coverage labels (2018-2022) are missing on every sack and scramble, which would hide much of what a blitz achieves; FTN's 2023-2025 labels cover nearly every dropback.", "Paper Section 5.5"),
    ("Abstract: one sentence on the offense's response and one on run plays", "n/a",
     "Offenses called more screens (+0.4 points) and less play action (-0.9 points) per 10 points of the opponent's earlier blitz rate; run-play estimates are upper bounds.", "Notebook off.ant keys"),
    ("New: one definition across all eleven seasons", "2016-2021 used Next Gen Stats counts and 2022-2026 FTN counts, which disagree on 13% of 2022 plays.",
     "Next Gen Stats counts translated into the share FTN called a blitz on the 21,107 plays of 2022 both charted (stable by down and by half-season). On one definition: edge +0.031 (95% CI +0.014 to +0.048) over 2016-2026; blitz rates about 21% through 2022, then 25-27% in 2023-2025 and 31% in 2026. Paper Sections 1.5 and 3.7.",
     "harmonize_definitions.py; notebook def.* keys"),
    ("New: who-rushes check", "Only the count definition was tested.", "2022-2025, counting four-man rushes with a linebacker or DB as blitzes: edge +0.027 vs +0.017 on the count definition. Conclusion unchanged. Paper Section 3.8.", "Notebook def.who keys"),
    ("Abstract: where the edge is concentrated (correction)", "\"First down and third down with five or more yards to go.\"",
     "\"First down and third down with ten or more yards to go.\" On one definition, third and 5-9 is not significant (p 0.229 same offense, same game), while first down and third and 10+ are.", "Notebook def.sit keys"),
    ("Theory sources upgraded (December 2)", "Sections 1.2, 2.1 and 2.2 cited Wikipedia (Blitz; Zone blitz), two USA Football coaching blogs and Football Nation, none of which had been opened.",
     "Those five citations removed. The sections now cite PFF (Diante Lee, 2022), Grantland (Chris B. Brown, 2011) and Bleacher Report (Matt Bowen, 2014), all opened and matching, and add PFF's figure that offenses used five-man pass protection more than 70% of the time in every season from 2018 through 2021. The Sports Info Solutions citation for simulated pressure stays.", "Paper Sections 1.2, 2.1, 2.2; Published statistics table below"),
    ("Cover 0 citation (correction, December 1)", "Wikipedia link labeled Cover 0 whose address was the Cover 6 page; the sentence said Cover 0 trades deep help for an extra rusher.",
     "The Scouting Academy glossary (Dan Hatman), opened and matching: man coverage with zero deep defenders, normally behind six or more rushers. The paper's sentence now says that.", "Paper Section 1.2; Published statistics table below"),
    ("Theory and abstract judgment calls (December 14)", "Section 2.1 listed the creeper, a four-man rush, as something a blitz buys; 2.2 cited chip blocks as a blitz counter and said defenses mostly play Cover 1 behind blitzes (47%); 2.4 predicted little or no edge against spread shotgun while its mechanism argued for blitzing, gave no situation row, and the heavy-personnel mechanism named one side only. The abstract ended: defenses play close to, but not at, equilibrium, and disguise matters as much as numbers.",
     "Creeper moved under simulated pressure and set apart from a delayed blitz; chip blocks dropped; Cover 1 called the most common coverage behind blitzes; spread shotgun and heavy rows name the forces on both sides (spread shotgun now ambiguous; 3.5 notes the data favor blitzing); third-and-long row added. Abstract: defenses blitz slightly less than an EPA equilibrium predicts, with the variance caveat; who rushed mattered at least as much as how many, backed by a new controlled rush-type model in 3.4 (simulated pressure -0.055 vs a standard four, p 0.013; five-man -0.018; simulated vs five-man -0.037, p 0.128). FTN records who rushed, not the pre-snap disguise. The nflverse files were re-pulled the same day; one 2022-2026 dropback now charted as a screen rather than a standard dropback moves four pass-design figures in the last digit (screens 8,505 to 8,506 dropbacks; screen CI low -0.115 to -0.114; screen EPA vs blitz +0.001 to 0.000; adjusted screen edge -0.046 to -0.045, p 0.129 to 0.133).",
     "Paper Sections 2.1-2.4, 3.4, 3.5, abstract; notebook rush_model keys"),
    ("Abstract: earlier vs later seasons (replaced)", "Era edges on mixed definitions (+0.011 FTN seasons vs +0.034 Next Gen Stats seasons).",
     "On one definition: +0.021 (2022-2026) vs +0.051 (2016-2021); the change is not statistically significant (p 0.147). Season-by-season, edges are not lower when blitzing is higher (correlation -0.11).", "Notebook def.era and def.change keys"),
]
H.append(table(["Item", "Before", "Now", "Where to check"], [[E(x[0]), E(x[1]), E(x[2]), E(x[3])] for x in dv]))

H.append("<h2>What changed in this version (quarterback controls, November 28, 2026)</h2>")
qv = [
    ("New: quarterback archetypes and controls", "Not in the paper.", "Section 4 of the paper, a quarterback section in the research notes and nine QB tabs in the data sheet. Archetypes from play-by-play mobility and Next Gen Stats time to throw; selection model; blitz edge with QB-season and same-offense-same-game fixed effects.", "qb_archetypes.py; notebook"),
    ("Date range wording (correction)", "\"Through Week 12 of 2026.\"", "\"Through November 26, 2026\": the data has 2026 Weeks 1-11 and four Week 12 games (Nov 25-26). Denver at Pittsburgh (Nov 27) was not yet charted by FTN, and the rest of Week 12 had not been played. No numbers change.", "Notebook: 2026 game filter"),
    ("Time to throw \"excluding sacks\" (tightened)", "Computed on all dropbacks; correct for 2016-2022, where time to throw is blank on sacks.", "Now excludes sacks explicitly. In 2023-2025, 2-3% of sacks carry a time to throw. The printed values do not change (2.59 s vs blitz, 2.76 s otherwise).", "Notebook: s10.ttt keys"),
    ("2026 quarterback labels (made stable)", "Would have used Next Gen Stats season totals, which change every week.", "2026 labels use Weeks 1-11 only, so they will not move as games are added. Results were identical to three decimals.", "qb_archetypes.py"),
    ("Joint-model sentence (wording)", "\"Heavy personnel subtracts 0.072.\"", "\"Heavy personnel changes it by -0.072\", so the printed number is the model term itself and can be checked directly.", "Notebook: joint_model keys"),
]
H.append(table(["Item", "Before", "Now", "Where to check"], [[E(x[0]), E(x[1]), E(x[2]), E(x[3])] for x in qv]))

H.append("<h2>What changed in the 11-season version (2016-2026)</h2>")
vh = [
    ("Sample", "96,610 dropbacks, 2022 through Week 12 of 2026 (FTN charting only).", "220,088 dropbacks, 2016 through Week 12 of 2026. Rusher counts for 2016-2021 come from NFL Next Gen Stats in the nflverse participation file; public play-level rusher counts do not exist before 2016.", a("nflreadr: participation sources", "https://nflreadr.nflverse.com/reference/load_participation.html")),
    ("Charting eras", "One source.", "Next Gen Stats (2016-2021) and FTN (2022-2026) disagree: on 2022 plays both charted, they agree on blitz vs no blitz 86.9% of the time, and NGS calls 26.9% blitzes vs FTN's 20.2%. Results are now reported by era where they differ.", "Sheet tabs: Bridge 2022 NGS vs FTN; League by situation by era"),
    ("Headline result", "No down-and-distance bucket had a blitz edge whose 95% interval excluded zero.", "With 11 seasons, 1st & 10 (+0.027) and 3rd & 10-14 (+0.075) exclude zero, and controlled regressions show blitzes lowering EPA on 1st down (p = 0.002), 3rd & 5-9 (p = 0.048) and 3rd & 10+ (p = 0.013). The FTN era alone still shows a near-zero edge (+0.011).", "Sheet tabs: League by down &amp; distance; Regression-adjusted"),
    ("Cross-team test, 3rd & 10+", "Correlation +0.46 between team blitz rate and blitz edge.", "+0.18 with 231 team-seasons. The earlier figure was mostly small-sample noise.", "Sheet tab: Equilibrium check"),
    ("Empty formations", "Blitz edge -0.041 (blitzing looked worse).", "-0.004 over 11 seasons; +0.022 in 2016-2021 and -0.071 in 2022-2025. Not a stable result.", "Sheet tabs: Formation; Paper - formation by era"),
    ("Pressure on sacks (fix)", "2022 pressure rates excluded sacks, because the Next Gen Stats participation file leaves pressure blank on sacks. This understated 2022 pressure rates.", "Sacks with no pressure label are counted as pressures. FTN marks all 4,178 sacks in 2023-2025 as pressures, so this matches the later charting.", "verify_independent.py; build_dataset.py"),
    ("Coverage on sacks (fix)", "Coverage tables included 2022, where coverage is blank on sacks, which biases EPA by coverage upward.", "Coverage tables now use 2023-2025 only, where coverage is labeled on sacks too.", "Sheet tab: Coverage behind rush"),
]
H.append(table(["Item", "Before", "Now", "Where to check"], [[E(x[0]), E(x[1]), E(x[2]), x[3]] for x in vh]))

H.append("<h2>Corrections made after fact-checking (5-season version)</h2>")
corr = [
    ("Steelers blitz rates (19.8% preseason, 37.1% regular season) were labeled 2026.", "They are 2025. The PFF article (Aug 13, 2026) states it uses 2025 preseason and regular-season data.", a("PFF", "https://www.pff.com/news/nfl-preseason-2026-do-nfl-defenses-really-show-their-hand")),
    ("Defector article described as linking blitz rates to more under-center snaps.", "The article does not mention under-center snaps; its argument is about tighter formations and more tight ends. Description rewritten with its actual numbers.", a("Defector", "https://defector.com/blitzing-is-more-common-because-formations-are-becoming-tighter")),
    ("SumerSports described as showing coverage rates and situational filters.", "The free page shows EPA, success rate and 3-man/4-man rush rates; situational and coverage splits are paywalled.", a("SumerSports", "https://sumersports.com/teams/defensive/?mm-view=app")),
    ("PFF pressure-rate article had no season.", "Added: 2024 season (published June 5, 2025); Packers' blitz pressure rate 48.3%.", a("PFF", "https://www.pff.com/news/nfl-qb-pressure-teams-with-highest-pressure-rates-from-four-man-rushes-blitzes-stunts")),
    ("PFF's higher blitz rate attributed to its definition, written as PFF's claim.", "Relabeled as our inference; PFF does not say this.", a("PFF", "https://www.pff.com/team-blitzing/")),
    ("Validation: \"within about 0.5 points of FTN for every team checked.\"", "True for 2024 (all 8 teams within 0.4). For 2023 the gap reaches 1.4 points (Giants 47.4% vs 48.8%). Both years now stated; every comparison is on the Validation tab.", a("FTN", "https://ftnfantasy.com/?p=157159")),
    ("Team edges: \"standard errors near 0.06 to 0.10 EPA\" on \"100 to 250 blitzes.\"", "Measured: 0.09 to 0.15 in 2025 (107 to 250 blitzes) and 0.12 to 0.21 in 2026 (66 to 243 blitzes).", "verify_independent.py"),
    ("\"Defenses blitz least on 3rd & 15+, which is where the edge is largest.\"", "4th down has a larger edge (+0.134). Now reads: largest edge of any third-down bucket.", "Sheet tab: League by down &amp; distance"),
    ("Simulated pressure described as rising in usage.", "FTN data shows a flat share: 6.1%, 4.0%, 5.1%, 5.1% of dropbacks in 2022-2025. Claim removed and the shares added.", "verify_independent.py; Sheet tab: Rush type by situation"),
    ("\"Six-man pressure did better than a standard rush on 3rd and 4th down.\"", "Not on 3rd & 10+ (-0.051 vs -0.096). Now: better on 3rd & 1-9 and 4th down, worse on 2nd down and 3rd & 10+.", "Sheet tab: Rush type by situation"),
    ("1st-down blitz result explained as \"because the extra sacks offset the extra completions.\"", "Causal wording not tested. Now states only that it fits the higher sack rate (6.7% vs 4.6% on 1st & 10).", "Sheet tab: League by down &amp; distance"),
    ("Heavier personnel blitzed more \"because those groupings are more often under center and in short yardage.\"", "Short-yardage part not measured. Replaced with measured under-center shares: 7.7% (11), 32% (12), 52% (13), 53% (22).", "verify_independent.py"),
    ("3rd-down curve: \"lowest on 3rd & 3-4 (about 22%).\"", "3rd & 13-15 are lower (18%, 16%, 13.5%). Now: dips to 22% on 3rd & 3-4.", "Sheet tab: 3rd down by yards to go"),
    ("Team-shrinkage claim: \"most situations shrink all the way back.\"", "Measured and made specific: 23 of 35 season-by-situation cells.", "Sheet tab: Team x situation (EB), column Shrink weight"),
    ("Participation data credited to FTN only.", "nflreadr documentation: before 2023 the data is NFL Next Gen Stats (credit \"NFL NextGenStats via nflverse\"); 2023 onward is FTN (credit \"FTN Data via nflverse\").", a("nflreadr", "https://nflreadr.nflverse.com/reference/load_participation.html")),
    ("Citation details (eight papers).", "Fixed author names and titles for Bundrick, Jordan et al., Michels et al. (arXiv 2602.10784) and Seth; added journal versions, titles or pages for Biro and Walker, McGarrity and Linnen, Levitt et al., and Stilling and Critchfield.", "See Academic citations below"),
]
H.append(table(["What the first version said", "What the source or data shows", "Where to check"], [[E(c[0]), E(c[1]) if "<a" not in c[1] else c[1], c[2]] for c in corr]))

H.append("<h2>Published statistics and articles</h2>")
H.append("<p>Status: <b>Opened</b> = page fetched and the numbers read on it; <b>Indexed</b> = numbers read from the page text returned by web search, page not opened separately.</p>")
arts = [
    ("Opta Analyst, Matt Becker, Nov 11, 2026", "https://theanalyst.com/articles/nfl-blitz-rate-minnesota-vikings-brian-flores",
     "2026 league blitz rate 33.8% (highest since 2010, 34.8%); 5+ rushers 29.1%; blitz rate 42.7% under center vs 31.5% shotgun; Vikings 75.3%, 87.5% vs under center, 67.9% with 5+ rushers; explosive rate vs blitzes 9.0%, lowest since 2005.", "Opened. All figures match."),
    ("FTN, 2024 Blitz Rates: The Blitz is Back! (no author or date on page)", "https://ftnfantasy.com/?p=157159",
     "Team blitz rates 2023/2024 for DET, MIN, NYG, KC, JAX, GB, NYJ, ARI; blitz counted as 5+ rushers.", "Opened. All eight teams' figures match the Validation tab."),
    ("PFF, Nic Bodiford, June 8, 2026", "https://www.pff.com/news/fantasy-football-emerging-blitz-trends-and-scheme-rates",
     "Blitz rate by package 2025: base 30.24%, nickel 29.63%, dime 22.56% (also 2023-2024); Vikings 63.40% in nickel.", "Opened. Figures match. The Vikings figure has no season stated in the article."),
    ("PFF, 5 most effective blitzers from the 2025 season", "https://www.pff.com/news/nfl-5-most-effective-blitzers-from-the-2025-nfl-season",
     "League pass blitz rate steady near 33% for several years.", "Indexed. Matches."),
    ("PFF, Dalton Wasserman, June 5, 2025", "https://www.pff.com/news/nfl-qb-pressure-teams-with-highest-pressure-rates-from-four-man-rushes-blitzes-stunts",
     "2024: Broncos 39.3% pressure with 4 or fewer rushers; Packers led NFL in blitz pressure rate (48.3%).", "Opened. Season added (correction)."),
    ("PFF, Dissecting the most effective blitzing defenses from 2020", "https://pff.com/news/nfl-most-effective-blitzing-defenses-2020",
     "2020 third-down blitz rates and EPA by team (e.g., Dolphins 47%, 49ers 51%).", "Indexed. Matches."),
    ("PFF, team blitzing signature stats", "https://www.pff.com/team-blitzing/",
     "An inside linebacker rushing instead of an outside linebacker counts as a blitz even in a four-man rush.", "Opened December 19, 2026. Matches."),
    ("PFF, Daire Carragher, Aug 13, 2026", "https://www.pff.com/news/nfl-preseason-2026-do-nfl-defenses-really-show-their-hand",
     "Steelers 19.8% preseason blitz rate (28th), 37.1% regular season (3rd), 2025 data.", "Opened. Season corrected to 2025."),
    ("Sharp Football Analysis, Dan Pizzuta, Oct 22, 2021", "https://www.sharpfootballanalysis.com/?p=44407",
     "2021 blitz rate 24.6% (TruMedia), lowest since at least 2013; Mahomes least blitzed at 12.8%.", "Opened. Matches; title, author and rate added."),
    ("Sharp Football Analysis, Divisional Round blitz preview", "https://www.sharpfootballanalysis.com/analysis/divisional-round-blitz-mahomes-allen-stafford-brady-rodgers/",
     "QB-level EPA vs blitz and vs four-man rushes (2021 playoffs).", "Indexed. Matches."),
    ("Sharp Football Analysis, NFL defensive tendencies", "https://www.sharpfootballanalysis.com/stats-nfl/nfl-defensive-tendencies/?mm-view=app",
     "Team blitz rate, light box, heavy box and sub-package rates.", "Indexed. Column names match."),
    ("Yardbarker, NFL Defenses Are Bringing Blitzing Back (2024)", "https://www.yardbarker.com/nfl/articles/nfl_defenses_are_bringing_blitzing_back/s1_17304_41038171",
     "First time in a decade offenses averaged negative EPA per dropback vs blitzes (TruMedia); disguise and post-snap rotation.", "Indexed. Matches."),
    ("Sports Info Solutions, Brad Beatson, Oct 31, 2024", "https://www.sportsinfosolutions.com/2024/10/31/brian-flores-the-bogeyman",
     "Definition of simulated pressure; Vikings pressure similar with or without blitzing.", "Definition opened December 19, 2026: matches ('a 4-man rush with a player dropping into coverage from an alignment that typically rushes'). Author added. The Vikings figure was not re-read."),
    ("MatchQuarters, Cody Alexander", "https://www.matchquarters.com/p/early-down-run-pressures-simulated-blitz-thresholds-saints-buccaneers-patriots",
     "Run-blitz rates above 25% hurt efficiency; best run-blitzing defenses at 18-24%.", "Indexed. Matches."),
    ("NFL.com Next Gen Stats, pressure in the 2023 season", "https://www.nfl.com/_amp/next-gen-stats-how-defensive-pressure-defined-the-2023-nfl-season",
     "49ers rushed four on 89.6% of postseason pass rushes; blitzed 10.4% of dropbacks.", "Indexed. Matches."),
    ("NFL.com Next Gen Stats, James Reber, chip blocks", "https://www.nfl.com/_amp/the-secret-weapon-nfl-offenses-are-using-to-buy-qbs-an-extra-half-second",
     "Chip blocks on 21.3% (2023), 23.9% (2024), 26.8% (2025) of pass plays.", "Opened December 14. Matches. No longer cited in the paper: the article ties chips to edge rushers, not to blitzes."),
    ("Chicago Sun-Times, Oct 21, 2026", "https://chicago.suntimes.com/bears/2026/10/21/bears-patriots-dennis-allen-blitzing-dominated-third-down-thursday-night-football-nfl",
     "Bears allow 25.8% third-down conversions, second to Vikings; 9 of 17 sacks on third down.", "Indexed. Matches."),
    ("Sports Illustrated, Michael Hanich, Nov 7, 2025", "https://www.si.com/nfl/seahawks/onsi/seahawks-news/nfl-nextgenstat-shows-how-dominant-seahawks-pass-rush-is-01k9f9tv1f07",
     "Seahawks 19.2% blitz rate (2nd lowest), 40.1% pressure rate (2nd highest), 2025 to that date, per NGS.", "Opened. Matches; date added."),
    ("Vikings.com Lunchbreak (2026)", "https://www.vikings.com/news/lunchbreak-blitz-rate-pounds-of-pressure-leading-nfl",
     "Vikings 71% blitz rate early in 2026; Buccaneers second at 46%.", "Indexed. Matches."),
    ("Defector, Arif Hasan, Oct 1, 2026", "https://defector.com/blitzing-is-more-common-because-formations-are-becoming-tighter",
     "Tighter formations; width 28.1 yd (2016) to 21.7 (2026); Vikings 76.9% (PFF), Commanders 52.1%.", "Opened. Description corrected."),
    ("Bruin Sports Analytics, QBs vs the blitz 2016-2024", "https://www.bruinsportsanalytics.com/post/which-quarterbacks-have-been-historically-great-against-the-blitz",
     "Blitz defined as more than 4 rushers; QBs with 150+ blitzed dropbacks.", "Indexed. Matches."),
    ("PFF, Diante Lee, Feb 25, 2022", "https://www.pff.com/news/nfl-how-nfl-defenses-attacked-five-man-protections-2021",
     "Offenses used five-man protection more than 70% of the time in every season since 2018 (article published before the 2022 season). In a half slide the center slides toward the likeliest fifth rusher; against six on the line the half slide leaves an unblockable defender and the QB must throw hot, typically underneath; a creeper adds a rusher while dropping an on-ball defender, wasting sliding linemen. Cited in the paper draft (Sections 2.1, 2.2).", "Opened. Matches."),
    ("Grantland, Chris B. Brown, Sep 20, 2011", "https://grantland.com/features/beating-blitz/",
     "Brady changed the play and protection against an all-out Jets blitz, keeping three bunch receivers in to block so the line could slide toward the overload; Manning checked to a receiver screen against a Dolphins pressure look. Cited in the paper draft (Section 2.2).", "Opened. Matches."),
    ("Bleacher Report, Matt Bowen, June 2014", "https://bleacherreport.com/articles/2102559-nfl-101-breaking-down-the-basics-of-the-zone-blitz",
     "The base zone blitz (fire zone) applies five-man pressure with a three-deep, three-under zone shell; pre-snap disguise aims to confuse protection schemes (slide protection, scan). Cited in the paper draft (Sections 1.2, 2.1, 2.2).", "Opened. Matches."),
    ("The Scouting Academy, ITP Glossary: Cover 0 (Dan Hatman, Sep 23, 2015)", "https://scoutingacademy.com/itp-glossary-cover-0/",
     "Cover 0 is man coverage with zero deep defenders, normally behind a rush of six or more. Cited in the paper draft (replaces a Wikipedia link whose address pointed to the Cover 6 page).", "Opened. Matches."),
    ("ESPN, Four ways Dolphins QB Tua Tagovailoa can improve in 2024", "https://global.espn.com/nfl/story/_/id/39493805/four-ways-dolphins-qb-tua-tagovailoa-improve-2024",
     "Tagovailoa's 2.36-second time to throw was the fastest in the NFL in 2023. Used to check the time-to-throw input; our Next Gen Stats data has 2.36.", "Opened December 19, 2026. Matches; the article does not name its data source, so the earlier note '(Next Gen Stats)' was removed. Note: PFF's 2023 QB Annual gives Tagovailoa 2.52 seconds (fourth-lowest) because PFF measures time to throw its own way; the paper uses Next Gen Stats throughout. https://www.pff.com/news/nfl-biggest-takeaways-2023-pff-qb-annual"),
    ("nflreadr, Next Gen Stats data dictionary", "https://nflreadr.nflverse.com/articles/dictionary_nextgen_stats.html",
     "avg_time_to_throw = average time from snap to throw on pass attempts, sacks excluded.", "Opened. Matches the definition in paper Section 4.2."),
    ("SumerSports team defense", "https://sumersports.com/teams/defensive/?mm-view=app",
     "Free columns: EPA/play, success, EPA/pass, EPA/rush, 3-man and 4-man rush %.", "Opened. Description corrected."),
]
H.append(table(["Source", "Claim in the doc", "Status"], [[a(s, u), E(c), E(st)] for s, u, c, st in arts]))

H.append("<h2>Academic citations</h2>")
lit = [
    ("Kovash and Levitt (2009), NBER WP 15347", "https://www.nber.org/papers/w15347", "125,000 NFL play calls (2001-2005); teams pass less than minimax implies; negative serial correlation.", "Opened December 19, 2026 (NBER abstract). Matches."),
    ("McGarrity and Linnen (2010), Southern Economic Journal 76(3), 791-810", "https://ideas.repec.org/a/wly/soecon/v76y2010i3p791-810.html", "2006 QB injuries, 11 teams; pass rate unchanged with backup QB.", "Opened (IDEAS abstract). Details added."),
    ("Emara, Owens, Smith and Wilmer (2017), J. Behavioral and Experimental Economics 69, 125-132", "https://mpra.ub.uni-muenchen.de/67862/", "3,455 games 2000-2012; negative serial correlation; exploitable.", "Indexed from MPRA and RePEc."),
    ("Chiappori, Levitt and Groseclose (2002), AER 92(4), 1138-1151", "https://www.aeaweb.org/articles?id=10.1257/00028280260344678", "Penalty kicks; mixed-strategy test with heterogeneous players.", "Opened December 19, 2026: AEA page confirms authors and details; the full text (scispace.com copy) concludes the authors 'cannot reject that players optimally choose strategies, conditional on the opponent's behavior.' Matches."),
    ("Walker and Wooders (2001), AER 91(5), 1521-1538", "https://ideas.repec.org/a/aea/aecrev/v92y2002i4p1138-1151.html", "Minimax play at Wimbledon.", "Indexed from the reference list on IDEAS (link shows the list)."),
    ("Levitt, List and Reiley (2010), Econometrica 78(4), 1413-1434", "https://www.nber.org/papers/w15609.pdf", "Professionals did not play minimax in lab games.", "Opened (NBER working-paper version)."),
    ("Burke (2008), Game Theory and Run/Pass Balance, Advanced NFL Stats", "http://archive.advancedfootballanalytics.com/2008/06/game-theory-and-runpass-balance.html", "Indifference condition applied to run/pass.", "Could not open (archive site did not respond). Title, author, date and URL taken from a Cornell course blog that cites it: https://blogs.cornell.edu/info2040/2019/09/25/game-theory-in-american-football-play-calling"),
    ("Bundrick, J. (2024), Mixed Strategy and The Money Down, ATU JBAO 18(1)", "https://atu.edu/business/jbao/spring2024/01%20Bundrick.pdf", "476 third downs, Central Arkansas, 2018-2020; near equilibrium except short yardage.", "Opened. Author first name and title corrected. The PDF does not spell out the journal's full name."),
    ("Jordan, Melouk and Perry (2009), JQAS 5(2)", "https://ideas.repec.org/a/bpj/jqsprt/v5y2009i2n2.html", "Game-theoretic play calling updated during games.", "Indexed from IDEAS and De Gruyter. Authors corrected."),
    ("Biro and Walker (2022), JQAS 18(2), 97-112; arXiv 2103.06939", "https://arxiv.org/abs/2103.06939", "Reinforcement-learning play calling.", "Indexed. Journal version added."),
    ("Stilling and Critchfield (2010), JEAB 93(3)", "https://pmc.ncbi.nlm.nih.gov/articles/PMC2861879", "Matching law and play selection.", "Indexed from PubMed Central."),
    ("Michels, Bajons and Fischer (2026), arXiv 2602.10784", "https://www.arxiv.org/pdf/2602.10784", "HMM of pre-snap motion for man/zone prediction, Big Data Bowl 2025 data.", "Opened. Title and authors corrected (first version had a made-up descriptive title)."),
    ("Seth, T. (2023), Optimal Strategy for Defensive Pressure in American Football", "https://wsb.wharton.upenn.edu/wp-content/uploads/2023/12/Seth_2023_A.pdf", "Hurries and hits move EPA little; sacks drive pressure value.", "Opened. Title and author corrected."),
    ("NFL Big Data Bowl 2025 (Kaggle)", "https://kaggle.com/competitions/nfl-big-data-bowl-2025/overview", "Pre-snap theme; blitz prediction listed as an example topic.", "Indexed. Matches."),
]
H.append(table(["Citation", "What the doc says", "Status"], [[a(s, u), E(c), E(st)] for s, u, c, st in lit]))

H.append("<h2>Data numbers: where to check each one</h2>")
H.append(f"<p>All tables are in the {a('nfl blitz data tables', SHEET_URL)} sheet. Each doc section draws on the tab named below. "
         "\"Recomputed\" means verify_independent.py got the same value from the raw files.</p>")
data_rows = [
    ("220,088 dropbacks 2016-2026; 27.1% blitz rate; EPA 0.019 vs blitz, 0.042 vs no blitz; edge +0.024 (CI +0.011 to +0.037)", "Season trend (sum of rows)", "Recomputed (total dropbacks, overall rates)"),
    ("Every row of the down-and-distance table (n, blitz rate, edge, 1st-down and sack rates)", "League by down &amp; distance", "Recomputed (15 rows x 5 values)"),
    ("Season trend 2016-2026 (blitz rate and edge by season)", "Season trend", "Recomputed (11 seasons)"),
    ("Era split: NGS 2016-2021 vs FTN 2022-2026", "League by situation by era", "Recomputed (dropbacks per era)"),
    ("2022 bridge: 86.9% agreement; NGS 26.9% vs FTN 20.2% blitz rate", "Bridge 2022 NGS vs FTN", "Recomputed from raw files"),
    ("3rd down by exact yards to go", "3rd down by yards to go", "Recomputed (15 rows x 3 values)"),
    ("Rush types 2022-2025: sim pressure -0.021 EPA, 38.6% pressure; standard 4 +0.031; 5-man +0.029", "Rush type (2022-25)", "Recomputed"),
    ("Personnel blitz rates and edges (11, 12, 13, 21, 22), 2016-2025", "Offensive personnel", "Recomputed, fullbacks counted as backs"),
    ("Under center 38.4%, edge +0.047; play action +0.043; screen -0.059", "Formation; Pre-snap features", "Recomputed"),
    ("Team blitz rates and edges, 2017-2026", "Team summary by season", "Recomputed for MIN, SEA, CIN, TB, BAL in 2017, 2019, 2021, 2025, 2026"),
    ("Paper draft: every printed number (formation, personnel class, rush type by formation, joint model, quarterback section)", "Paper - tabs; QB - tabs; Fact-check - paper numbers", f"Recomputed: {P_NUM:,} of {N_NUM:,} numbers and {P_LAB} of {N_LAB} QB labels match (factcheck_paper.py / notebook)"),
    ("Paper regressions: joint model, who gets blitzed, edge with QB controls, edge by archetype", "Paper - joint model; QB - who gets blitzed; QB - edge with QB controls; QB - edge by type in-game", "Recomputed with separate code (own fixed-effect and clustered standard-error routines): estimates, SEs and p-values match"),
    ("Run-play flag and the offense's side: flag from the raw Big Data Bowl 2020 file, game matrix, pass designs, anticipation, man vs zone", "Off tabs",
     "Recomputed with separate code (own flag, joins, tendencies, fixed-effect and clustered standard-error routines): all match"),
    ("One blitz definition: translation table, eras, season trend, situations, who-rushes check", "Definitions tabs", "Recomputed with separate code (own translation, fixed-effect and clustered standard-error routines): all match"),
    ("Regression-adjusted effects in the research notes", "Regression-adjusted", "Run with fixed effects (pyfixest) on all 11 seasons; not separately recomputed"),
    ("Cross-team correlations", "Equilibrium check", "From analyze_blitz.py; not separately recomputed"),
    ("1st & under 10 is mostly goal-to-go", "verify_independent.py output", "Measured: 86.9%"),
]
H.append(table(["Claim", "Sheet tab", "Check"], [[E(c) if "&amp;" not in c else c, t, E(k)] for c, t, k in data_rows]))

H.append("<h2>How to reproduce everything</h2><ol>"
         "<li>Download the raw files (free, no account): play_by_play_YYYY.parquet (2016-2026) from https://github.com/nflverse/nflverse-data/releases/tag/pbp, ftn_charting_YYYY.parquet (2022-2026) from https://github.com/nflverse/nflverse-data/releases/tag/ftn_charting, and pbp_participation_YYYY.parquet (2016-2025) from https://github.com/nflverse/nflverse-data/releases/tag/pbp_participation.</li>"
         "<li>For the quarterback analysis also download ngs_passing.parquet from https://github.com/nflverse/nflverse-data/releases/tag/nextgen_stats.</li>"
         "<li>Run build_dataset.py, then analyze_blitz.py, section_tables.py, qb_archetypes.py, harmonize_definitions.py and offense_response.py (the last needs the Big Data Bowl 2020 run files), then verify_independent.py and factcheck_paper.py (all in the Drive folder; Python 3 with pandas, pyarrow, statsmodels and pyfixest). The fact-check notebook does the last step on its own, with no other files.</li>"
         "<li>Note that nflverse updates its files during the season, so 2026 numbers will change as weeks are added and charting is corrected. The numbers here were pulled November 28, 2026.</li></ol>")

open(OUT, "w").write("<html><head><meta charset='utf-8'></head><body style='font-family:Arial;font-size:11pt'>" + "\n".join(H) + "</body></html>")
print("ok")
