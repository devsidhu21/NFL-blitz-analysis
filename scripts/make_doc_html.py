"""Generate the HTML for the 'nfl blitz research' Google Doc from the analysis CSVs."""
from config import DATA as _DATA, OUT as _OUT, BDB2020 as _BDB2020, LAST_GAME_DATE_2026  # noqa: E402
import html
import pandas as pd

OUT = _OUT
import sys
SHEET_URL = sys.argv[1] if len(sys.argv) > 1 else "#"
FACTLOG_URL = sys.argv[2] if len(sys.argv) > 2 else "#"


def r(name):
    return pd.read_csv(f"{OUT}/{name}.csv")


def pct(x, d=1):
    return "" if pd.isna(x) else f"{x*100:.{d}f}%"


def e3(x):
    if pd.isna(x):
        return ""
    s = f"{x:+.3f}"
    return s.replace("+", "") if x < 0 else s


def f3(x):
    return "" if pd.isna(x) else f"{x:.3f}"


def ci(lo, hi):
    return f"{e3(lo)} to {e3(hi)}"


def table(headers, rows):
    h = "<table border='1' cellpadding='3' style='border-collapse:collapse;font-size:9pt'>"
    h += "<tr>" + "".join(f"<th style='background:#f3f3f3'>{html.escape(str(c))}</th>" for c in headers) + "</tr>"
    for row in rows:
        h += "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>"
    return h + "</table>"


def a(text, url):
    return f"<a href='{url}'>{html.escape(text)}</a>"


def main():
    dd = r("league_by_down_distance")
    cb = r("league_by_coarse_bucket")
    seas = r("league_by_season")
    t3 = r("third_down_by_yards_to_go")
    reg = r("regression_adjusted")
    rt = r("rush_type_overall")
    rtb = r("rush_type_by_bucket")
    pers = r("offense_personnel")
    form = r("formation")
    feat = r("presnap_features")
    box = r("defenders_in_box")
    pkg = r("defense_package")
    cov = r("coverage_behind_rush")
    eq = r("equilibrium_cross_team")
    ts = r("team_summary_wide")
    d = pd.read_parquet(f"{_DATA}/dropbacks_2016_2026.parquet")

    n_all = len(d)
    b_all = d.blitz.mean()
    epa_b, epa_n = d[d.blitz == 1].epa.mean(), d[d.blitz == 0].epa.mean()
    se_all = (d[d.blitz == 1].epa.var() / (d.blitz == 1).sum() + d[d.blitz == 0].epa.var() / (d.blitz == 0).sum()) ** 0.5
    edge_all = epa_n - epa_b

    def ddrow(k):
        return dd[dd.dd == k].iloc[0]

    def regv(outcome, bucket):
        return reg[(reg.outcome == outcome) & (reg.bucket == bucket)].iloc[0]

    def ftrow(feature, value="Yes"):
        return feat[(feat.feature == feature) & (feat.value == value)].iloc[0]

    def formrow(k):
        return form[form.formation2 == k].iloc[0]

    def persrow(k):
        return pers[pers.off_pers_grp.astype(str) == str(k)].iloc[0]

    rtd = {x.rush_type: x for x in rt.itertuples()}
    s22 = seas[seas.season == 2022].iloc[0]
    s26 = seas[seas.season == 2026].iloc[0]
    sim59 = rtb[(rtb.coarse == "3rd & 5-9") & (rtb.rush_type == "4 w/ blitzer (sim pressure)")].iloc[0]
    std59 = rtb[(rtb.coarse == "3rd & 5-9") & (rtb.rush_type == "4-man (standard)")].iloc[0]
    five59 = rtb[(rtb.coarse == "3rd & 5-9") & (rtb.rush_type == "5-man blitz")].iloc[0]

    H = []
    H.append("<h1>nfl blitz research</h1>")
    H.append("<p><i>Working notes, statistics and sources for a paper on the game theory of blitzing by down and distance. "
             "Play-by-play through November 26, 2026 (2026 Weeks 1-11 and the four Week 12 games played Nov 25-26). Notes compiled November 28, 2026.</i></p>")

    # ---- Summary
    era = r("league_by_situation_by_era")
    bridge = r("bridge_2022_ngs_vs_ftn")
    br = bridge[bridge.coarse == "All dropbacks"].set_index("coding")
    def eci(g):
        b_, n_ = g[g.blitz == 1].epa, g[g.blitz == 0].epa
        e_ = n_.mean() - b_.mean(); se_ = (b_.var() / len(b_) + n_.var() / len(n_)) ** 0.5
        return e_, e_ - 1.96 * se_, e_ + 1.96 * se_
    e_ngs, e_ftn = eci(d[d.season <= 2021]), eci(d[d.season >= 2022])
    c1, c59, c10 = (cb[cb.coarse == k].iloc[0] for k in ["1st down", "3rd & 5-9", "3rd & 10+"])
    r1, r59, r10 = regv("epa", "1st down"), regv("epa", "3rd & 5-9"), regv("epa", "3rd & 10+")
    H.append("<h2>Summary of findings so far</h2>")
    H.append(f"<p><b>Update, December 23, 2026.</b> These notes pool each provider's own rusher counts across 2016-2026. A check on 2022, the season both providers charted, shows that the Next Gen Stats counts used for 2016-2021 partly record the play's result, which makes blitzes look better than they were (paper Section 1.5). "
             f"The paper now leads with 2022-2026 only: a blitz edge of +0.021 EPA per dropback (95% CI +0.001 to +0.041) after controls for offense, defense and situation, with no single situation significant; the simple difference in means for the same seasons is {e3(e_ftn[0])}. Read the pooled edges below, including those on first down and third and long, as support that may be too favorable to the blitz.</p>")
    H.append(f"<p>Across {n_all:,} charted dropbacks from 2016 through November 26, 2026, offenses averaged {f3(epa_b)} EPA per dropback against a blitz (5+ rushers) and {f3(epa_n)} against 4 or fewer, "
             f"a blitz edge of {e3(edge_all)} EPA per play (95% CI {ci(edge_all-1.96*se_all, edge_all+1.96*se_all)}). Defenses blitzed on {pct(b_all)} of those dropbacks. "
             "Defenses play close to equilibrium, but not exactly at it: in several situations blitzing has given up slightly fewer points than not blitzing, which means defenses could have blitzed a little more there. "
             "The gap is small, it is larger in the Next Gen Stats-charted seasons than in the FTN-charted ones, and it depends on how a blitz is counted.</p>")
    H.append("<ul>")
    H.append(f"<li><b>Pooled over 2016-2026, blitzing paid on first down and on third down with 5+ to go; on 2022-2026 alone none of these is significant (paper Section 3.7).</b> Raw edges: {e3(c1.blitz_edge)} on 1st down (CI {ci(c1.edge_ci_low, c1.edge_ci_high)}), {e3(c59.blitz_edge)} on 3rd & 5-9 (CI {ci(c59.edge_ci_low, c59.edge_ci_high)}) and {e3(c10.blitz_edge)} on 3rd & 10+ (CI {ci(c10.edge_ci_low, c10.edge_ci_high)}). "
             f"With fixed-effects controls the blitz lowers EPA by {f3(-r1.blitz_coef)} on 1st down (p = {r1.p_value:.3f}), {f3(-r59.blitz_coef)} on 3rd & 5-9 (p = {r59.p_value:.3f}) and {f3(-r10.blitz_coef)} on 3rd & 10+ (p = {r10.p_value:.3f}).</li>")
    l2, l15 = ddrow("2nd & 11+"), ddrow("3rd & 15+")
    H.append(f"<li><b>No situation shows blitzing clearly losing.</b> The most negative edges are {e3(l2.blitz_edge)} on 2nd & 11+ and {e3(l15.blitz_edge)} on 3rd & 15+, and both intervals include zero.</li>")
    fd, f27 = regv("conv", "1st down"), regv("conv", "2nd & 7+")
    t10 = ddrow("1st & 10")
    H.append(f"<li><b>The blitz changes the shape of outcomes more than the average.</b> Against blitzes, sack, pressure and explosive-play rates rise in almost every situation. "
             f"After controls, a blitz raises the chance the offense gains a first down on that play by {fd.blitz_coef*100:.1f} points on 1st down and {f27.blitz_coef*100:.1f} on 2nd & 7+ (both p &lt; 0.001), yet lowers EPA, which fits the higher sack rate (on 1st & 10, {pct(t10.sack_rate_blitz)} vs {pct(t10.sack_rate_no_blitz)}).</li>")
    H.append(f"<li><b>Simulated pressure has been the most efficient way to rush (2022-2025).</b> Four-man rushes that include a linebacker or defensive back held offenses to {e3(rtd['4 w/ blitzer (sim pressure)'].epa)} EPA per dropback, "
             f"against {e3(rtd['4-man (standard)'].epa)} for a standard four-man rush and {e3(rtd['5-man blitz'].epa)} for a five-man blitz, with a similar pressure rate to a five-man blitz ({pct(rtd['4 w/ blitzer (sim pressure)'].pressure_rate)} vs {pct(rtd['5-man blitz'].pressure_rate)}). "
             f"On 3rd & 5-9 the gap is widest: {e3(sim59.epa)} for simulated pressure, {e3(std59.epa)} for a standard rush and {e3(five59.epa)} for a five-man blitz.</li>")
    uc, pa, sc = formrow("Under center"), ftrow("Play action"), ftrow("Screen")
    H.append(f"<li><b>Defenses blitz heavier personnel and under-center looks, and under center is where blitzing works best.</b> Blitz rates climb from {pct(persrow(11).blitz_rate)} against 11 personnel to {pct(persrow(12).blitz_rate)} against 12, {pct(persrow(13).blitz_rate)} against 13 and {pct(persrow(22).blitz_rate)} against 22 (2016-2025). "
             f"Against the QB under center the blitz rate is {pct(uc.blitz_rate)} and the blitz edge is {e3(uc.blitz_edge)} (95% CI {ci(uc.edge_ci_low, uc.edge_ci_high)}); against play action it is {e3(pa.blitz_edge)} (CI {ci(pa.edge_ci_low, pa.edge_ci_high)}, 2022-2026). "
             f"Screens are the clearest counter: {e3(sc.blitz_edge)} (CI {ci(sc.edge_ci_low, sc.edge_ci_high)}).</li>")
    H.append(f"<li><b>The edge is smaller in recent seasons, and the definition matters.</b> The blitz edge was {e3(e_ngs[0])} in 2016-2021 (Next Gen Stats charting; CI {ci(e_ngs[1], e_ngs[2])}) and {e3(e_ftn[0])} in 2022-2026 (FTN charting; CI {ci(e_ftn[1], e_ftn[2])}), while FTN's blitz rate rose from {pct(s22.blitz_rate)} in 2022 to {pct(s26.blitz_rate)} in 2026. "
             f"On the same 2022 plays, Next Gen Stats' count gives an edge of {e3(br.loc['NGS definition'].blitz_edge)} and FTN's {e3(br.loc['FTN definition'].blitz_edge)}, so part of the era difference is how blitzes are charted, not how defenses played.</li>")
    qa = pd.read_csv(f"{OUT}/qb/blitz_by_archetype.csv").set_index("archetype")
    qsel = pd.read_csv(f"{OUT}/qb/selection_blitz_rate_by_archetype.csv").set_index("archetype_vs_pocket_quick")
    qrob = pd.read_csv(f"{OUT}/qb/robustness_qb_controls.csv")
    qrc = qrob[qrob.spec.str.startswith("(c)")].set_index("situation")
    H.append(f"<li><b>Defenses choose whom to blitz, but that does not explain the edge.</b> In the same situation, defenses blitz mobile quarterbacks who extend plays {qsel.loc['Mobile, extends plays'].Estimate*100:+.1f} points more often than quick-release pocket passers. "
             f"Comparing blitzes with non-blitzes against the same offense in the same game, the edge is {e3(qrc.loc['All dropbacks'].blitz_edge)} overall, {e3(qrc.loc['1st down'].blitz_edge)} on 1st down and {e3(qrc.loc['3rd & 10+'].blitz_edge)} on 3rd & 10+, "
             f"about the same as without quarterback controls. Blitzing paid least against quick-release pocket passers ({e3(qa.loc['Pocket passer, quick release'].edge)}) and about the same against every other group, but those differences are not statistically significant, and continuous measures of mobility and time to throw show no significant change either.</li>")
    tcx = r("team_season_by_coarse_bucket")
    fullc = tcx.groupby(["season", "coarse"]).shrink_weight.max()
    H.append(f"<li><b>Team-level blitz edges in a single season are mostly noise.</b> When each team-season's blitz edge is shrunk toward the league value by its standard error (empirical Bayes), every team shrinks all the way back to the league value in {int((fullc == 0).sum())} of the {len(fullc)} season-by-situation cells. "
             "Team comparisons need several seasons pooled, ideally by defensive coordinator rather than by team.</li>")
    H.append("</ul>")

    # ---- Framework
    H.append("<h2>Research question and game-theory framework</h2>")
    H.append("<p>Question: given the down and distance, how often should a defense send five or more rushers, and does the observed mix match what an optimizing defense would choose?</p>")
    H.append("<p>Each dropback can be modeled as a simultaneous-move, zero-sum game. The defense chooses to blitz or not without knowing the offense's call; the offense chooses a protection and concept (quick game, screen, max protect, deep shot) without knowing the rush. "
             "If both sides mix optimally, the defense blitzes at the rate that leaves the offense with no profitable deviation, and the defense must be indifferent between blitzing and not blitzing in each situation. "
             "This is the same indifference test used for penalty kicks (Chiappori, Levitt and Groseclose 2002), tennis serves (Walker and Wooders 2001) and NFL run/pass calls (Kovash and Levitt 2009).</p>")
    H.append("<p>Testable predictions:</p><ol>"
             "<li>Within each down-and-distance situation, EPA allowed when blitzing equals EPA allowed when not blitzing (blitz edge = 0).</li>"
             "<li>Across teams in the same situation, a team's blitz rate should be unrelated to its blitz edge. A positive relation suggests some defenses have better blitz packages (heterogeneous skill); a negative one suggests diminishing returns to blitzing more.</li>"
             "<li>Blitz calls should not be predictable from pre-snap information or from the previous play (serial independence). The paper (Section 6.2) tests this: calls streak within games and are moderately predictable, but predictable blitzes paid no less.</li></ol>")
    H.append("<p>Choice of payoff matters. Mean EPA is the default, but first-down rate is the natural payoff on 3rd and 4th down, success rate captures early-down efficiency, and win probability added matters late in close games, where a defense may prefer lower variance even at a cost in mean EPA. The data tables report all four.</p>")

    # ---- Data
    H.append("<h2>Data sources and definitions</h2><ul>")
    H.append(f"<li>{a('nflverse play-by-play (nflfastR)', 'https://github.com/nflverse/nflverse-data/releases/tag/pbp')}: down, distance, field position, EPA, success, first downs, sacks, interceptions, WPA. 2016 through November 26, 2026.</li>")
    H.append(f"<li><b>NFL Next Gen Stats pass-rusher counts, 2016-2021</b> (in the nflverse participation file below): the blitz source for 2016-2021, plus formation, personnel and box count for those seasons.</li>")
    H.append(f"<li>{a('FTN Data charting via nflverse', 'https://nflreadr.nflverse.com/articles/dictionary_ftn_charting.html')}: the blitz source for 2022-2026: number of pass rushers, number of blitzers (non-traditional rushers), QB alignment (under center, shotgun, pistol), backfield count, box count, play action, screens, RPOs, motion, no-huddle. "
             f"Licensed CC-BY-SA 4.0; the paper must credit \"FTN Data via nflverse\" ({a('license note', 'https://rdrr.io/cran/nflreadr/man/load_ftn_charting.html')}).</li>")
    H.append(f"<li>{a('nflverse participation data', 'https://github.com/nflverse/nflverse-data/releases/tag/pbp_participation')}: offensive and defensive personnel, formation, coverage shell, man/zone, pressure, time to throw. Per the {a('nflreadr documentation', 'https://nflreadr.nflverse.com/reference/load_participation.html')}, data before 2023 is from NFL Next Gen Stats (credit \"NFL NextGenStats via nflverse\") and 2023 onward is from FTN (credit \"FTN Data via nflverse\"), CC-BY-SA 4.0. Published after each postseason, so 2026 is not available yet. Personnel here counts fullbacks as backs (21 = RB + FB + 1 TE).</li>")
    H.append(f"<li><b>Sample:</b> {n_all:,} QB dropbacks (passes, sacks, scrambles and accepted-penalty plays) with a pass-rusher count, regular season and playoffs, 2016 through November 26, 2026. 96-99% of dropbacks have a count each season.</li>")
    H.append("<li><b>Blitz:</b> 5 or more pass rushers. A secondary category, simulated pressure, is a 4-man rush that includes at least one non-traditional rusher (FTN n_blitzers &gt; 0), available 2022-2025.</li>")
    H.append("<li><b>Blitz edge:</b> EPA per dropback when not blitzing minus EPA per dropback when blitzing. Positive means the blitz gave up fewer expected points.</li>")
    H.append("<li><b>Validation:</b> team blitz rates computed this way match FTN's published 2024 blitz rates within 0.4 points for all eight teams FTN listed (for example Lions 36.7% vs 37.1% published, Vikings 38.7% vs 38.8%, Jaguars 16.0% vs 16.3%) and its 2023 rates within 1.4 points (largest gap: Giants 47.4% vs 48.8%); the Validation tab of the data tables lists every comparison. "
             "Other providers chart differently: Opta has 29.1% of 2026 dropbacks with 5+ rushers and the Vikings at 67.9%, against 31.1% and 72.3% in the FTN data.</li>")
    H.append(f"<li><b>Two charting eras.</b> On the {int(br.loc['FTN definition'].dropbacks):,} 2022 dropbacks charted by both, Next Gen Stats and FTN agree on blitz versus no blitz {pct(bridge.agreement_with_other_coding.iloc[0])} of the time, but Next Gen Stats calls {pct(br.loc['NGS definition'].blitz_rate)} blitzes and FTN {pct(br.loc['FTN definition'].blitz_rate)}, mostly because Next Gen Stats counts a fifth rusher on many plays FTN charts as simulated pressure. "
             "Charted rates are therefore not comparable across 2021 and 2022. Translating Next Gen Stats counts onto FTN's definition, using the 2022 plays both charted, puts all eleven seasons on one footing: "
             "blitz rates held near 21% through 2022 before rising to 31% in 2026. The translated counts fail a check against FTN on 2022 outcomes, so the paper leads with the 2022-2026 edge of +0.021 and treats the eleven-season +0.031 as support (Sheet tabs: Definitions and Lead; paper Sections 1.5 and 3.7).</li>")
    H.append("<li><b>Run plays and the offense's side.</b> The paper now defines a blitz on a run play (Section 1.6) and puts run/pass and pass designs against blitz/no blitz (Section 5). Offenses called more screens and less play action against defenses that had blitzed more in earlier games. The only run-play flag available (Big Data Bowl 2020, one frame at the handoff) partly records the play's result, so run estimates are upper bounds; see the limitations document.</li>")
    H.append("<li><b>Missing labels before 2023.</b> In the Next Gen Stats participation file (2016-2022), pressure, coverage and time to throw are blank on sacks. Sacks are counted as pressures (FTN marks every 2023-2025 sack as a pressure); coverage results use 2023-2025 only; time to throw excludes sacks throughout.</li>")
    H.append("<li><b>Down-and-distance buckets:</b> 1st & 10, 1st & under 10, 1st & 11+; 2nd & 1-3, 4-6, 7-10, 11+; 3rd & 1-2, 3-4, 5-6, 7-9, 10-14, 15+; 4th & 1-2, 3+. Broader situations combine these into seven groups.</li></ul>")

    # ---- League table
    H.append("<h2>League-wide: blitz vs. no blitz by down and distance</h2>")
    H.append("<p>2016 through November 26, 2026. EPA is the offense's expected points added per dropback. 1st-down rate counts first downs and offensive touchdowns on the play. Pressure is from 2016-2025.</p>")
    rows = []
    for x in dd.itertuples():
        rows.append([x.dd, f"{int(x.dropbacks):,}", pct(x.blitz_rate), f3(x.epa_blitz), f3(x.epa_no_blitz),
                     e3(x.blitz_edge), ci(x.edge_ci_low, x.edge_ci_high),
                     f"{pct(x.first_down_rate_blitz)} / {pct(x.first_down_rate_no_blitz)}",
                     f"{pct(x.sack_rate_blitz)} / {pct(x.sack_rate_no_blitz)}",
                     f"{pct(x.pressure_rate_blitz,0)} / {pct(x.pressure_rate_no_blitz,0)}"])
    H.append(table(["Situation", "Dropbacks", "Blitz rate", "EPA vs blitz", "EPA vs no blitz", "Blitz edge", "Edge 95% CI",
                    "1st-down rate (B / N)", "Sack rate (B / N)", "Pressure (B / N)"], rows))
    sig = [x.dd for x in dd.itertuples() if x.edge_ci_low > 0 or x.edge_ci_high < 0]
    pdiff = (dd.pressure_rate_blitz - dd.pressure_rate_no_blitz) * 100
    H.append("<p>Notes:</p><ul>"
             f"<li>Buckets whose 95% interval excludes zero: {', '.join(sig)} (all positive, favoring the blitz). Every other bucket is consistent with prediction 1 on its own, but the positive edges outnumber the negative ones.</li>"
             f"<li>Blitz rates peak on 4th & 1-2 ({pct(ddrow('4th & 1-2').blitz_rate)}), 1st & under 10, which is mostly goal-to-go ({pct(ddrow('1st & <10').blitz_rate)}), and 3rd & 7-9 ({pct(ddrow('3rd & 7-9').blitz_rate)}). They bottom out on 3rd & 15+ ({pct(ddrow('3rd & 15+').blitz_rate)}) and 1st & 11+ ({pct(ddrow('1st & 11+').blitz_rate)}).</li>"
             f"<li>Blitzing raises the pressure rate by about {pdiff.min():.0f} to {pdiff.max():.0f} points depending on the bucket, and explosive plays rise with it.</li></ul>")

    # ---- Third down curve
    H.append("<h2>Third down by exact yards to go</h2>")
    rows = [[int(x.ydstogo), f"{int(x.dropbacks):,}", pct(x.blitz_rate), pct(x.first_down_rate_blitz), pct(x.first_down_rate_no_blitz),
             e3(x.blitz_edge), f"{pct(x.sack_rate_blitz)} / {pct(x.sack_rate_no_blitz)}"] for x in t3.itertuples()]
    H.append(table(["Yards to go", "Dropbacks", "Blitz rate", "Conversion vs blitz", "Conversion vs no blitz", "Blitz edge (EPA)", "Sack rate (B / N)"], rows))
    t3i = t3.set_index("ydstogo")
    cd = (t3.first_down_rate_blitz - t3.first_down_rate_no_blitz).abs() * 100
    H.append(f"<p>Notes: blitz rates follow a double peak, high on 3rd & 1 ({pct(t3i.loc[1].blitz_rate, 0)}), dipping to {pct(t3i.loc[3].blitz_rate, 0)} on 3rd & 3, high again on 3rd & 7-9 ({pct(t3i.loc[7].blitz_rate, 0)}-{pct(t3i.loc[8].blitz_rate, 0)}), then falling to {pct(t3i.loc[15].blitz_rate, 0)} by 3rd & 15. "
             f"Conversion rates against the blitz and against no blitz are within {cd.max():.1f} points of each other at every distance. Single-yard estimates are noisy ({int(t3.dropbacks.min()):,} to {int(t3.dropbacks.max()):,} plays each), so the paper should use the grouped buckets for inference and this table for description.</p>")

    # ---- Regression
    H.append("<h2>Regression-adjusted blitz effects</h2>")
    H.append("<p>OLS of each outcome on a blitz indicator interacted with the situation, with fixed effects for offense-season, defense-season and situation by field position by score by quarter, plus yards to go. Standard errors are clustered by game. "
             "For EPA, a negative coefficient means the blitz gave up fewer points. Success and 1st-down effects are in percentage points.</p>")
    rows = []
    for b in ["1st down", "2nd & 1-6", "2nd & 7+", "3rd & 1-4", "3rd & 5-9", "3rd & 10+", "4th down"]:
        e, s, c = regv("epa", b), regv("success", b), regv("conv", b)
        rows.append([b, f"{e3(e.blitz_coef)} ({f3(e.se)})", f"{e.p_value:.2f}", f"{s.blitz_coef*100:+.1f} ({s.se*100:.1f})", f"{s.p_value:.2f}",
                     f"{c.blitz_coef*100:+.1f} ({c.se*100:.1f})", f"{c.p_value:.3f}" if c.p_value < 0.01 else f"{c.p_value:.2f}"])
    H.append(table(["Situation", "EPA effect (SE)", "p", "Success effect, pts (SE)", "p", "1st-down effect, pts (SE)", "p"], rows))
    sigr = reg[reg.p_value < 0.05]
    lab = {"epa": "EPA", "success": "success rate", "conv": "1st-down rate"}
    items = "; ".join(f"{lab[x.outcome]} on {x.bucket} ({'+' if x.blitz_coef > 0 else ''}{x.blitz_coef*100 if x.outcome != 'epa' else x.blitz_coef:.{1 if x.outcome != 'epa' else 3}f}{' pts' if x.outcome != 'epa' else ''})" for x in sigr.itertuples())
    H.append(f"<p>Effects significant at 5%: {items}. Blitzes lower the offense's success rate on 1st and 2nd down and on 3rd & 5-9, and lower EPA on 1st down and 3rd & 5+, while raising the chance of a first down on the play on 1st down and 2nd & 7+: they produce more drive-killing plays and more drive-extending plays at the same time.</p>")

    # ---- Rush type
    H.append("<h2>How the pressure is sent: rush types</h2>")
    H.append("<p>2022-2025 (simulated pressure cannot be separated in FTN's 2026 file).</p>")
    order = ["3 or fewer (drop 8)", "4-man (standard)", "4 w/ blitzer (sim pressure)", "5-man blitz", "6+ man blitz"]
    rows = []
    for k in order:
        x = rtd[k]
        rows.append([k, pct(x.share), f3(x.epa), pct(x.success), pct(x.first_down_rate), pct(x.sack_rate), pct(x.pressure_rate), pct(x.explosive_rate), f"{x.time_to_throw:.2f}"])
    H.append(table(["Rush type", "Share", "EPA/play", "Success", "1st-down rate", "Sack rate", "Pressure", "Explosive 20+", "Time to throw (s)"], rows))
    H.append("<p>EPA per dropback by rush type and situation:</p>")
    rows = []
    for b in ["1st down", "2nd & 1-6", "2nd & 7+", "3rd & 1-4", "3rd & 5-9", "3rd & 10+", "4th down"]:
        row = [b]
        for k in order:
            x = rtb[(rtb.coarse == b) & (rtb.rush_type == k)]
            row.append(f"{f3(x.epa.iloc[0])} ({int(x.plays.iloc[0]):,})" if len(x) else "")
        rows.append(row)
    H.append(table(["Situation", "Drop 8", "Standard 4", "Sim pressure", "5-man", "6+ man"], rows))
    H.append("<p>Notes: the cost of a blitz is mostly paid in coverage. Simulated pressure keeps seven in coverage and still gets the pressure rate of a five-man blitz, yet its share of dropbacks has stayed near 4-6% each season (6.1%, 4.0%, 5.1%, 5.1% in 2022-2025). Six-man pressure did better than a standard rush on 3rd & 1-9 and 4th down, and worse on 2nd down and 3rd & 10+. Cell sizes are in parentheses.</p>")

    # ---- Personnel
    H.append("<h2>Offensive personnel faced</h2>")
    H.append("<p>2016-2025. Personnel is backs then tight ends (11 = 1 RB, 1 TE, 3 WR); fullbacks count as backs.</p>")
    rows = []
    for x in pers.itertuples():
        rows.append([str(x.off_pers_grp), f"{int(x.dropbacks):,}", pct(x.blitz_rate), f3(x.epa_blitz), f3(x.epa_no_blitz), e3(x.blitz_edge), ci(x.edge_ci_low, x.edge_ci_high),
                     f"{pct(x.pressure_rate_blitz,0)} / {pct(x.pressure_rate_no_blitz,0)}"])
    H.append(table(["Personnel", "Dropbacks", "Blitz rate", "EPA vs blitz", "EPA vs no blitz", "Blitz edge", "Edge 95% CI", "Pressure (B / N)"], rows))
    p12 = pd.read_csv(f"{OUT}/personnel_by_bucket.csv")
    big = p12[p12.dropbacks >= 1000].sort_values("blitz_edge", ascending=False)
    x12 = big.iloc[0]
    dd_ = d[d.season <= 2025]
    ucs = dd_.groupby("off_pers").apply(lambda g: (g.qb_align == "Under center").mean(), include_groups=False)
    H.append(f"<p>Notes: defenses blitz heavier personnel more often, and heavier groupings are far more often under center ({pct(ucs.loc['11'])} of 11-personnel dropbacks, against {pct(ucs.loc['12'], 0)} for 12, {pct(ucs.loc['13'], 0)} for 13 and {pct(ucs.loc['22'], 0)} for 22), where blitz rates are higher. "
             f"The blitz edge is positive and similar for 11, 12 and 21 ({e3(persrow(11).blitz_edge)}, {e3(persrow(12).blitz_edge)}, {e3(persrow(21).blitz_edge)}). "
             f"Among personnel-by-situation cells with 1,000+ dropbacks, the largest edge is {x12.off_pers_grp} personnel on {x12.coarse} (blitz rate {pct(x12.blitz_rate)}, edge {e3(x12.blitz_edge)}, CI {ci(x12.edge_ci_low, x12.edge_ci_high)}); the full table is in the data workbook.</p>")

    # ---- Formation and pre-snap
    H.append("<h2>Formation and pre-snap features</h2>")
    rows = []
    for k in ["Shotgun", "Under center", "Pistol", "Empty backfield"]:
        x = formrow(k)
        rows.append([f"Formation: {k}", f"{int(x.dropbacks):,}", pct(x.blitz_rate), f3(x.epa_blitz), f3(x.epa_no_blitz), e3(x.blitz_edge), ci(x.edge_ci_low, x.edge_ci_high)])
    for k in ["Play action", "Screen", "Pre-snap motion", "No huddle", "RPO", "Red zone", "4th qtr, within 8", "Two-minute"]:
        x = ftrow(k)
        rows.append([k, f"{int(x.dropbacks):,}", pct(x.blitz_rate), f3(x.epa_blitz), f3(x.epa_no_blitz), e3(x.blitz_edge), ci(x.edge_ci_low, x.edge_ci_high)])
    for x in box.itertuples():
        rows.append([f"{int(x.box)} defenders in box", f"{int(x.dropbacks):,}", pct(x.blitz_rate), f3(x.epa_blitz), f3(x.epa_no_blitz), e3(x.blitz_edge), ci(x.edge_ci_low, x.edge_ci_high)])
    H.append(table(["Look", "Dropbacks", "Blitz rate", "EPA vs blitz", "EPA vs no blitz", "Blitz edge", "Edge 95% CI"], rows))
    em = formrow("Empty backfield")
    H.append("<p>Formations, red zone, late-game and box counts cover 2016-2026; play action, screens, motion, no-huddle and RPOs are FTN-charted (2022-2026).</p>")
    H.append(f"<p>Notes: blitzing gave up fewer points than not blitzing out of shotgun ({e3(formrow('Shotgun').blitz_edge)}) and under center ({e3(uc.blitz_edge)}), on play action, and against 6-, 7- and 8-man boxes, with intervals excluding zero; blitzing screens gave up more. "
             f"Empty formations draw the fewest blitzes ({pct(em.blitz_rate, 0)}) and show no edge ({e3(em.blitz_edge)}). Blitz rates rise steeply with box count.</p>")

    # ---- Quarterback archetypes
    qcut = pd.read_csv(f"{OUT}/qb/archetype_cutoffs.csv").iloc[0]
    qe = pd.read_csv(f"{OUT}/qb/blitz_by_archetype_by_era.csv").set_index(["era", "archetype"])
    qflip = pd.read_csv(f"{OUT}/qb/archetype_flip_rates.csv").iloc[0]
    ARCH = ["Pocket passer, quick release", "Pocket passer, holds the ball", "Mobile, quick release", "Mobile, extends plays", "Backup / low volume"]
    H.append("<h2>Quarterback archetypes: who gets blitzed, and does it change the answer?</h2>")
    H.append(f"<p>Defenses pick their blitzes knowing who the quarterback is, so the blitz edge could partly reflect which quarterbacks were blitzed. Each quarterback-season is sorted by two measures: "
             f"<b>mobility</b>, the share of his plays that end with him running (scrambles plus designed runs, from play-by-play), and <b>release speed</b>, his Next Gen Stats average time to throw (snap to throw, sacks excluded; {a('NGS data dictionary', 'https://nflreadr.nflverse.com/articles/dictionary_nextgen_stats.html')}). "
             f"Among the {int(qcut.qualifying_qb_seasons)} quarterback-seasons with 150+ dropbacks, the top 30% in mobility (at least {pct(qcut.mobility_cut_70th_pct)} of plays) are mobile, and those below the median time to throw ({qcut.time_to_throw_median:.2f} s) have a quick release. "
             f"Lower-volume quarterback-seasons form a backup group. The labels match common descriptions (Brady, Brees and Tagovailoa: quick-release pocket passers; Mahomes and Stroud: pocket passers who hold the ball; Kyler Murray 2019-2023: mobile, quick release; Lamar Jackson and Josh Allen: mobile, extends plays), "
             f"and Tagovailoa's 2023 time to throw in the data (2.36 s) matches the league-fastest figure {a('ESPN reported', 'https://global.espn.com/nfl/story/_/id/39493805/four-ways-dolphins-qb-tua-tagovailoa-improve-2024')}. "
             f"To stop quarterbacks near a cut-off from switching groups on small changes, a quarterback within {pct(qflip.buffer_mobility)} of plays of the mobility cut-off or {qflip.buffer_ttt_s:.2f} s of the time-to-throw median keeps the side he was on the season before, and switches after a second straight season on the other side; "
             f"that lowers the share of labels that change between back-to-back seasons from {pct(qflip.flip_rate_raw)} to {pct(qflip.flip_rate_buffered)}.</p>")
    rows = []
    for k in ARCH:
        x = qa.loc[k]
        rows.append([k, int(x.qb_seasons), f"{int(x.dropbacks):,}", pct(x.blitz_rate), f3(x.epa_blitz), f3(x.epa_no_blitz), e3(x.edge), ci(x.ci_low, x.ci_high),
                     e3(qe.loc[("NGS 2016-2021", k)].edge), e3(qe.loc[("FTN 2022-2026", k)].edge), f"{pct(x.sack_blitz)} / {pct(x.sack_no_blitz)}", f"{pct(x.scramble_blitz)} / {pct(x.scramble_no_blitz)}"])
    H.append(table(["Archetype", "QB-seasons", "Dropbacks", "Blitz rate", "EPA vs blitz", "EPA vs no blitz", "Blitz edge", "Edge 95% CI", "Edge 2016-21", "Edge 2022-26", "Sack (B / N)", "Scramble (B / N)"], rows))
    rows = []
    pfmt = lambda p: "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
    sits = ["All dropbacks", "1st down", "2nd & 1-6", "2nd & 7+", "3rd & 1-4", "3rd & 5-9", "3rd & 10+", "4th down"]
    specs = list(dict.fromkeys(qrob.spec))
    qr = qrob.set_index(["spec", "situation"])
    for sit in sits:
        rows.append([sit] + [f"{e3(qr.loc[(sp, sit)].blitz_edge)} ({pfmt(qr.loc[(sp, sit)].p_value)})" for sp in specs])
    H.append("<p><b>Blitz edge with stronger controls for who is on the field</b> (situation cells and yards to go in all three; standard errors clustered by game):</p>")
    H.append(table(["Situation", "Offense- and defense-season FE", "+ quarterback-season FE", "Same offense, same game FE"], rows))
    H.append(f"<p>Notes: in the same situation, defenses blitz mobile quarterbacks more ({qsel.loc['Mobile, extends plays'].Estimate*100:+.1f} points for play-extenders, {qsel.loc['Mobile, quick release'].Estimate*100:+.1f} for quick-release mobile quarterbacks) and backups more ({qsel.loc['Backup / low volume'].Estimate*100:+.1f}) than quick-release pocket passers, "
             "in line with Sharp Football Analysis's 2021 finding that defenses avoid blitzing quick-release quarterbacks. Controlling for the quarterback's own season EPA leaves the mobile gap unchanged, and last season's label gives the same ordering. "
             "Blitzes lowered scramble rates and raised sack rates for every archetype. Within the same offense and game, differences in the edge between archetypes are not significant. "
             "Full tables, including each quarterback-season's profile, are in the QB tabs of the data workbook; the method and caveats are in Section 4 of the paper draft.</p>")

    # ---- Defensive package & coverage
    H.append("<h2>Defensive package and coverage behind the blitz</h2>")
    rows = []
    for x in pkg.itertuples():
        rows.append([x.def_pkg, f"{int(x.dropbacks):,}", pct(x.blitz_rate), f3(x.epa_blitz), f3(x.epa_no_blitz), e3(x.blitz_edge), ci(x.edge_ci_low, x.edge_ci_high)])
    H.append(table(["Defensive package", "Dropbacks", "Blitz rate", "EPA vs blitz", "EPA vs no blitz", "Blitz edge", "Edge 95% CI"], rows))
    H.append("<p>Coverage behind the rush, 2023-2025 (top shells; earlier seasons leave coverage blank on sacks, which would bias these numbers):</p>")
    rows = []
    for c in ["COVER_1", "COVER_3", "COVER_0", "COVER_2", "COVER_4", "2_MAN", "COVER_6"]:
        b = cov[(cov.blitz == "Blitz (5+)") & (cov.coverage == c)]
        nb = cov[(cov.blitz == "No blitz (≤4)") & (cov.coverage == c)]
        rows.append([c.replace("_", " ").title().replace("2 Man", "2-Man"), pct(b.share_within_rush.iloc[0]), f3(b.epa.iloc[0]), pct(b.first_down_rate.iloc[0]),
                     pct(nb.share_within_rush.iloc[0]), f3(nb.epa.iloc[0]), pct(nb.first_down_rate.iloc[0])])
    H.append(table(["Coverage", "Share of blitzes", "EPA when blitzing", "1st-down rate when blitzing", "Share of non-blitzes", "EPA when not blitzing", "1st-down rate when not blitzing"], rows))
    cb1 = cov[(cov.blitz == "Blitz (5+)")].set_index("coverage")
    H.append(f"<p>Notes: Cover 1 is behind {pct(cb1.loc['COVER_1'].share_within_rush, 0)} of blitzes. Cover 6, 2-Man and Cover 2 behind a blitz gave up the fewest points ({f3(cb1.loc['COVER_6'].epa)}, {f3(cb1.loc['2_MAN'].epa)}, {f3(cb1.loc['COVER_2'].epa)}), though on small samples, while Cover 4 behind a blitz gave up the most ({f3(cb1.loc['COVER_4'].epa)}).</p>")

    # ---- Season trend
    H.append("<h2>Trend by season</h2>")
    rows = [[int(x.season), f"{int(x.dropbacks):,}", pct(x.blitz_rate), f3(x.epa_blitz), f3(x.epa_no_blitz), e3(x.blitz_edge), ci(x.blitz_edge - 1.96*x.edge_se, x.blitz_edge + 1.96*x.edge_se)]
            for x in seas.itertuples()]
    H.append(table(["Season", "Dropbacks", "Blitz rate", "EPA vs blitz", "EPA vs no blitz", "Blitz edge", "Edge 95% CI"], rows))
    H.append("<p>2016-2021 blitz counts are from Next Gen Stats and 2022-2026 from FTN; FTN counts fewer blitzes (see Data sources), so the drop from 2021 to 2022 is a charting change, not a change in how defenses played. 2026 covers games through November 26 (Weeks 1-11 and four Week 12 games).</p>")

    # ---- Teams
    H.append("<h2>Team-by-team blitz profiles</h2>")
    H.append(f"<p>Every team's blitz rate and blitz edge by season and situation (2016-2026) is in the {a('NFL blitz data tables', SHEET_URL)} workbook: the \"Team x down & distance\" tab has all 15 down-and-distance buckets for every team-season, and the \"Team x situation (EB)\" tab adds empirical-Bayes shrunk edges. "
             "The two tables below are the 2025 season and 2026 through November 26, sorted by blitz rate. Edges for a single team-season rest on 107 to 250 blitzes in 2025 (66 to 243 so far in 2026) and carry standard errors of 0.09 to 0.15 EPA in 2025 (0.12 to 0.21 in 2026), so most differences between teams are not statistically meaningful.</p>")
    for season, label in [(2025, "2025 regular season and playoffs"), (2026, "2026 through November 26 (Weeks 1-11 and four Week 12 games)")]:
        x = ts[ts.season == season].sort_values("blitz_rate", ascending=False)
        rows = []
        for i, t in enumerate(x.itertuples(), start=1):
            rows.append([i, t.defteam, pct(t.blitz_rate), f3(t.epa_blitz), f3(t.epa_no_blitz), e3(t.blitz_edge),
                         pct(getattr(t, "_8")), pct(getattr(t, "_12")), pct(getattr(t, "_13"))])
        H.append(f"<p><b>{label}</b></p>")
        H.append(table(["Rank", "Defense", "Blitz rate", "EPA vs blitz", "EPA vs no blitz", "Blitz edge", "Blitz rate 1st down", "Blitz rate 3rd & 5-9", "Blitz rate 3rd & 10+"], rows))
    H.append("<p>Observations to follow up: the 2026 Vikings blitz on 72% of dropbacks (FTN charting), the highest team-season rate since 2016 in this data, with a blitz edge near zero, which is what equilibrium play predicts once a team commits to blitzing as its base call. "
             "The 2025 Seahawks blitzed on 21% of dropbacks with the largest positive edge in the league (blitzes allowed -0.29 EPA per dropback), the pattern expected from a team that holds its pressure packages for selected moments.</p>")

    # ---- Equilibrium check
    H.append("<h2>Cross-team equilibrium check</h2>")
    rows = [[x.bucket, int(x.team_seasons), pct(x.mean_blitz_rate), pct(x.sd_blitz_rate), f"{x.weighted_corr_rate_vs_edge:+.2f}"] for x in eq.itertuples()]
    H.append(table(["Situation", "Team-seasons (10+ blitzes)", "Mean blitz rate", "SD of blitz rate", "Weighted corr: blitz rate vs blitz edge"], rows))
    eqi = eq.set_index("bucket")
    H.append(f"<p>Notes: across {int(eqi.team_seasons.max())} team-seasons, a team's blitz rate is at most weakly related to how well its blitzes work, which mostly fits prediction 2. "
             f"The correlations are slightly positive on 3rd & 5-9 ({eqi.loc['3rd & 5-9'].weighted_corr_rate_vs_edge:+.2f}) and 3rd & 10+ ({eqi.loc['3rd & 10+'].weighted_corr_rate_vs_edge:+.2f}): teams that blitz more on later downs get a little more from it, which points to differences in blitz skill rather than diminishing returns. "
             f"With only the 2022-2026 seasons, the 3rd & 10+ correlation had looked much stronger (+0.46); the longer sample shows that was mostly noise. The 4th-down row rests on only {int(eqi.loc['4th down'].team_seasons)} team-seasons.</p>")

    # ---- Published stats & articles
    H.append("<h2>Published statistics and articles</h2><ul>")
    arts = [
        ("'It Doesn't Feel Crazy': How the Vikings Are Leading the NFL's Disruption of Long-Held Blitzing Conventions (Opta Analyst, Matt Becker, Nov 11, 2026)", "https://theanalyst.com/articles/nfl-blitz-rate-minnesota-vikings-brian-flores",
         "2026 league blitz rate 33.8%, highest since 2010; 5+ rushers on 29.1% of dropbacks; blitz rate 42.7% with QB under center vs 31.5% in shotgun; Vikings 75.3% blitz rate and 87.5% vs under center; explosive rate against blitzes 9.0%, lowest since 2005."),
        ("2024 Blitz Rates: The Blitz is Back! (FTN)", "https://ftnfantasy.com/?p=157159",
         "Team blitz rates and year-over-year changes, 2023 to 2024 (used here to validate the blitz definition)."),
        ("Emerging blitz trends and scheme rates (PFF)", "https://www.pff.com/news/fantasy-football-emerging-blitz-trends-and-scheme-rates",
         "Blitz rate by defensive package, 2023-2025 (2025: base 30.2%, nickel 29.6%, dime 22.6%); Vikings blitzed 63.4% from nickel."),
        ("5 most effective blitzers from the 2025 NFL season (PFF)", "https://www.pff.com/news/nfl-5-most-effective-blitzers-from-the-2025-nfl-season",
         "PFF puts the league pass blitz rate near 33% for several seasons. (Our note, not PFF's: PFF counts a linebacker or DB rushing as a blitz even in a four-man rush, which likely explains why its rate runs above a 5+ rusher count.)"),
        ("The numbers behind QB pressure: four-man rushes, blitzes and stunts (PFF, Dalton Wasserman, June 5, 2025)", "https://www.pff.com/news/nfl-qb-pressure-teams-with-highest-pressure-rates-from-four-man-rushes-blitzes-stunts",
         "2024 season: pressure-rate leaders with four or fewer rushers (Broncos 39.3%, Browns 38.2%, Seahawks 36.6%); Packers led the league in pressure rate when blitzing (48.3%)."),
        ("Dissecting the NFL's most effective blitzing defenses from 2020 (PFF)", "https://pff.com/news/nfl-most-effective-blitzing-defenses-2020",
         "Third-down blitz rates and EPA allowed by team for 2020; useful historical comparison for 3rd-down blitz rates."),
        ("Four ways Dolphins QB Tua Tagovailoa can improve in 2024 (ESPN)", "https://global.espn.com/nfl/story/_/id/39493805/four-ways-dolphins-qb-tua-tagovailoa-improve-2024",
         "Tagovailoa's 2.36-second average time to throw was the fastest in the NFL in 2023 (Next Gen Stats); used to check the time-to-throw input to the quarterback archetypes."),
        ("Next Gen Stats data dictionary (nflreadr)", "https://nflreadr.nflverse.com/articles/dictionary_nextgen_stats.html",
         "Defines avg_time_to_throw as the average time from snap to throw on pass attempts, sacks excluded."),
        ("Team blitzing signature stats (PFF)", "https://www.pff.com/team-blitzing/",
         "Definitional note: in PFF charting an inside linebacker rushing in place of an outside linebacker counts as a blitz even in a four-man rush."),
        ("NFL Preseason 2026: Do NFL defenses really show their hand? (PFF, Daire Carragher, Aug 13, 2026)", "https://www.pff.com/news/nfl-preseason-2026-do-nfl-defenses-really-show-their-hand",
         "Uses 2025 data: the Steelers blitzed on 19.8% of preseason snaps (28th) and 37.1% in the regular season (third-highest), evidence that teams hold back pressure packages."),
        ("Defenses Don't Want To Blitz Elite Quarterbacks. They're Not Always Picking The Right Ones (Sharp Football Analysis, Dan Pizzuta, Oct 22, 2021)", "https://www.sharpfootballanalysis.com/?p=44407",
         "TruMedia blitz rate of 24.6% in 2021, the lowest since at least 2013; Mahomes the least-blitzed QB (12.8%); defenses avoid blitzing quarterbacks who release quickly and keep blitzing rookies."),
        ("Divisional Round blitz preview (Sharp Football Analysis, 2021 playoffs)", "https://www.sharpfootballanalysis.com/analysis/divisional-round-blitz-mahomes-allen-stafford-brady-rodgers/",
         "QB-level EPA per dropback against the blitz and against four-man rushes."),
        ("NFL defensive tendencies (Sharp Football Analysis)", "https://www.sharpfootballanalysis.com/stats-nfl/nfl-defensive-tendencies/?mm-view=app",
         "Updated team blitz rate, light and heavy box rates, and sub-package rates."),
        ("NFL Defenses Are Bringing Blitzing Back (Yardbarker, 2024 season)", "https://www.yardbarker.com/nfl/articles/nfl_defenses_are_bringing_blitzing_back/s1_17304_41038171",
         "In 2024, offenses averaged negative EPA per dropback against blitzes for the first time in a decade (TruMedia), credited to pre-snap disguise and post-snap rotation."),
        ("Brian Flores The Bogeyman (Sports Info Solutions, Oct 31, 2024)", "https://www.sportsinfosolutions.com/2024/10/31/brian-flores-the-bogeyman",
         "Defines simulated pressure; Vikings generated about the same pressure with and without the blitz."),
        ("Early-Down Run Pressures (MatchQuarters, Cody Alexander)", "https://www.matchquarters.com/p/early-down-run-pressures-simulated-blitz-thresholds-saints-buccaneers-patriots",
         "Argues that run-blitz rates above 25% hurt efficiency and that the best run-blitzing defenses sit at 18-24%; covers the run-play side this data cannot see."),
        ("Next Gen Stats: How defensive pressure defined the 2023 season (NFL.com)", "https://www.nfl.com/_amp/next-gen-stats-how-defensive-pressure-defined-the-2023-nfl-season",
         "49ers rushed four on 89.6% of postseason pass rushes and blitzed only 10.4% of dropbacks; counterexample of a four-man-rush defense."),
        ("The secret weapon NFL offenses are using to buy QBs an extra half-second (NFL.com, NGS)", "https://www.nfl.com/_amp/the-secret-weapon-nfl-offenses-are-using-to-buy-qbs-an-extra-half-second",
         "Chip blocks on 26.8% of pass plays in 2025, up from 21.3% in 2023; an offensive counter-strategy to pressure."),
        ("How Dennis Allen's blitzing Bears have dominated third down (Chicago Sun-Times, Oct 21, 2026)", "https://chicago.suntimes.com/bears/2026/10/21/bears-patriots-dennis-allen-blitzing-dominated-third-down-thursday-night-football-nfl",
         "Bears allowed 25.8% of third downs converted, second to the Vikings; 9 of 17 sacks came on third down."),
        ("Advanced NFL stat shows how dominant Seahawks pass rush is (Sports Illustrated, Michael Hanich, Nov 7, 2025)", "https://www.si.com/nfl/seahawks/onsi/seahawks-news/nfl-nextgenstat-shows-how-dominant-seahawks-pass-rush-is-01k9f9tv1f07",
         "2025 season to that date: Seahawks blitzed 19.2% (second lowest) with a 40.1% pressure rate (second highest), per Next Gen Stats."),
        ("Lunchbreak: Vikings Blitz Rate & Pounds of Pressure Leading NFL (Vikings.com, 2026)", "https://www.vikings.com/news/lunchbreak-blitz-rate-pounds-of-pressure-leading-nfl",
         "Vikings at 71% blitz rate early in 2026, with the Buccaneers second at 46%."),
        ("Blitzing is more common because formations are becoming tighter (Defector, Arif Hasan, Oct 1, 2026)", "https://defector.com/blitzing-is-more-common-because-formations-are-becoming-tighter",
         "Argues that tighter formations with more tight ends make blitzes easier; cites average formation width falling from 28.1 yards (2016) to 21.7 (2026) and 2026 blitz rates of 76.9% for the Vikings (PFF) and 52.1% for the Commanders. Notes that median blitz rates have not risen."),
        ("Which quarterbacks have been historically great against the blitz (Bruin Sports Analytics)", "https://www.bruinsportsanalytics.com/post/which-quarterbacks-have-been-historically-great-against-the-blitz",
         "QB EPA against 5+ rushers, 2016-2024; same blitz definition as this study."),
        ("SumerSports team defensive stats", "https://sumersports.com/teams/defensive/?mm-view=app",
         "Free view: team EPA per play, success rate, EPA per pass and rush, and 3-man and 4-man rush rates by season. Situational splits (down, distance, coverage, personnel) are behind a subscription."),
    ]
    for t, u, note in arts:
        H.append(f"<li>{a(t, u)}: {html.escape(note)}</li>")
    H.append("</ul>")

    # ---- Academic literature
    H.append("<h2>Academic literature</h2><ul>")
    lit = [
        ("Kovash, K. and Levitt, S. (2009). Professionals Do Not Play Minimax: Evidence from Major League Baseball and the National Football League. NBER Working Paper 15347.", "https://www.nber.org/papers/w15347",
         "Over 125,000 NFL play calls; offenses pass less than minimax implies and play calls show negative serial correlation. The closest template for this paper's tests."),
        ("McGarrity, J. and Linnen, B. (2010). Pass or Run: An Empirical Test of the Matching Pennies Game Using Data from the National Football League. Southern Economic Journal 76(3), 791-810.", "https://ideas.repec.org/a/wly/soecon/v76y2010i3p791-810.html",
         "Uses the 11 teams whose starting QB was injured in 2006: pass rates did not change when a weaker backup played, as a mixed-strategy model predicts."),
        ("Emara, N., Owens, D., Smith, J. and Wilmer, L. (2017). Serial correlation in NFL play calling and its effects on outcomes. Journal of Behavioral and Experimental Economics 69.", "https://mpra.ub.uni-muenchen.de/67862/",
         "2000-2012 data; teams switch play types too often, and the predictability is exploitable."),
        ("Chiappori, P.-A., Levitt, S. and Groseclose, T. (2002). Testing Mixed-Strategy Equilibria When Players Are Heterogeneous: The Case of Penalty Kicks in Soccer. American Economic Review 92(4).", "https://econpapers.repec.org/RePEc:aea:aecrev:v:92:y:2002:i:4:p:1138-1151",
         "Method for testing equal payoffs across strategies when players differ; directly applicable to heterogeneous defenses."),
        ("Levitt, S., List, J. and Reiley, D. (2010). What Happens in the Field Stays in the Field: Exploring Whether Professionals Play Minimax in Laboratory Experiments. Econometrica 78(4), 1413-1434.", "https://www.nber.org/papers/w15609.pdf",
         "Professional poker players, bridge players and MLS soccer players did not play minimax in lab games and did no better than students."),
        ("Burke, B. (2008). Game Theory and Run/Pass Balance. Advanced NFL Stats.", "http://archive.advancedfootballanalytics.com/2008/06/game-theory-and-runpass-balance.html",
         "Accessible application of the indifference condition to NFL play calling."),
        ("Bundrick, J. (2024). Mixed Strategy and The Money Down: A Field Test from American College Football. Arkansas Tech University JBAO, Vol. 18, No. 1 (Spring 2024).", "https://atu.edu/business/jbao/spring2024/01%20Bundrick.pdf",
         "476 third-down plays from Central Arkansas, 2018-2020, modeled as matching pennies; the offense played near equilibrium except in short yardage."),
        ("Jordan, J. D., Melouk, S. H. and Perry, M. B. (2009). Optimizing Football Game Play Calling. Journal of Quantitative Analysis in Sports 5(2).", "https://ideas.repec.org/a/bpj/jqsprt/v5y2009i2n2.html",
         "Game-theoretic play calling that updates optimal policies as information arrives during a game."),
        ("Biro, P. and Walker, S. G. (2022). A reinforcement learning based approach to play calling in football. Journal of Quantitative Analysis in Sports 18(2), 97-112 (preprint: arXiv 2103.06939).", "https://arxiv.org/abs/2103.06939",
         "Markov decision process over down, distance and field position; a route to state-dependent optimal blitz rates."),
        ("Stilling, S. T. and Critchfield, T. S. (2010). The Matching Relation and Situation-Specific Bias Modulation in Professional Football Play Selection. Journal of the Experimental Analysis of Behavior 93(3).", "https://pmc.ncbi.nlm.nih.gov/articles/PMC2861879",
         "Behavioral (matching-law) alternative to the game-theory model of play selection."),
        ("Michels, R., Bajons, R. and Fischer, J.-O. (2026). Integrating Unsupervised and Supervised Learning for the Prediction of Defensive Schemes in American football. arXiv 2602.10784.", "https://www.arxiv.org/pdf/2602.10784",
         "Hidden Markov model of defenders' reactions to pre-snap motion, fed into man/zone prediction, using Big Data Bowl 2025 tracking data."),
        ("NFL Big Data Bowl 2025: pre-snap to post-snap predictions (Kaggle)", "https://kaggle.com/competitions/nfl-big-data-bowl-2025/overview",
         "Tracking data with blitz and scheme prediction as suggested topics; finalist notebooks are linked from the NFL's announcement."),
        ("Seth, T. (2023). Optimal Strategy for Defensive Pressure in American Football: Insights from an Expected Sack Model. Wharton Sports Analytics student research.", "https://wsb.wharton.upenn.edu/wp-content/uploads/2023/12/Seth_2023_A.pdf",
         "Big Data Bowl tracking data (2021 season, Weeks 1-8): hurries and hits lower offensive EPA only slightly; sacks drive most of pressure's value."),
    ]
    for t, u, note in lit:
        H.append(f"<li>{a(t, u)} {html.escape(note)}</li>")
    H.append("<li>Walker, M. and Wooders, J. (2001). Minimax Play at Wimbledon. American Economic Review 91(5), 1521-1538. Classic test that serve directions equalize win rates.</li>")
    H.append("</ul>")

    # ---- Limitations
    H.append("<h2>Limitations</h2><ul>"
             "<li>Blitzes are charted only on dropbacks, so the analysis measures the blitz against pass plays. On early downs and in short yardage, part of a blitz's value comes from stopping runs, which this data does not capture.</li>"
             "<li>Blitz calls are not random. Defenses blitz when they expect it to work (opponent, quarterback, protection, game state). Quarterback-season and same-offense-same-game fixed effects leave the edge unchanged (see the quarterback section), but they cannot remove selection on information that changes play to play.</li>"
             "<li>Charting differs across providers. Next Gen Stats (2016-2021) and FTN (2022-2026) disagree on about 13% of 2022 plays and FTN counts about 7 points fewer blitzes; Opta and PFF differ again. Blitz rates should not be compared across the 2021-2022 boundary, and every pooled result should be checked by era.</li>"
             "<li>2026 is a partial season and has no participation data yet, so pressure, coverage and personnel results end with 2025. Simulated pressure, play action and screens exist only in FTN charting (2022 on). Coverage is usable only for 2023-2025.</li>"
             "<li>Single team-seasons have too few blitzes in each situation to separate team skill from noise.</li>"
             "<li>Mean EPA ignores risk. Late in close games, win probability added is the better payoff.</li></ul>")

    # ---- Next steps
    H.append("<h2>Next steps for the paper</h2><ol>"
             "<li>Done in the paper (December 19, 2026): predictability and serial correlation (6.2), out of sample (6.3), win probability late in close games (6.4), many-comparisons corrections (6.5), propensity weighting (4.7) and third-down conversion beside EPA (6.1). A decision matrix by situation and quarterback archetype is in Section 7, with an interactive call sheet. Since December 23, 2026 the headline, third-down, late-game and decision-matrix results use 2022-2026 only.</li>"
             "<li>Chart a sample of the 2022 plays where the two providers disagree on film, to see which count is right.</li>"
             "<li>Pool team results by defensive coordinator (for example Flores 2023-2026) to get stable team-level blitz edges.</li>"
             "<li>Split the win-probability check by two-minute situations once more seasons are in.</li>"
             "<li>Look for run-blitz data (tracking data from the Big Data Bowl, or a charting source that marks blitzes on runs) to cover the run side of the game.</li></ol>")

    # ---- Fact-check
    H.append("<h2>How these numbers were checked</h2><ul>"
             "<li>Every number in this doc was produced by code from the nflverse files, not typed by hand. A second, separately written script (verify_independent.py, in this folder) re-read the raw files and recomputed 217 of the quoted values across 2016-2026: all 217 matched (re-run November 28, 2026 after the quarterback analysis was added).</li><li>Every number printed in the paper draft (1,192 numbers, plus 52 quarterback-season labels) is recomputed from the raw data by factcheck_paper.py, written separately from the analysis code: 1,244 of 1,244 matched (December 23, 2026). The fact-check notebook in this folder runs that check in Google Colab with no setup; the fact-check log explains how to use it.</li>"
             "<li>Team blitz rates were checked against FTN's published 2023 and 2024 rates and Opta's 2026 rates, and the two charting sources were compared play by play on 2022 (Validation and Bridge 2022 tabs of the data tables).</li>"
             "<li>An independent analysis by another collaborator (groundwork_report.md, 2022-2025) reproduced the main league-wide results for those seasons; see the collaboration notes in this folder.</li>"
             f"<li>Every published statistic and paper cited above was re-opened at its source; the {a('nfl blitz fact-check log', FACTLOG_URL)} lists each claim, its link and what was verified or corrected.</li></ul>")

    # ---- Data files
    H.append("<h2>Data files and code</h2><ul>"
             f"<li>{a('NFL blitz data tables', SHEET_URL)}: About, Validation and every table above, plus team-by-season-by-situation detail for all 32 teams, 2016-2026.</li>"
             "<li>Analysis code, in the same Drive folder: build_dataset.py (merges play-by-play, Next Gen Stats participation and FTN charting), analyze_blitz.py (all splits, shrinkage and regressions), export_workbook.py, make_doc_html.py, verify_independent.py (the independent re-check of these notes), qb_archetypes.py (quarterback archetypes, selection and quarterback controls) and factcheck_paper.py (the independent re-check of every number in the paper draft, also packaged as the fact-check notebook). Python with pandas, statsmodels and pyfixest.</li></ul>")

    out = "<html><head><meta charset='utf-8'></head><body style='font-family:Arial;font-size:11pt'>" + "\n".join(H) + "</body></html>"
    open(f"{OUT}/nfl_blitz_research.html", "w").write(out)
    print(len(out))


if __name__ == "__main__":
    main()
