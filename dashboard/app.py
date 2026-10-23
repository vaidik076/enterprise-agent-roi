import os
import sys
import glob
import json
from typing import List, Dict, Any

import altair as alt
import streamlit as st
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evidence.catalog import BANDS, EVIDENCE_SOURCES, SCENARIOS  # noqa: E402


@st.cache_data
def load_records(folder: str) -> List[Dict[str, Any]]:
    records = []
    pattern = os.path.join(folder, "*.json")
    for p in glob.glob(pattern):
        try:
            with open(p, "r", encoding="utf-8") as f:
                records.append(json.load(f))
        except Exception as e:
            st.warning(f"Failed to load {p}: {e}")
    return records


def to_summary_df(records: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in records:
        scores = r.get("scores", {})
        roi = r.get("roi", {})
        rca = r.get("rca", {})
        owner = r.get("owner", {})
        rec = r.get("recommendation", {})
        rows.append(
            {
                "task_id": r.get("task_id"),
                "overall_score": scores.get("overall_score"),
                "reliability": scores.get("reliability"),
                "retry_penalty": scores.get("retry_penalty"),
                "cost_efficiency": scores.get("cost_efficiency"),
                "human_effort": scores.get("human_effort"),
                "roi_percent": roi.get("roi_percent"),
                "net_benefit": roi.get("net_annual_benefit_usd"),
                "root_cause": rca.get("root_cause"),
                "rca_confidence": rca.get("confidence"),
                "owner": owner.get("owner"),
                "owner_contact": owner.get("contact"),
                "recommendation_text": rec.get("text"),
                "recommendation_priority": rec.get("priority"),
                "recommendation_effort_hours": rec.get("estimated_effort_hours"),
                "recommendation_confidence": rec.get("confidence"),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(by="overall_score", ascending=False)
    return df


def show_chart(chart):
    """Full-width chart that works on old and new Streamlit versions."""
    try:
        st.altair_chart(chart, width="stretch")
    except Exception:
        st.altair_chart(chart, use_container_width=True)


def show_df(df, **kwargs):
    """Full-width table that works on old and new Streamlit versions."""
    try:
        st.dataframe(df, width="stretch", **kwargs)
    except Exception:
        st.dataframe(df, use_container_width=True, **kwargs)


@st.cache_data
def load_csv(path: str, mtime: float) -> pd.DataFrame:
    """mtime is part of the cache key so the table refreshes after you re-run the pipeline."""
    return pd.read_csv(path)


def read_table(root: str, name: str):
    path = os.path.join(root, name)
    if not os.path.isfile(path):
        return None
    return load_csv(path, os.path.getmtime(path))


def read_json(root: str, name: str):
    path = os.path.join(root, name)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def source_names(keys):
    return ", ".join(EVIDENCE_SOURCES[k]["label"].split(" (")[0] for k in keys) if keys else "none"


def tab_real(root: str):
    st.subheader("Real data: how often do AI coding tools get their work accepted?")
    st.info(
        "**REAL:** accepted rate, time to decision, retries (from public GitHub data, AIDev dataset).  \n"
        "**ASSUMED:** anything starting with *assumed_* (AI cost and developer time). "
        "AIDev does not contain money numbers."
    )
    df = read_table(root, "real_agents_summary.csv")
    if df is None:
        st.warning(
            "No real-data results found yet. Run this in PowerShell, then refresh this page:\n\n"
            "`python run_hybrid.py --aidev-pr data/aidev/pull_request.parquet "
            "--aidev-commits data/aidev/pr_commits.parquet`"
        )
        return

    df = df.sort_values("accepted_rate", ascending=False).reset_index(drop=True)

    cols = st.columns(len(df))
    for col, (_, row) in zip(cols, df.iterrows()):
        col.metric(
            row["agent"].replace("_", " "),
            f"{row['accepted_rate']:.0%}",
            help=f"{int(row['prs_used']):,} pull requests. 95% range: "
                 f"{row['accepted_rate_ci_low']:.0%} to {row['accepted_rate_ci_high']:.0%}",
        )

    ev = read_json(root, "evidence_report.json")
    if ev:
        by = {i["insight"]: i for i in ev["report"]["insights"]}
        st.success(
            f"**Confidence in these results:**  accepted rate **{by['engineering_outcome']['confidence']}%** "
            f"({by['engineering_outcome']['band']}).  AI cost per task **{by['ai_cost']['confidence']}%**.  "
            f"Business ROI **{by['engineering_roi']['confidence']}%** ({by['engineering_roi']['band']}).  \n"
            "See the *Evidence & confidence* tab for what is missing.")

    order = df["agent"].tolist()  # already sorted best to worst
    base = alt.Chart(df).encode(y=alt.Y("agent:N", sort=order, title=None))
    bars = base.mark_bar().encode(
        x=alt.X("accepted_rate:Q", title="Share of pull requests accepted (merged)", axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0, 1])),
        tooltip=["agent", "prs_used", alt.Tooltip("accepted_rate:Q", format=".1%")],
    )
    ranges = base.mark_rule(color="black", strokeWidth=2).encode(x="accepted_rate_ci_low:Q", x2="accepted_rate_ci_high:Q")
    show_chart((bars + ranges).properties(height=240))
    st.caption("The black line is the 95% range: the true rate probably lies inside it. "
               "A long line means few pull requests, so trust that number less.")

    small = df[df["prs_used"] < 1000]
    if not small.empty:
        st.warning("Small sample, be careful when comparing: " + ", ".join(
            f"{r.agent} ({int(r.prs_used)} PRs)" for r in small.itertuples()))
    overlapping = []
    rows = list(df.itertuples())
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            a, b = rows[i], rows[j]
            if a.accepted_rate_ci_low <= b.accepted_rate_ci_high and b.accepted_rate_ci_low <= a.accepted_rate_ci_high:
                overlapping.append(f"{a.agent} vs {b.agent}")
    if overlapping:
        st.caption("Too close to call (ranges overlap): " + "; ".join(overlapping))

    st.markdown("**Assumed cost of one accepted task** (cost of all attempts, divided by accepted ones)")
    cost = alt.Chart(df).mark_bar(color="#d98c3f").encode(
        y=alt.Y("agent:N", sort=df.sort_values("assumed_cost_per_accepted_task_usd")["agent"].tolist(), title=None),
        x=alt.X("assumed_cost_per_accepted_task_usd:Q", title="USD (ASSUMED: depends on cost settings)"),
        tooltip=["agent", "assumed_cost_per_accepted_task_usd"],
    ).properties(height=240)
    show_chart(cost)

    show = df.rename(columns={
        "agent": "AI tool", "prs_used": "Pull requests used", "accepted_rate": "Accepted rate (real)",
        "accepted_rate_ci_low": "95% range low", "accepted_rate_ci_high": "95% range high",
        "median_hours_to_decision": "Median hours to decision (real)", "avg_retries": "Avg retries (real)",
        "confidence_outcome": "Confidence: accepted rate %", "confidence_ai_cost": "Confidence: AI cost %",
        "confidence_roi": "Confidence: business ROI %",
    })
    show_df(show)
    st.download_button("Download this table (CSV)", df.to_csv(index=False), "real_agents_summary.csv")
    st.caption("Note: 'hours to decision' includes the time a human takes to review, not only the AI's work. "
               "'Accepted' means a human merged it; it is a fair sign of usefulness, not proof of quality.")


def tab_simulated(root: str):
    st.subheader("Simulated agents: which AI helpers are worth the money?")
    st.warning("**SIMULATED.** The 100 agents and their costs are generated by the computer. "
               "This shows how the system works; it is not a result about a real company.")
    df = read_table(root, "agent_roi_summary.csv")
    if df is None:
        st.info("No simulated results yet. Run `python run_hybrid.py`, then refresh this page.")
        return

    c1, c2 = st.columns(2)
    domains = c1.multiselect("Department / domain", sorted(df["domain"].unique()))
    maturities = c2.multiselect("Maturity", ["Prototype", "Beta", "Production"])
    view = df
    min_conf = st.slider("Minimum confidence in ROI (%)", 0, 100, 0,
                         help="Hide agents whose ROI rests on too little evidence")
    if "confidence_roi" in view.columns:
        view = view[view["confidence_roi"] >= min_conf]
    if domains:
        view = view[view["domain"].isin(domains)]
    if maturities:
        view = view[view["maturity"].isin(maturities)]
    if view.empty:
        st.info("No agents match these filters.")
        return

    m1, m2, m3 = st.columns(3)
    m1.metric("Agents shown", len(view))
    m2.metric("With positive ROI", int((view["roi_percent"] > 0).sum()))
    m3.metric("Median success rate", f"{view['success_rate'].median():.0%}")

    ranked = view.sort_values("roi_percent", ascending=False)
    chart_df = pd.concat([ranked.head(10), ranked.tail(10)]).drop_duplicates("agent_id").sort_values("roi_percent", ascending=False)
    chart = alt.Chart(chart_df).mark_bar().encode(
        y=alt.Y("agent_name:N", sort=chart_df["agent_name"].tolist(), title=None),
        x=alt.X("roi_percent:Q", title="ROI % (best 10 and worst 10)"),
        color=alt.condition(alt.datum.roi_percent > 0, alt.value("#3a8f5c"), alt.value("#c0504d")),
        tooltip=["agent_name", "domain", "maturity", "success_rate", "roi_percent"],
    ).properties(height=26 * len(chart_df))
    show_chart(chart)

    keep = ["agent_name", "domain", "maturity", "success_rate", "cost_per_accepted_task_usd",
            "roi_percent", "confidence_roi", "scenario", "payback_months", "top_problem", "responsible_team"]
    show_df(ranked[[c for c in keep if c in ranked.columns]], height=380)


def tab_teams(root: str):
    st.subheader("Which team needs to act?")
    st.warning("**SIMULATED.** The mix of failure types is an assumption (see FAILURE_MODE_WEIGHTS in config/assumptions.py). "
               "Real GitHub data does not record *why* a pull request failed, so no team is guessed for it.")
    teams = read_table(root, "team_action_summary.csv")
    agents = read_table(root, "agent_roi_summary.csv")
    if teams is None or agents is None:
        st.info("No team summary yet. Run `python run_hybrid.py`, then refresh this page.")
        return

    chart = alt.Chart(teams).mark_bar().encode(
        y=alt.Y("team:N", sort=teams.sort_values("problem_runs", ascending=False)["team"].tolist(), title=None),
        x=alt.X("problem_runs:Q", title="Problem runs this team should fix"),
        tooltip=["team", "problem_runs", alt.Tooltip("share_of_all_problems:Q", format=".0%"), "main_causes"],
    ).properties(height=220)
    show_chart(chart)
    show_df(teams.rename(columns={
        "team": "Team", "problem_runs": "Problem runs", "share_of_all_problems": "Share of problems",
        "main_causes": "Main causes", "most_affected_agents": "Most affected agents"}))

    st.markdown("**The 10 agents with the worst ROI, and who should fix them**")
    worst = agents.sort_values("roi_percent").head(10)
    show_df(worst[["agent_name", "roi_percent", "top_problem", "responsible_team"]].rename(columns={
        "agent_name": "Agent", "roi_percent": "ROI %", "top_problem": "Biggest problem",
        "responsible_team": "Team to fix it"}))


def tab_evidence(root: str):
    st.subheader("Evidence and confidence")
    st.markdown("Every insight has a **confidence level** that depends on which evidence is connected. "
                "Missing evidence lowers confidence, and the dashboard says what is missing.")
    st.dataframe(pd.DataFrame(
        [{"Confidence": f"{lo}% and above" if lo else "Below 40%", "Meaning": m} for lo, m in BANDS]), hide_index=True)

    st.markdown("### Real data (AIDev)")
    ev = read_json(root, "evidence_report.json")
    if not ev:
        st.info("No evidence report yet. Run `python run_hybrid.py --aidev-pr ... --aidev-commits ...`, then refresh.")
    else:
        rep = ev["report"]
        st.caption(f"Evidence connected: **{source_names(rep['sources_present'])}**  |  "
                   f"{rep['sample_size']:,} pull requests")
        rows = [{"Insight": i["label"], "Confidence %": i["confidence"], "Level": i["band"], "Basis": i["basis"],
                 "Evidence used": source_names(i["evidence_used"]), "Evidence missing": source_names(i["evidence_missing"])}
                for i in rep["insights"]]
        chart_df = pd.DataFrame(rows)
        bars = alt.Chart(chart_df).mark_bar().encode(
            y=alt.Y("Insight:N", sort=chart_df["Insight"].tolist(), title=None),
            x=alt.X("Confidence %:Q", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("Confidence %:Q", scale=alt.Scale(domain=[0, 60, 100], range=["#c0504d", "#d9a53f", "#3a8f5c"]), legend=None),
            tooltip=["Insight", "Confidence %", "Level", "Basis"]).properties(height=230)
        show_chart(bars)
        show_df(chart_df)
        st.markdown("**To raise confidence, connect next:**")
        steps = pd.DataFrame([{"Evidence": n["label"], "Weight": n["weight"], "How": n["how_to_add"],
                               "Would raise confidence of": "; ".join(n["would_raise_confidence_of"])}
                              for n in rep["next_steps"]])
        show_df(steps)

    st.markdown("### Simulated agents: different teams have different evidence")
    st.warning("**SIMULATED.** Which evidence each team has is an assumption (SCENARIO_WEIGHTS in config/assumptions.py).")
    agents = read_table(root, "agent_roi_summary.csv")
    if agents is None or "scenario" not in agents.columns:
        st.info("No simulated results yet. Run `python run_hybrid.py`, then refresh.")
        return
    g = agents.groupby("scenario").agg(
        agents=("agent_id", "count"), outcome=("confidence_outcome", "mean"),
        ai_cost=("confidence_ai_cost", "mean"), roi=("confidence_roi", "mean"),
        root_cause=("confidence_root_cause", "mean")).round(0).reset_index()
    g["situation"] = g["scenario"].map(lambda k: SCENARIOS.get(k, {}).get("description", ""))
    long = g.melt(id_vars=["scenario"], value_vars=["outcome", "ai_cost", "roi", "root_cause"],
                  var_name="insight", value_name="confidence")
    chart = alt.Chart(long).mark_bar().encode(
        y=alt.Y("scenario:N", title=None), x=alt.X("confidence:Q", title="Average confidence %"),
        yOffset="insight:N", color=alt.Color("insight:N", title="Insight"),
        tooltip=["scenario", "insight", "confidence"]).properties(height=320)
    show_chart(chart)
    show_df(g.rename(columns={"scenario": "Situation", "agents": "Agents", "outcome": "Outcome %", "ai_cost": "AI cost %",
                              "roi": "ROI %", "root_cause": "Root cause %", "situation": "What is missing"}))


def tab_judge(root: str):
    st.subheader("LLM as judge: automatic review of AI work")
    results = read_table(root, "judge_results.csv")
    agree = read_json(root, "judge_agreement.json")
    if results is None:
        st.info("No judge results yet. Run:  `python run_judge.py --aidev-pr data/aidev/pull_request.parquet`  "
                "(add `--sample 10` for 10 pull requests per AI tool), then refresh.")
        return
    results = results.fillna("")

    backends = sorted(set(results["backend"]))
    nfb = int((results["backend"] == "rule_based_fallback").sum())
    if nfb and nfb / len(results) > 0.2:
        st.error(f"**{nfb} of {len(results)} reviews ({nfb / len(results):.0%}) did NOT come from the LLM.** "
                 "They fell back to the simple rule-based reviewer after errors. Do not present these as LLM results. "
                 "Open judge_results.csv and read the error column, fix the cause, and run run_judge.py again.")
    elif backends == ["rule_based"]:
        st.warning("**These reviews are NOT from an LLM.** No API key was set, so a simple rule-based reviewer was used. "
                   "Set `ANTHROPIC_API_KEY` (or JUDGE_BASE_URL and JUDGE_MODEL) and run `run_judge.py` again for real LLM review.")
    else:
        models = ", ".join(sorted({m for m in results["model"] if m}))
        st.success(f"Reviewed by an LLM judge: **{', '.join(b for b in backends if b != 'rule_based_fallback')}** ({models})")
    if nfb and nfb / len(results) <= 0.2:
        st.warning(f"{nfb} review(s) fell back to the rule-based reviewer after an error. See the error column.")

    st.markdown("**How it works:** each item is scored 1 to 5 on a fixed rubric. The overall score and verdict are "
                "computed from those scores. The judge is never told whether the pull request was really accepted.")

    if agree and not agree.get("n") and agree.get("n_fallback"):
        st.warning("No pull request was reviewed by the LLM, so there is no agreement result to show.")
    if agree and agree.get("n"):
        st.markdown("### Does the judge agree with human maintainers? (real pull requests)")
        if agree.get("n_fallback"):
            st.caption(f"Computed on the {agree['n']} reviews done by the LLM. "
                       f"{agree['n_fallback']} reviews that fell back to the rule-based reviewer are excluded.")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Judge accuracy", f"{agree['accuracy']:.0%}",
                  help="How often 'accept' vs 'not accept' matches the human decision")
        m2.metric("Naive baseline", f"{agree['baseline_accuracy_always_majority']:.0%}",
                  help="Accuracy of always guessing the most common outcome. The judge must beat this.")
        m3.metric("Ranking quality (AUC)", f"{agree['auc']}" if agree.get("auc") is not None else "n/a",
                  help="0.5 = no better than chance, 1.0 = perfect")
        m4.metric("Pull requests judged", agree["n"])
        score_df = pd.DataFrame({"Human decision": ["Accepted", "Rejected"],
                                 "Mean judge score": [agree["mean_score_when_human_accepted"], agree["mean_score_when_human_rejected"]]})
        show_chart(alt.Chart(score_df).mark_bar().encode(
            x=alt.X("Human decision:N", title=None), y=alt.Y("Mean judge score:Q", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("Human decision:N", legend=None)).properties(height=220, width=300))
        c = agree["confusion"]
        st.dataframe(pd.DataFrame({"Human accepted": [c["true_accept"], c["false_reject"]],
                                   "Human rejected": [c["false_accept"], c["true_reject"]]},
                                  index=["Judge says accept", "Judge says not accept"]))
        show_df(pd.DataFrame(agree["per_agent"]).rename(columns={
            "agent": "AI tool", "n": "Judged", "mean_judge_score": "Mean judge score",
            "judge_accept_rate": "Judge accept rate", "human_accept_rate": "Human accept rate"}))
        st.caption(agree.get("caveat", ""))

    st.markdown("### All reviews")
    kinds = sorted(set(results["judge_type"]))
    kind = st.radio("Show", kinds, horizontal=True)
    view = results[results["judge_type"] == kind]
    counts = view["verdict"].value_counts().rename_axis("Verdict").reset_index(name="Items")
    show_chart(alt.Chart(counts).mark_bar().encode(
        x=alt.X("Verdict:N", sort=["accept", "needs_work", "reject"]), y="Items:Q",
        color=alt.Color("Verdict:N", legend=None)).properties(height=200, width=360))
    show_cols = [c for c in ["item_id", "agent", "overall_score", "verdict", "judge_confidence",
                             "human_decision", "summary"] if c in view.columns]
    show_df(view[show_cols].sort_values("overall_score"), height=300)

    sel = st.selectbox("Open one review", view["item_id"].tolist())
    row = view[view["item_id"] == sel].iloc[0]
    st.markdown(f"**{sel}**: score **{row['overall_score']}/100**, verdict **{row['verdict']}**, "
                f"judge confidence **{row['judge_confidence']}%**")
    st.dataframe(pd.DataFrame(json.loads(row["criteria_json"])).rename(
        columns={"name": "Criterion", "score": "Score (1-5)", "rationale": "Why"}), hide_index=True)
    for label, key in [("Strengths", "strengths"), ("Risks", "risks"), ("Suggested fix", "suggested_fix"),
                       ("Evidence the judge could NOT see", "missing_evidence")]:
        if row[key]:
            st.markdown(f"**{label}:** {row[key]}")
    if row["error"]:
        st.warning(f"Error: {row['error']}")


def tab_tasks(root: str):
    st.subheader("Task explorer (one run at a time)")
    default = os.path.join(root, "traces")
    if not os.path.isdir(default):
        default = os.path.join("output", "demo")
    folder = st.text_input("Folder with task JSON files", value=default)

    if not os.path.isdir(folder):
        st.error(f"Folder not found: {os.path.abspath(folder)}")
        return
    records = load_records(folder)
    if not records:
        st.info(f"No JSON records found in {os.path.abspath(folder)}. Run python run_demo.py or run_hybrid.py first.")
        return

    df = to_summary_df(records)
    c1, c2 = st.columns(2)
    min_score = c1.slider("Min overall score", 0, 100, 0)
    owner_filter = c2.text_input("Team contains (leave blank for all)")
    filtered = df[df["overall_score"] >= min_score]
    if owner_filter.strip():
        filtered = filtered[filtered["owner"].str.contains(owner_filter, case=False, na=False)]

    show_df(filtered, height=260)
    sel = st.selectbox("Select task", options=filtered["task_id"].tolist())
    if sel:
        rec = next((r for r in records if r.get("task_id") == sel), None)
        if rec:
            for title, key in [("Trace summary", "trace"), ("Scores", "scores"), ("ROI", "roi"),
                               ("Root cause analysis", "rca"), ("Ownership", "owner"),
                               ("Recommendation", "recommendation")]:
                st.markdown(f"**{title}**")
                st.json(rec.get(key, {}))
        else:
            st.warning("Selected task record could not be found")


def main():
    st.set_page_config(page_title="AI Agent ROI Dashboard", layout="wide")
    st.title("AI Agent ROI Dashboard")
    st.caption("Are AI helpers worth the money, and which team should fix their problems?")

    root = st.sidebar.text_input("Results folder", value=os.path.join("output", "hybrid"))
    st.sidebar.markdown(
        "Create the results with:  \n`python run_hybrid.py`  \n"
        "and add real data with  \n`--aidev-pr ... --aidev-commits ...`  \n"
        "LLM judge:  \n`python run_judge.py`"
    )

    t_real, t_sim, t_team, t_evid, t_judge, t_task = st.tabs(
        ["Real data (AIDev)", "Simulated agents (ROI)", "Which team should act",
         "Evidence & confidence", "LLM judge", "Task explorer"]
    )
    with t_real:
        tab_real(root)
    with t_sim:
        tab_simulated(root)
    with t_team:
        tab_teams(root)
    with t_evid:
        tab_evidence(root)
    with t_judge:
        tab_judge(root)
    with t_task:
        tab_tasks(root)


if __name__ == "__main__":
    main()
