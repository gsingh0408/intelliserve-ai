import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

PROJECT = Path(os.getenv("INTELLISERVE_HOME", "/content/drive/MyDrive/intelliserve-ai"))
API = os.getenv("INTELLISERVE_API_URL", "http://127.0.0.1:5000")
HEADERS = {"X-API-Key": os.getenv("INTELLISERVE_API_KEY", "")}
FEEDBACK = PROJECT / "data/feedback/reply_feedback.csv"

APPS = {"com.urbanclap.urbanclap": "Urban Company", "com.snabbit.customer": "Snabbit",
        "com.hometriangle.consumer": "HomeTriangle"}
APP_COLORS = {"Urban Company": "#257de0", "Snabbit": "#f47230", "HomeTriangle": "#00b894"}
CATEGORIES = ["pricing", "no_show", "service_quality", "booking", "support", "app", "vague"]
CAT_COLORS = dict(zip(CATEGORIES, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]))

st.set_page_config(page_title="IntelliServe AI", page_icon="📞", layout="wide")


# ---------- data (cached: loads once, not on every click) ----------
@st.cache_data(show_spinner="Loading reviews...")
def load_reviews():
    df = pd.read_parquet(PROJECT / "data/processed/reviews_clean.parquet")
    df["app"] = df["app_id"].map(APPS).fillna(df["app_id"])
    df["posted_at"] = pd.to_datetime(df["posted_at"])
    df["month"] = df["posted_at"].dt.to_period("M").dt.to_timestamp()
    df["replied_at"] = pd.to_datetime(df["replied_at"], errors="coerce")
    gap = (df["replied_at"] - df["posted_at"]).dt.total_seconds() / 3600
    df["reply_hours"] = gap.where(gap >= 0)          # negative gap = review edited after the reply
    return df


@st.cache_data(show_spinner="Classifying complaints...")
def classify_complaints(df):
    from intelliserve.classifier import load_model    # same model the API serves
    model = load_model()
    c = df[df["is_complaint"]].copy()
    proba = model.predict_proba(c["text_clean"].tolist())
    c["category"] = model.classes_[proba.argmax(axis=1)]
    c["confidence"] = proba.max(axis=1).round(3)
    return c


def call_api(path, payload):
    try:
        r = requests.post(API + path, json=payload, headers=HEADERS, timeout=120)
        data = r.json()
        if not r.ok:
            st.error(f"API error {r.status_code}: {data.get('error')}")
            return None, None
        return data, r.headers.get("X-Response-Time-ms")
    except requests.RequestException as e:
        st.error(f"Cannot reach the API at {API} - is it running? ({e.__class__.__name__})")
        return None, None


reviews = load_reviews()
complaints = classify_complaints(reviews)

# ---------- sidebar: API status + global filters ----------
with st.sidebar:
    st.title("📞 IntelliServe AI")
    try:
        ok = requests.get(API + "/health", timeout=3).ok
    except requests.RequestException:
        ok = False
    st.caption(("🟢 API online" if ok else "🔴 API offline") + f" · {API}")
    apps = st.multiselect("Apps", list(APP_COLORS), default=list(APP_COLORS))
    months = sorted(reviews["month"].dt.date.unique())
    start, end = st.select_slider("Months", options=months, value=(months[0], months[-1]),
                                  format_func=lambda d: d.strftime("%b %Y"))
    st.caption("Public Google Play reviews only. Reviewer names removed.")

in_range = lambda d: d[d["app"].isin(apps) & d["month"].dt.date.between(start, end)]
R, C = in_range(reviews), in_range(complaints)
if R.empty:
    st.warning("No reviews match the filters.")
    st.stop()

tab_overview, tab_explore, tab_agent, tab_policy = st.tabs(
    ["📊 Overview", "🔎 Complaint explorer", "🤖 Agent console", "📜 Policy Q&A"])

# ---------- tab 1: overview ----------
with tab_overview:
    replied = R[R["is_complaint"]]["reply_hours"]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Reviews", f"{len(R):,}")
    k2.metric("Complaint rate", f"{R['is_complaint'].mean():.1%}")
    k3.metric("Avg rating", f"{R['rating'].mean():.2f} ★")
    k4.metric("Complaints replied", f"{replied.notna().mean():.1%}")
    k5.metric("Median reply time", f"{replied.median():.1f} h" if replied.notna().any() else "-")

    by_app = (R.groupby("app").agg(reviews=("review_id", "count"), complaint_rate=("is_complaint", "mean"),
                                   avg_rating=("rating", "mean")).reset_index())
    rep = R[R["is_complaint"]].groupby("app")["reply_hours"].agg(
        reply_rate=lambda s: s.notna().mean(), median_reply_h="median").reset_index()
    by_app = by_app.merge(rep, on="app", how="left")

    # auto-generated insights: the "so what" for a manager
    worst = by_app.loc[by_app["complaint_rate"].idxmax()]
    top_cat = C["category"].value_counts(normalize=True)
    lines = [f"**{worst.app}** has the highest complaint rate: **{worst.complaint_rate:.1%}** of reviews."]
    if not top_cat.empty:
        lines.append(f"Most common complaint type: **{top_cat.index[0]}** ({top_cat.iloc[0]:.0%} of complaints).")
    slow = by_app.dropna(subset=["median_reply_h"])
    if len(slow) > 1:
        s = slow.loc[slow["median_reply_h"].idxmax()]
        lines.append(f"Slowest replies: **{s.app}**, median **{s.median_reply_h:.1f} h**, "
                     f"replying to {s.reply_rate:.0%} of complaints.")
    st.info("  \n".join(lines))

    left, right = st.columns(2)
    fig = px.bar(by_app, x="app", y="complaint_rate", color="app", color_discrete_map=APP_COLORS,
                 text_auto=".1%", category_orders={"app": list(APP_COLORS)}, title="Complaint rate by app", labels={"complaint_rate": "Complaint rate", "app": ""})
    fig.update_layout(showlegend=False, yaxis_tickformat=".0%")
    left.plotly_chart(fig, width="stretch")

    trend = R.groupby(["month", "app"])["is_complaint"].mean().reset_index(name="complaint_rate")
    fig = px.line(trend, x="month", y="complaint_rate", color="app", color_discrete_map=APP_COLORS, markers=True,
                  title="Monthly complaint rate", labels={"complaint_rate": "Complaint rate", "month": "", "app": "App"})
    fig.update_layout(yaxis_tickformat=".0%", hovermode="x unified")
    right.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)
    mix = C.groupby(["app", "category"]).size().reset_index(name="n")
    mix["share"] = mix["n"] / mix.groupby("app")["n"].transform("sum")
    fig = px.bar(mix, x="share", y="app", color="category", orientation="h", color_discrete_map=CAT_COLORS,
                 category_orders={"category": CATEGORIES, "app": list(APP_COLORS)}, title="What customers complain about (share of complaints)",
                 labels={"share": "Share", "app": "", "category": "Category"}, hover_data={"n": True})
    fig.update_layout(xaxis_tickformat=".0%", barmode="stack")
    left.plotly_chart(fig, width="stretch")

    fig = px.bar(by_app.dropna(subset=["median_reply_h"]), x="app", y="median_reply_h", color="app",
                 color_discrete_map=APP_COLORS, text_auto=".1f", category_orders={"app": list(APP_COLORS)}, title="Median hours to reply to a complaint",
                 labels={"median_reply_h": "Hours", "app": ""})
    fig.update_layout(showlegend=False)
    right.plotly_chart(fig, width="stretch")

    with st.expander("Table view"):
        st.dataframe(by_app.style.format({"complaint_rate": "{:.1%}", "avg_rating": "{:.2f}",
                                          "reply_rate": "{:.1%}", "median_reply_h": "{:.1f}"}),
                     width="stretch", hide_index=True)

# ---------- tab 2: complaint explorer ----------
with tab_explore:
    f1, f2, f3 = st.columns([2, 2, 1])
    cats = f1.multiselect("Category", CATEGORIES, default=CATEGORIES)
    keyword = f2.text_input("Keyword contains", placeholder="refund, late, rude ...")
    min_conf = f3.slider("Min confidence", 0.0, 1.0, 0.0, 0.05)
    view = C[C["category"].isin(cats) & (C["confidence"] >= min_conf)]
    if keyword:
        view = view[view["text_clean"].str.contains(keyword, case=False, regex=False)]
    st.caption(f"{len(view):,} complaints · predicted by the TF-IDF model "
               f"(confidence < 0.6 would be routed to the LLM / a human)")
    cols = ["app", "posted_at", "rating", "category", "confidence", "text_clean"]
    st.dataframe(view.sort_values("posted_at", ascending=False)[cols].head(500), width="stretch",
                 hide_index=True, column_config={"text_clean": st.column_config.TextColumn("complaint", width="large")})
    st.download_button("Download CSV", view[cols].to_csv(index=False), "complaints.csv", "text/csv")

# ---------- tab 3: agent console (human in the loop) ----------
with tab_agent:
    st.subheader("Analyse a complaint and draft a reply")
    text = st.text_area("Customer complaint", height=120,
                        placeholder="e.g. technician nahi aaya aur cancellation fee bhi kaat li")
    clicked = st.button("Analyse", type="primary")
    if clicked and len(text.strip()) < 3:
        st.warning("Please paste a complaint first.")
    elif clicked:
        with st.spinner("Calling the API..."):
            analysis, ms1 = call_api("/v1/analyze", {"text": text})
            draft, ms2 = call_api("/v1/reply", {"text": text})
        if analysis and draft:
            st.session_state.update(analysis=analysis, draft=draft, complaint=text, timings=(ms1, ms2))
            st.session_state.pop("decision", None)

    if "analysis" in st.session_state:
        a, d = st.session_state.analysis, st.session_state.draft
        clf, ins = a["classifier"], a["llm"]["insight"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Model category", clf["category"])
        c1.caption(f"{clf['confidence']:.0%} confidence")
        c2.metric("LLM category", ins["category"])
        c3.metric("Urgency", ins["urgency"].upper())
        c4.metric("Sentiment", ins["sentiment"])
        if clf["category"] != ins["category"] or clf["needs_review"]:
            st.warning("⚠️ Model and LLM disagree, or model confidence is low - check the category before routing.")
        st.markdown(f"**Summary:** {ins['summary']}  \n**Customer wants:** {', '.join(ins['customer_wants']) or '-'}"
                    f"  \n**Next action:** {ins['next_action']}")
        if a["llm"]["hallucination_flags"]:
            st.caption("Removed unsupported details: " + "; ".join(a["llm"]["hallucination_flags"]))

        st.markdown("#### Reply draft (edit before approving)")
        for issue in d["guardrail_issues"]:
            st.error(f"Guardrail: {issue}")
        final = st.text_area("Reply", d["reply"], height=180, label_visibility="collapsed")
        st.caption("Sources: " + (", ".join(d["sources"]) or "none") +
                   f" · analyse {st.session_state.timings[0]} ms, reply {st.session_state.timings[1]} ms")

        b1, b2, _ = st.columns([1, 1, 4])
        decision = "approved" if b1.button("✅ Approve") else "rejected" if b2.button("❌ Reject") else None
        if decision:
            row = pd.DataFrame([{"logged_at": datetime.now().isoformat(timespec="seconds"), "decision": decision,
                                 "complaint": st.session_state.complaint, "llm_category": ins["category"],
                                 "model_category": clf["category"], "draft": d["reply"], "final": final,
                                 "edited": final.strip() != d["reply"].strip(),
                                 "guardrail_issues": "; ".join(d["guardrail_issues"])}])
            FEEDBACK.parent.mkdir(parents=True, exist_ok=True)
            row.to_csv(FEEDBACK, mode="a", header=not FEEDBACK.exists(), index=False)
            st.session_state.decision = decision
        if st.session_state.get("decision"):
            st.success(f"Logged as **{st.session_state.decision}**. Nothing is sent to the customer automatically.")

    if FEEDBACK.exists():
        fb = pd.read_csv(FEEDBACK)
        st.caption(f"Feedback log: {len(fb)} drafts · {(fb['decision'] == 'approved').mean():.0%} approved · "
                   f"{fb['edited'].mean():.0%} edited before approval")

# ---------- tab 4: policy Q&A ----------
with tab_policy:
    q = st.text_input("Ask about the company policy", placeholder="Is a booking cancelled before confirmation charged?")
    asked = st.button("Ask")
    if asked and len(q.strip()) < 3:
        st.warning("Please type a question first.")
    elif asked:
        with st.spinner("Searching the policy documents..."):
            res, ms = call_api("/v1/policy/ask", {"question": q})
        if res:
            st.markdown(res["answer"])
            st.caption("Sources: " + (", ".join(res["sources"]) or "none") + f" · {ms} ms")
