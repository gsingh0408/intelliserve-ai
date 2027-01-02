import json, os, sys, time
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("INTELLISERVE_HOME", str(HERE))
try:                                            # Streamlit Cloud secret -> environment variable
    if not os.getenv("GEMINI_API_KEY") and "GEMINI_API_KEY" in st.secrets:
        os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass
from intelliserve import classifier, config  # noqa: E402

MAX_CHARS, SESSION_LLM_LIMIT, DAILY_LLM_LIMIT = 1000, 5, 250   # daily limit counts Gemini calls
USAGE = Path("/tmp/intelliserve_llm_usage.json")
GITHUB = "https://github.com/gsingh0408/intelliserve-ai"
APP_COLORS = {"Urban Company": "#257de0", "Snabbit": "#f47230", "HomeTriangle": "#00b894"}
CATEGORIES = ["pricing", "no_show", "service_quality", "booking", "support", "app", "vague"]
CAT_COLORS = dict(zip(CATEGORIES, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]))
EXAMPLES = ["Technician never came and they still charged me a cancellation fee. I want my money back.",
            "Professional asked for extra cash on top of the app price for the AC service.",
            "Cleaner left after 2 hours, half the kitchen still dirty. Very bad experience.",
            "App keeps crashing when I try to reschedule my booking.",
            "technician nahi aaya aur fee bhi kaat li, paisa wapas chahiye"]
LLM_READY = bool(os.getenv("GEMINI_API_KEY"))

st.set_page_config(page_title="IntelliServe AI", page_icon="📞", layout="wide")


def _usage():
    try:
        return json.loads(USAGE.read_text()) if USAGE.exists() else {}
    except (OSError, ValueError):
        return {}


def llm_allowed(cost=1):
    """Per-visitor and shared daily limits, so a public demo can't drain the API quota."""
    if st.session_state.get("llm_calls", 0) >= SESSION_LLM_LIMIT:
        return False, f"Demo limit reached ({SESSION_LLM_LIMIT} AI calls per visit). The free classifier still works."
    if _usage().get(str(date.today()), 0) + cost > DAILY_LLM_LIMIT:
        return False, "Today's shared demo limit is used up. Please try again tomorrow."
    return True, ""


def count_llm_call(cost=1):
    st.session_state["llm_calls"] = st.session_state.get("llm_calls", 0) + 1
    today = str(date.today())
    try:
        USAGE.write_text(json.dumps({today: _usage().get(today, 0) + cost}))
    except OSError:
        pass


@st.cache_data
def load_insights():
    d = HERE / "data"
    return (pd.read_csv(d / "insights_apps.csv"), pd.read_csv(d / "insights_monthly.csv"),
            pd.read_csv(d / "insights_category.csv"))


st.title("📞 IntelliServe AI — Customer Complaint Intelligence")
st.caption(f"Classify complaints, get AI insights and draft policy-based replies · Built by Gaurav Singh · [View code on GitHub]({GITHUB})")
if not LLM_READY:
    st.warning("AI features are off (no GEMINI_API_KEY secret). The classifier and insights still work.")

tab_try, tab_analyst, tab_policy, tab_insights, tab_about = st.tabs(
    ["🧪 Try a complaint", "💬 Ask the analyst", "📜 Policy Q&A", "📊 Insights", "ℹ️ About"])

with tab_try:
    pick = st.selectbox("Pick an example or write your own", ["(write my own)"] + EXAMPLES)
    text = st.text_area("Complaint", "" if pick == "(write my own)" else pick, height=110, max_chars=MAX_CHARS)
    c1, c2 = st.columns(2)
    do_classify = c1.button("Classify (free)", type="primary")
    do_ai = c2.button("Classify + AI insights + reply draft", disabled=not LLM_READY)
    if (do_classify or do_ai) and len(text.strip()) < 5:
        st.warning("Please enter a complaint of at least a few words.")
    elif do_classify or do_ai:
        t0 = time.time()
        res = classifier.classify(text)
        st.subheader(f"Category: `{res['category']}`")
        st.caption(f"{res['confidence']:.0%} confidence · {(time.time() - t0) * 1000:.0f} ms on CPU · TF-IDF + Logistic Regression")
        if res["needs_review"]:
            st.info("Low confidence: in production this complaint is routed to the LLM / a human for a second opinion.")
        st.dataframe(pd.DataFrame(res["top3"]), hide_index=True,
                     column_config={"confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=1)})
        if do_ai:
            ok, why = llm_allowed()
            if not ok:
                st.warning(why)
            else:
                from intelliserve import extraction, rag
                try:
                    with st.spinner("Gemini is analysing the complaint..."):
                        out = extraction.extract(text)
                        count_llm_call()
                    ins = out["insight"]
                    a, b, c = st.columns(3)
                    a.metric("LLM category", ins["category"])
                    b.metric("Urgency", ins["urgency"].upper())
                    c.metric("Sentiment", ins["sentiment"])
                    st.markdown(f"**Summary:** {ins['summary']}  \n**Customer wants:** {', '.join(ins['customer_wants']) or '-'}"
                                f"  \n**Next action for the agent:** {ins['next_action']}")
                    if out["hallucination_flags"]:
                        st.caption("Removed unsupported details: " + "; ".join(out["hallucination_flags"]))
                    with st.spinner("Drafting a policy-grounded reply..."):
                        d = rag.draft_reply(text)
                    st.markdown("#### Reply draft (a human agent must approve it)")
                    for issue in d["guardrail_issues"]:
                        st.error(f"Guardrail: {issue}")
                    st.text_area("Draft", d["reply"], height=150, label_visibility="collapsed")
                    st.caption("Sources: " + (", ".join(d["sources"]) or "none") + " · the DemoHome policy is fictional")
                except Exception:
                    st.error("The AI service is busy right now. Please try again in a minute.")

with tab_analyst:
    st.caption("A team of AI agents (planner → data agent + policy agent → writer → fact-checker) answers from "
               "**aggregated** review statistics and the **fictional** demo policy. It remembers the conversation, "
               "so follow-ups like *\"and for Snabbit?\"* work. One question = 1 of your AI calls.")
    if "analyst_chat" not in st.session_state:
        st.session_state.analyst_chat = []
    ex_cols = st.columns(3)
    examples = ["Which app has the highest complaint rate, and what is its main complaint category?",
                "Which app replies to complaints the slowest?",
                "What does the policy say if the professional does not arrive?"]
    picked = None
    for col, ex in zip(ex_cols, examples):
        if col.button(ex, width="stretch", disabled=not LLM_READY):
            picked = ex
    for m in st.session_state.analyst_chat:
        with st.chat_message(m["role"]):
            st.markdown(m["text"])
            if m.get("details"):
                with st.expander("How the team answered"):
                    st.markdown(m["details"])
    typed = st.chat_input("Ask about complaint rates, categories, reply times or the policy", disabled=not LLM_READY)
    question = typed or picked
    if question:
        ok, why = llm_allowed(cost=8)
        if not ok:
            st.warning(why)
        else:
            from intelliserve import analyst
            history = [{"role": m["role"], "text": m["text"]} for m in st.session_state.analyst_chat]
            try:
                with st.spinner("The agent team is working (planning, querying, writing, fact-checking)..."):
                    res = analyst.ask(question[:MAX_CHARS], history)
                count_llm_call(cost=res["calls"])
                status = "✅ approved by the fact-checker" if res["approved"] else "⚠️ not fully verified by the fact-checker"
                details = (f"**Understood as:** {res['standalone']}\n\n" + "\n".join(f"- {t}" for t in res["trace"]) +
                           f"\n\n**Evidence used:**\n" + "\n".join(f"- `[{e['id']}]` {e['source']}" for e in res["evidence"]) +
                           f"\n\n{status} · {res['calls']} AI calls")
                st.session_state.analyst_chat += [{"role": "user", "text": question},
                                                  {"role": "assistant", "text": res["answer"], "details": details}]
                st.rerun()
            except Exception:
                st.error("The AI service is busy right now. Please try again in a minute.")
    if st.session_state.analyst_chat and st.button("Clear conversation"):
        st.session_state.analyst_chat = []
        st.rerun()

with tab_policy:
    st.caption("Answers come only from a short **fictional** policy (DemoHome Services). Ask something it doesn't cover to see a refusal.")
    q = st.text_input("Question", placeholder="Will I be charged if the professional doesn't arrive?", max_chars=300)
    if st.button("Ask", disabled=not LLM_READY):
        ok, why = llm_allowed()
        if len(q.strip()) < 5:
            st.warning("Please type a question.")
        elif not ok:
            st.warning(why)
        else:
            from intelliserve import rag
            try:
                with st.spinner("Searching the policy..."):
                    r = rag.answer(q)
                    count_llm_call()
                st.markdown(r["answer"])
                st.caption("Sources: " + (", ".join(r["sources"]) or "none"))
            except Exception:
                st.error("The AI service is busy right now. Please try again in a minute.")
    with st.expander("Read the full demo policy"):
        st.markdown((HERE / "docs/demo_policy.md").read_text(encoding="utf-8"))

with tab_insights:
    apps, monthly, category = load_insights()
    st.caption("Aggregated from public Google Play reviews. Each app covers a different date window, shown under its name.")
    for col, row in zip(st.columns(len(apps)), apps.itertuples()):
        col.metric(row.app, f"{row.complaint_rate:.1%} complaints")
        col.caption(f"{row.avg_rating:.2f} ★ avg · {row.reviews:,} reviews · {row.first} to {row.last} · "
                    f"replies to {row.reply_rate:.0%} of complaints, median {row.median_reply_h:.1f} h")
    monthly["complaint_rate"] = monthly["complaints"] / monthly["reviews"]
    fig = px.line(monthly, x="month", y="complaint_rate", color="app", markers=True, color_discrete_map=APP_COLORS,
                  title="Monthly complaint rate", labels={"complaint_rate": "Complaint rate", "month": "", "app": "App"})
    fig.update_layout(yaxis_tickformat=".0%", hovermode="x unified")
    st.plotly_chart(fig, width="stretch")
    category["share"] = category["complaints"] / category.groupby("app")["complaints"].transform("sum")
    fig = px.bar(category, x="share", y="app", color="category", orientation="h", color_discrete_map=CAT_COLORS,
                 category_orders={"category": CATEGORIES, "app": list(APP_COLORS)},
                 title="What customers complain about (predicted by the classifier)",
                 labels={"share": "Share of complaints", "app": "", "category": "Category"})
    fig.update_layout(xaxis_tickformat=".0%")
    st.plotly_chart(fig, width="stretch")

with tab_about:
    st.markdown(f"""
**IntelliServe AI** is an end-to-end portfolio project: data collection → cleaning → labelling → ML and fine-tuned
transformers → Gemini LLM extraction → RAG with citations → LangGraph agent → Flask API → Streamlit → cloud deployment.

- Classifier: TF-IDF + Logistic Regression, 71.4% accuracy / 0.678 macro F1 on 297 human-adjudicated complaints.
- LLM output validated with Pydantic, with hallucination checks and reply guardrails. **Every reply is a draft for a human agent.**
- **Ask the analyst** is a LangGraph multi-agent team: a planner, a data agent (read-only SQL on aggregated statistics),
  a policy agent, a writer and a fact-checker, with conversation memory and dependency-aware planning.
- To fit the free hosting tier, this demo retrieves policy text with TF-IDF; the full project uses bge embeddings, ChromaDB and a cross-encoder reranker.
- The policy is **fictional**, and only aggregated statistics are shown. No review text is published.
- Limits: {SESSION_LLM_LIMIT} AI actions per visit, {DAILY_LLM_LIMIT} Gemini calls per day in total.

Code, notebooks and evaluation report: [{GITHUB}]({GITHUB})
""")
