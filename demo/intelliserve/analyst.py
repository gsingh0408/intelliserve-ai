"""Ask the analyst: a small multi-agent team for the public demo.

Privacy-safe by design: it only sees AGGREGATED statistics (no review text) and the fictional demo policy.
Supervisor (plan) -> data agent (read-only SQL on aggregates) and/or policy agent (TF-IDF RAG)
-> writer (cites [D1] / [P1]) -> critic (code check + LLM check), built with LangGraph.
"""
import operator
import re
import sqlite3
from functools import lru_cache
from typing import Annotated, List, Literal, Optional, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from . import config, llm, rag

CALLS = {"n": 0}

SCHEMA = """SQLite tables with AGGREGATED public Google Play review statistics (there is NO review text):
  apps(app TEXT, reviews INTEGER, complaint_rate REAL  -- share 0-1,
       avg_rating REAL, first TEXT 'YYYY-MM', last TEXT 'YYYY-MM',
       reply_rate REAL  -- share 0-1 of complaints that got a reply, median_reply_h REAL  -- median hours to reply)
  monthly(app TEXT, month TEXT 'YYYY-MM', reviews INTEGER, complaints INTEGER, avg_rating REAL)
  category(app TEXT, category TEXT, complaints INTEGER)
    -- categories: pricing, no_show, service_quality, booking, support, app, vague
App names: 'Urban Company', 'Snabbit', 'HomeTriangle'.
Definitions (always use these):
  complaint rate %   = ROUND(100.0 * complaint_rate, 1) from apps, or ROUND(100.0 * SUM(complaints) / SUM(reviews), 1) from monthly
  reply rate %       = ROUND(100.0 * reply_rate, 1) from apps
  category share %   = ROUND(100.0 * complaints / SUM(complaints) OVER (PARTITION BY app), 1) from category"""


def _text(prompt, generation_config=None):
    CALLS["n"] += 1
    return llm.call_gemini(prompt, generation_config)


def _structured(schema, prompt):
    for _ in range(2):
        raw = _text(prompt, {"response_mime_type": "application/json", "response_schema": schema})
        try:
            return schema.model_validate_json(raw)
        except Exception:
            continue
    raise ValueError(f"{schema.__name__}: invalid structured output")


@lru_cache(maxsize=1)
def _db():
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    d = config.PROJECT / "data"
    pd.read_csv(d / "insights_apps.csv").to_sql("apps", conn, index=False)
    pd.read_csv(d / "insights_monthly.csv").to_sql("monthly", conn, index=False)
    pd.read_csv(d / "insights_category.csv").to_sql("category", conn, index=False)
    return conn


def data_agent(task):
    sql = _text(f"""Write ONE SQLite SELECT query for this task.
{SCHEMA}
Rules: only SELECT; always include the computed metric as a column next to names; LIMIT 20; return only the SQL.
Task: {task}
SQL:""")
    sql = re.sub(r"^```(sql)?|```$", "", sql.strip(), flags=re.I).strip().rstrip(";")
    if not sql.lower().startswith(("select", "with")) or ";" in sql or \
            re.search(r"\b(insert|update|delete|drop|alter|attach|pragma|create)\b", sql, re.I):
        return [{"source": "statistics (blocked)", "text": "Query blocked: only a single SELECT is allowed."}]
    try:
        table = pd.read_sql(sql, _db()).head(20).to_string(index=False)
    except Exception as e:
        table = f"SQL error: {type(e).__name__}"
    return [{"source": "review statistics", "text": f"Query: {sql}\nResult:\n{table}"}]


def policy_agent(task):
    return [{"source": f"{h['source']} section {h['page']}", "text": h["text"][:700]} for h in rag.retrieve(task)]


AGENTS = {"data": data_agent, "policy": policy_agent}
PREFIX = {"data": "D", "policy": "P"}


class Step(BaseModel):
    agent: Literal["data", "policy"]
    task: str = Field(description="what this agent must find, in one sentence")
    uses_previous: bool = Field(default=False, description="true if it needs an earlier step's answer")


class Plan(BaseModel):
    in_scope: bool = Field(description="false if unrelated to home-services complaints, review statistics or the policy")
    steps: List[Step] = Field(default_factory=list, description="1-3 steps in order")


class Verdict(BaseModel):
    supported: bool = Field(description="every claim is backed by the cited evidence")
    complete: bool = Field(description="every part of the question is answered or clearly marked as not answerable")
    problems: List[str] = Field(default_factory=list)


def _evidence_text(evidence):
    return "\n\n".join(f"[{e['id']}] ({e['source']}) {e['text']}" for e in evidence) or "(no evidence)"


def _ids(items, prefix, n):
    return [{**e, "id": f"{prefix}{n}{chr(97 + j)}" if len(items) > 1 else f"{prefix}{n}"} for j, e in enumerate(items)]


class TeamState(TypedDict):
    question: str
    plan: Optional[Plan]
    evidence: Annotated[list, operator.add]
    draft: Optional[str]
    approved: bool
    problems: list
    revisions: int
    trace: Annotated[list, operator.add]


def supervisor(state):
    plan = _structured(Plan, f"""You plan work for an analytics team. Plan 1-3 steps, in order.
Agents:
- data: numbers from AGGREGATED review statistics of Urban Company, Snabbit and HomeTriangle:
  complaint rates, ratings, reply rates and times, monthly trends, complaint categories. It has NO review text.
- policy: rules in the demo company policy (booking, cancellation fees, no-show, refunds, re-work, damage, pricing, grievances).
Set uses_previous=true on a step that needs an earlier step's answer.
Set in_scope=false for questions unrelated to these topics (weather, sports, coding, jokes).
Question: {state["question"]}""")
    return {"plan": plan, "trace": [f"Plan: " + "; ".join(f"{s.agent} → {s.task}" + (" (after step 1)" if s.uses_previous else "")
                                                         for s in plan.steps[:3]) if plan.in_scope else "Plan: out of scope"]}


def fan_out(state):
    plan = state["plan"]
    if not plan.in_scope or not plan.steps:
        return "out_of_scope"
    first = [(i, s) for i, s in enumerate(plan.steps[:3]) if not s.uses_previous] or list(enumerate(plan.steps[:1]))
    return [Send("specialist", {"step": s.model_dump(), "n": i + 1}) for i, s in first]


def specialist(payload):
    step = payload["step"]
    items = _ids(AGENTS[step["agent"]](step["task"]), PREFIX[step["agent"]], payload["n"])
    return {"evidence": items, "trace": [f"{step['agent']} agent: {len(items)} evidence item(s)"]}


def dependent(state):
    evidence, new, trace = list(state["evidence"]), [], []
    done = {re.sub(r"\D", "", e["id"]) for e in evidence}
    for i, s in enumerate(state["plan"].steps[:3]):
        if not s.uses_previous or str(i + 1) in done:
            continue
        task = _text(f"""Rewrite this task so it names the specific app or item found in the evidence. Return only the task.
Evidence:
{_evidence_text(evidence + new)}
Task: {s.task}
Rewritten task:""")
        new += _ids(AGENTS[s.agent](task), PREFIX[s.agent], i + 1)
        trace.append(f"{s.agent} agent (after step 1): {task[:90]}")
    return {"evidence": new, "trace": trace}


def writer(state):
    fix = "\nA reviewer rejected your previous draft. Fix: " + "; ".join(state["problems"]) if state.get("problems") else ""
    draft = _text(f"""Answer the question using ONLY the evidence. Cite every fact with its ID like [D1] or [P2a].
Percentages: the statistics store shares as 0-1; present them as percentages. If part of the question is not covered
by the evidence, say so briefly (this demo has no individual review texts: mention that ONLY if the question asks for
example reviews). 2-5 sentences.{fix}
Evidence:
{_evidence_text(state["evidence"])}
Question: {state["question"]}
Answer:""")
    if not re.search(r"review|example|say|text", state["question"], re.I):   # drop an unasked "no review texts" note
        draft = re.sub(r"\s*[^.]*\breview texts?\b[^.]*\.(\s*\[[^\]]*\])?", "", draft, flags=re.I).strip()
    return {"draft": draft, "trace": [f"writer: draft {state.get('revisions', 0) + 1}"]}


def _cited(draft):
    return {c.strip() for grp in re.findall(r"\[([^\]]+)\]", draft) for c in grp.split(",")
            if re.fullmatch(r"[DP]\d+[a-z]?", c.strip())}


def critic(state):
    ids = {e["id"] for e in state["evidence"]}
    cited = _cited(state["draft"])
    problems = [f"cites [{c}] which does not exist" for c in sorted(cited - ids)]
    if state["evidence"] and not cited:
        problems.append("has no citations")
    v = _structured(Verdict, f"""You are a strict fact-checker. Check the draft against the evidence.
Evidence:
{_evidence_text(state["evidence"])}
Question: {state["question"]}
Draft: {state["draft"]}""")
    problems += v.problems
    ok = v.supported and v.complete and not problems[:len(problems) - len(v.problems)]
    return {"approved": ok, "problems": problems, "revisions": state.get("revisions", 0) + 1,
            "trace": ["critic: approved" if ok else "critic: sent back - " + "; ".join(problems)[:140]]}


def after_critic(state):
    return "done" if state["approved"] or state["revisions"] >= 2 else "revise"      # at most 1 rewrite (cost)


def out_of_scope(state):
    return {"draft": "I can only answer questions about the review statistics of these apps and the demo policy.",
            "approved": True, "trace": ["out of scope"]}


@lru_cache(maxsize=1)
def _team():
    g = StateGraph(TeamState)
    for name, fn in [("supervisor", supervisor), ("specialist", specialist), ("dependent", dependent),
                     ("writer", writer), ("critic", critic), ("out_of_scope", out_of_scope)]:
        g.add_node(name, fn)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", fan_out, ["specialist", "out_of_scope"])
    g.add_edge("specialist", "dependent")
    g.add_edge("dependent", "writer")
    g.add_edge("writer", "critic")
    g.add_conditional_edges("critic", after_critic, {"revise": "writer", "done": END})
    g.add_edge("out_of_scope", END)
    return g.compile()


def condense(question, history):
    """Memory: rewrite a follow-up ("and for Snabbit?") into a standalone question using the chat history."""
    if not history:
        return question
    convo = "\n".join(f"{m['role']}: {m['text'][:300]}" for m in history[-6:])
    q = _text(f"""Rewrite the user's latest message as ONE standalone question that makes sense without the conversation.
Resolve words like "it", "that", "they" to the TOPIC they refer to. Add an app name only if the latest message is about that app.
If it is already standalone, return it unchanged. Return only the question.
Conversation:
{convo}
Latest message: {question}
Standalone question:""")
    q = re.sub(r"^\s*standalone question:\s*", "", q, flags=re.I).strip() or question
    # guard: a policy question is about the (single) policy, so drop an app name the user did not type
    low = question.lower()
    if "polic" in q.lower() and not any(a in low for a in ["urban company", "snabbit", "hometriangle", "home triangle"]):
        q = re.sub(r"\s*\b(for|of|at|on|by)\s+(urban company|snabbit|hometriangle|home triangle)\b", "", q, flags=re.I)
        q = re.sub(r"\b(urban company|snabbit|hometriangle|home triangle)('s)?\s+", "", q, flags=re.I)
    return q


def ask(question, history=None):
    CALLS["n"] = 0
    standalone = condense(question, history or [])
    out = _team().invoke({"question": standalone, "evidence": [], "trace": [], "revisions": 0,
                          "approved": False, "problems": []})
    return {"standalone": standalone, "answer": out["draft"], "approved": out["approved"],
            "trace": out["trace"], "evidence": out["evidence"], "calls": CALLS["n"]}
