"""LangGraph definition: nodes, routing, interrupt, checkpointer."""
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Send

from .analysis import compute_stats, confidence
from .llm import get_model, structured
from .state import (ScoutState, ClarityCheck, SearchPlan, BatchResult, Brief)
from .tools import search_jobs

MIN_POSTINGS = 30      # below this we broaden
MAX_RETRIES = 2
MAX_PLAN_EDITS = 2
BATCH_SIZE = 40


# ---------- Step 1-2: intake + clarify ----------
def intake(state: ScoutState):
    r = state["request"]
    return {"retries": 0, "notes": [f"Request: role={r.get('role')!r}, location={r.get('location')!r}, details={r.get('details')!r}"]}


def assess_clarity(state: ScoutState):
    sys = ("You triage hiring requests for a job-market tool. The request is CLEAR only if the role maps to one "
           "profession (e.g. 'Engineer' is NOT clear: software/civil/mechanical) and the location is a searchable "
           "place. Ask at most 3 short questions, only for what is truly missing. Optional details may be absent.")
    res = structured(ClarityCheck).invoke([SystemMessage(sys), HumanMessage(str(state["request"]))])
    return {"questions": [] if res.clear else res.questions[:3]}


def route_clarity(state: ScoutState):
    return "ask_user" if state.get("questions") else "plan_search"


def ask_user(state: ScoutState):
    # Graph pauses here. On resume, interrupt() returns the value passed to Command(resume=...)
    answer = interrupt({"questions": state["questions"]})
    answer = (answer or "").strip() if isinstance(answer, str) else str(answer)
    notes = [f"Asked: {state['questions']}", f"Answered: {answer or '(blank)'}"]
    if not answer:
        notes.append("Assumption: user gave no answer; used the most common interpretation of the request.")
    return {"answers": answer, "qa_log": [{"questions": state["questions"], "answer": answer}], "notes": notes}


# ---------- Step 3: plan + fetch ----------
def plan_search(state: ScoutState):
    ctx = f"Request: {state['request']}\nUser clarifications: {state.get('answers', 'none')}"
    plan = structured(SearchPlan).invoke([
        SystemMessage("Draft a job search plan. If the user's answer is vague, pick the most common "
                      "interpretation and keep going. Country must be an Adzuna code."),
        HumanMessage(ctx)])
    return {"plan": plan.model_dump(), "notes": [f"Search plan: {plan.model_dump()}"]}


def approve_plan(state: ScoutState):
    """Second pause: user approves the plan or describes an edit."""
    reply = interrupt({"plan": state["plan"]})
    reply = reply.strip() if isinstance(reply, str) else str(reply)
    approved = reply.lower() in ("", "y", "yes", "ok", "okay", "approve", "approved", "looks good", "go")
    if approved:
        return {"plan_feedback": "", "notes": ["Search plan approved by user."]}
    return {"plan_feedback": reply, "notes": [f"User requested plan edit: {reply}"]}


def route_plan_approval(state: ScoutState):
    if state.get("plan_feedback") and state.get("plan_revisions", 0) < MAX_PLAN_EDITS:
        return "revise_plan"
    return "fetch_postings"


def revise_plan(state: ScoutState):
    plan = structured(SearchPlan).invoke([
        SystemMessage("Apply the user's requested edits to the search plan. Change only what they asked for."),
        HumanMessage(f"Current plan: {state['plan']}\nUser edit request: {state['plan_feedback']}")])
    n = state.get("plan_revisions", 0) + 1
    return {"plan": plan.model_dump(), "plan_revisions": n, "notes": [f"Plan revised (edit {n}): {plan.model_dump()}"]}


def broaden(state: ScoutState):
    old = state["plan"]
    plan = structured(SearchPlan).invoke([
        SystemMessage("The previous search returned too few postings. Broaden it: add more title synonyms, "
                      "widen the location one level (city -> state/region -> country), and double max_days_old "
                      "(cap 180). Stay on the same profession."),
        HumanMessage(f"Request: {state['request']}\nPrevious plan: {old}")])
    n = state.get("retries", 0) + 1
    return {"plan": plan.model_dump(), "retries": n, "notes": [f"Broadened search (retry {n}): {plan.model_dump()}"]}


def fetch_postings(state: ScoutState):
    """Model decides the tool-call arguments; we execute them and dedupe."""
    plan = state["plan"]
    model = get_model().bind_tools([search_jobs])
    msg = model.invoke([
        SystemMessage("Call search_jobs once per title variant using the plan. Use pages so the total is "
                      "close to target_postings (50 per page)."),
        HumanMessage(f"Plan: {plan}")])
    seen = {(p["title"].lower(), p["company"].lower(), p["location"].lower()) for p in state.get("postings", [])}
    postings, notes = list(state.get("postings", [])), []
    ids = {p["id"] for p in postings}
    for call in msg.tool_calls:
        res = search_jobs.invoke(call["args"])
        if res.get("error"):
            notes.append(f"API issue for {call['args'].get('what')!r}: {res['error']}")
        for p in res["postings"]:
            key = (p["title"].lower(), p["company"].lower(), p["location"].lower())
            if p["id"] in ids or key in seen:
                continue
            ids.add(p["id"]); seen.add(key); postings.append(p)
    if not msg.tool_calls:
        notes.append("Model made no tool calls; no postings fetched.")
    notes.append(f"Fetched {len(postings)} unique postings so far.")
    return {"postings": postings, "notes": notes}


def route_after_fetch(state: ScoutState):
    n = len(state["postings"])
    if n < MIN_POSTINGS and state.get("retries", 0) < MAX_RETRIES:
        return "broaden"
    if n == 0:
        return "write_brief"
    ps = state["postings"]
    return [Send("analyse_batch", {"batch": ps[i:i + BATCH_SIZE], "role": state["request"].get("role", "")})
            for i in range(0, len(ps), BATCH_SIZE)]


# ---------- Step 4: analyse (parallel batches) ----------
def analyse_batch(payload: dict):
    docs = "\n\n".join(f"ID: {p['id']}\nTITLE: {p['title']}\nTEXT: {p['description']}" for p in payload["batch"])
    res = structured(BatchResult).invoke([
        SystemMessage("For each posting return: relevant (is it truly a posting for this role? exclude "
                      "unrelated roles/sales spam), and canonical technical/professional skills mentioned "
                      "(one canonical spelling, e.g. PostgreSQL not Postgres). Return every ID once."),
        HumanMessage(f"Target role: {payload['role']}\n\n{docs}")])
    return {"batch_results": [res.model_dump()]}


def aggregate(state: ScoutState):
    stats = compute_stats(state["postings"], state["batch_results"], state["plan"]["country"])
    return {"stats": stats}


# ---------- Step 5: brief ----------
def write_brief(state: ScoutState):
    stats = state.get("stats") or {"n_fetched": 0, "n_relevant": 0}
    notes = list(state.get("notes", []))
    if stats["n_relevant"] == 0:
        notes.append("No relevant postings found after all retries; no market claims are made.")
        brief = Brief(summary="Not enough postings were found to describe this market.", insights=[],
                      recommendations={"job_title": state["request"].get("role", ""), "salary_band": "n/a", "top_skills": []},
                      hiring_outlook={"label": "Competitive", "reason": "Insufficient data to judge."}, run_notes=notes)
    else:
        if state["stats"]["n_relevant"] < MIN_POSTINGS:
            notes.append(f"Only {stats['n_relevant']} relevant postings after {state.get('retries', 0)} broadening retries; "
                         "conclusions are limited.")
        brief = structured(Brief).invoke([
            SystemMessage(
                "Write a market brief for a client-facing CSM. Use ONLY the numbers in STATS; never invent figures. "
                "Each insight must cite n_postings taken from STATS (e.g. n_relevant, n_disclosed, a skill's n). "
                "Give 4-6 insights covering demand, pay, skills. hiring_outlook: Favourable (talent plentiful vs "
                "demand), Competitive (many employers chasing same profile), Hard to fill (scarce/high demand); "
                "one-line reason grounded in the stats. Salary band = p25-p75 with currency; say if pay is rarely disclosed."),
            HumanMessage(f"Request: {state['request']}\nClarifications: {state.get('answers', 'none')}\nSTATS: {stats}")])
        for ins in brief.insights:               # thresholds are enforced in code, not left to the LLM
            ins.confidence = confidence(ins.n_postings)
        brief.run_notes = notes
    d = brief.model_dump()
    return {"brief": d, "markdown": render_markdown(d, state["request"])}


def render_markdown(b: dict, req: dict) -> str:
    L = [f"# Talent Market Brief: {req.get('role')} — {req.get('location')}", "", "## Summary", b["summary"], "", "## Insights"]
    L += [f"- **[{i['confidence']}]** {i['finding']} _(n={i['n_postings']})_" for i in b["insights"]]
    r = b["recommendations"]
    L += ["", "## Recommendations", f"- Job title: **{r['job_title']}**", f"- Salary band: **{r['salary_band']}**",
          f"- Lead the JD with: {', '.join(r['top_skills'])}", "", "## Hiring outlook",
          f"**{b['hiring_outlook']['label']}** — {b['hiring_outlook']['reason']}", "", "## Run notes"]
    L += [f"- {n}" for n in b["run_notes"]]
    return "\n".join(L)


# ---------- Build ----------
def build_graph():
    g = StateGraph(ScoutState)
    for name, fn in [("intake", intake), ("assess_clarity", assess_clarity), ("ask_user", ask_user),
                     ("plan_search", plan_search), ("approve_plan", approve_plan), ("revise_plan", revise_plan), ("fetch_postings", fetch_postings), ("broaden", broaden),
                     ("analyse_batch", analyse_batch), ("aggregate", aggregate), ("write_brief", write_brief)]:
        g.add_node(name, fn)
    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_clarity")
    g.add_conditional_edges("assess_clarity", route_clarity, ["ask_user", "plan_search"])
    g.add_edge("ask_user", "plan_search")
    g.add_edge("plan_search", "approve_plan")
    g.add_conditional_edges("approve_plan", route_plan_approval, ["revise_plan", "fetch_postings"])
    g.add_edge("revise_plan", "approve_plan")
    g.add_conditional_edges("fetch_postings", route_after_fetch, ["broaden", "write_brief", "analyse_batch"])
    g.add_edge("broaden", "fetch_postings")
    g.add_edge("analyse_batch", "aggregate")
    g.add_edge("aggregate", "write_brief")
    g.add_edge("write_brief", END)
    return g.compile(checkpointer=MemorySaver())
