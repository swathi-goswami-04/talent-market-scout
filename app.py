"""Streamlit UI that handles both pauses (clarifying questions + plan approval)."""
import os, json, uuid
import streamlit as st
from langgraph.types import Command

try:  # on Streamlit Cloud, secrets are provided via the dashboard
    for k in st.secrets:
        os.environ.setdefault(k, str(st.secrets[k]))
except Exception:
    pass

from scout.graph import build_graph

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎")
st.title("🔎 Talent Market Scout")
st.caption("Enter a hiring request. The agent may ask questions, shows its search plan for approval, then writes a market brief.")


@st.cache_resource
def get_graph():
    return build_graph()   # one MemorySaver shared across reruns


graph = get_graph()
ss = st.session_state
ss.setdefault("cfg", None)
ss.setdefault("result", None)


def invoke(payload):
    try:
        with st.spinner("Working..."):
            ss.result = graph.invoke(payload, ss.cfg)
    except Exception as e:
        ss.result = None
        st.error(f"The run failed: {type(e).__name__}: {e}")


with st.form("request"):
    role = st.text_input("Role", placeholder="Data Analyst")
    location = st.text_input("Location", placeholder="Bangalore")
    details = st.text_input("Optional details", placeholder="senior, remote ok, INR")
    start = st.form_submit_button("Start")

if start:
    if not role.strip() or not location.strip():
        st.warning("Please enter both a role and a location.")
    else:
        ss.cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
        invoke({"request": {"role": role, "location": location, "details": details}})

res = ss.result
if res and "__interrupt__" in res:
    payload = res["__interrupt__"][0].value
    if "questions" in payload:
        st.subheader("I need a bit more information")
        for i, q in enumerate(payload["questions"], 1):
            st.write(f"{i}. {q}")
        with st.form("answer"):
            ans = st.text_area("Your answer")
            ok = st.form_submit_button("Submit")
    else:
        st.subheader("Proposed search plan")
        st.json(payload["plan"])
        with st.form("approve"):
            ans = st.text_input("Describe a change, or leave blank to approve")
            ok = st.form_submit_button("Approve / apply change")
    if ok:
        invoke(Command(resume=ans))
        st.rerun()
elif res and "markdown" in res:
    st.markdown(res["markdown"])
    c1, c2 = st.columns(2)
    c1.download_button("Download JSON", json.dumps(res["brief"], indent=2), "brief.json")
    c2.download_button("Download Markdown", res["markdown"], "brief.md")
