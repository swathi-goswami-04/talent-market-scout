# Talent Market Scout Agent

A human-in-the-loop LangGraph agent that turns a hiring request ("Data Analyst, Bangalore") into an
evidence-backed market brief using real Adzuna job postings.

## Graph
```
START → intake → assess_clarity ─(unclear)→ ask_user [interrupt] ─┐
                      └─(clear)────────────────────────────────→ plan_search → approve_plan [interrupt]
approve_plan ─(edit, max 2)→ revise_plan → approve_plan
             ─(approved)→ fetch_postings
fetch_postings ─(<30 postings & retries<2)→ broaden → fetch_postings
              ─(enough / retries used)→ analyse_batch ×N (Send, parallel) → aggregate → write_brief → END
              ─(zero postings)→ write_brief
```
- **State**: `ScoutState` (TypedDict) in `scout/state.py`. List fields written by parallel nodes use `operator.add` reducers.
- **Pause**: `interrupt()` in `ask_user`; resumed with `Command(resume=answer)` on the same `thread_id` (`MemorySaver`).
- **Second pause**: `approve_plan` shows the search plan; Enter approves, free text is applied by `revise_plan` (max 2 edits, then it proceeds). Broaden retries skip approval.
- **Tool calling**: `search_jobs` (`@tool`) is bound to the model, which chooses args per title variant.
- **Numbers come from Python** (`scout/analysis.py`): medians/quartiles, employer counts, per-posting skill counts with alias merging. The LLM only tags postings (relevance + skills) and writes prose from the computed stats.
- **Confidence** is set in code: High ≥ 50 postings, Medium 15–49, Low < 15.
- **Salary**: Adzuna-predicted salaries are excluded; values < 500 are treated as hourly (×2080); one currency per country.
- **Robustness**: API retries with backoff and partial results, LLM `.with_retry` and optional fallback model, batches of 40, zero-posting path.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # add LLM key + Adzuna app id/key
python main.py "Data Analyst" "Bangalore" --out samples/clear_run
python main.py "Engineer" "Texas" --out samples/ambiguous_run   # triggers the pause
```

## Known limitations
- Monthly salaries are not detected (only hourly vs annual). Skill extraction is limited to the 1,200-char snippet Adzuna returns.
- Relevance filter is LLM-judged and can misclassify adjacent titles.
- Hiring outlook is a judgement from posting volume and pay disclosure, not true candidate-supply data.
- MemorySaver is in-memory; a server restart loses paused runs.

## Web UI
```bash
streamlit run app.py
```
Handles both pauses (clarifying questions and plan approval). Deployed on Streamlit Community Cloud;
API keys are set in the app's Secrets settings, never in the repo.
