"""Typed graph state + Pydantic schemas for every LLM output."""
from __future__ import annotations
import operator
from typing import Annotated, Literal, TypedDict
from pydantic import BaseModel, Field


# ---------- LLM output schemas ----------
class ClarityCheck(BaseModel):
    clear: bool = Field(description="True if role AND location are specific enough to search.")
    questions: list[str] = Field(default_factory=list, max_length=3,
                                 description="1-3 targeted questions, only if not clear.")


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="2-4 job title variants to search.")
    location: str = Field(description="City/state/region string for the API; empty for whole country.")
    country: str = Field(description="Adzuna country code: in, us, gb, au, ca, de, fr, sg ...")
    max_days_old: int = Field(default=30, ge=1, le=180)
    target_postings: int = Field(default=100, ge=20, le=500)


class PostingTags(BaseModel):
    id: str
    relevant: bool = Field(description="Is this posting genuinely for the requested role?")
    skills: list[str] = Field(description="Canonical skill names, max 12, no soft-skill filler.")


class BatchResult(BaseModel):
    items: list[PostingTags]


class Insight(BaseModel):
    finding: str
    confidence: Literal["High", "Medium", "Low"]
    n_postings: int


class Recommendations(BaseModel):
    job_title: str
    salary_band: str
    top_skills: list[str]


class Outlook(BaseModel):
    label: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str


class Brief(BaseModel):
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: Outlook
    run_notes: list[str] = Field(default_factory=list)


# ---------- Graph state ----------
class ScoutState(TypedDict, total=False):
    request: dict                      # {role, location, details}
    questions: list[str]               # clarifying questions shown to user
    answers: str                       # user's reply at the pause
    qa_log: list[dict]                 # [{question(s), answer}] for run notes
    plan: dict                         # SearchPlan.model_dump()
    plan_feedback: str                 # user's reply at the plan-approval pause ('' = approved)
    plan_revisions: int                # edits applied so far (max 2)
    postings: list[dict]               # deduped raw postings
    retries: int                       # broaden attempts used (max 2)
    batch_results: Annotated[list, operator.add]   # fan-in from parallel Send workers
    stats: dict                        # computed numbers (python, not LLM)
    brief: dict                        # final Brief.model_dump()
    markdown: str
    notes: Annotated[list, operator.add]           # run notes accumulated by nodes
