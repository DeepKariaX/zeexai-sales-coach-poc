"""Structured-output contracts for the LLM stages. Every claim carries Evidence that is verified afterwards.
Fields a model may omit default to their most conservative value: an empty quote never verifies, confidence
"low" triggers human review, an empty evidence list cannot support "covered". Identity fields stay required."""
from typing import Literal

from pydantic import BaseModel, Field

Status = Literal["covered", "incomplete", "missed", "not_applicable"]
Role = Literal["sales_rep", "retailer", "other", "unknown"]
Level = Literal["high", "medium", "low"]


class Evidence(BaseModel):
    segment_id: str = Field("", description="Transcript segment id, e.g. S07")
    quote: str = Field("", description="Exact words copied from that segment, original script, no translation")


# ---------- Stage 2-4: conversation intelligence + checklist ----------
class SpeakerRole(BaseModel):
    speaker: str
    role: Role
    reason: str


class QA(BaseModel):
    question: str = Field(description="The question in English")
    asked_by: Role
    question_evidence: Evidence
    answer: str = Field("", description="English summary of the answer; empty string if unanswered")
    answer_evidence: list[Evidence] = []
    checklist_item_id: str = Field("", description="Related checklist item id or empty string")


class Fact(BaseModel):
    category: Literal["product_mention", "competitor_mention", "stock_info", "pricing", "scheme",
                      "objection", "commitment", "follow_up", "demand_signal"]
    entity: str = Field("", description="Product / brand / company name if any, else empty string")
    detail: str = Field(description="What was said, in English")
    speaker_role: Role = "unknown"
    evidence: list[Evidence] = []


class ChecklistAssessment(BaseModel):
    item_id: str
    status: Status
    rationale: str = ""
    retailer_response: str = Field("", description="What the retailer communicated for this item, English; empty if nothing")
    evidence: list[Evidence] = []
    confidence: Level = "low"


class Analysis(BaseModel):
    language_observed: str
    speaker_roles: list[SpeakerRole]
    visit_summary: str
    questions: list[QA]
    facts: list[Fact]
    checklist: list[ChecklistAssessment]


# ---------- Stage 5: coaching ----------
class Recommendation(BaseModel):
    checklist_item_id: str
    priority: Level
    observation: str = Field(description="What happened or was missed in this visit")
    recommendation: str = Field(description="Specific action for the next visit")
    suggested_question: str = Field(description="Exact question to ask next time, in the language of the conversation")
    suggested_question_en: str = Field("", description="English version of suggested_question")
    basis: Literal["evidence", "omission", "inference"] = "inference"
    evidence: list[Evidence] = []


class Strength(BaseModel):
    text: str
    evidence: list[Evidence] = []


class Coaching(BaseModel):
    overall_feedback: str
    strengths: list[Strength] = []
    recommendations: list[Recommendation]
    next_visit_focus: list[str] = Field(default=[], description="Checklist item ids to prioritise next visit")


# ---------- Gemini STT ----------
class STTSegment(BaseModel):
    speaker: str = Field(description="SPK_0, SPK_1, ... in order of first appearance")
    start_s: float
    end_s: float
    text: str


class STTResult(BaseModel):
    language_code: str = Field(description="BCP-47 code of the dominant language, e.g. hi-IN")
    segments: list[STTSegment]
