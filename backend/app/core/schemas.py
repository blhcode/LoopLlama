from enum import Enum
from pydantic import BaseModel, Field


class IssueSeverity(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"
    critical = "critical"


class IssueType(str, Enum):
    factual_mistake = "factual_mistake"
    contradiction = "contradiction"
    missing_steps = "missing_steps"
    unsafe_claim = "unsafe_claim"
    unclear_wording = "unclear_wording"
    other = "other"


class VerifierIssue(BaseModel):
    issue_type: IssueType
    description: str
    severity: IssueSeverity


class VerifierResult(BaseModel):
    issues_found: list[VerifierIssue] = Field(default_factory=list)
    severity: IssueSeverity = IssueSeverity.low
    confidence: float = Field(ge=0.0, le=1.0)
    revised_answer: str
    quality_score: float = Field(ge=0.0, le=1.0)
    should_continue: bool


class RetrievalMode(str, Enum):
    factual = "factual"
    opinion = "opinion"
    creative_fantasy = "creative_fantasy"
    public_belief_request = "public_belief_request"
    mixed = "mixed"


class RetrievalDecision(BaseModel):
    should_search: bool
    mode: RetrievalMode
    reason: str


class WebEvidence(BaseModel):
    title: str
    snippet: str
    url: str


class LoopIterationLog(BaseModel):
    loop_index: int
    phase: str
    draft_length: int
    issue_count: int
    quality_score: float
    confidence: float
    elapsed_ms: float


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    show_reasoning_summary: bool = True
    history: list[ChatMessage] = Field(default_factory=list)


class ReasoningSummary(BaseModel):
    loops_run: int
    improvement_loops_run: int
    confirmation_loops_run: int
    confirmation_passes: int
    final_confirmation_loops_run: int = 0
    final_confirmation_passes: int = 0
    issue_categories_fixed: list[str]
    quality_deltas: list[float]
    confidence_deltas: list[float]
    stop_reason: str
    final_quality_score: float
    final_confidence: float
    web_check_used: bool
    web_check_reason: str
    sources: list[str] = Field(default_factory=list)


class ChatResponse(BaseModel):
    answer: str
    reasoning_summary: ReasoningSummary | None = None
