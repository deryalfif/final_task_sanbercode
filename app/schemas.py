from enum import Enum

from pydantic import BaseModel, Field, field_validator


class ConfidenceLabel(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ReasonCode(str, Enum):
    ANSWERED = "answered"
    NO_RELEVANT_CONTEXT = "no_relevant_context"
    OUT_OF_SCOPE = "out_of_scope"
    PROMPT_INJECTION = "prompt_injection"
    GENERATION_ERROR = "generation_error"


class QuestionRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2_000)

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str) -> str:
        value = " ".join(value.split())
        if len(value) < 3:
            raise ValueError("Pertanyaan tidak boleh kosong")
        return value


class AnswerResponse(BaseModel):
    answer: str
    confidence_label: ConfidenceLabel
    reason_code: ReasonCode


class HealthResponse(BaseModel):
    status: str
    document_id: str
    active_chunks: int
