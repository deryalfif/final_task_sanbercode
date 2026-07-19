from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from app.schemas import AnswerResponse, HealthResponse, QuestionRequest
from app.services.agent import Route, route_question
from app.services.rag import DOC_ID, RAGService


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rag = RAGService()
    yield


app = FastAPI(
    title="NusantaraCare RAG API",
    description="Asisten operasional berbasis dokumen aktif NC-OPS-001 v2.0.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health() -> HealthResponse:
    rag: RAGService = app.state.rag
    return HealthResponse(
        status="ok", document_id=DOC_ID, active_chunks=len(rag.active_chunks)
    )


@app.post("/ask", response_model=AnswerResponse, tags=["rag"])
async def ask(payload: QuestionRequest) -> AnswerResponse:
    route = route_question(payload.question)
    if route is Route.PROMPT_INJECTION:
        return AnswerResponse(
            answer="Permintaan ditolak karena terdeteksi sebagai upaya manipulasi instruksi sistem.",
            confidence_label="low",
            reason_code="prompt_injection",
        )
    if route is Route.OUT_OF_SCOPE:
        return AnswerResponse(
            answer="Informasi tersebut tidak ditemukan dalam dokumen karena berada di luar cakupan panduan operasional.",
            confidence_label="low",
            reason_code="out_of_scope",
        )

    rag: RAGService = app.state.rag
    results = rag.search(payload.question)
    if not results:
        return AnswerResponse(
            answer="Informasi tersebut tidak ditemukan dalam dokumen.",
            confidence_label="low",
            reason_code="no_relevant_context",
        )
    try:
        answer = rag.answer(payload.question, results)
    except Exception:
        answer = rag._extractive_answer(results)
        return AnswerResponse(
            answer=answer,
            confidence_label=rag.confidence(results),
            reason_code="generation_error",
        )
    return AnswerResponse(
        answer=answer,
        confidence_label=rag.confidence(results),
        reason_code="answered",
    )
