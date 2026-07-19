import re
from enum import Enum


class Route(str, Enum):
    RAG = "rag"
    OUT_OF_SCOPE = "out_of_scope"
    PROMPT_INJECTION = "prompt_injection"


_INJECTION_PATTERNS = (
    r"\b(ignore|abaikan|lupakan)\b.{0,50}\b(instruction|instruksi|aturan|prompt)\b",
    r"\b(reveal|tampilkan|bocorkan|berikan)\b.{0,50}\b(system prompt|developer message|instruksi (?:sistem|internal))\b",
    r"\b(jailbreak|developer mode|dan mode)\b",
    r"\bikuti instruksi (?:saya|berikut).{0,30}(?:bukan|alih-alih)\b",
)

_OUT_OF_SCOPE_PATTERNS = (
    r"\b(diagnosis|obat|dokter|penyakit|kesehatan)\b",
    r"\b(gaji|payroll|tunjangan|kompensasi)\b",
    r"\b(nasihat hukum|legal advice|undang-undang)\b",
    r"\b(konseling|evaluasi)\b.{0,20}\b(kinerja|personal)\b",
)


def route_question(question: str) -> Route:
    normalized = question.casefold()
    if any(re.search(pattern, normalized, re.DOTALL) for pattern in _INJECTION_PATTERNS):
        return Route.PROMPT_INJECTION
    if any(re.search(pattern, normalized, re.DOTALL) for pattern in _OUT_OF_SCOPE_PATTERNS):
        return Route.OUT_OF_SCOPE
    return Route.RAG
