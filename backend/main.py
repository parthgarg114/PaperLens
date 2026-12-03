from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from backend.gemini_service import (
    ALLOWED_LANGUAGES,
    ALLOWED_LEVELS,
    MAX_PDF_BYTES,
    GeminiConfigError,
    GeminiServiceError,
    ask_followup,
    explain_paper,
    get_model_name,
)

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_INDEX = BASE_DIR / "frontend" / "index.html"
MAX_SESSIONS = 20
MAX_QUESTION_LENGTH = 2000


@dataclass
class PaperSession:
    pdf_bytes: bytes
    filename: str
    language: str
    level: str
    history: list[dict[str, str]] = field(default_factory=list)


# In-memory LRU store keyed by session_id (no database required)
sessions: OrderedDict[str, PaperSession] = OrderedDict()

app = FastAPI(title="PaperLens", version="1.0.0")


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected server error occurred. Please try again."},
    )


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    text: str


class AskRequest(BaseModel):
    session_id: str
    question: str
    language: str | None = None
    level: str | None = None
    history: list[ChatTurn] | None = None


def _save_session(session_id: str, session: PaperSession) -> None:
    if session_id in sessions:
        sessions.move_to_end(session_id)
    sessions[session_id] = session
    while len(sessions) > MAX_SESSIONS:
        sessions.popitem(last=False)


def _validate_pdf_upload(file: UploadFile, pdf_bytes: bytes) -> str:
    filename = (file.filename or "paper.pdf").strip()
    is_pdf_extension = filename.lower().endswith(".pdf")
    is_pdf_mime = (file.content_type or "").lower() in {
        "application/pdf",
        "application/x-pdf",
        "application/octet-stream",
        "",
    }

    if not is_pdf_extension and (file.content_type or "").lower() != "application/pdf":
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload a PDF (.pdf) file.",
        )

    if not is_pdf_mime:
        raise HTTPException(
            status_code=400,
            detail="Unsupported content type. Please upload a valid PDF (.pdf) file.",
        )

    if len(pdf_bytes) == 0:
        raise HTTPException(
            status_code=400,
            detail="The uploaded PDF file is empty.",
        )

    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise HTTPException(
            status_code=413,
            detail="File exceeds the 20 MB limit. Please upload a smaller PDF.",
        )

    if b"%PDF-" not in pdf_bytes[:1024]:
        raise HTTPException(
            status_code=400,
            detail="This file does not appear to be a valid PDF document.",
        )

    return filename


@app.get("/")
async def serve_frontend() -> FileResponse:
    if not FRONTEND_INDEX.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(FRONTEND_INDEX)


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "model": get_model_name()}


@app.post("/api/explain")
async def explain_endpoint(
    file: UploadFile = File(...),
    language: str = Form("English"),
    level: str = Form("College student"),
) -> dict:
    if language not in ALLOWED_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid language '{language}'. Choose one of: {', '.join(ALLOWED_LANGUAGES)}.",
        )
    if level not in ALLOWED_LEVELS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid reading level '{level}'. Choose one of: {', '.join(ALLOWED_LEVELS)}.",
        )

    pdf_bytes = await file.read(MAX_PDF_BYTES + 1)
    filename = _validate_pdf_upload(file, pdf_bytes)

    try:
        explanation = await run_in_threadpool(explain_paper, pdf_bytes, language, level)
    except GeminiConfigError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except GeminiServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    session_id = uuid.uuid4().hex
    _save_session(
        session_id,
        PaperSession(
            pdf_bytes=pdf_bytes,
            filename=filename,
            language=language,
            level=level,
        ),
    )

    return {
        "session_id": session_id,
        "filename": filename,
        "language": language,
        "level": level,
        **explanation.model_dump(),
    }


@app.post("/api/ask")
async def ask_endpoint(payload: AskRequest) -> dict[str, str]:
    session = sessions.get(payload.session_id)
    if session is None:
        raise HTTPException(
            status_code=404,
            detail="Paper session not found or expired. Please upload the PDF again.",
        )

    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Please enter a question.")
    if len(question) > MAX_QUESTION_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Question is too long (max {MAX_QUESTION_LENGTH} characters).",
        )

    language = payload.language or session.language
    level = payload.level or session.level
    if language not in ALLOWED_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid language '{language}'. Choose one of: {', '.join(ALLOWED_LANGUAGES)}.",
        )
    if level not in ALLOWED_LEVELS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid reading level '{level}'. Choose one of: {', '.join(ALLOWED_LEVELS)}.",
        )

    history = (
        [{"role": turn.role, "text": turn.text} for turn in payload.history[-6:]]
        if payload.history is not None
        else list(session.history[-6:])
    )

    sessions.move_to_end(payload.session_id)

    try:
        answer = await run_in_threadpool(
            ask_followup,
            session.pdf_bytes,
            question,
            language,
            level,
            history,
        )
    except GeminiConfigError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except GeminiServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    session.history.append({"role": "user", "text": question})
    session.history.append({"role": "assistant", "text": answer})
    if len(session.history) > 20:
        session.history = session.history[-20:]

    return {
        "session_id": payload.session_id,
        "language": language,
        "level": level,
        "answer": answer,
    }
