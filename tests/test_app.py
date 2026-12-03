from types import SimpleNamespace

from fastapi.testclient import TestClient
from google.genai import errors

from backend.gemini_service import (
    MAX_PDF_BYTES,
    GeminiConfigError,
    GeminiServiceError,
    GlossaryEntry,
    KeyFinding,
    PaperExplanation,
    explain_paper,
)
from backend.main import app, sessions

client = TestClient(app)

SAMPLE_PDF = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\ntrailer\n<< /Root 1 0 R >>\n%%EOF"


def _sample_explanation() -> PaperExplanation:
    return PaperExplanation(
        title="Sample Paper Title",
        one_line_summary="A concise one-line summary of the paper.",
        eli5_summary="Simple explanation for anyone.",
        problem_it_solves="Solves a clear research problem.",
        key_findings=[
            KeyFinding(finding="Finding 1", why_it_matters="It matters because X.")
        ],
        how_it_works=["Step 1", "Step 2", "Step 3"],
        glossary=[GlossaryEntry(term="Term", meaning="Simple meaning")],
        limitations=["Small dataset size."],
        real_world_impact="Could improve everyday workflows.",
        questions_to_ask=[
            "What was the sample size?",
            "How does this compare to prior work?",
            "What are the next steps?",
        ],
    )


def setup_function() -> None:
    sessions.clear()


def test_serves_frontend_index() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "PaperLens" in response.text


def test_rejects_non_pdf_extension() -> None:
    response = client.post(
        "/api/explain",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
        data={"language": "English", "level": "College student"},
    )
    assert response.status_code == 400
    assert "PDF" in response.json()["detail"]


def test_rejects_invalid_pdf_magic_bytes() -> None:
    response = client.post(
        "/api/explain",
        files={"file": ("fake.pdf", b"not actually a pdf", "application/pdf")},
        data={"language": "English", "level": "College student"},
    )
    assert response.status_code == 400
    assert "valid PDF" in response.json()["detail"]


def test_rejects_empty_pdf() -> None:
    response = client.post(
        "/api/explain",
        files={"file": ("empty.pdf", b"", "application/pdf")},
        data={"language": "English", "level": "College student"},
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_rejects_oversized_pdf() -> None:
    oversized = b"%PDF-1.4\n" + b"0" * (MAX_PDF_BYTES + 10)
    response = client.post(
        "/api/explain",
        files={"file": ("huge.pdf", oversized, "application/pdf")},
        data={"language": "English", "level": "College student"},
    )
    assert response.status_code == 413
    assert "20 MB" in response.json()["detail"]


def test_rejects_invalid_language_and_level() -> None:
    bad_lang = client.post(
        "/api/explain",
        files={"file": ("paper.pdf", SAMPLE_PDF, "application/pdf")},
        data={"language": "Punjabi", "level": "College student"},
    )
    assert bad_lang.status_code == 400

    bad_level = client.post(
        "/api/explain",
        files={"file": ("paper.pdf", SAMPLE_PDF, "application/pdf")},
        data={"language": "English", "level": "PhD"},
    )
    assert bad_level.status_code == 400


def test_accepts_professional_and_researcher_levels(monkeypatch) -> None:
    monkeypatch.setattr(
        "backend.main.explain_paper", lambda pdf, lang, lvl: _sample_explanation()
    )
    for level in ("Professional", "Researcher"):
        response = client.post(
            "/api/explain",
            files={"file": ("paper.pdf", SAMPLE_PDF, "application/pdf")},
            data={"language": "English", "level": level},
        )
        assert response.status_code == 200
        assert response.json()["level"] == level


def test_missing_api_key_returns_friendly_error(monkeypatch) -> None:
    def _raise_config(*args, **kwargs):
        raise GeminiConfigError("GEMINI_API_KEY is not set.")

    monkeypatch.setattr("backend.main.explain_paper", _raise_config)
    response = client.post(
        "/api/explain",
        files={"file": ("paper.pdf", SAMPLE_PDF, "application/pdf")},
        data={"language": "English", "level": "School student"},
    )
    assert response.status_code == 500
    assert "GEMINI_API_KEY" in response.json()["detail"]


def test_explain_and_ask_flow(monkeypatch) -> None:
    monkeypatch.setattr(
        "backend.main.explain_paper", lambda pdf, lang, lvl: _sample_explanation()
    )
    monkeypatch.setattr(
        "backend.main.ask_followup",
        lambda pdf, q, lang, lvl, history: f"[{lang}] Grounded answer based on Section 2 for: {q}",
    )

    explain_res = client.post(
        "/api/explain",
        files={"file": ("research.pdf", SAMPLE_PDF, "application/pdf")},
        data={"language": "Hindi", "level": "School student"},
    )
    assert explain_res.status_code == 200
    body = explain_res.json()
    assert body["title"] == "Sample Paper Title"
    assert len(body["questions_to_ask"]) == 3
    session_id = body["session_id"]
    assert session_id in sessions

    ask_res = client.post(
        "/api/ask",
        json={"session_id": session_id, "question": "What method did they use?"},
    )
    assert ask_res.status_code == 200
    ask_body = ask_res.json()
    assert "[Hindi]" in ask_body["answer"]
    assert len(sessions[session_id].history) == 2


def test_ask_unknown_session_returns_404() -> None:
    response = client.post(
        "/api/ask",
        json={"session_id": "nonexistent", "question": "Hello?"},
    )
    assert response.status_code == 404


def test_ask_empty_question_returns_400(monkeypatch) -> None:
    monkeypatch.setattr(
        "backend.main.explain_paper", lambda pdf, lang, lvl: _sample_explanation()
    )
    explain_res = client.post(
        "/api/explain",
        files={"file": ("research.pdf", SAMPLE_PDF, "application/pdf")},
        data={"language": "English", "level": "Non-technical adult"},
    )
    session_id = explain_res.json()["session_id"]

    response = client.post(
        "/api/ask",
        json={"session_id": session_id, "question": "   "},
    )
    assert response.status_code == 400


def test_rejects_wrong_content_type_even_with_pdf_extension() -> None:
    response = client.post(
        "/api/explain",
        files={"file": ("paper.pdf", SAMPLE_PDF, "text/plain")},
        data={"language": "English", "level": "College student"},
    )
    assert response.status_code == 400
    assert "content type" in response.json()["detail"].lower()


def test_retries_once_on_transient_429_and_succeeds(monkeypatch) -> None:
    attempts = {"count": 0}
    sample_json = _sample_explanation().model_dump_json()

    class FakeModels:
        def generate_content(self, **kwargs):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise errors.APIError(429, {"error": {"message": "rate limit"}})
            return SimpleNamespace(text=sample_json)

    monkeypatch.setattr("backend.gemini_service.time.sleep", lambda _: None)
    monkeypatch.setattr(
        "backend.gemini_service.get_client",
        lambda: SimpleNamespace(models=FakeModels()),
    )

    result = explain_paper(SAMPLE_PDF, "English", "College student")
    assert attempts["count"] == 2
    assert result.title == "Sample Paper Title"


def test_retries_once_on_invalid_json_then_succeeds(monkeypatch) -> None:
    attempts = {"count": 0}
    sample_json = _sample_explanation().model_dump_json()

    class FakeModels:
        def generate_content(self, **kwargs):
            attempts["count"] += 1
            if attempts["count"] == 1:
                return SimpleNamespace(text="{not valid json")
            return SimpleNamespace(text=sample_json)

    monkeypatch.setattr(
        "backend.gemini_service.get_client",
        lambda: SimpleNamespace(models=FakeModels()),
    )

    result = explain_paper(SAMPLE_PDF, "English", "College student")
    assert attempts["count"] == 2
    assert result.title == "Sample Paper Title"


def test_invalid_json_twice_returns_friendly_error(monkeypatch) -> None:
    class FakeModels:
        def generate_content(self, **kwargs):
            return SimpleNamespace(text="still broken")

    monkeypatch.setattr(
        "backend.gemini_service.get_client",
        lambda: SimpleNamespace(models=FakeModels()),
    )

    response = client.post(
        "/api/explain",
        files={"file": ("paper.pdf", SAMPLE_PDF, "application/pdf")},
        data={"language": "English", "level": "College student"},
    )
    assert response.status_code == 502
    assert "unexpected format" in response.json()["detail"].lower()


def test_timeout_retries_once_and_redacts_key(monkeypatch) -> None:
    attempts = {"count": 0}

    class FakeModels:
        def generate_content(self, **kwargs):
            attempts["count"] += 1
            raise TimeoutError("timed out")

    monkeypatch.setattr("backend.gemini_service.time.sleep", lambda _: None)
    monkeypatch.setattr(
        "backend.gemini_service.get_client",
        lambda: SimpleNamespace(models=FakeModels()),
    )

    response = client.post(
        "/api/explain",
        files={"file": ("paper.pdf", SAMPLE_PDF, "application/pdf")},
        data={"language": "English", "level": "College student"},
    )
    assert attempts["count"] == 2
    assert response.status_code == 504
    assert "timed out" in response.json()["detail"].lower()


def test_error_message_redacts_api_key(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "secret-test-key-12345")

    class FakeModels:
        def generate_content(self, **kwargs):
            raise RuntimeError("boom with key secret-test-key-12345")

    monkeypatch.setattr(
        "backend.gemini_service.get_client",
        lambda: SimpleNamespace(models=FakeModels()),
    )

    try:
        explain_paper(SAMPLE_PDF, "English", "College student")
        assert False, "Expected GeminiServiceError"
    except GeminiServiceError as exc:
        assert "secret-test-key-12345" not in str(exc)
        assert "[REDACTED]" in str(exc)


def test_session_store_caps_at_20_and_evicts_oldest(monkeypatch) -> None:
    monkeypatch.setattr(
        "backend.main.explain_paper", lambda pdf, lang, lvl: _sample_explanation()
    )
    created_ids = []
    for i in range(21):
        res = client.post(
            "/api/explain",
            files={"file": (f"paper_{i}.pdf", SAMPLE_PDF, "application/pdf")},
            data={"language": "English", "level": "College student"},
        )
        assert res.status_code == 200
        created_ids.append(res.json()["session_id"])

    assert len(sessions) == 20
    assert created_ids[0] not in sessions
    assert created_ids[-1] in sessions


def test_ask_accepts_language_level_and_browser_history(monkeypatch) -> None:
    monkeypatch.setattr(
        "backend.main.explain_paper", lambda pdf, lang, lvl: _sample_explanation()
    )
    captured = {}

    def _fake_ask(pdf, question, language, level, history):
        captured["language"] = language
        captured["level"] = level
        captured["history"] = history
        return "See Section 3."

    monkeypatch.setattr("backend.main.ask_followup", _fake_ask)

    explain_res = client.post(
        "/api/explain",
        files={"file": ("paper.pdf", SAMPLE_PDF, "application/pdf")},
        data={"language": "English", "level": "College student"},
    )
    session_id = explain_res.json()["session_id"]

    ask_res = client.post(
        "/api/ask",
        json={
            "session_id": session_id,
            "question": "What about its accuracy?",
            "language": "Hindi",
            "level": "Professional",
            "history": [
                {"role": "user", "text": "What dataset was used?"},
                {"role": "assistant", "text": "Section 2 lists ImageNet."},
            ],
        },
    )
    assert ask_res.status_code == 200
    assert ask_res.json()["language"] == "Hindi"
    assert ask_res.json()["level"] == "Professional"
    assert captured["language"] == "Hindi"
    assert captured["level"] == "Professional"
    assert len(captured["history"]) == 2

    bad_lang_res = client.post(
        "/api/ask",
        json={
            "session_id": session_id,
            "question": "Hello?",
            "language": "Punjabi",
            "level": "Professional",
        },
    )
    assert bad_lang_res.status_code == 400
