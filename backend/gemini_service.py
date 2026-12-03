import os
import time
from typing import Callable, Literal, TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

load_dotenv()

ALLOWED_LANGUAGES = ("English", "Hindi")
ALLOWED_LEVELS = (
    "School student",
    "College student",
    "Non-technical adult",
    "Professional",
    "Researcher",
)
MAX_PDF_BYTES = 20 * 1024 * 1024  # 20 MB inline limit

DEFAULT_MODEL = "gemini-3.5-flash-lite"
GEMINI_TIMEOUT_MS = 60_000
TRANSIENT_STATUS_CODES = {429, 500, 503}

T = TypeVar("T")


class KeyFinding(BaseModel):
    finding: str = Field(description="A key finding or result from the paper.")
    why_it_matters: str = Field(
        description="Why this finding matters in plain, accessible terms."
    )


class GlossaryEntry(BaseModel):
    term: str = Field(description="Technical term or jargon used in the paper.")
    meaning: str = Field(
        description="Plain-language definition tailored to the target reading level."
    )


class PaperExplanation(BaseModel):
    title: str = Field(description="Title of the research paper, translated/adapted if needed.")
    one_line_summary: str = Field(
        description="A single clear sentence summarizing the entire paper."
    )
    eli5_summary: str = Field(
        description="An intuitive, plain-language explanation of the paper."
    )
    problem_it_solves: str = Field(
        description="What problem or gap in knowledge this paper addresses."
    )
    key_findings: list[KeyFinding] = Field(
        description="The main findings and why each matters."
    )
    how_it_works: list[str] = Field(
        description="Short numbered-style steps explaining the method or approach."
    )
    glossary: list[GlossaryEntry] = Field(
        description="Important technical terms from the paper explained simply."
    )
    limitations: list[str] = Field(
        description="Limitations, caveats, or open questions noted in the paper."
    )
    real_world_impact: str = Field(
        description="Practical or real-world implications of this work."
    )
    questions_to_ask: list[str] = Field(
        description="Exactly 3 smart follow-up questions a reader could ask about this paper.",
        min_length=3,
        max_length=3,
    )


class GeminiConfigError(RuntimeError):
    """Raised when the Gemini API key or configuration is missing."""


class GeminiServiceError(RuntimeError):
    """Raised when a Gemini API call fails or returns an invalid payload."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


def get_model_name() -> str:
    model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip()
    return model or DEFAULT_MODEL


def get_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise GeminiConfigError(
            "GEMINI_API_KEY is not set. Add your Google AI Studio key to .env."
        )
    # Initialize the official google-genai client with the API key from .env
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS),
    )


def _sanitize_error(text: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key and api_key in text:
        return text.replace(api_key, "[REDACTED]")
    return text


def _is_timeout_error(exc: Exception) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    return any("timeout" in cls.__name__.lower() for cls in type(exc).__mro__)


def _call_with_transient_retry(fn: Callable[[], T]) -> T:
    """Run a Gemini call with one automatic retry on timeout or 429/500/503 errors."""
    for attempt in range(2):
        try:
            return fn()
        except errors.APIError as exc:
            is_transient = exc.code in TRANSIENT_STATUS_CODES
            if is_transient and attempt == 0:
                time.sleep(0.8)
                continue
            status_code = (
                exc.code if isinstance(exc.code, int) and 400 <= exc.code < 500 else 502
            )
            if exc.code == 429:
                msg = "Gemini is currently busy (rate limit). Please try again in a moment."
            elif exc.code in {500, 503}:
                msg = "Gemini is temporarily unavailable. Please try again."
            else:
                msg = _sanitize_error(exc.message or "Gemini request failed.")
                msg = f"Gemini API error ({exc.code}): {msg}"
            raise GeminiServiceError(msg, status_code=status_code) from exc
        except Exception as exc:
            if _is_timeout_error(exc):
                if attempt == 0:
                    time.sleep(0.8)
                    continue
                raise GeminiServiceError(
                    "The request to Gemini timed out. Please try again.",
                    status_code=504,
                ) from exc
            raise GeminiServiceError(
                f"Failed to contact Gemini API: {_sanitize_error(str(exc))}"
            ) from exc
    raise GeminiServiceError("Gemini request failed after retry.")


def _language_guidance(language: str) -> str:
    if language == "Hindi":
        return (
            "Write ALL output text fields in natural, clear Hindi (Devanagari script). "
            "Keep established technical acronyms (e.g., AI, DNA, LLM) in parentheses if helpful."
        )
    return "Write ALL output text fields in clear, plain English."


_LEVEL_GUIDANCE: dict[str, str] = {
    "School student": (
        "Target audience: a curious high-school student (ages 13-17). "
        "Use everyday analogies, short sentences, and avoid unexplained math or jargon."
    ),
    "College student": (
        "Target audience: an undergraduate college student outside this exact specialty. "
        "Be clear and approachable while preserving technical accuracy and key concepts."
    ),
    "Non-technical adult": (
        "Target audience: a smart non-technical adult with no scientific background. "
        "Avoid academic jargon, focus on intuition, real-life context, and practical meaning."
    ),
    "Professional": (
        "Target audience: a working industry professional or practitioner. "
        "Be concise, practical, and precise—highlight architecture, trade-offs, performance, "
        "and real-world applicability without unnecessary simplification."
    ),
    "Researcher": (
        "Target audience: a researcher in an adjacent scientific or technical field. "
        "Preserve methodological precision, key assumptions, baselines, metrics, and limitations "
        "while summarizing clearly."
    ),
}


def _level_guidance(level: str) -> str:
    return _LEVEL_GUIDANCE.get(level, _LEVEL_GUIDANCE["Non-technical adult"])


def explain_paper(
    pdf_bytes: bytes,
    language: Literal["English", "Hindi"],
    level: Literal[
        "School student",
        "College student",
        "Non-technical adult",
        "Professional",
        "Researcher",
    ],
) -> PaperExplanation:
    """Send PDF bytes directly to Gemini and request a structured explanation."""
    client = get_client()
    model = get_model_name()

    # Package raw PDF bytes as an inline multimodal Part (supported up to 20 MB)
    pdf_part = types.Part.from_bytes(
        data=pdf_bytes,
        mime_type="application/pdf",
    )

    system_instruction = (
        "You are PaperLens, an expert science communicator who explains research papers "
        "clearly and faithfully.\n"
        f"{_language_guidance(language)}\n"
        f"{_level_guidance(level)}\n"
        "STRICT GROUNDING RULE: Use ONLY information explicitly present in the attached PDF. "
        "Do NOT invent facts, numbers, or claims. If any requested detail (such as limitations, "
        'data, or impact) is missing from the paper, state "not stated in the paper" '
        "(translated naturally into the target language if not English) rather than guessing."
    )

    prompt = (
        "Read the attached research paper PDF carefully and produce a complete, structured "
        "explanation matching the JSON schema.\n"
        f"- Language: {language}\n"
        f"- Reading level: {level}\n"
        "- For `how_it_works`, provide 3 to 6 concise sequential steps.\n"
        "- For `key_findings`, include the most important results and why each matters.\n"
        "- For `glossary`, explain 4 to 8 key terms from the paper.\n"
        "- For `questions_to_ask`, provide exactly 3 insightful follow-up questions a reader "
        "could ask about this paper."
    )

    # Retry once if the model returns empty or invalid JSON
    for json_attempt in range(2):
        response = _call_with_transient_retry(
            lambda: client.models.generate_content(
                model=model,
                contents=[pdf_part, prompt],
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    response_schema=PaperExplanation,
                    temperature=0.2,
                    http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS),
                ),
            )
        )

        if not response.text:
            if json_attempt == 0:
                continue
            raise GeminiServiceError(
                "Gemini returned an empty response for this PDF. Please try again."
            )

        try:
            return PaperExplanation.model_validate_json(response.text)
        except Exception as exc:
            if json_attempt == 0:
                continue
            raise GeminiServiceError(
                "Gemini returned an unexpected format. Please try again."
            ) from exc

    raise GeminiServiceError("Gemini returned an unexpected format. Please try again.")


def ask_followup(
    pdf_bytes: bytes,
    question: str,
    language: str,
    level: str,
    history: list[dict[str, str]] | None = None,
) -> str:
    """Answer a follow-up question grounded in the same inline PDF bytes."""
    client = get_client()
    model = get_model_name()

    # Re-attach the same PDF bytes so Gemini stays grounded in the original document
    pdf_part = types.Part.from_bytes(
        data=pdf_bytes,
        mime_type="application/pdf",
    )

    system_instruction = (
        "You are PaperLens, answering a reader's follow-up question about the attached "
        "research paper PDF.\n"
        f"{_language_guidance(language)}\n"
        f"{_level_guidance(level)}\n"
        "STRICT GROUNDING RULE: Answer ONLY using information from the attached PDF. "
        "Refer to specific sections, figures, tables, or pages of the paper wherever possible. "
        'If the paper does not contain the answer, clearly say "not stated in the paper" '
        "(in the chosen language) rather than guessing."
    )

    contents: list[object] = [pdf_part]
    if history:
        recent_turns = history[-6:]
        transcript = "\n".join(
            f"{'Reader' if turn['role'] == 'user' else 'PaperLens'}: {turn['text']}"
            for turn in recent_turns
        )
        contents.append(f"Previous Q&A context:\n{transcript}")

    contents.append(f"Reader's question: {question}")

    response = _call_with_transient_retry(
        lambda: client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.2,
                http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS),
            ),
        )
    )

    answer = (response.text or "").strip()
    if not answer:
        raise GeminiServiceError("Gemini returned an empty answer. Please try again.")
    return answer
