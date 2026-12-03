# PaperLens

**Upload any research paper PDF and get a plain-language explanation anyone can understand — in your chosen language and reading level.**

> **Live App:** [https://paperlens-durp.onrender.com](https://paperlens-durp.onrender.com) • **Screenshots:** [View below](#screenshots) • **Demo Video:** [Watch on YouTube](https://youtu.be/5PCgY_a0i1Y)

---

## Screenshots

### Upload & Main Interface (Dark Mode)

![PaperLens dark-mode upload interface showing drag-and-drop PDF upload, language and reading level selectors, and Explain Paper button](docs/screenshots/home-dark.png)

### Language & Reading Level Options

| Language Selector | Reading Level Selector |
| --- | --- |
| ![Language dropdown showing English and Hindi](docs/screenshots/language-dropdown.png) | ![Reading level dropdown showing School student, College student, Non-technical adult, Professional, and Researcher](docs/screenshots/reading-level-dropdown.png) |

---

## Demo Video

- [Watch the PaperLens Demo on YouTube](https://youtu.be/5PCgY_a0i1Y)

---

## The Problem It Solves

Academic research papers are written for specialists: dense jargon, assumed background math, and multi-page methodology walls lock valuable discoveries away from students, non-technical readers, and busy practitioners outside the exact subfield. PaperLens turns any PDF research paper into a structured, grounded, plain-language breakdown in seconds — without inventing facts that aren't in the paper.

## Features

- **Drag-and-Drop PDF Upload**: Upload research papers up to 20 MB with client- and server-side validation (`content-type`, `%PDF-` header, empty/size checks).
- **Tailored Language & Reading Levels**: Generate explanations in **English** or **Hindi** across 5 reading levels (**School student**, **College student**, **Non-technical adult**, **Professional**, **Researcher**).
- **Structured Breakdown Cards**: Displays a one-line summary, ELI5 explanation, problem it solves, key findings (with why each matters), numbered how-it-works steps, glossary, limitations, and real-world impact.
- **Grounded Follow-Up Chat (`POST /api/ask`)**: Ask follow-up questions about the same uploaded paper using suggested question chips or custom prompts, keeping recent chat turns for context and citing paper sections where possible.
- **Export & Theme Support**: Copy the full summary to clipboard, download as a `.txt` file, and toggle between light and dark themes.
- **Resilient Error Handling**: Automatic 60-second request timeout, single automatic retry on transient `429`/`500`/`503` errors or malformed JSON, and an inline **Retry** button in the UI.

## Gemini Features Used

1. **Native PDF Understanding (`types.Part.from_bytes`)**: Sends raw PDF bytes directly to Gemini as an inline `application/pdf` part — preserving multi-column layout, equations, tables, and figures without brittle local text parsing.
2. **Long Context Processing**: Feeds full multi-page research papers together with structured instructions and conversational follow-up history in a single prompt window.
3. **Structured Output via JSON Schema (`response_mime_type` + `response_schema`)**: Enforces a strict Pydantic `PaperExplanation` schema in `types.GenerateContentConfig` so every response maps deterministically to UI cards.
4. **Multilingual Generation**: Translates and adapts technical explanations and follow-up answers naturally into **English** or **Hindi** (Devanagari script) tuned to the selected reading level.
5. **Grounded Follow-Up Q&A**: Re-attaches the session's PDF bytes on `POST /api/ask` with strict grounding rules instructing Gemini to cite sections/figures/tables and reply `"not stated in the paper"` rather than guessing.

## Tech Stack

- **Backend**: Python 3.11+, FastAPI, Uvicorn, Pydantic, `python-dotenv`
- **AI SDK**: Official `google-genai` Python SDK (`gemini-3.5-flash-lite` by default, configurable via `GEMINI_MODEL`)
- **Frontend**: Single-page `frontend/index.html` with vanilla JavaScript and Tailwind CSS via CDN (no build step)
- **Storage**: In-memory LRU session dictionary (capped at 20 sessions; no database or auth required)

## Setup & Run

1. **Clone / enter the project directory** and create a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Create `.env` from `.env.example`** and add your Google AI Studio API key:
   ```bash
   cp .env.example .env
   ```
   Edit `.env`:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```

4. **Run the app**:
   ```bash
   uvicorn backend.main:app --reload
   ```

5. Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

6. *(Optional)* Run tests:
   ```bash
   python -m pytest -v
   ```

## Deploy to Render

PaperLens includes a [`render.yaml`](render.yaml) Blueprint (configured as a single free-tier web service so the in-memory `sessions` LRU store in `backend/main.py` stays in one process):

1. Push your branch to GitHub (`main`).
2. Create a new **Blueprint** (or **Web Service**) in the [Render Dashboard](https://dashboard.render.com) pointing to this repository, or open:
   `https://render.com/deploy?repo=https://github.com/parthgarg114/PaperLens`
3. When prompted, enter your `GEMINI_API_KEY` environment variable and deploy. Render builds with `pip install -r requirements.txt`, starts `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`, and checks `/api/health`.

## Project Structure

```text
.
├── backend/
│   ├── __init__.py
│   ├── gemini_service.py   # google-genai client, Pydantic schema, retry/timeout & prompts
│   └── main.py             # FastAPI routes (/, /api/explain, /api/ask, /api/health) & LRU store
├── docs/
│   └── screenshots/        # README UI screenshots
├── frontend/
│   └── index.html          # Single-page Tailwind + vanilla JS UI (light/dark mode, cards, chat)
├── tests/
│   └── test_app.py         # FastAPI TestClient validation, retry, and session tests
├── .dockerignore
├── .env.example            # Environment variable template
├── .gitignore
├── Dockerfile              # Container image
├── render.yaml             # Render Blueprint configuration
├── requirements.txt        # Pinned Python dependencies
└── README.md
```

## 2-Minute Demo Script

1. **0:00–0:20 (Hook & Problem)**: Show a dense ML/science PDF paper and explain how hard it is for students or non-specialists to extract the core idea without spending an hour decoding jargon.
2. **0:20–0:50 (Upload & Structured Output)**: Drag and drop the PDF into PaperLens, choose **School student** (or **Non-technical adult**) and **English**, and click **Explain Paper**. Point out the rotating loading states and highlight how Gemini reads the raw PDF natively and returns guaranteed JSON cards (One-Line Summary, ELI5, Key Findings, How It Works, Glossary, Limitations).
3. **0:50–1:15 (Multilingual & Reading Levels)**: Switch language to **Hindi** and reading level to **Professional**, re-run, and show how both terminology and depth adapt cleanly.
4. **1:15–1:45 (Grounded Follow-Up Chat)**: Click one of the 3 generated **Suggested questions** chips, inspect the section-cited answer, and ask an out-of-scope question (e.g., *"What was the exact funding budget?"*) to demonstrate `"not stated in the paper"` grounding.
5. **1:45–2:00 (Polish & Wrap-Up)**: Toggle dark mode, click **Download .txt** / **Copy summary**, and summarize the Gemini capabilities used.

## Limitations

- **20 MB Inline PDF Cap**: Uses inline `types.Part.from_bytes` rather than the Gemini Files API, so PDFs larger than 20 MB are rejected.
- **In-Memory Sessions**: Uploaded PDFs and chat histories live in an in-memory LRU cache (max 20 sessions) and reset when the server restarts.
- **No Persistent Auth or Saved Library**: Designed for fast single-session comprehension; summaries are exported via copy or `.txt` download.

## Future Work

- Support PDFs larger than 20 MB via the Gemini Files API (`client.files.upload`).
- Stream follow-up chat answers token-by-token (`generate_content_stream`) for lower perceived latency.
- Add side-by-side PDF page previews synchronized with section citations in chat answers.
- Add a comparison mode to contrast two research papers on the same topic.
