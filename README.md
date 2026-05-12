# DermaAid Showcase

DermaAid is an academic prototype for a mobile dermatology assistant that combines on-device image classification, cloud-based multi-agent RAG, and layered guardrails to reduce hallucination risk in AI-generated health information.

> Disclaimer: this project is a research and educational prototype. It is not a medical device and does not replace professional diagnosis.

## Highlights

- Android app with camera scan, auth flow, history, and offline TFLite fallback.
- FastAPI backend with multi-agent workflow for diagnosis, retrieval, critique, and safety validation.
- Retrieval-Augmented Generation pipeline using semantic retrieval and vector database integration.
- Guardrails for prompt injection, unsafe medical advice, low-confidence output, and grounding checks.
- Reflexion-style self-correction, semantic chunking, web-search fallback, and uncertainty utilities.
- Technical validation artifacts: 27/27 new-method unit tests passed and 15/15 stress-test SLO passed.

## Tech Stack

- Backend: Python, FastAPI, LangGraph-style orchestration, Pydantic
- AI/RAG: GPT-4o API integration, Qdrant vector database, semantic chunking, reranking
- Mobile: Android Kotlin, Retrofit, Room, Firebase, TensorFlow Lite
- Web: Next.js, TypeScript, Tailwind CSS
- Testing: Pytest, stress-test scripts, automated guardrail checks

## Repository Structure

```text
.
├── backend/       # FastAPI backend, agents, guardrails, services, tests
├── android-app/   # Android Kotlin app source
├── web-app/       # Next.js web prototype
└── docs/          # reports, stress-test dashboard, mobile audit notes
```

## Key Results

- New-method module tests: 27 passed, 0 failed.
- Stress test v3: 15/15 SLO passed.
- Adversarial prompt checks: 100% blocked in the documented stress scenario.
- Pipeline stress scenario: 100% success rate with documented latency and fallback metrics.

See `docs/GLADI_BERSIH_REPORT.md` and `docs/LAPORAN_IMPLEMENTASI_REVISI_3.md` for details.

## Local Setup

### Backend

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
uvicorn main:app --reload
```

Fill `.env` with your own API keys and service endpoints. Never commit `.env`.

### Android App

```bash
cd android-app
copy local.properties.example local.properties
```

Open the project in Android Studio. Add your own Firebase `google-services.json` if Firebase-backed features are needed.

### Web App

```bash
cd web-app
npm install
npm run dev
```

## Notes for Reviewers

Large assets, trained models, build outputs, local logs, `.env`, and Firebase config files are intentionally excluded from this showcase repository.
