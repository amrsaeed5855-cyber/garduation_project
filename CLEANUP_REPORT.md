# Cleanup Report

## Reduction executed

| Metric | Before | After | Change |
|--------|--------|-------|--------|
| Python modules | 9 | 5 | **-44%** |
| Python LOC | ~3,400 | ~1,289 | **-62%** |
| Deleted files | — | 6 modules | rag_logic, medication_context, data_cleaning, trade_name_utils, response_grounding, test_retrieval |

## Features removed

- Clinical triage (pregnancy, allergy, chronic disease, emergency)
- ElevenLabs workflow / delegation / orchestrator escalation
- LLM entity pre-extraction (extra Gemini call)
- Startup rerank auto-tuning
- Eval harness and data-prep scripts

## Features preserved

- Drug search by trade name
- Hybrid retrieval (FAISS + fuzzy)
- Substitute matching
- Optional Gemini guidance
- Frontend + REST API

## Verification

- `pytest test_pharmacy.py` — PASS
- `POST /chat` panadol price — 3 medications
- FAISS 26,577 vectors loaded
