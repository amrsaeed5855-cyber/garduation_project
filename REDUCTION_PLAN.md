# Reduction Plan — Pharmacy RAG Assistant

## Current (9 Python modules, ~3,400 LOC)

| Module | LOC | Verdict |
|--------|-----|---------|
| rag_logic.py | 1358 | **DELETE** — clinical triage, ElevenLabs workflow, duplicate search orchestration |
| medication_context.py | 391 | **DELETE** — over-engineered conversation state machine |
| data_cleaning.py | 247 | **MERGE** → minimal startup in retrieval.py |
| trade_name_utils.py | 257 | **MERGE** → query helpers in retrieval.py |
| response_grounding.py | 57 | **MERGE** → 15 lines in pharmacy.py |
| test_retrieval.py | 266 | **REPLACE** → test_pharmacy.py (~60 LOC) |
| retrieval.py | 804 | **KEEP** (core hybrid + FAISS) |
| app.py | 55 | **SIMPLIFY** |
| build_index.py | 57 | **KEEP** |

## Remove entirely (features, not files)

- Patient assessment (age/sex/pregnancy/allergy/chronic)
- Emergency / red-flag escalation
- Ingredient safety screening (`INGREDIENT_SAFETY_RULES`)
- ElevenLabs delegation / workflow blocks / orchestrator return
- LLM entity pre-extraction (`llm_extract_query_entities` — extra Gemini call)
- Startup rerank auto-tuning (`tune_rerank_thresholds`)
- Symptom-treatment triage (keep one-line redirect only)
- Eval harness (already excluded)

## Target (4 Python modules, ~1,200 LOC)

```
app.py          FastAPI: /, /health, /chat
pharmacy.py     RAG orchestration + Gemini + drug cards
retrieval.py    Hybrid search + FAISS + query normalization + CSV load
build_index.py  Offline index builder
test_pharmacy.py
```

## Workflow preserved

1. User query → intent (price / substitute / info)
2. Drug name extraction (regex + aliases)
3. Hybrid retrieval (FAISS + fuzzy + rerank)
4. Substitute matching (same ingredient profile)
5. Optional Gemini guidance (fallback without API key)
6. JSON response + medication cards

## Expected reduction

- Files: 9 → 4 Python modules (-56%)
- LOC: ~3,400 → ~1,200 (-65%)
