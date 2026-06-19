# Architecture Overview

## Final structure (4 modules)

```
index.html          Frontend chat UI
app.py              FastAPI: GET /, /health, POST /chat
pharmacy.py         RAG orchestration + Gemini + drug cards
retrieval.py        Hybrid search (FAISS + fuzzy) + CSV load + query parsing
build_index.py      Offline FAISS index builder
```

## Request flow

```
User → POST /chat → pharmacy_consult()
  → classify_query (price | substitute | info)
  → extract_drug_name + optional history follow-up
  → DrugRetrievalEngine.match_by_trade_name / find_substitutes
  → optional Gemini guidance
  → { response, medications[] }
```

## Data flow

```
egypt_drugs_cleaned_utf8.csv  → load_and_clean_csv() at startup
faiss.index                   → faiss.read_index() at startup
Query                         → encode (if ENABLE_SEMANTIC_SEARCH) → FAISS search
                             → rapidfuzz lexical search
                             → rerank + relevance gate
```

## Removed layers

- ElevenLabs subagent / workflow delegation
- Patient clinical assessment
- Emergency / allergy / pregnancy screening
- Separate context/grounding/cleaning modules (merged)
