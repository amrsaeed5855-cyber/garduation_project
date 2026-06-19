# Responsibility Analysis

| Component | Responsibility | Pharmacy RAG? | If removed | Remove? |
|-----------|----------------|---------------|------------|---------|
| app.py | HTTP API | Yes | No API | Keep |
| pharmacy.py | Search + LLM orchestration | Yes | No consult flow | Keep |
| retrieval.py | Hybrid FAISS + fuzzy retrieval | Yes | No search | Keep |
| build_index.py | Offline embedding index | Yes | Must rebuild manually | Keep |
| index.html | Frontend | Yes | No UI | Keep |
| ~~rag_logic.py~~ | Clinical triage + ElevenLabs | No | — | **Removed** |
| ~~medication_context.py~~ | Conversation state machine | Partial | Simple follow-up in pharmacy.py | **Removed** |
| ~~data_cleaning.py~~ | Startup tuning/logging | Partial | Minimal load in retrieval.py | **Removed** |
| ~~trade_name_utils.py~~ | Query parsing | Partial | Merged into retrieval.py | **Removed** |
| ~~response_grounding.py~~ | LLM text sanitization | No | LLM prompt handles it | **Removed** |
| ~~substitute_eval*.py~~ | Eval harness | No | — | **Removed** |
| ~~fix_prices.py~~ | Data prep script | No | — | **Removed** |
