# Final Project Structure

```
Graduation_Project_Final/
├── app.py                          # FastAPI (42 LOC)
├── pharmacy.py                     # RAG orchestration (208 LOC)
├── retrieval.py                    # Hybrid search + data load (943 LOC)
├── build_index.py                  # Offline FAISS builder (57 LOC)
├── test_pharmacy.py                # Smoke tests (39 LOC)
├── index.html                      # Chat frontend
├── requirements.txt
├── Procfile
├── egypt_drugs_cleaned_utf8.csv    # 26,577 drugs
├── faiss.index                     # Precomputed embeddings
└── *.md                            # Audit reports
```

**Run:** `uvicorn app:app --host 0.0.0.0 --port 8000`

**Env:** `GEMINI_API_KEY` (optional), `ENABLE_SEMANTIC_SEARCH=true` (optional, needs RAM)
