# Hybrid Search Report

| Component | Implementation |
|-----------|----------------|
| Vector | FAISS IndexFlatIP on `combined` field |
| Keyword | rapidfuzz multi-scorer on name_ar, name_en, ingredient, combined |
| Fusion | Candidate merge + rerank weights (semantic + lexical + exact bonus) |
| Substitutes | Same ingredient profile + form + strength scan |

| Test | Result |
|------|--------|
| Trade name "panadol" | PASS — returns Panadol variants |
| POST /chat "panadol price" | PASS — 3 medication cards |
| Lexical-only mode | PASS — no online dependency |
| Semantic boost | Optional via ENABLE_SEMANTIC_SEARCH |

Fallback: if embed model unavailable, hybrid degrades to lexical + exact name matching (still functional).
