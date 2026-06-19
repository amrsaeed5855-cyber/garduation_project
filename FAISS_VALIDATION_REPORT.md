# FAISS Validation Report

| Check | Result |
|-------|--------|
| Index loads offline | PASS — 26,577 vectors, dim=384 |
| CSV row count match | PASS — 26,577 rows |
| Index rebuild | `python build_index.py` (requires sentence-transformers) |
| Runtime without embed model | PASS — lexical-only fallback when ENABLE_SEMANTIC_SEARCH=false |
| Semantic search | Requires ENABLE_SEMANTIC_SEARCH=true + RAM for PyTorch |
| Metadata mapping | Row index = DataFrame iloc index |

Model: `paraphrase-multilingual-MiniLM-L12-v2` (384-dim, IndexFlatIP, L2-normalized)
