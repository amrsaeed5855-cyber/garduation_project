import asyncio

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from pharmacy import (
    CHAT_TIMEOUT_SEC,
    ENABLE_SEMANTIC_SEARCH,
    ChatRequest,
    ChatResponse,
    _embed_failed,
    _rag_lock,
    df,
    index,
    pharmacy_consult,
)

app = FastAPI(title="Pharmacy RAG Assistant", description="Egyptian drug search and RAG")


@app.get("/", response_class=HTMLResponse)
def index():
    with open("index.html", encoding="utf-8") as f:
        return f.read()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "drug_count": len(df) if not df.empty else 0,
        "index_loaded": index is not None,
        "semantic_search": ENABLE_SEMANTIC_SEARCH and not _embed_failed,
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="message must not be empty")

    def _run():
        with _rag_lock:
            return pharmacy_consult(req.message, req.history)

    try:
        result = await asyncio.wait_for(asyncio.to_thread(_run), timeout=CHAT_TIMEOUT_SEC)
    except asyncio.TimeoutError:
        return ChatResponse(response="الطلب أخد وقت طويل — حاول تاني.")
    except Exception:
        return ChatResponse(response="مش قادر أكمّل الطلب — جرّب تاني.")

    return ChatResponse(**result)
