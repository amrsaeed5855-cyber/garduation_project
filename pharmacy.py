"""Pharmacy RAG assistant: drug search, hybrid retrieval, optional LLM guidance."""

from __future__ import annotations

import os
import re
from threading import Lock
from typing import Any, Dict, List, Optional, Set

import faiss
import pandas as pd
import requests
from pydantic import BaseModel

from retrieval import (
    DrugRetrievalEngine,
    classify_query,
    extract_drug_name,
    extract_strengths,
    load_and_clean_csv,
    normalize_text,
)

CSV_PATH = os.getenv("EGYPT_DRUGS_CSV", "egypt_drugs_cleaned_utf8.csv")
FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH", "faiss.index")
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
ENABLE_SEMANTIC_SEARCH = os.getenv("ENABLE_SEMANTIC_SEARCH", "false").strip().lower() in ("1", "true", "yes")
CHAT_TIMEOUT_SEC = int(os.getenv("CHAT_TIMEOUT_SEC", "50"))
MAX_CARDS = 3

SYSTEM_PROMPT = """أنت صيدلي مصري عندك 15 سنة خبرة — مساعد صيدلة RAG (Pharmacy Subagent).

## دورك
- شرح استخدام، تحذيرات، وملاحظات دوائية.
- إجابات قصيرة بالعامية المصرية.
- البدائل والأسعار من بيانات الاسترجاع المرفقة فقط — لا تخترع منتجات.

## استفسارات المنتج (سعر / بديل / معلومات)
- لا تسأل عن سن أو حمل أو حساسية.
- لا تكتب أسماء تجارية أو أسعار أو مواد فعالة — البطاقات تعرضها.
- اكتب إرشادات وملاحظات فقط.

## ممنوع
- لا تشخّص أمراض.
- لا تقترح علاجاً للأعراض أو اختَر دواءً لحالة مرضية.
- لا تحجز مواعيد ولا تحوّل لطبيب مختص.
- لا تكتب بلوكات 💊 أو أرقام صفوف.
- لا تستخدم معرفة عامة عن أدوية غير موجودة في البيانات المسترجعة.

## رفض الطلبات خارج النطاق
- حجز / مواعيد / طوارئ / علاج أعراض → ارفض بلطف ووضّح أنك للبحث عن الأدوية من قاعدة البيانات فقط."""

OUT_OF_SCOPE_PATTERNS = {
    "booking": [
        r"حجز", r"موعد", r"appointment", r"book\s", r"احجز", r"عايز\s*موعد",
        r"ميعاد", r"كشف\s*عند", r"احجزلي",
    ],
    "referral": [
        r"تحويل\s*لدكتور", r"عايز\s*دكتور", r"طبيب\s*متخصص",
        r"specialist", r"referral",
    ],
    "symptom": [
        r"دواء ل", r"عاوز دواء", r"عايز دواء", r"علاج", r"للصداع", r"للكحة",
        r"للحرارة", r"للزكام", r"للألم", r"للام", r"للمغص", r"للاسهال",
        r"للإسهال", r"medicine for", r"treatment for",
    ],
    "emergency": [
        r"ضيق نفس شديد", r"ألم صدر", r"فقدان وعي", r"إغماء", r"تشنجات",
        r"نزيف", r"طوارئ", r"emergency",
    ],
}

OUT_OF_SCOPE_MESSAGES = {
    "booking": "حجز المواعيد مش من اختصاص مساعد الصيدلة — اسأل عن دواء بالاسم أو المادة الفعالة.",
    "referral": "التحويل لطبيب مختص خارج نطاق مساعد الصيدلة — اسأل عن معلومات دواء محدد.",
    "symptom": "اقتراح علاج للأعراض مش من نطاق البحث عن الأدوية — اذكر اسم الدواء أو المادة الفعالة.",
    "emergency": "🚨 فيه علامات خطر محتملة — ده خارج نطاق البحث عن الأدوية. روح لأقرب مكان رعاية فوراً.",
}

NOT_FOUND = "No medically appropriate result found in the database."
NO_SUBSTITUTE = "No medically appropriate substitute found with the same strength and dosage form."

# Lightweight response grounding (inline — no separate module)
_HALLUCINATED_DRUG_BLOCK = re.compile(
    r"(?:^|\n)\s*💊\s*\*\*.+?\*\*.*?(?:\(صف\s*\d+\)|\(row\s*\d+\)).*?(?=\n\s*💊|\n\s*---|\Z)",
    re.DOTALL | re.IGNORECASE,
)
_INLINE_DRUG_DETAILS = re.compile(
    r"(?:^|\n)\s*(?:💊|🔹)\s*\*\*.+?\*\*.*?(?=\n\s*(?:💊|🔹|💡|---)|\Z)",
    re.DOTALL,
)
_ROW_REF = re.compile(r"\(صف\s*\d+\)|\(row\s*\d+\)", re.IGNORECASE)
_PRICE_IN_TEXT = re.compile(r"\d+(?:\.\d+)?\s*(?:جنيه|egp|ج\.?م)", re.IGNORECASE)

_rag_lock = Lock()
index: Optional[faiss.Index] = None
embed_model: Optional[Any] = None
_embed_failed = False
retrieval_engine: Optional[DrugRetrievalEngine] = None
df = pd.DataFrame()
INGREDIENT_COL = "ingredient_clean"


def _load_gemini_keys() -> list:
    keys = []
    for name in ("GEMINI_API_KEY", "GEMINI_API_KEY_2", "GEMINI_API_KEY_3"):
        val = os.getenv(name, "").strip()
        if val:
            keys.append(val)
    return keys


GEMINI_KEYS = _load_gemini_keys()
_gemini_idx = 0


try:
    df, INGREDIENT_COL = load_and_clean_csv(CSV_PATH)
    print(f"[OK] CSV loaded: {len(df)} rows")
except Exception as exc:
    print(f"[ERR] CSV load failed: {exc}")

if os.path.isfile(FAISS_INDEX_PATH):
    try:
        index = faiss.read_index(FAISS_INDEX_PATH)
        print(f"[OK] FAISS index: {index.ntotal} vectors, dim={index.d}")
    except Exception as exc:
        print(f"[ERR] FAISS load failed: {exc}")


def get_embed_model() -> Optional[Any]:
    global embed_model, _embed_failed
    if not ENABLE_SEMANTIC_SEARCH or _embed_failed:
        return None
    if embed_model is not None:
        return embed_model
    try:
        from sentence_transformers import SentenceTransformer
        embed_model = SentenceTransformer(EMBED_MODEL_NAME)
        return embed_model
    except Exception as exc:
        print(f"[ERR] embed model: {exc}")
        _embed_failed = True
        return None


def _engine() -> Optional[DrugRetrievalEngine]:
    global retrieval_engine
    if retrieval_engine is None and not df.empty:
        retrieval_engine = DrugRetrievalEngine(
            df=df, index=index, ingredient_col=INGREDIENT_COL,
            get_embed_model=get_embed_model, enable_semantic=ENABLE_SEMANTIC_SEARCH,
        )
    return retrieval_engine


def _format_price(row: dict) -> str:
    raw = row.get("price_egp_raw") or row.get("price_egp", "")
    s = str(raw).strip()
    if not s or s.lower() in ("nan", "none", "0"):
        return "السعر غير متاح"
    try:
        return f"{float(s):g} جنيه"
    except (ValueError, TypeError):
        return s


def row_to_record(row: dict) -> dict:
    ai = row.get("active_ingredient") or row.get(INGREDIENT_COL, "")
    rec = {
        "row": row.get("row_id"),
        "name_ar": row.get("name_ar", ""),
        "name_en": row.get("name_en", ""),
        "active_ingredient": str(ai).strip(),
        "price_egp": _format_price(row),
        "dosage": str(row.get("dosage_clean") or row.get("dosage") or "").strip(),
        "usage": str(row.get("mechanism") or row.get("composition") or "").strip()[:200],
        "retrieval_score": row.get("retrieval_score"),
    }
    form = str(row.get("form_clean") or row.get("form") or "").strip()
    if form and form.lower() != "nan":
        rec["form"] = form
    return rec


def detect_out_of_scope(query: str) -> Optional[str]:
    norm = normalize_text(query)
    for reason, patterns in OUT_OF_SCOPE_PATTERNS.items():
        if any(re.search(p, norm) for p in patterns):
            return reason
    return None


def _allowed_price_numbers(medications: List[dict]) -> Set[str]:
    allowed: Set[str] = set()
    for med in medications:
        raw = str(med.get("price_egp") or "")
        m = re.search(r"(\d+(?:\.\d+)?)", raw.replace(",", ""))
        if m:
            allowed.add(m.group(1))
            allowed.add(f"{float(m.group(1)):g}")
    return allowed


def _strip_unknown_prices(text: str, medications: List[dict]) -> str:
    allowed = _allowed_price_numbers(medications)
    if not allowed:
        return text
    out = text
    for match in _PRICE_IN_TEXT.finditer(text):
        num = re.search(r"(\d+(?:\.\d+)?)", match.group())
        if num and num.group(1) not in allowed and f"{float(num.group(1)):g}" not in allowed:
            out = out.replace(match.group(), "[السعر في البطاقة]")
    return out


def sanitize_grounded_response(text: str, medications: List[dict]) -> str:
    """Remove LLM drug blocks, row refs, and prices not in retrieved records."""
    out = (text or "").strip()
    out = _HALLUCINATED_DRUG_BLOCK.sub("", out)
    out = _INLINE_DRUG_DETAILS.sub("", out)
    out = _ROW_REF.sub("", out)
    out = _strip_unknown_prices(out, medications)
    return re.sub(r"\n{3,}", "\n\n", out).strip()


def _compact_drug_summary(medications: List[dict]) -> str:
    lines = []
    for rec in medications[:8]:
        name = rec.get("name_ar") or rec.get("name_en") or "—"
        lines.append(
            f"- {name} (صف {rec.get('row', '?')}): {rec.get('active_ingredient', '')}, {rec.get('price_egp', '')}"
        )
    return "\n".join(lines) if lines else "(لا توجد نتائج)"


def _build_gemini_prompt(query: str, intent: str, medications: List[dict]) -> str:
    return (
        f"سؤال الصيدلية:\n{query.strip()}\n"
        f"نوع السؤال: {intent}\n\n"
        "بيانات من قاعدة الأدوية (للمرجعية — لا تكررها في النص، البطاقات تعرضها):\n"
        f"{_compact_drug_summary(medications)}\n\n"
        "اكتب إرشادات وملاحظات صيدلية قصيرة فقط."
    )


def _grounded_text(raw: Optional[str], medications: List[dict], fallback: str) -> str:
    if not raw:
        return fallback
    cleaned = sanitize_grounded_response(raw, medications)
    return cleaned or fallback


def _resolve_query(query: str, history: list) -> tuple[str, set]:
    drug = extract_drug_name(query)
    strengths = extract_strengths(query)
    if drug:
        return drug, strengths
    if history and re.match(r"^\s*\d", query.strip()):
        for msg in reversed(history):
            if msg.get("role") != "user":
                continue
            prev = extract_drug_name(msg.get("content", "")) or msg.get("content", "").strip()
            if prev and len(prev) >= 2:
                return prev, strengths | extract_strengths(msg.get("content", ""))
    return query.strip(), strengths


def search_by_name(name: str, max_results: int = MAX_CARDS, strengths: Optional[set] = None) -> List[dict]:
    eng = _engine()
    if eng is None or eng.empty:
        return []
    rows = eng.match_by_trade_name(
        name=name,
        row_filter=lambda _r, _i, _q: None,
        max_results=max_results + 2,
        query_strengths=strengths or set(),
        normalize_fn=normalize_text,
    )
    return [row_to_record(r) for r in rows[:max_results]]


def search_substitutes(query: str, max_results: int = MAX_CARDS) -> tuple[List[dict], List[dict]]:
    eng = _engine()
    if eng is None or eng.empty:
        return [], []
    drug = extract_drug_name(query) or query
    sources = eng.match_by_trade_name(drug, lambda _r, _i, _q: None, max_results=5, normalize_fn=normalize_text)
    if not sources:
        return [], []
    src = sources[0]
    subs = eng.find_substitutes(
        source_row=src, source_index=src.get("row_index", 0),
        row_filter=lambda _r, _i, _q: None, max_results=max_results,
    )
    return [row_to_record(src)], [row_to_record(r) for r in subs]


def call_gemini(user_text: str, history: list) -> Optional[str]:
    global _gemini_idx
    if not GEMINI_KEYS:
        return None
    messages = [{"role": "user" if m["role"] == "user" else "model", "parts": [{"text": m["content"]}]}
                for m in (history or [])[-8:]]
    messages.append({"role": "user", "parts": [{"text": user_text}]})
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": messages,
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 1024},
    }
    for attempt in range(len(GEMINI_KEYS)):
        key = GEMINI_KEYS[_gemini_idx]
        try:
            r = requests.post(url, headers={"Content-Type": "application/json", "x-goog-api-key": key},
                              json=payload, timeout=25)
            resp = r.json()
            if "error" in resp:
                _gemini_idx = (_gemini_idx + 1) % len(GEMINI_KEYS)
                continue
            parts = (resp.get("candidates") or [{}])[0].get("content", {}).get("parts") or []
            if parts and "text" in parts[0]:
                return parts[0]["text"].strip()
        except Exception:
            _gemini_idx = (_gemini_idx + 1) % len(GEMINI_KEYS)
    return None


def pharmacy_consult(query: str, history: list = None) -> dict:
    history = history or []

    scope = detect_out_of_scope(query)
    if scope:
        return {"response": OUT_OF_SCOPE_MESSAGES.get(scope, OUT_OF_SCOPE_MESSAGES["symptom"]), "medications": []}

    intent = classify_query(query)
    if intent == "symptom":
        return {"response": OUT_OF_SCOPE_MESSAGES["symptom"], "medications": []}

    drug, strengths = _resolve_query(query, history)

    if intent == "substitute":
        source, medications = search_substitutes(drug or query)
        if not source:
            return {"response": NOT_FOUND, "medications": []}
        all_records = source + medications
        if not medications:
            return {"response": NO_SUBSTITUTE, "medications": source}
        guidance = call_gemini(_build_gemini_prompt(query, "substitute", all_records), history)
        text = _grounded_text(guidance, all_records, "دي بدائل متاحة بنفس المادة الفعالة والشكل.")
        return {"response": text, "medications": medications}

    medications = search_by_name(drug or query, strengths=strengths)
    if not medications:
        return {"response": NOT_FOUND, "medications": []}

    guidance = call_gemini(_build_gemini_prompt(query, intent, medications), history)
    text = _grounded_text(guidance, medications, "دي البيانات المتاحة من قاعدة الأدوية المصرية.")
    return {"response": text, "medications": medications}


class ChatRequest(BaseModel):
    message: str
    history: list = []


class ChatResponse(BaseModel):
    response: str
    medications: list = []
