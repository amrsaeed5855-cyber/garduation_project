"""Smoke tests for pharmacy RAG (no FAISS embed model required)."""

import pandas as pd
import pytest

from retrieval import (
    DrugRetrievalEngine,
    classify_query,
    extract_drug_name,
)


def _sample_df():
    return pd.DataFrame([
        {"name_ar": "بانادول", "name_en": "Panadol 500mg 24 Tabs", "active_ingredient": "paracetamol 500mg",
         "combined": "panadol paracetamol", "price_egp": "25", "form_clean": "tablet", "dosage_clean": "500mg"},
        {"name_ar": "بروفين", "name_en": "Brufen 400mg", "active_ingredient": "ibuprofen 400mg",
         "combined": "brufen ibuprofen", "price_egp": "30", "form_clean": "tablet", "dosage_clean": "400mg"},
    ])


def test_extract_drug_name():
    assert extract_drug_name("panadol price") == "panadol"
    assert extract_drug_name("بديل augmentin") == "augmentin"


def test_classify_query():
    assert classify_query("سعر panadol") == "product_info"
    assert classify_query("بديل brufen") == "substitute"


def test_out_of_scope_booking():
    from pharmacy import detect_out_of_scope, OUT_OF_SCOPE_MESSAGES, pharmacy_consult
    assert detect_out_of_scope("عايز احجز موعد") == "booking"
    r = pharmacy_consult("عايز احجز موعد", [])
    assert r["medications"] == []
    assert "حجز" in r["response"]


def test_sanitize_strips_drug_blocks():
    from pharmacy import sanitize_grounded_response
    meds = [{"name_ar": "بانادول", "name_en": "Panadol", "price_egp": "25 جنيه", "row": 1, "active_ingredient": "paracetamol"}]
    raw = "ملاحظة مفيدة.\n💊 **دواء وهمي** (صف 99)\n25 جنيه"
    out = sanitize_grounded_response(raw, meds)
    assert "💊" not in out
    assert "صف 99" not in out


def test_hybrid_trade_search():
    eng = DrugRetrievalEngine(_sample_df(), None, "active_ingredient", lambda: None, False)
    rows = eng.match_by_trade_name("panadol", lambda r, i, q: None, max_results=2)
    assert rows and "panadol" in rows[0]["name_en"].lower()



@pytest.mark.skipif(not __import__("os").path.exists("egypt_drugs_cleaned_utf8.csv"), reason="needs dataset")
def test_live_search():
    from pharmacy import _engine, search_by_name
    assert _engine() is not None
    meds = search_by_name("panadol", max_results=2)
    assert meds
