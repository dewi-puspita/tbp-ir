"""Minimal Streamlit UI for Evidence-Aware Sentiment & Emotion (NLP_IR.md §3 Serving).

Run:
  streamlit run app/frontend/streamlit_app.py
"""

from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.getenv("IR_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Evidence-Aware Sentiment & Emotion",
    page_icon="📝",
    layout="centered",
    initial_sidebar_state="collapsed",
)
st.title("Evidence-Aware Sentiment & Emotion")
st.caption("Klasifikasi sentimen & emosi ulasan aplikasi Bahasa Indonesia berbasis **B4 (Adaptive RAG)** + *Guardrails*.")

review_text = st.text_area(
    "Masukkan teks ulasan pengguna:",
    height=130,
    placeholder="Contoh: Aplikasinya sering force close setelah update, bikin kesal banget!",
)

if st.button("Analisis Ulasan", type="primary", use_container_width=True):
    if not review_text.strip():
        st.warning("Silakan masukkan teks ulasan terlebih dahulu.")
    else:
        with st.spinner("Memproses klasifikasi, retrieval, dan verifikasi evidence..."):
            try:
                r = requests.post(
                    f"{API_URL}/predict",
                    json={
                        "text": review_text.strip(),
                        "domain": "General",
                        "enable_guardrails": True,
                    },
                    timeout=180,
                )
                r.raise_for_status()
                res = r.json()
            except Exception as e:
                st.error(f"Gagal memanggil API: {e}")
                st.stop()

        if res.get("fallback_used"):
            st.error(f"**Fallback aktif:** {res.get('abstain_reason')}")
        elif res.get("abstain"):
            st.warning(f"**Abstain:** {res.get('abstain_reason')}")

        if res.get("guardrail_flags"):
            st.info("Guardrail flags: " + ", ".join(f"`{f}`" for f in res["guardrail_flags"]))

        col1, col2, col3 = st.columns(3)
        col1.metric("Sentiment", res["sentiment_label"])
        col2.metric("Emotion", res["emotion_label"])
        col3.metric("Confidence", f"{res['confidence']:.2f}")

        st.markdown(f"**Rationale:** {res.get('rationale', '-')}")
        st.caption(f"Guideline Version: `{res.get('guideline_version', 'v1.0')}` | Config: `{res.get('config_id', 'B4')}`")

        st.subheader("Evidence Spans")
        spans = res.get("evidence_spans", [])
        if spans:
            for sp in spans:
                badge = "Grounded" if sp.get("is_grounded_in_text") else "Ungrounded"
                st.markdown(f"- `{sp.get('target_dimension')}` → **\"{sp.get('evidence_text')}\"** *({sp.get('evidence_type')}, {badge})*")
        else:
            st.write("*(Tidak ada evidence span yang diekstrak)*")

        with st.expander("Log & Trace"):
            st.json(
                {
                    "request_id": res.get("request_id"),
                    "latency_ms": res.get("latency_ms"),
                    "prompt_tokens": res.get("prompt_tokens"),
                    "completion_tokens": res.get("completion_tokens"),
                    "retrieved_chunk_ids": res.get("retrieved_chunk_ids"),
                    "trace": res.get("trace"),
                }
            )
