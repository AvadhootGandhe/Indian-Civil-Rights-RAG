"""
app.py
Streamlit UI for the Civil Rights Act RAG assistant.
Run with:  streamlit run app.py
"""

import os
import sys

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from pipeline import RAGPipeline  # noqa: E402
from generate import DEFAULT_ROUTER_MODEL, DEFAULT_ANSWER_MODEL  # noqa: E402

st.set_page_config(
    page_title="1955 — RAG Assistant",
    page_icon="⚖️",
    layout="centered",
)

st.title("⚖️ 1955 — RAG Assistant")

with st.sidebar:
    st.header("⚙️ Settings")

    st.subheader("Model 1 — Router")
    router_model = st.text_input(
        "Router model (fast)",
        value=DEFAULT_ROUTER_MODEL,
        help="Classifies the query. Use a small, fast model.",
    )

    st.subheader("Model 2 — Answerer")
    answer_model = st.text_input(
        "Answer model (capable)",
        value=DEFAULT_ANSWER_MODEL,
        help="Generates grounded legal answers. Only runs for legal queries.",
    )

    st.divider()
    st.subheader("Retrieval")
    mode = st.selectbox("Mode", ["hybrid", "dense", "bm25"], index=0)
    use_rerank = st.checkbox("Cross-encoder reranking", value=True)
    final_k = st.slider("Chunks to retrieve", min_value=2, max_value=8, value=5)


@st.cache_resource(show_spinner="Loading indexes and models…")
def load_pipeline():
    return RAGPipeline()


try:
    rag = load_pipeline()
except Exception as e:
    st.error(
        f"Failed to load the pipeline: {e}\n\n"
        "Have you run `python src/ingest.py` and `python src/build_index.py` yet?"
    )
    st.stop()

st.caption(
    "⚠️ This is not legal advice. This tool provides information about the text of "
    "the Protection of Civil Rights Act, 1955 only. For real legal issues, consult a "
    "licensed advocate."
)

query = st.text_input(
    "Ask a question about the Protection of Civil Rights Act, 1955:",
    placeholder="e.g. Can a hotel refuse to serve me on grounds of untouchability?",
)

if st.button("Ask", type="primary") and query.strip():
    with st.spinner("Thinking…"):
        try:
            result = rag.answer(
                query,
                final_k=final_k,
                mode=mode,
                use_rerank=use_rerank,
                router_model=router_model,
                answer_model=answer_model,
            )
        except RuntimeError as e:
            st.error(str(e))
            st.stop()

    is_legal = result.get("is_legal", True)

    # ------------------------------------------------------------------
    # Off-topic / greeting — just show the router's reply, nothing else
    # ------------------------------------------------------------------
    if not is_legal:
        st.write(result["answer"])

    # ------------------------------------------------------------------
    # Legal query — show answer + citations only
    # ------------------------------------------------------------------
    else:
        if not result.get("in_scope", True):
            st.info("This question doesn't appear to be covered by the Act based on the retrieved sections.")

        st.subheader("Answer")
        st.write(result["answer"])

        conf = result.get("confidence", "low")
        conf_color = {"high": "green", "medium": "orange", "low": "red"}.get(conf, "gray")
        st.markdown(f"**Confidence:** :{conf_color}[{conf.upper()}]")

        if result.get("has_unverified_citation"):
            st.warning(
                "One or more citations below could not be verified against the source text. "
                "Treat this answer with caution."
            )

        citations = result.get("citations", [])
        if citations:
            st.subheader("Citations")
            for c in citations:
                status = c["status"]
                icon = {"verified": "✅", "verified_fuzzy": "🟡", "UNVERIFIED": "❌"}.get(status, "❔")
                with st.expander(f"{icon} Section {c['section']}"):
                    st.write(f"> {c['quoted_text']}")
