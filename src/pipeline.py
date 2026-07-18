"""
pipeline.py
Wires the full two-model pipeline together:

  query
    │
    ├─[Model 1: Router] route_query()
    │     ├─ is_legal=False  →  return router's conversational reply immediately
    │     └─ is_legal=True   ↓
    │
    ├─ hybrid retrieval (BM25 + dense + RRF fusion)
    │
    ├─ cross-encoder rerank
    │
    ├─[Model 2: Answerer] generate_answer()  — grounded, citation-backed JSON
    │
    └─ citation verification  →  return verified result

Import `RAGPipeline` and call `.answer(query)` from the Streamlit app or eval script.
"""

from retrieval import RetrievalPipeline
from generate import (
    generate_answer,
    route_query,
    DEFAULT_ROUTER_MODEL,
    DEFAULT_ANSWER_MODEL,
)
from verify import verify_citations


class RAGPipeline:
    def __init__(
        self,
        router_model: str = DEFAULT_ROUTER_MODEL,
        answer_model: str = DEFAULT_ANSWER_MODEL,
    ):
        self.retriever = RetrievalPipeline()
        self.router_model = router_model
        self.answer_model = answer_model

    def answer(
        self,
        query: str,
        final_k: int = 5,
        mode: str = "hybrid",
        use_rerank: bool = True,
        router_model: str = None,
        answer_model: str = None,
    ) -> dict:
        """
        Run the full two-model pipeline.

        Returns a dict with at minimum:
          - answer        : str
          - citations     : list
          - confidence    : str
          - in_scope      : bool
          - routed_by     : str  (which router model was used)
          - is_legal      : bool (router decision)
          - router_reply  : str  (router's conversational reply if not legal)
        """
        _router_model = router_model or self.router_model
        _answer_model = answer_model or self.answer_model

        # ------------------------------------------------------------------
        # Step 1 — Route: ask Model 1 whether this query is legal
        # ------------------------------------------------------------------
        route = route_query(query, router_model=_router_model)

        if not route["is_legal"]:
            # Model 1 handles it — no retrieval, no heavy model needed
            return {
                "answer": route["reply"] or "I can only answer questions about the Protection of Civil Rights Act, 1955. Please ask a legal question about the Act.",
                "citations": [],
                "confidence": "high",
                "in_scope": False,
                "has_unverified_citation": False,
                "retrieved_sections": [],
                "is_legal": False,
                "router_reply": route["reply"],
                "routed_by": _router_model,
                "answered_by": _router_model,
            }

        # ------------------------------------------------------------------
        # Step 2 — Retrieve relevant chunks from the Act
        # ------------------------------------------------------------------
        chunks = self.retriever.retrieve(
            query, final_k=final_k, mode=mode, use_rerank=use_rerank
        )
        if not chunks:
            return {
                "answer": "No relevant sections were found in the Act for this question.",
                "citations": [],
                "confidence": "low",
                "in_scope": False,
                "has_unverified_citation": False,
                "retrieved_sections": [],
                "is_legal": True,
                "router_reply": "",
                "routed_by": _router_model,
                "answered_by": _answer_model,
            }

        # ------------------------------------------------------------------
        # Step 3 — Generate: ask Model 2 for a grounded, cited answer
        # ------------------------------------------------------------------
        raw_result = generate_answer(query, chunks, model=_answer_model)
        verified_result = verify_citations(raw_result, chunks)
        verified_result["retrieved_sections"] = [
            {"section": c["metadata"]["section"], "title": c["metadata"].get("title", "")}
            for c in chunks
        ]
        verified_result["is_legal"] = True
        verified_result["router_reply"] = ""
        verified_result["routed_by"] = _router_model
        verified_result["answered_by"] = _answer_model
        return verified_result


if __name__ == "__main__":
    import json

    rag = RAGPipeline()

    for test_q in [
        "hi",
        "what's the weather today?",
        "Can a hotel refuse to serve me on grounds of untouchability?",
    ]:
        print(f"\n{'='*60}\nQ: {test_q}")
        result = rag.answer(test_q)
        print(f"is_legal={result['is_legal']}  answered_by={result['answered_by']}")
        print(f"Answer: {result['answer'][:200]}")
