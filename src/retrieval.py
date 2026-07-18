"""
retrieval.py
Hybrid retrieval pipeline:
  BM25 (keyword search)  ─┐
                           ├─→ Reciprocal Rank Fusion → Cross-encoder rerank → top-k chunks
  Dense (semantic search)─┘

Why hybrid: legal text has exact terms of art ("untouchability", "Section 7A",
"disability") where plain keyword match (BM25) beats embeddings, but embeddings
catch paraphrased / conceptual questions ("can a hotel refuse me service?") that
BM25 would miss. RRF combines both rankings without needing to normalize scores
that live on different scales.
"""

import json
import os
import pickle
import re

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
CHUNKS_PATH = os.path.join(BASE_DIR, "data", "processed", "chunks.json")
BM25_PATH = os.path.join(BASE_DIR, "data", "processed", "bm25.pkl")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
COLLECTION_NAME = "civil_rights_act"


def tokenize(text: str):
    return re.findall(r"\w+", text.lower())


class RetrievalPipeline:
    """Loads all indexes + models once; reuse a single instance across queries."""

    def __init__(self):
        # --- chunks lookup ---
        with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
            chunk_list = json.load(f)
        self.chunk_by_id = {c["id"]: c for c in chunk_list}

        # --- BM25 ---
        with open(BM25_PATH, "rb") as f:
            bm25_data = pickle.load(f)
        self.bm25 = bm25_data["bm25"]
        self.bm25_chunk_ids = bm25_data["chunk_ids"]

        # --- Dense / Chroma ---
        self.embed_model = SentenceTransformer(EMBED_MODEL_NAME)
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        self.collection = client.get_collection(COLLECTION_NAME)

        # --- Cross-encoder reranker ---
        self.reranker = CrossEncoder(RERANK_MODEL_NAME)

    # ---------- stage 1a: BM25 ----------
    def bm25_search(self, query: str, k: int = 20):
        scores = self.bm25.get_scores(tokenize(query))
        ranked_idx = scores.argsort()[::-1][:k]
        return [self.bm25_chunk_ids[i] for i in ranked_idx]

    # ---------- stage 1b: dense ----------
    def dense_search(self, query: str, k: int = 20):
        q_emb = self.embed_model.encode([query], normalize_embeddings=True).tolist()
        results = self.collection.query(query_embeddings=q_emb, n_results=k)
        return results["ids"][0]

    # ---------- stage 2: reciprocal rank fusion ----------
    @staticmethod
    def reciprocal_rank_fusion(bm25_ids, dense_ids, rrf_k: int = 60, top_n: int = 15):
        scores = {}
        for rank, cid in enumerate(bm25_ids):
            scores[cid] = scores.get(cid, 0) + 1 / (rrf_k + rank + 1)
        for rank, cid in enumerate(dense_ids):
            scores[cid] = scores.get(cid, 0) + 1 / (rrf_k + rank + 1)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
        return [cid for cid, _ in ranked]

    # ---------- stage 3: cross-encoder rerank ----------
    def rerank(self, query: str, candidate_ids, top_k: int = 5):
        candidates = [self.chunk_by_id[cid] for cid in candidate_ids if cid in self.chunk_by_id]
        if not candidates:
            return []
        pairs = [[query, c["text"]] for c in candidates]
        scores = self.reranker.predict(pairs)
        scored = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return [c for c, _ in scored[:top_k]]

    # ---------- full retrieval (stages 1-3) ----------
    def retrieve(self, query: str, bm25_k=20, dense_k=20, fusion_top_n=15, final_k=5,
                 mode="hybrid", use_rerank=True):
        """
        `mode` lets the eval script ablate the retrieval strategy independently
        of reranking:
          "bm25"   -> keyword search only
          "dense"  -> semantic search only
          "hybrid" -> BM25 + dense fused with RRF (default, recommended)
        use_rerank=False -> skip the cross-encoder stage entirely.
        """
        if mode == "bm25":
            fused_ids = self.bm25_search(query, k=fusion_top_n)
        elif mode == "dense":
            fused_ids = self.dense_search(query, k=fusion_top_n)
        elif mode == "hybrid":
            bm25_ids = self.bm25_search(query, k=bm25_k)
            dense_ids = self.dense_search(query, k=dense_k)
            fused_ids = self.reciprocal_rank_fusion(bm25_ids, dense_ids, top_n=fusion_top_n)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        if use_rerank:
            top_chunks = self.rerank(query, fused_ids, top_k=final_k)
        else:
            top_chunks = [self.chunk_by_id[cid] for cid in fused_ids[:final_k] if cid in self.chunk_by_id]

        return top_chunks


if __name__ == "__main__":
    pipeline = RetrievalPipeline()
    q = "Can a hotel refuse to serve me on grounds of untouchability?"
    results = pipeline.retrieve(q)
    for r in results:
        print(f"[Section {r['metadata']['section']}] {r['text'][:120]}...")
