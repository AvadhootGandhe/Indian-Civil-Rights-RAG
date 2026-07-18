"""
build_index.py
Builds both retrieval indexes from data/processed/chunks.json:
  1. BM25 sparse index -> saved as a pickle (data/processed/bm25.pkl)
  2. Dense semantic index -> stored in a persistent ChromaDB collection (./chroma_db)

Run this once after ingest.py, and again any time chunks.json changes.
"""

import json
import os
import pickle
import re

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
CHUNKS_PATH = os.path.join(BASE_DIR, "data", "processed", "chunks.json")
BM25_PATH = os.path.join(BASE_DIR, "data", "processed", "bm25.pkl")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")

# Free, local embedding model — no API key/cost needed.
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "civil_rights_act"


def tokenize(text: str):
    return re.findall(r"\w+", text.lower())


def load_chunks():
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def build_bm25(chunks):
    print("Building BM25 index...")
    tokenized_corpus = [tokenize(c["text"]) for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    with open(BM25_PATH, "wb") as f:
        pickle.dump({"bm25": bm25, "chunk_ids": [c["id"] for c in chunks]}, f)
    print(f"Saved BM25 index -> {BM25_PATH}")


def build_dense(chunks):
    print(f"Loading embedding model: {EMBED_MODEL_NAME} (first run downloads it, then it's cached)")
    model = SentenceTransformer(EMBED_MODEL_NAME)

    print("Encoding chunks...")
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)

    print("Writing to ChromaDB...")
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    # Fresh build each time — drop old collection if present
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)

    collection.add(
        ids=[c["id"] for c in chunks],
        embeddings=embeddings.tolist(),
        documents=texts,
        metadatas=[c["metadata"] for c in chunks],
    )
    print(f"Saved dense index -> {CHROMA_DIR} (collection: {COLLECTION_NAME})")


def main():
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks from {CHUNKS_PATH}")
    build_bm25(chunks)
    build_dense(chunks)
    print("Index build complete.")


if __name__ == "__main__":
    main()
