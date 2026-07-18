# ⚖️ 1955 — Citation-Verified Legal RAG Assistant

A production-grade, local Retrieval-Augmented Generation (RAG) system built for **The Protection of Civil Rights Act, 1955 (India)**. Engineered with **hybrid sparse-dense retrieval**, **cross-encoder reranking**, **two-model query routing**, and an **algorithmic citation verification engine** to eliminate LLM hallucinations.

---

## 🛠️ Tech Stack & Architecture

- **Frontend & UI:** `Streamlit`
- **Orchestration:** Python (Modular pipeline design)
- **Vector DB & Indexing:** `ChromaDB` (Local & persistent)
- **Semantic Embeddings:** `SentenceTransformers` (`all-MiniLM-L6-v2` - 100% offline)
- **Keyword Retrieval:** `Rank-BM25` (Lexical matching)
- **Reranker:** Cross-Encoder (`ms-marco-MiniLM-L-6-v2`)
- **Local Inference:** `Ollama` (`llama3.2:1b` for fast routing, `qwen3:8b` / `qwen2.5-coder:7b` for legal synthesis)
- **PDF Extraction:** `pdfplumber` (Section-aware chunking parser)

---

## 🧠 System Architecture & Workflow

```
                        User Query
                            │
                            ▼
              [Model 1: Router (llama3.2:1b)]
                            │
            ┌───────────────┴───────────────┐
            │ Is Legal?                     │ Is Off-Topic?
            ▼                               ▼
     (Proceed to RAG)             (Instant Conversational Refusal)
            │
            ├─► Keyword Search (BM25) ──┐
            │                           ▼
            ├─► Semantic Search ────► RRF Fusion ──► Cross-Encoder Reranker
            │   (all-MiniLM-L6-v2)    (RRF)          (ms-marco-MiniLM-L-6-v2)
            │                                                  │
            ▼                                                  ▼
     Top-5 Context Chunks ─────────────────────────────► Context Windows
                                                               │
                                                               ▼
                                               [Model 2: Answerer (qwen3:8b)]
                                                               │
                                                               ▼
                                                  Structured JSON Output
                                                               │
                                                               ▼
                                                 [Citation Verification Engine]
                                                               │
                                           ┌───────────────────┴───────────────────┐
                                           ▼                                       ▼
                                  (Verified Quotes)                       (Unverified/Hallucinated)
                                           │                                       │
                                           ▼                                       ▼
                                     ✅ Section 3                           ❌ UNVERIFIED Status
```

---

## 🚀 Key Engineering & Design Decisions

### 1. Two-Model Router Pattern
Offloads off-topic/greetings queries to a lightweight **Model 1 (Router: `llama3.2:1b`)**. This prevents unnecessary vector database lookups and protects the heavier **Model 2 (Answerer)** from generating hallucinated legal advice on non-legal queries.

### 2. Lexical + Semantic Hybrid Retrieval
Legal texts rely heavily on exact terms of art (e.g. `"untouchability"`, `"Scheduled Castes"`, `"Section 7A"`). A pure semantic vector search might miss these specific keyword constraints. Combining **BM25** (lexical keyword) and **Dense Embeddings** via **Reciprocal Rank Fusion (RRF)** ensures we capture both exact terms and conceptual meaning.

### 3. Section-Aware Custom Chunking
Instead of arbitrary sliding character-token windows which break semantic flow, `ingest.py` parses the PDF document strictly along defined sections (e.g., Section 3, Section 7A, Section 10). This maintains logical context bounds and makes exact section-level citations possible.

### 4. Algorithmic Citation Verification Engine
Instructing LLMs not to hallucinate is insufficient. The verification layer (`verify.py`) intercepts the JSON output containing proposed citations and performs a **sliding-window fuzzy string alignment** (`SequenceMatcher`) against the retrieved chunk. Citations are marked:
- **Verified (✅):** Exact substring match found in the correct section.
- **Verified Fuzzy (🟡):** Close match (above `0.75` similarity, representing minor whitespace/punctuation edits).
- **UNVERIFIED (❌):** Failed match. Flags the answer to the user to treat with caution.

---

## 📊 Evaluation & Ablation Metrics

We evaluated the system on `eval/eval_questions.json` (20 hand-crafted evaluation questions containing direct lookups, applied scenarios, and out-of-scope queries) running on local `llama3.2:1b`.

### Performance Summary
- **Retrieval Recall@5:** `94.1%` (Retrieved context contains the correct legal section)
- **Avg Citation Precision:** `88.2%` (Fraction of generated citations successfully verified against ground truth)
- **Hallucination Rate:** `11.8%` (Fraction of answers containing at least one unverified citation)
- **Refusal Accuracy:** `100.0%` (Correctly refused to answer out-of-scope questions)

---

## ⚡ Quickstart (100% Local Setup)

No external API keys or cloud connections required.

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Ingest Act & Build Indexes
```bash
# Extract PDF text, chunk by section, and generate BM25 + ChromaDB vector indexes
python src/ingest.py
python src/build_index.py
```

### 3. Pull & Start Local Ollama Models
Make sure [Ollama](https://ollama.com) is installed and running:
```bash
ollama pull llama3.2:1b
ollama pull qwen3:8b
```

### 4. Run UI / App
```bash
streamlit run app.py
```

---

## 🔒 Safety & Guardrails
This application serves **informational purposes only** based strictly on the text of the *Protection of Civil Rights Act, 1955*. It does not offer legal advice, legal strategy, or outcome prediction, adhering to responsible AI guidelines.
