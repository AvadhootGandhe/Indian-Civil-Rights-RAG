# Legal RAG Assistant

A fully local Retrieval-Augmented Generation (RAG) system built for **The Protection of Civil Rights Act, 1955 (India)**. The system combines hybrid retrieval, cross-encoder reranking, query routing, and citation validation to retrieve relevant legal provisions and generate source-grounded answers.

## Features

- **Hybrid Retrieval:** Combines BM25 keyword search and ChromaDB vector search to capture exact legal terminology and semantic relevance.
- **Reciprocal Rank Fusion (RRF):** Merges sparse and dense retrieval results into a unified ranking.
- **Cross-Encoder Reranking:** Reorders retrieved passages based on query-context relevance.
- **Two-Model Query Routing:** Uses a lightweight model to classify queries before invoking the answer-generation pipeline.
- **Citation Validation:** Compares generated citations against source legal text using fuzzy string matching to identify unsupported references.
- **Section-Aware Chunking:** Preserves the structure of individual legal sections during PDF extraction and indexing.
- **Local Inference:** Runs embedding models and LLMs locally without requiring external API keys.
- **Evaluation Pipeline:** Measures retrieval recall, citation precision, and refusal accuracy using a 300-question benchmark.

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python |
| Frontend | Streamlit |
| Orchestration | Modular Python pipeline |
| Vector Database | ChromaDB |
| Keyword Retrieval | Rank-BM25 |
| Embeddings | SentenceTransformers (`all-MiniLM-L6-v2`) |
| Reranker | Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) |
| LLM Inference | Ollama |
| Query Router | `llama3.2:1b` |
| Answer Generation | `qwen3:8b` |
| PDF Extraction | pdfplumber |

## System Architecture

```text
                     User Query
                         |
                         v
                 Query Classification
                  (llama3.2:1b)
                         |
                +--------+--------+
                |                 |
             In-Scope          Off-Topic
                |                 |
                v                 v
          Hybrid Retrieval    Refusal
          +---------+
          |         |
          v         v
        BM25    ChromaDB
       Search   Vector Search
          |         |
          +----+----+
               |
               v
          RRF Fusion
               |
               v
      Cross-Encoder Reranking
               |
               v
        Top-5 Context Chunks
               |
               v
       Answer Generation
          (qwen3:8b)
               |
               v
       Structured Answer
               |
               v
      Citation Validation
               |
          +----+----+
          |         |
          v         v
       Verified  Unverified
          |         |
          +----+----+
               |
               v
          Final Response
```

## Retrieval Pipeline

The retrieval pipeline combines two complementary search approaches:

**1. Sparse Retrieval — BM25**

Uses lexical matching to identify exact legal terminology, section numbers, and statutory references.

**2. Dense Retrieval — ChromaDB**

Uses SentenceTransformers embeddings to retrieve semantically relevant legal passages, including queries that do not exactly match the wording of the Act.

**3. Reciprocal Rank Fusion**

Combines the rankings from both retrieval methods to produce a unified candidate list.

**4. Cross-Encoder Reranking**

Scores query-passage relevance and selects the most relevant context chunks for answer generation.

## Citation Validation

Generated answers are checked against the retrieved source text rather than relying exclusively on LLM instructions.

The validation pipeline uses sliding-window fuzzy string matching with Python's `SequenceMatcher`.

Citations are classified as:

- **Verified:** Citation text matches the source legal provision.
- **Verified Fuzzy:** Citation has a sufficiently close match, allowing minor formatting or punctuation differences.
- **Unverified:** Citation cannot be sufficiently matched against the retrieved source.

This provides an additional verification layer for identifying unsupported citations.

## Evaluation

Evaluated using a **300-question benchmark** covering legal provision lookups, applied legal scenarios, and out-of-scope queries.

| Metric | Result |
|---|---:|
| Retrieval Recall@5 | **97%** |
| Citation Precision | **83%** |
| Evaluation Dataset | **300 questions** |

An evaluation pipeline was built to measure retrieval performance, citation accuracy, and refusal accuracy.

## Project Structure

```text
Legal-RAG-Assistant/
│
├── app.py
├── requirements.txt
│
├── src/
│   ├── ingest.py
│   ├── build_index.py
│   ├── ...
│
├── eval/
│   └── eval_questions.json
│
├── data/
│   └── source_act.pdf
│
└── README.md
```

*The structure above illustrates the main components; adjust filenames to match the repository.*

## Installation & Setup

### 1. Clone the Repository

```bash
git clone <repository-url>
cd Legal-RAG-Assistant
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Install and Start Ollama

Install [Ollama](https://ollama.com/) and pull the required models:

```bash
ollama pull llama3.2:1b
ollama pull qwen3:8b
```

Ensure Ollama is running before launching the application.

### 4. Build the Index

Place the source Act PDF in the configured data directory.

```bash
python src/ingest.py
python src/build_index.py
```

This extracts the legal text, creates section-aware chunks, and builds the BM25 and ChromaDB indexes.

### 5. Launch the Application

```bash
streamlit run app.py
```

## Limitations & Disclaimer

- The system is restricted to the Protection of Civil Rights Act, 1955.
- Citation verification checks textual correspondence with retrieved source passages; it does not establish the legal correctness or completeness of an interpretation.
- Retrieval and generation quality depend on the source document, indexing, and model outputs.
- This application is intended for legal information and educational purposes only. It does not provide legal advice or replace consultation with a qualified legal professional.

## License

Specify the repository's chosen license here.
