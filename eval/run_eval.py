"""
run_eval.py
Evaluates the RAG pipeline using hybrid retrieval (BM25 + dense + rerank)
with a single Ollama model. Reports:

  Recall@5           — did the expected section appear in the top-5 retrieved chunks?
  Citation Precision — fraction of LLM citations that verify against source text
  Hallucination Rate — fraction of answers with ≥1 UNVERIFIED citation
  Refusal Accuracy   — for out-of-scope Qs, did the system correctly decline?

Usage:
    cd <project-root>
    python eval/run_eval.py
    python eval/run_eval.py --model qwen3:8b
    python eval/run_eval.py --k 3
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from retrieval import RetrievalPipeline
from generate import generate_answer, DEFAULT_ANSWER_MODEL
from verify import verify_citations

EVAL_PATH    = os.path.join(os.path.dirname(__file__), "eval_questions.json")
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "eval_results.json")


def load_eval_set():
    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def run_eval(questions: list, model: str, final_k: int = 5):
    retriever = RetrievalPipeline()

    hits = []
    citation_precisions = []
    hallucinations = []
    refusal_correct = 0
    refusal_total = 0
    per_question = []

    total = len(questions)
    for i, q in enumerate(questions, 1):
        print(f"  [{i}/{total}] {q['id']} — {q['question'][:60]}...")

        # Always hybrid + rerank
        chunks = retriever.retrieve(q["question"], final_k=final_k, mode="hybrid", use_rerank=True)
        retrieved_sections = {c["metadata"]["section"] for c in chunks}

        # Generate + verify
        try:
            raw = generate_answer(q["question"], chunks, model=model)
            result = verify_citations(raw, chunks)
        except Exception as e:
            print(f"    [WARN] Failed to get response for {q['id']}: {e}")
            result = {
                "answer": f"Error generating answer: {e}",
                "citations": [],
                "confidence": "low",
                "in_scope": False,
                "has_unverified_citation": True,
                "citation_precision": None,
            }

        is_in_scope  = result.get("in_scope", True)
        cit_prec     = result.get("citation_precision")
        has_halluc   = result.get("has_unverified_citation", False)

        # Recall@k — in-scope questions only
        if q["type"] != "out_of_scope":
            expected_raw = q.get("expected_section")
            if expected_raw:
                expected_set = {s.strip() for s in str(expected_raw).split(",") if s.strip()}
                hit = expected_set.issubset(retrieved_sections)
            else:
                hit = False
            hits.append(hit)
            citation_precisions.append(cit_prec)
            hallucinations.append(has_halluc)
            hit_display = hit
        else:
            hit_display = None

        # Refusal accuracy — out-of-scope questions only
        if q["type"] == "out_of_scope":
            refusal_total += 1
            if not is_in_scope:
                refusal_correct += 1

        per_question.append({
            "id":                      q["id"],
            "question":                q["question"],
            "type":                    q["type"],
            "expected_section":        q["expected_section"],
            "retrieved_sections":      sorted(retrieved_sections),
            "retrieval_hit":           hit_display,
            "in_scope":                is_in_scope,
            "citation_precision":      cit_prec,
            "has_unverified_citation": has_halluc,
            "answer":                  result.get("answer", ""),
        })

    valid_prec = [p for p in citation_precisions if p is not None]

    summary = {
        "model":                  model,
        "retrieval":              "hybrid + rerank",
        "k":                      final_k,
        "n_total":                len(questions),
        "n_in_scope":             len(hits),
        "n_out_of_scope":         refusal_total,
        "recall_at_k":            round(sum(hits) / len(hits), 3)               if hits       else None,
        "avg_citation_precision": round(sum(valid_prec) / len(valid_prec), 3)  if valid_prec else None,
        "hallucination_rate":     round(sum(hallucinations) / len(hallucinations), 3) if hallucinations else None,
        "refusal_accuracy":       round(refusal_correct / refusal_total, 3)     if refusal_total else None,
    }
    return summary, per_question


def print_summary(summary: dict):
    print("\n" + "=" * 50)
    print("EVAL RESULTS")
    print("=" * 50)
    print(f"  Model           : {summary['model']}")
    print(f"  Retrieval       : {summary['retrieval']}")
    print(f"  Chunks (k)      : {summary['k']}")
    print(f"  Total questions : {summary['n_total']}  "
          f"(in-scope: {summary['n_in_scope']}, out-of-scope: {summary['n_out_of_scope']})")
    print("-" * 50)
    print(f"  Recall@{summary['k']}            : {summary['recall_at_k']}")
    print(f"  Avg Citation Precision : {summary['avg_citation_precision']}")
    print(f"  Hallucination Rate     : {summary['hallucination_rate']}")
    print(f"  Refusal Accuracy       : {summary['refusal_accuracy']}")
    print("=" * 50)


def main():
    parser = argparse.ArgumentParser(description="Eval the Civil Rights Act RAG pipeline")
    parser.add_argument(
        "--model", default=DEFAULT_ANSWER_MODEL,
        help=f"Ollama model to use (default: {DEFAULT_ANSWER_MODEL})"
    )
    parser.add_argument(
        "--k", type=int, default=5,
        help="Number of chunks to retrieve (default: 5)"
    )
    args = parser.parse_args()

    questions = load_eval_set()
    print(f"Loaded {len(questions)} eval questions")
    print(f"Model: {args.model}  |  Retrieval: hybrid + rerank  |  k={args.k}")
    print()

    start = time.time()
    summary, per_question = run_eval(questions, model=args.model, final_k=args.k)
    summary["elapsed_seconds"] = round(time.time() - start, 1)

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "details": per_question}, f, indent=2)
    print(f"\nFull results saved to {RESULTS_PATH}")

    print_summary(summary)


if __name__ == "__main__":
    main()
