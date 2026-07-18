"""
generate.py
Calls LOCAL Ollama models (free, no API key).

Two-model design
----------------
  Model 1 (router_model)  — fast, small model that:
      • Decides whether the query is related to the Protection of Civil Rights
        Act, 1955.
      • If NOT related, replies conversationally itself (greeting, off-topic, etc.)
        so the heavy answering model is never invoked.
  Model 2 (answer_model)  — larger / more capable model that:
      • Only runs for legal queries.
      • Produces a grounded, citation-backed JSON answer from retrieved chunks.

Requires Ollama running locally: https://ollama.com
    ollama serve    (usually auto-started after install)
"""

import json
import re
import time
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_ROUTER_MODEL = "llama3.2:1b"   # fast model — used for routing / chitchat
DEFAULT_ANSWER_MODEL = "qwen3:8b"      # capable model — used for legal QA
DEFAULT_MODEL = DEFAULT_ROUTER_MODEL   # kept for backward compatibility

# ---------------------------------------------------------------------------
# Router prompt — instructs Model 1 to classify + reply if off-topic
# ---------------------------------------------------------------------------
_ROUTER_PROMPT = """\
You are the gatekeeper for a legal Q&A assistant that ONLY covers the
Protection of Civil Rights Act, 1955 (India).

Classify the user's query and respond in EXACTLY this JSON format:
{{
  "is_legal": true or false,
  "reply": "only fill this when is_legal is false — write a short friendly reply. If it is a greeting, greet back warmly and invite a legal question. If off-topic, politely explain what you can help with."
}}

Rules:
- Set is_legal to true if the query is about the Act, untouchability, civil
  rights under this Act, or any specific section of this Act.
- Set is_legal to false for greetings, chitchat, or unrelated topics.
- When is_legal is true, set reply to an empty string.
- Return ONLY the JSON object. No markdown, no extra text.

USER QUERY: {query}
"""

SYSTEM_PROMPT = """You are a legal information assistant answering questions ONLY about \
The Protection of Civil Rights Act, 1955 (India). You are NOT a lawyer and this is NOT legal advice.

Rules:
1. Answer ONLY using the CONTEXT provided below. Never use outside knowledge.
2. Every factual claim must be backed by a citation to a specific section in the CONTEXT.
3. If the CONTEXT does not contain enough information to answer, set "in_scope" to false \
and explain briefly what is missing, instead of guessing.
4. Never invent a section number or quote text that is not verbatim present in the CONTEXT.
5. Keep quoted_text under 25 words and copy it EXACTLY as it appears in the CONTEXT.

Respond with ONLY valid JSON, no other text, no markdown fences, in exactly this shape:
{
  "answer": "plain-language answer to the question",
  "citations": [
    {"section": "exact section number from context, e.g. 4", "quoted_text": "exact verbatim snippet from that section supporting the claim"}
  ],
  "confidence": "high" | "medium" | "low",
  "in_scope": true | false
}
"""


def _build_context(chunks):
    parts = []
    for c in chunks:
        sec = c["metadata"]["section"]
        title = c["metadata"].get("title", "")
        parts.append(f"[Section {sec} - {title}]\n{c['text']}")
    return "\n\n---\n\n".join(parts)


def _extract_json(raw_text: str):
    """Ollama models sometimes wrap JSON in markdown fences or add stray text.
    Strip fences and grab the first {...} block as a safety net."""
    text = raw_text.strip()
    text = re.sub(r"^```(json)?", "", text.strip())
    text = re.sub(r"```$", "", text.strip())
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        text = match.group(0)
    return json.loads(text)


def _call_ollama(model: str, prompt: str, use_json_mode: bool = True, timeout: int = 30) -> str:
    """Low-level helper: POST to Ollama and return the raw response string with retries."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1},
    }
    if use_json_mode:
        payload["format"] = "json"

    max_retries = 3
    for attempt in range(max_retries):
        try:
            resp = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
            resp.raise_for_status()
            return resp.json().get("response", "")
        except requests.exceptions.ConnectionError:
            if attempt == max_retries - 1:
                raise RuntimeError(
                    "Could not reach Ollama at http://localhost:11434. "
                    "Make sure Ollama is installed and running (`ollama serve`), "
                    f"and that you've pulled a model (`ollama pull {model}`)."
                )
        except requests.exceptions.RequestException as e:
            if attempt == max_retries - 1:
                raise RuntimeError(f"Ollama request failed after {max_retries} attempts: {e}")
            # exponential backoff: 2s, 4s...
            time.sleep(2 ** attempt)
    return ""


def route_query(query: str, router_model: str = DEFAULT_ROUTER_MODEL, timeout: int = 30) -> dict:
    """
    Model 1 — Router / Classifier.

    Calls the fast router model to decide whether the query is about the
    Protection of Civil Rights Act, 1955.

    Returns a dict:
        {
            "is_legal": bool,           # True  → send to RAG pipeline
            "reply":    str,            # Non-empty only when is_legal=False
            "router_model": str,        # which model was used
        }
    """
    prompt = _ROUTER_PROMPT.format(query=query)
    raw = _call_ollama(router_model, prompt, use_json_mode=True, timeout=timeout)

    try:
        parsed = _extract_json(raw)
        is_legal = bool(parsed.get("is_legal", False))
        reply = parsed.get("reply", "").strip()
    except (json.JSONDecodeError, AttributeError):
        # If the router fails to parse, default to treating it as legal
        # (safe fallback — the answerer will handle it properly)
        is_legal = True
        reply = ""

    return {
        "is_legal": is_legal,
        "reply": reply,
        "router_model": router_model,
    }


def generate_answer(query: str, chunks, model: str = DEFAULT_ANSWER_MODEL, timeout: int = 120):
    """
    Model 2 — Legal Answer Generator.

    Called only for queries that the router classifies as legal.
    Produces a grounded, citation-backed JSON answer from retrieved chunks.
    """
    context = _build_context(chunks)
    prompt = f"{SYSTEM_PROMPT}\n\nCONTEXT:\n{context}\n\nQUESTION: {query}\n\nJSON RESPONSE:"

    raw_text = _call_ollama(model, prompt, use_json_mode=True, timeout=timeout)

    try:
        parsed = _extract_json(raw_text)
    except json.JSONDecodeError:
        # Fallback: return an unstructured, low-confidence response rather than crashing
        parsed = {
            "answer": raw_text.strip() or "The model did not return a parseable answer.",
            "citations": [],
            "confidence": "low",
            "in_scope": False,
            "parse_error": True,
        }

    parsed.setdefault("citations", [])
    parsed.setdefault("confidence", "low")
    parsed.setdefault("in_scope", True)
    return parsed


if __name__ == "__main__":
    from retrieval import RetrievalPipeline

    pipeline = RetrievalPipeline()
    q = "Can a hotel refuse to serve me on grounds of untouchability?"
    chunks = pipeline.retrieve(q)
    result = generate_answer(q, chunks)
    print(json.dumps(result, indent=2))
