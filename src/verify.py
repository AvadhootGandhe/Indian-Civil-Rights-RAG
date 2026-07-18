"""
verify.py
The most important trust component of this project: checks that every citation
the LLM produced is actually backed by text that exists in the retrieved chunks.
LLMs (even when instructed not to) will sometimes fabricate a plausible-sounding
section number or slightly misquote text. This step catches that BEFORE showing
the answer to a user.
"""

import re
from difflib import SequenceMatcher


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _clean_section_id(sec_str: str) -> str:
    """Extract standard section ID (e.g., '3', '7A', '10A') from raw section strings."""
    # remove "section" (case-insensitive, possibly repeated)
    cleaned = re.sub(r'(?i)\bsection\b', '', sec_str).strip()
    # match digits followed optionally by letters (e.g., 7A, 10, 15A)
    match = re.search(r'([0-9]+[a-zA-Z]*)', cleaned)
    if match:
        return match.group(1).upper()
    return cleaned.upper().strip()


def verify_citations(llm_output: dict, retrieved_chunks: list, fuzzy_threshold: float = 0.75):
    """
    Mutates and returns llm_output with each citation tagged:
      - "verified"       exact substring match found in the correct section's text
      - "verified_fuzzy" close match (paraphrase/whitespace/punctuation diff) above threshold
      - "UNVERIFIED"      no supporting text found — section may be wrong or quote fabricated
    Also sets llm_output["has_unverified_citation"] as a top-level trust flag.
    """
    chunk_text_by_section = {}
    for c in retrieved_chunks:
        sec = _clean_section_id(str(c["metadata"]["section"]))
        chunk_text_by_section.setdefault(sec, "")
        chunk_text_by_section[sec] += " " + c["text"]

    # Normalize: small/cheap models sometimes return citations as strings,
    # booleans, ints, or other non-dict values. Skip anything that isn't a dict.
    raw_citations = llm_output.get("citations", [])
    if not isinstance(raw_citations, list):
        raw_citations = []

    verified_citations = []
    for citation in raw_citations:
        if not isinstance(citation, dict):
            continue   # drop malformed entries silently
        section_raw = str(citation.get("section", "")).strip()
        section_cleaned = _clean_section_id(section_raw)
        quoted = citation.get("quoted_text", "").strip()

        source_text = chunk_text_by_section.get(section_cleaned, "")
        status = "UNVERIFIED"
        similarity = 0.0

        if source_text and quoted:
            norm_source = _normalize(source_text)
            norm_quoted = _normalize(quoted)

            if norm_quoted in norm_source:
                status = "verified"
                similarity = 1.0
            else:
                # sliding-window fuzzy match against source in case of minor diffs
                best = 0.0
                window = len(norm_quoted)
                if window > 0:
                    for i in range(0, max(len(norm_source) - window, 0) + 1, max(window // 4, 1)):
                        seg = norm_source[i:i + window + 20]
                        ratio = SequenceMatcher(None, norm_quoted, seg).ratio()
                        best = max(best, ratio)
                similarity = best
                status = "verified_fuzzy" if best >= fuzzy_threshold else "UNVERIFIED"

        verified_citations.append({
            "section": section_cleaned,
            "quoted_text": quoted,
            "status": status,
            "similarity": round(similarity, 3),
        })

    llm_output["citations"] = verified_citations
    llm_output["has_unverified_citation"] = any(
        c["status"] == "UNVERIFIED" for c in verified_citations
    )
    llm_output["citation_precision"] = (
        sum(1 for c in verified_citations if c["status"] in ("verified", "verified_fuzzy"))
        / len(verified_citations)
    ) if verified_citations else None

    return llm_output
