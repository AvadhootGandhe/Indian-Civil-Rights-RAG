"""
ingest.py
Reads the Protection of Civil Rights Act, 1955 PDF, extracts text, and splits it
into SECTION-AWARE chunks (not naive fixed-token chunks). Legal text has strong
structure (Section 1, Section 2, Section 3...), so we chunk along that structure
and keep section metadata attached to every chunk. This is what makes accurate
citation possible later.

Output: data/processed/chunks.json
Each chunk: {id, section, title, text, act, metadata}
"""

import json
import re
import os
import pdfplumber

RAW_PDF = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "A1955-22Eng.pdf")
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "chunks.json")
ACT_NAME = "The Protection of Civil Rights Act, 1955"

# Matches REAL section headers only, e.g. "3. Punishment for enforcing religious
# disabilities.—Whoever..." or "4[7A. Unlawful compulsory labour...—(1)...".
# Requires an em-dash (—) right after the title (allowing the title to wrap one
# line), which is how this Act formats real section headers in the body text.
# This deliberately excludes:
#   - footnote lines like "2. Subs. by Act 106 of 1976, s. 2, for..." (no em-dash)
#   - the "ARRANGEMENT OF SECTIONS" table of contents (no em-dash, just a period)
# An optional leading "<digit>[" handles inserted-section footnote markers like
# "4[7A. Unlawful compulsory labour...".
SECTION_HEADER_RE = re.compile(
    r"(?m)^(?:\d+\[)?(\d{1,2}[A-Z]?)\.\s+([A-Z][\s\S]{2,170}?)\.\u2014"
)


def extract_full_text(pdf_path: str) -> str:
    text_parts = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            text_parts.append(page_text)
    return "\n".join(text_parts)


def clean_text(text: str) -> str:
    # Drop page-number-only lines and footnote junk that pdfplumber picks up
    lines = text.split("\n")
    cleaned = []
    for ln in lines:
        stripped = ln.strip()
        if re.fullmatch(r"\d{1,3}", stripped):
            continue
        cleaned.append(ln)
    text = "\n".join(cleaned)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_into_sections(full_text: str):
    """
    Finds every section header occurrence and slices the text between
    consecutive headers. Returns list of (section_no, title, body_text).
    """
    matches = list(SECTION_HEADER_RE.finditer(full_text))
    sections = []
    for i, m in enumerate(matches):
        sec_no = m.group(1)
        title = re.sub(r"\s+", " ", m.group(2)).strip()
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
        body = full_text[start:end].strip()
        # Filter out false positives from the "ARRANGEMENT OF SECTIONS" table of contents
        # (real sections have a decent amount of body text; TOC entries are one line)
        if len(body) < 80:
            continue
        sections.append((sec_no, title, body))
    return sections


def dedupe_sections(sections):
    """The Act text appears once in the body; TOC listing is short and gets filtered
    by the length check above, but if a section number repeats (e.g. due to a stray
    match), keep the longest version."""
    best = {}
    for sec_no, title, body in sections:
        if sec_no not in best or len(body) > len(best[sec_no][1]):
            best[sec_no] = (title, body)
    ordered = sorted(best.items(), key=lambda kv: (len(kv[0]), kv[0]))
    return [(sec_no, t, b) for sec_no, (t, b) in ordered]


def chunk_section(sec_no, title, body, max_chars=1200):
    """
    If a section's body is short, keep it as ONE chunk (preserves full legal context).
    If it's long (e.g. Section 4, 7, 10A with many sub-clauses), split on sub-clause
    boundaries like (a), (b), (i), (ii) rather than blind fixed-size windows, so each
    chunk still reads as a coherent legal unit.
    """
    if len(body) <= max_chars:
        return [body]

    # try splitting on sub-clause markers e.g. "(a)", "(i)", "(1)"
    parts = re.split(r"(?=\n?\((?:[a-z]|[ivx]+|\d+)\)\s)", body)
    parts = [p.strip() for p in parts if p.strip()]

    chunks, current = [], ""
    for p in parts:
        if len(current) + len(p) <= max_chars:
            current = (current + "\n" + p).strip()
        else:
            if current:
                chunks.append(current)
            current = p
    if current:
        chunks.append(current)
    return chunks if chunks else [body]


def build_chunks():
    print(f"Reading PDF: {RAW_PDF}")
    raw_text = extract_full_text(RAW_PDF)
    text = clean_text(raw_text)

    sections = split_into_sections(text)
    sections = dedupe_sections(sections)
    print(f"Found {len(sections)} sections")

    chunks = []
    chunk_idx = 0
    for sec_no, title, body in sections:
        pieces = chunk_section(sec_no, title, body)
        for part_i, piece in enumerate(pieces):
            chunk_id = f"sec_{sec_no}" if len(pieces) == 1 else f"sec_{sec_no}_p{part_i+1}"
            chunks.append({
                "id": chunk_id,
                "text": piece,
                "metadata": {
                    "section": sec_no,
                    "title": title,
                    "act": ACT_NAME,
                    "part": part_i + 1,
                    "total_parts": len(pieces),
                }
            })
            chunk_idx += 1

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    print(f"Wrote {len(chunks)} chunks to {OUT_PATH}")
    return chunks


if __name__ == "__main__":
    build_chunks()
