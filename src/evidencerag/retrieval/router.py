"""Automatic choice of retrieval method for a question ("auto" mode).

Rule-based on purpose: it is instant, free and explainable, whereas asking the LLM to choose would spend a second
model request per question (the free Gemini tier allows 20 a day for the main model).

  * dense  — a question in plain words about ideas ("why does the method work?"): match by meaning.
  * hybrid — a question that also names exact things: identifiers (BLEU-4, SciQA-Lite, EviDense), acronyms
             (BM25), numbers (0.81, 2e-5), quoted phrases or references (Table 3, Section 4.1). Meaning-based
             search can blur such terms, keyword search keeps them; reciprocal rank fusion combines both.
  * bm25   — a bare keyword lookup ("BLEU-4 results", "SciQA-Lite"): a few terms, at least one exact term,
             no question words. Nothing to interpret, so exact keyword matching works best.

Hybrid also gave the best ranking of the three methods on the synthetic self-test (MRR 0.909 vs 0.864 for dense),
but that benchmark reuses document wording, so the router only prefers keyword signals when the question has them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from evidencerag.config import RetrievalMode

QUESTION_WORDS = {
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how", "is", "are", "was", "were", "do", "does",
    "did", "can", "could", "should", "would", "will", "explain", "describe", "compare", "summarize", "summarise",
    "list", "tell", "give", "show",
}
STOPWORDS = QUESTION_WORDS | {
    "the", "a", "an", "of", "in", "on", "for", "to", "and", "or", "with", "by", "from", "about", "at", "as", "be",
    "this", "that", "these", "those", "it", "its", "their", "they", "them", "paper", "papers", "document",
    "documents", "pdf", "pdfs", "me", "i", "we", "our", "you", "your", "there", "any", "between", "than", "into", "used",
}

_QUOTED = re.compile(r"[\"“”']([^\"“”']{3,})[\"“”']")
_REFERENCE = re.compile(r"\b(?:table|fig(?:ure)?|section|sec|eq(?:uation)?|appendix|algorithm|chapter)\.?\s*\(?\d",
                        re.IGNORECASE)
_TOKEN = re.compile(r"[\w@.+/-]+", re.UNICODE)


def _is_identifier(token: str) -> bool:
    core = token.strip(".,;:!?()[]{}")
    if len(core) < 2:
        return False
    has_digit = any(c.isdigit() for c in core)
    has_alpha = any(c.isalpha() for c in core)
    if has_digit and has_alpha:  # BLEU-4, GPT-4o, Recall@5, F1, ResNet50, 2e-5
        return True
    if has_digit and re.fullmatch(r"\d+(?:[.,]\d+)+%?|\d+%", core):  # 0.81, 1,200, 95%
        return True
    letters = [c for c in core if c.isalpha()]
    if len(letters) >= 2 and all(c.isupper() for c in letters):  # BM25 handled above; NLP, MRR, RAG
        return True
    if re.search(r"[a-z][A-Z]", core):  # EviDense, SciQA
        return True
    return bool(re.fullmatch(r"[A-Z]\w*-[A-Z][\w-]*", core))  # Llama-Guard, Vision-Transformer


@dataclass(frozen=True)
class Route:
    mode: RetrievalMode
    reason: str
    exact_terms: tuple[str, ...] = ()


def choose_retrieval_mode(question: str) -> Route:
    """Pick dense, hybrid or bm25 for ``question`` and explain why in one sentence."""
    text = question.strip()
    quoted = [q.strip() for q in _QUOTED.findall(text)]
    references = [m.group(0).strip() for m in _REFERENCE.finditer(text)]
    tokens = _TOKEN.findall(_QUOTED.sub(" ", text))
    identifiers = [t.strip(".,;:!?()[]{}") for t in tokens
                   if _is_identifier(t) and t.lower().strip(".,;:!?") not in STOPWORDS]
    content = [t for t in tokens if t.lower().strip(".,;:!?") not in STOPWORDS]
    has_question_word = any(t.lower().strip(".,;:!?") in QUESTION_WORDS for t in tokens) or text.endswith("?")

    exact = tuple(dict.fromkeys([*quoted, *references, *identifiers]))[:4]
    shown = ", ".join(exact)
    if exact and not has_question_word and len(content) + len(quoted) <= 4:
        return Route("bm25", f"A short keyword lookup ({shown}), so passages were matched on the exact terms.", exact)
    if exact:
        return Route("hybrid", f"The question names exact terms ({shown}), so search by meaning and by keyword "
                               "were combined.", exact)
    return Route("dense", "A question in plain words, so passages were found by meaning.")
