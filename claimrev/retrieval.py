"""Evidence retrieval for B3 (retrieval-assisted revision).

For each report sentence, rank the analysis outputs (results.json keys) by (a) numbers in the sentence
that match a key's value at the reported precision and (b) word overlap between the sentence and the key
name. The code lines that mention each retrieved key come along as context. No claim templates or gold
links are used: retrieval sees only the rendered report, the code, and the outputs, like any baseline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from claimrev.schema import Results
from claimrev.score import numbers_in

WORD = re.compile(r"[a-z]+")


@dataclass(frozen=True)
class Evidence:
    key: str
    old: object
    new: object
    code: tuple[str, ...]


def _words(text: str) -> set[str]:
    return {w for w in WORD.findall(text.lower()) if len(w) > 2}


def _value_matches(value: object, sentence_numbers: list[tuple[float, int]]) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    candidates = [float(value), float(value) * 100]  # shares are often reported as percentages
    return any(abs(c - n) <= 0.5 * 10.0 ** -d + 1e-12 * abs(n) for c in candidates for n, d in sentence_numbers)


def retrieve(sentence: str, old: Results, new: Results | None, code: str, k: int = 4,
             exact_keys: bool = False) -> list[Evidence]:
    """``exact_keys`` (retrieve-v2) matches code lines on whole identifiers and numbers them; the default (retrieve)
    matches any line containing the key."""
    if k < 1:
        raise ValueError("k must be positive")
    numbers = numbers_in(sentence)
    words = _words(sentence)
    scored = []
    for key, value in old.items():
        key_words = set(key.lower().split("_"))
        score = 3.0 * _value_matches(value, numbers) + len(words & key_words) / max(1, len(key_words))
        if isinstance(value, str) and value.lower() in sentence.lower():
            score += 3.0
        if score > 0:
            scored.append((score, key))
    lines = code.splitlines()
    out = []
    for _, key in sorted(scored, reverse=True)[:k]:
        if exact_keys:
            # Identifier boundaries prevent mean_age from matching mean_age_control.
            pattern = re.compile(r"(?<!\w)" + re.escape(key) + r"(?!\w)")
            snippet = tuple(f"L{i}: {line.strip()}" for i, line in enumerate(lines, 1)
                            if pattern.search(line))[:3]
        else:
            snippet = tuple(line.strip() for line in lines if key in line)[:3]
        out.append(Evidence(key=key, old=old.get(key), new=(new or {}).get(key), code=snippet))
    return out
