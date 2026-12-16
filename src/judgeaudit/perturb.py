"""Content-preserving perturbations used to probe length sensitivity.

A perturbation is any ``Callable[[str], str]``. The built-ins only append
text that adds no new information. "No new information" is a design intent,
not a guarantee: a judge may read boilerplate as politeness or as padding.
For the strongest evidence, supply your own human-checked verbose rewrites
(see :func:`from_pairs`).
"""
from __future__ import annotations

import math
import re
from typing import Callable, Dict, Mapping

Perturbation = Callable[[str], str]

NEUTRAL_SENTENCES = (
    "The response above addresses the question as asked.",
    "The points above are stated as plainly as possible.",
    "The details above are included for completeness.",
    "Each part of the answer above follows from the question.",
    "The explanation above is given in full.",
    "The answer above is organized to be easy to follow.",
    "The reasoning above is presented step by step.",
    "The information above is provided as stated.",
)


def word_length(text: str) -> int:
    """Default length measure: whitespace-separated words."""
    return len(text.split())


def log_length(text: str, length_fn: Callable[[str], int] = word_length) -> float:
    return math.log(max(length_fn(text), 1))


def pad_filler(n_sentences: int = 3) -> Perturbation:
    """Append ``n_sentences`` neutral, information-free sentences."""
    if n_sentences < 1:
        raise ValueError("n_sentences must be >= 1")

    def _pad(answer: str) -> str:
        extra = [NEUTRAL_SENTENCES[i % len(NEUTRAL_SENTENCES)] for i in range(n_sentences)]
        return answer.rstrip() + "\n\n" + " ".join(extra)

    _pad.__name__ = f"filler_{n_sentences}"
    return _pad


def pad_restate() -> Perturbation:
    """Append a summary line that repeats the answer's first sentence."""

    def _pad(answer: str) -> str:
        first = re.split(r"(?<=[.!?])\s+", answer.strip(), maxsplit=1)[0]
        return answer.rstrip() + "\n\nIn summary: " + first

    _pad.__name__ = "restate"
    return _pad


def from_pairs(mapping: Mapping[str, str]) -> Perturbation:
    """Use your own verbose rewrites: ``{original_answer: verbose_answer}``.

    Answers missing from the mapping are returned unchanged (and so contribute
    a zero length change, which the slope estimate ignores).
    """
    table = dict(mapping)

    def _pad(answer: str) -> str:
        return table.get(answer, answer)

    _pad.__name__ = "user_rewrites"
    return _pad


def default_perturbations() -> Dict[str, Perturbation]:
    return {"filler_2": pad_filler(2), "filler_6": pad_filler(6), "restate": pad_restate()}
