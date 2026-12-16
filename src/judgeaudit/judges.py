"""Judge interface.

A judge is any plain Python callable. judgeaudit never talks to a provider
itself: you wrap your own API client or in-house model and pass the function in.

Pairwise judge
    ``judge(prompt, answer_a, answer_b) -> preference``
    The preference is how strongly the judge prefers the answer shown in the
    FIRST slot (A). Accepted return values:

    * a float in [0, 1]  (1.0 = A is better, 0.0 = B is better, 0.5 = tie),
      e.g. a probability from logprobs or a normalized score difference;
    * the strings ``"A"``, ``"B"`` or ``"tie"`` (case-insensitive);
    * a bool (True = A).

Pointwise judge
    ``judge(prompt, answer) -> score``
    Any real number on any fixed scale (1-10, 0-1, ...). Higher is better.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Tuple

PairwiseJudge = Callable[[str, str, str], Any]
PointwiseJudge = Callable[[str, str], Any]

_A = {"A", "1", "FIRST", "ANSWER A", "[[A]]"}
_B = {"B", "2", "SECOND", "ANSWER B", "[[B]]"}
_TIE = {"TIE", "C", "EQUAL", "=", "[[C]]", "DRAW"}


def to_preference(value: Any) -> float:
    """Normalize a pairwise judge output to a preference for slot A in [0, 1]."""
    if isinstance(value, str):
        s = value.strip().upper()
        if s in _A:
            return 1.0
        if s in _B:
            return 0.0
        if s in _TIE:
            return 0.5
        raise ValueError(
            f"Cannot read pairwise verdict {value!r}; return 'A', 'B', 'tie' "
            "or a float in [0, 1]."
        )
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    v = float(value)
    if not (0.0 <= v <= 1.0):
        raise ValueError(f"Pairwise preference must be in [0, 1], got {v}.")
    return v


def to_score(value: Any) -> float:
    """Normalize a pointwise judge output to a float."""
    v = float(value)
    if v != v:  # NaN
        raise ValueError("Pointwise judge returned NaN.")
    return v


class CachedJudge:
    """Memoize judge calls so repeated (prompt, answers) inputs are not re-billed.

    Diagnostics and audits query the same inputs more than once (for example
    the original order is needed by both the position check and the pairwise
    length check), so wrapping a paid API judge in this class saves money.
    ``calls`` counts real calls; ``hits`` counts cache hits.
    """

    def __init__(self, fn: Callable[..., Any]):
        self.fn = fn
        self._cache: Dict[Tuple[str, ...], Any] = {}
        self.calls = 0
        self.hits = 0

    def __call__(self, *args: str) -> Any:
        key = tuple(args)
        if key in self._cache:
            self.hits += 1
            return self._cache[key]
        self.calls += 1
        out = self.fn(*args)
        self._cache[key] = out
        return out
