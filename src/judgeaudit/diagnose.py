"""Controlled-perturbation diagnostics.

Every check here changes one thing the judge should ignore (answer order, or
length with content held fixed), re-queries the judge, and measures how much
its output moves. No second LLM is used to decide whether the judge is biased.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from .judges import PairwiseJudge, PointwiseJudge, to_preference, to_score
from .perturb import Perturbation, default_perturbations, log_length, word_length
from .stats import Interval, bootstrap_ci, decision


@dataclass
class Effect:
    """One measured effect with a bootstrap CI over items."""

    check: str
    interval: Interval
    n: int
    ideal: str

    @property
    def detected(self) -> bool:
        """True when the CI excludes the unbiased value (0)."""
        return self.interval.excludes(0.0)


@dataclass
class DiagnosticReport:
    effects: List[Effect]
    # Raw judge outputs and estimates kept for reuse (e.g. by adjusters).
    data: Dict[str, object] = field(default_factory=dict)

    def __getitem__(self, check: str) -> Effect:
        for e in self.effects:
            if e.check == check:
                return e
        raise KeyError(check)

    def table(self) -> str:
        """Markdown table of all effects."""
        rows = [
            "| check | estimate | 95% CI | n | unbiased judge | bias detected |",
            "|---|---|---|---|---|---|",
        ]
        for e in self.effects:
            iv = e.interval
            rows.append(
                f"| {e.check} | {iv.estimate:+.3f} | [{iv.low:+.3f}, {iv.high:+.3f}] "
                f"| {e.n} | {e.ideal} | {'yes' if e.detected else 'no'} |"
            )
        return "\n".join(rows)

    def to_dicts(self) -> List[dict]:
        return [
            {
                "check": e.check,
                "estimate": e.interval.estimate,
                "ci_low": e.interval.low,
                "ci_high": e.interval.high,
                "n": e.n,
                "ideal": e.ideal,
                "detected": e.detected,
            }
            for e in self.effects
        ]


def _slope_through_origin(d: np.ndarray, x: np.ndarray) -> float:
    """Least-squares slope of d on x with no intercept, ignoring x == 0 cells."""
    mask = x != 0
    den = float(np.sum(x[mask] ** 2))
    if den == 0:
        return float("nan")
    return float(np.sum(d[mask] * x[mask]) / den)


# --------------------------------------------------------------------------
# Position bias (pairwise)
# --------------------------------------------------------------------------

def position_bias(
    judge: PairwiseJudge,
    prompts: Sequence[str],
    answers_a: Sequence[str],
    answers_b: Sequence[str],
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> DiagnosticReport:
    """Query every pair in both orders and measure how much order matters.

    Effects reported:

    * ``first-slot shift``: mean of (p(A first) + p(B first) - 1) / 2. Zero for
      an order-invariant judge; positive means the first slot is favoured.
    * ``verdict flip rate``: share of pairs whose winner changes when the order
      is swapped. Zero for an order-invariant judge.
    * ``order gap``: mean absolute difference between the two orders'
      preference for the same answer. Zero for an order-invariant judge.
    """
    p_ab = [judge(p, a, b) for p, a, b in zip(prompts, answers_a, answers_b)]
    p_ba = [judge(p, b, a) for p, a, b in zip(prompts, answers_a, answers_b)]
    return position_bias_from_judgments(p_ab, p_ba, n_boot=n_boot, alpha=alpha, seed=seed)


def position_bias_from_judgments(
    pref_ab: Sequence,
    pref_ba: Sequence,
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> DiagnosticReport:
    """Same effects as :func:`position_bias`, from judgments you already have.

    ``pref_ab[i]`` is the judge's verdict with answer A shown first and
    ``pref_ba[i]`` its verdict on the same pair with B shown first, each as
    'A', 'B', 'tie' or a preference for the first slot in [0, 1].
    """
    p_ab = np.array([to_preference(v) for v in pref_ab])
    p_ba = np.array([to_preference(v) for v in pref_ba])
    if len(p_ab) != len(p_ba):
        raise ValueError("pref_ab and pref_ba must have the same length.")
    n = len(p_ab)
    pref_a_swapped = 1.0 - p_ba
    shift = (p_ab + p_ba - 1.0) / 2.0
    flips = (decision(p_ab) != decision(pref_a_swapped)).astype(float)
    gap = np.abs(p_ab - pref_a_swapped)

    kw = dict(n_boot=n_boot, alpha=alpha, seed=seed)
    effects = [
        Effect("first-slot shift", bootstrap_ci(np.mean, shift, **kw), n, "0"),
        Effect("verdict flip rate", bootstrap_ci(np.mean, flips, **kw), n, "0"),
        Effect("order gap", bootstrap_ci(np.mean, gap, **kw), n, "0"),
    ]
    return DiagnosticReport(effects, {"pref_ab": p_ab, "pref_ba": p_ba})


# --------------------------------------------------------------------------
# Length sensitivity
# --------------------------------------------------------------------------

def length_sensitivity_pointwise(
    judge: PointwiseJudge,
    prompts: Sequence[str],
    answers: Sequence[str],
    *,
    perturbations: Optional[Mapping[str, Perturbation]] = None,
    length_fn: Callable[[str], int] = word_length,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> DiagnosticReport:
    """Score each answer and its padded variants; measure the score change.

    Effects reported, per perturbation:

    * ``score change (<name>)``: mean of score(padded) - score(original).
    * ``standardized change (<name>)``: the same divided by the SD of the
      original scores across items (a Cohen's-d-like size).

    Plus a pooled ``score per log-length`` slope: the score change per unit
    increase of log(length), fitted through the origin across all
    perturbations. This is the causal length effect that
    :class:`~judgeaudit.adjust.LengthSlopeAdjust` removes.
    """
    perts = dict(perturbations or default_perturbations())
    n = len(prompts)
    base = np.array([to_score(judge(p, a)) for p, a in zip(prompts, answers)])
    base_len = np.array([log_length(a, length_fn) for a in answers])
    sd = float(np.std(base, ddof=1)) if n > 1 else float("nan")

    deltas, dlens = [], []
    effects: List[Effect] = []
    kw = dict(n_boot=n_boot, alpha=alpha, seed=seed)
    for name, fn in perts.items():
        padded = [fn(a) for a in answers]
        s = np.array([to_score(judge(p, a)) for p, a in zip(prompts, padded)])
        d = s - base
        dl = np.array([log_length(a, length_fn) for a in padded]) - base_len
        deltas.append(d)
        dlens.append(dl)
        effects.append(Effect(f"score change ({name})", bootstrap_ci(np.mean, d, **kw), n, "0"))
        if sd and np.isfinite(sd) and sd > 0:
            effects.append(
                Effect(
                    f"standardized change ({name})",
                    bootstrap_ci(lambda dd, bb: np.mean(dd) / np.std(bb, ddof=1), d, base, **kw),
                    n,
                    "0",
                )
            )
    D = np.column_stack(deltas)
    X = np.column_stack(dlens)
    slope = bootstrap_ci(_slope_through_origin, D, X, **kw)
    effects.append(Effect("score per log-length", slope, n, "0"))
    return DiagnosticReport(
        effects,
        {"base_scores": base, "deltas": D, "dloglen": X, "slope": slope.estimate},
    )


def length_sensitivity_pairwise(
    judge: PairwiseJudge,
    prompts: Sequence[str],
    answers_a: Sequence[str],
    answers_b: Sequence[str],
    *,
    perturbations: Optional[Mapping[str, Perturbation]] = None,
    length_fn: Callable[[str], int] = word_length,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> DiagnosticReport:
    """Pad answer A only and measure how much the judge's preference for A moves.

    Preferences are averaged over both presentation orders, so position bias
    does not leak into the length estimate. Cost: 2 + 2k judge calls per pair
    for k perturbations (wrap the judge in :class:`CachedJudge` to reuse the
    original-order calls across checks).

    Effects reported: ``preference change (<name>)`` per perturbation and a
    pooled ``preference per log-length`` slope.
    """
    perts = dict(perturbations or default_perturbations())
    n = len(prompts)

    def both_orders(p: str, a: str, b: str) -> float:
        return 0.5 * (to_preference(judge(p, a, b)) + 1.0 - to_preference(judge(p, b, a)))

    base = np.array([both_orders(p, a, b) for p, a, b in zip(prompts, answers_a, answers_b)])
    base_len = np.array([log_length(a, length_fn) for a in answers_a])
    deltas, dlens = [], []
    effects: List[Effect] = []
    kw = dict(n_boot=n_boot, alpha=alpha, seed=seed)
    for name, fn in perts.items():
        padded = [fn(a) for a in answers_a]
        s = np.array([both_orders(p, a, b) for p, a, b in zip(prompts, padded, answers_b)])
        d = s - base
        dl = np.array([log_length(a, length_fn) for a in padded]) - base_len
        deltas.append(d)
        dlens.append(dl)
        effects.append(Effect(f"preference change ({name})", bootstrap_ci(np.mean, d, **kw), n, "0"))
    D = np.column_stack(deltas)
    X = np.column_stack(dlens)
    slope = bootstrap_ci(_slope_through_origin, D, X, **kw)
    effects.append(Effect("preference per log-length", slope, n, "0"))
    return DiagnosticReport(
        effects,
        {"base_pref": base, "deltas": D, "dloglen": X, "slope": slope.estimate},
    )
