"""Alignment cost: how does an adjusted output compare with the raw one
against human judgments?

Removing a surface-form effect from judge outputs does not by itself give a
more valid measure, because that effect can carry real quality signal. So an
adjusted output is reported only next to its alignment change against human
labels, measured on items the adjuster was NOT fitted on, with a paired
bootstrap CI. Whatever the result, the raw score stays the reported score;
the adjusted one is an audit diagnostic.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np

from .stats import METRICS, Interval, bootstrap_ci

ALIGNMENT_COST = "alignment cost"
NO_DETECTABLE_CHANGE = "no detectable alignment change"
ALIGNMENT_GAIN = "alignment gain"


@dataclass
class AlignmentResult:
    metric: str
    n_test: int
    raw: Interval
    adjusted: Interval
    change: Interval  # adjusted minus raw, paired bootstrap; negative = cost
    verdict: str

    @property
    def cost_detected(self) -> bool:
        return self.verdict == ALIGNMENT_COST

    def message(self) -> str:
        d = self.change
        pct = int(round((1 - d.alpha) * 100))
        if self.verdict == ALIGNMENT_COST:
            head = "Adjustment COSTS alignment with humans"
            tail = f"the {pct}% CI of the change is entirely below zero."
        elif self.verdict == ALIGNMENT_GAIN:
            head = "Adjustment did not cost alignment here (alignment gain)"
            tail = (f"the {pct}% CI of the change is above zero. This shows that the removed "
                    "component was mostly noise on THIS data; it does not make the adjusted "
                    "score a replacement for the raw score.")
        else:
            head = "No detectable alignment change"
            tail = (f"the {pct}% CI of the change includes zero, so this data cannot rule out "
                    "an alignment cost.")
        small = " (fewer than 100 test items: CIs are wide)" if self.n_test < 100 else ""
        return (
            f"{head} on {self.metric} (n={self.n_test}{small}): "
            f"raw {self.raw.estimate:.3f} [{self.raw.low:.3f}, {self.raw.high:.3f}], "
            f"adjusted {self.adjusted.estimate:.3f} [{self.adjusted.low:.3f}, {self.adjusted.high:.3f}], "
            f"change {d}; {tail} Report the raw score; use the adjusted score as an audit diagnostic."
        )

    def table(self) -> str:
        rows = ["| | " + self.metric + " with humans | 95% CI |", "|---|---|---|"]
        for name, iv in (("raw judge (reported score)", self.raw),
                         ("adjusted (diagnostic)", self.adjusted),
                         ("alignment change", self.change)):
            rows.append(f"| {name} | {iv.estimate:+.3f} | [{iv.low:+.3f}, {iv.high:+.3f}] |")
        rows.append(f"| verdict | {self.verdict} | n_test={self.n_test} |")
        return "\n".join(rows)


def _verdict(change: Interval) -> str:
    if not np.isfinite(change.low) or not np.isfinite(change.high):
        return NO_DETECTABLE_CHANGE
    if change.high < 0:
        return ALIGNMENT_COST
    if change.low > 0:
        return ALIGNMENT_GAIN
    return NO_DETECTABLE_CHANGE


def alignment_change(
    raw: Sequence[float],
    adjusted: Sequence[float],
    human: Sequence[float],
    *,
    metric: str = "spearman",
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> AlignmentResult:
    """Agreement with humans of raw vs adjusted outputs, and the change.

    Pass only held-out items (items the adjuster was not fitted on).

    ``metric``: ``"spearman"``, ``"kendall"`` or ``"pearson"`` for pointwise
    scores; ``"agreement"`` (strict verdict match) or ``"expected_agreement"`` (a
    predicted tie earns half credit) for pairwise preferences, where human
    labels are 1 = A, 0 = B, 0.5 = tie.
    """
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {sorted(METRICS)}")
    f = METRICS[metric]
    r = np.asarray(raw, float)
    a = np.asarray(adjusted, float)
    h = np.asarray(human, float)
    if not (len(r) == len(a) == len(h)):
        raise ValueError("raw, adjusted and human must have the same length.")
    kw = dict(n_boot=n_boot, alpha=alpha, seed=seed)
    raw_iv = bootstrap_ci(lambda x, y: f(x, y), r, h, **kw)
    adj_iv = bootstrap_ci(lambda x, y: f(x, y), a, h, **kw)
    chg_iv = bootstrap_ci(lambda x, y, z: f(y, z) - f(x, z), r, a, h, **kw)
    return AlignmentResult(metric, len(h), raw_iv, adj_iv, chg_iv, _verdict(chg_iv))


def train_test_split(n: int, test_fraction: float = 0.5, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Random split of item indices into (calibration, test)."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be in (0, 1)")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_test = max(1, int(round(n * test_fraction)))
    return np.sort(perm[n_test:]), np.sort(perm[:n_test])
