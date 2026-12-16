"""Small statistics helpers: percentile bootstrap and agreement metrics."""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy import stats as _st


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    alpha: float = 0.05

    def excludes(self, value: float = 0.0) -> bool:
        """True when the whole CI lies strictly on one side of ``value``."""
        return bool(self.low > value or self.high < value)

    def __str__(self) -> str:
        return f"{self.estimate:+.3f} [{self.low:+.3f}, {self.high:+.3f}]"


def bootstrap_ci(
    stat: Callable[..., float],
    *arrays: Sequence,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Interval:
    """Percentile bootstrap CI, resampling rows (axis 0) of all arrays jointly.

    Resampling the same row indices for every array makes this a *paired*
    bootstrap, which is what you want when comparing two scores on the same
    items.
    """
    arrs = [np.asarray(a) for a in arrays]
    n = len(arrs[0])
    if any(len(a) != n for a in arrs):
        raise ValueError("All arrays must have the same length.")
    if n == 0:
        raise ValueError("Cannot bootstrap an empty sample.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        point = float(stat(*arrs))
        rng = np.random.default_rng(seed)
        vals = np.empty(n_boot)
        for b in range(n_boot):
            idx = rng.integers(0, n, n)
            vals[b] = stat(*[a[idx] for a in arrs])
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return Interval(point, float("nan"), float("nan"), alpha)
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return Interval(point, float(lo), float(hi), alpha)


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = _st.spearmanr(x, y).statistic
    return float(r)


def kendall(x: Sequence[float], y: Sequence[float]) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = _st.kendalltau(x, y).statistic  # tau-b, handles ties
    return float(r)


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = _st.pearsonr(x, y).statistic
    return float(r)


def decision(pref: Sequence[float], tie_band: float = 1e-9) -> np.ndarray:
    """Map preferences for slot A to verdicts: 1 (A), 0 (B), 0.5 (tie)."""
    p = np.asarray(pref, dtype=float)
    out = np.full(p.shape, 0.5)
    out[p > 0.5 + tie_band] = 1.0
    out[p < 0.5 - tie_band] = 0.0
    return out


def agreement(pred_pref: Sequence[float], human_pref: Sequence[float]) -> float:
    """Share of items where the judge's verdict (A / B / tie) matches the human's."""
    return float(np.mean(decision(pred_pref) == decision(human_pref)))


def expected_agreement(pred_pref: Sequence[float], human_pref: Sequence[float]) -> float:
    """Verdict match rate where a predicted tie on a non-tie human label earns 0.5.

    This is the accuracy you would expect if ties were broken by a coin flip,
    which makes an order-averaged judge (whose inconsistent pairs become ties)
    comparable with a single-order judge.
    """
    p = decision(pred_pref)
    h = decision(human_pref)
    credit = (p == h).astype(float)
    credit[(p == 0.5) & (h != 0.5)] = 0.5
    return float(np.mean(credit))


METRICS = {
    "spearman": spearman,
    "kendall": kendall,
    "pearson": pearson,
    "agreement": agreement,
    "expected_agreement": expected_agreement,
}
