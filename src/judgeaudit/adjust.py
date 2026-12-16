"""Post-hoc adjusters: audit diagnostics, not replacement scores.

An adjuster removes a predictable surface-form component (answer order,
answer length) from judge outputs. The adjusted output is an AUDIT DIAGNOSTIC:
it shows how much of the judge's output that component accounts for. It is
not a better score to report in place of the raw one, because the removed
component can carry real quality signal, and removing it can lower agreement
with the quality you actually meant to measure. This framing follows
"When Residualization Helps an Audit: Format Effects, Slice Gains, and Their
Limits" (arXiv:2609.24194).

Keep the raw score as the reported score. Report an adjusted score only next
to its alignment cost against human labels, which :func:`judgeaudit.audit_pointwise`
and :func:`judgeaudit.audit_pairwise` compute for you.

An adjuster is fitted on a calibration split and applied to held-out items.
Adjusters never see human labels unless you write one that does.

Plugging in your own method
---------------------------
Subclass :class:`PointwiseAdjuster` or :class:`PairwiseAdjuster` and
implement ``fit`` and ``transform``. The audit pipeline reports its format-effect
reduction and alignment change exactly as for the built-ins.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from .judges import PairwiseJudge, PointwiseJudge
from .perturb import Perturbation, log_length, word_length


@dataclass
class PointwiseData:
    prompts: Sequence[str]
    answers: Sequence[str]
    scores: np.ndarray  # raw judge scores


@dataclass
class PairwiseData:
    prompts: Sequence[str]
    answers_a: Sequence[str]
    answers_b: Sequence[str]
    pref_ab: np.ndarray  # judge(prompt, a, b): preference for a in slot A
    pref_ba: Optional[np.ndarray] = None  # judge(prompt, b, a): preference for b in slot A


class PointwiseAdjuster(ABC):
    """Base class. ``transform`` returns adjusted scores for diagnosis only."""

    def fit(self, data: PointwiseData, judge: Optional[PointwiseJudge] = None) -> "PointwiseAdjuster":
        return self

    @abstractmethod
    def transform(self, data: PointwiseData) -> np.ndarray:
        """Return adjusted scores (diagnostic), one per item."""

    def params(self) -> Dict[str, float]:
        return {}


class PairwiseAdjuster(ABC):
    """Base class. ``transform`` returns adjusted preferences for diagnosis only."""

    def fit(self, data: PairwiseData, judge: Optional[PairwiseJudge] = None) -> "PairwiseAdjuster":
        return self

    @abstractmethod
    def transform(self, data: PairwiseData) -> np.ndarray:
        """Return adjusted preferences for answer A (diagnostic), in [0, 1]."""

    def params(self) -> Dict[str, float]:
        return {}


# --------------------------------------------------------------------------
# Pointwise
# --------------------------------------------------------------------------

class Identity(PointwiseAdjuster):
    """No adjustment. Useful as a baseline."""

    def transform(self, data: PointwiseData) -> np.ndarray:
        return np.asarray(data.scores, dtype=float)


class LengthSlopeAdjust(PointwiseAdjuster):
    """Remove a linear effect of log(length) from pointwise scores.

    ``adjusted = score - slope * (log_len(answer) - mean log_len on calibration)``

    How the slope is obtained (``source``):

    * ``"perturbation"`` (default): from the controlled padding experiment on
      the calibration split. This estimates only how much the judge rewards
      *extra length with the same content*, so it does not remove any real
      link between length and quality.
    * ``"regression"``: ordinary least squares of score on log(length) on the
      calibration split. Cheaper (no extra judge calls) but it also removes
      any *genuine* length-quality relationship, so its alignment cost is
      usually larger. Included as a comparison point.
    * ``"fixed"``: use the ``slope`` you pass in.
    """

    def __init__(
        self,
        source: str = "perturbation",
        slope: Optional[float] = None,
        perturbations: Optional[Mapping[str, Perturbation]] = None,
        length_fn: Callable[[str], int] = word_length,
    ):
        if source not in {"perturbation", "regression", "fixed"}:
            raise ValueError("source must be 'perturbation', 'regression' or 'fixed'")
        if source == "fixed" and slope is None:
            raise ValueError("source='fixed' needs slope=")
        self.source = source
        self.slope = slope
        self.perturbations = perturbations
        self.length_fn = length_fn
        self.ref_loglen = 0.0

    def _loglens(self, answers: Sequence[str]) -> np.ndarray:
        return np.array([log_length(a, self.length_fn) for a in answers])

    def fit(self, data: PointwiseData, judge: Optional[PointwiseJudge] = None) -> "LengthSlopeAdjust":
        ll = self._loglens(data.answers)
        self.ref_loglen = float(np.mean(ll))
        if self.source == "regression":
            x = ll - ll.mean()
            den = float(np.sum(x**2))
            self.slope = float(np.sum(x * (np.asarray(data.scores) - np.mean(data.scores))) / den) if den else 0.0
        elif self.source == "perturbation" and self.slope is None:
            if judge is None:
                raise ValueError("source='perturbation' needs the judge (or pass slope=)")
            from .diagnose import length_sensitivity_pointwise

            rep = length_sensitivity_pointwise(
                judge, data.prompts, data.answers,
                perturbations=self.perturbations, length_fn=self.length_fn, n_boot=200,
            )
            self.slope = float(rep.data["slope"])
        return self

    def transform(self, data: PointwiseData) -> np.ndarray:
        if self.slope is None:
            raise RuntimeError("Call fit() first.")
        return np.asarray(data.scores, dtype=float) - self.slope * (self._loglens(data.answers) - self.ref_loglen)

    def params(self) -> Dict[str, float]:
        return {"slope": float(self.slope) if self.slope is not None else float("nan"),
                "ref_loglen": self.ref_loglen}


# --------------------------------------------------------------------------
# Pairwise
# --------------------------------------------------------------------------

class PositionAverage(PairwiseAdjuster):
    """Average the preference over both presentation orders.

    ``adjusted = (pref_ab + (1 - pref_ba)) / 2``. Needs both orders, so it
    doubles the number of judge calls. With hard A/B verdicts, pairs that flip
    become ties (0.5).
    """

    def transform(self, data: PairwiseData) -> np.ndarray:
        if data.pref_ba is None:
            raise ValueError("PositionAverage needs pref_ba (the swapped-order outputs).")
        return 0.5 * (np.asarray(data.pref_ab, float) + 1.0 - np.asarray(data.pref_ba, float))


class PairwiseLengthAdjust(PairwiseAdjuster):
    """Subtract a linear effect of the log-length difference from preferences.

    ``adjusted = clip(pref - slope * (log_len(a) - log_len(b)), 0, 1)``

    The slope comes from :func:`~judgeaudit.diagnose.length_sensitivity_pairwise`
    on the calibration split (order-averaged), or is passed in. Put
    :class:`PositionAverage` before it in a :class:`Chain` so it acts on
    order-averaged preferences, which is the scale its slope was measured on.
    Linear on the probability scale is a crude model near 0 and 1.
    """

    def __init__(
        self,
        slope: Optional[float] = None,
        perturbations: Optional[Mapping[str, Perturbation]] = None,
        length_fn: Callable[[str], int] = word_length,
    ):
        self.slope = slope
        self.perturbations = perturbations
        self.length_fn = length_fn

    def fit(self, data: PairwiseData, judge: Optional[PairwiseJudge] = None) -> "PairwiseLengthAdjust":
        if self.slope is None:
            if judge is None:
                raise ValueError("PairwiseLengthAdjust needs the judge to estimate its slope (or pass slope=)")
            from .diagnose import length_sensitivity_pairwise

            rep = length_sensitivity_pairwise(
                judge, data.prompts, data.answers_a, data.answers_b,
                perturbations=self.perturbations, length_fn=self.length_fn, n_boot=200,
            )
            self.slope = float(rep.data["slope"])
        return self

    def transform(self, data: PairwiseData) -> np.ndarray:
        if self.slope is None:
            raise RuntimeError("Call fit() first.")
        la = np.array([log_length(a, self.length_fn) for a in data.answers_a])
        lb = np.array([log_length(b, self.length_fn) for b in data.answers_b])
        return np.clip(np.asarray(data.pref_ab, float) - self.slope * (la - lb), 0.0, 1.0)

    def params(self) -> Dict[str, float]:
        return {"slope": float(self.slope) if self.slope is not None else float("nan")}


class Chain(PairwiseAdjuster):
    """Apply pairwise adjusters in order. After the first, ``pref_ba`` is dropped."""

    def __init__(self, *steps: PairwiseAdjuster):
        self.steps: List[PairwiseAdjuster] = list(steps)

    def fit(self, data: PairwiseData, judge: Optional[PairwiseJudge] = None) -> "Chain":
        cur = data
        for step in self.steps:
            step.fit(cur, judge)
            cur = replace(cur, pref_ab=step.transform(cur), pref_ba=None)
        return self

    def transform(self, data: PairwiseData) -> np.ndarray:
        cur = data
        for step in self.steps:
            cur = replace(cur, pref_ab=step.transform(cur), pref_ba=None)
        return np.asarray(cur.pref_ab, float)

    def params(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for i, s in enumerate(self.steps):
            for k, v in s.params().items():
                out[f"{i}.{type(s).__name__}.{k}"] = v
        return out
