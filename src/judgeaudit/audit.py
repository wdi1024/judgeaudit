"""One-call audits.

1. Diagnose format effects (order, length) on a calibration split by
   controlled perturbation.
2. Fit an adjuster on the calibration split.
3. On a held-out split, report side by side:
   * how much the adjustment reduces each format effect, and
   * what it does to agreement with human labels (the alignment cost),
   both with paired-bootstrap CIs.

The raw judge score stays the reported score. The adjusted score is an audit
diagnostic and is never offered as a replacement, whatever the alignment
result. See "When Residualization Helps an Audit: Format Effects, Slice
Gains, and Their Limits" (arXiv:2609.24194) for the framing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from .adjust import (
    Chain,
    LengthSlopeAdjust,
    PairwiseAdjuster,
    PairwiseData,
    PairwiseLengthAdjust,
    PointwiseAdjuster,
    PointwiseData,
    PositionAverage,
)
from .diagnose import (
    DiagnosticReport,
    _slope_through_origin,
    length_sensitivity_pairwise,
    length_sensitivity_pointwise,
    position_bias,
)
from .judges import CachedJudge, PairwiseJudge, PointwiseJudge, to_preference, to_score
from .perturb import Perturbation, default_perturbations, log_length, word_length
from .stats import Interval, bootstrap_ci
from .validate import AlignmentResult, alignment_change, train_test_split

PRIMARY_NOTE = ("Raw judge scores are the reported scores. Adjusted scores are an audit "
                "diagnostic, shown only with their alignment change against humans; "
                "they are not a replacement for the raw scores.")


@dataclass
class FormatEffect:
    """A format effect on the held-out split, measured on raw and adjusted outputs."""

    effect: str
    raw: Interval
    adjusted: Interval
    reduction: Interval  # |raw| - |adjusted|, paired bootstrap; positive = smaller effect
    n: int


def _format_table(effects: List[FormatEffect]) -> str:
    rows = ["| format effect (held-out) | raw judge | adjusted (diagnostic) | reduction in size |",
            "|---|---|---|---|"]
    for e in effects:
        rows.append(f"| {e.effect} | {e.raw} | {e.adjusted} | {e.reduction} |")
    return "\n".join(rows)


@dataclass
class AuditReport:
    diagnostics: List[DiagnosticReport]
    adjuster: object
    format_effects: List[FormatEffect]
    alignment: AlignmentResult
    n_calibration: int
    n_test: int
    judge_calls: Optional[int] = None
    extra: Dict[str, object] = field(default_factory=dict)

    @property
    def raw_test_scores(self) -> np.ndarray:
        """The reported scores on the held-out split."""
        return np.asarray(self.extra["raw_test"])

    @property
    def adjusted_test_scores(self) -> np.ndarray:
        """Diagnostic only. Do not report these in place of the raw scores."""
        return np.asarray(self.extra["adjusted_test"])

    def headline(self) -> str:
        parts = []
        for e in self.format_effects:
            parts.append(f"{e.effect} {e.raw.estimate:+.3f} -> {e.adjusted.estimate:+.3f}")
        a = self.alignment
        return (f"Adjustment (diagnostic): {'; '.join(parts)}; alignment with humans "
                f"{a.raw.estimate:.3f} -> {a.adjusted.estimate:.3f}, change {a.change} "
                f"({a.verdict}). Report the raw score.")

    def summary(self) -> str:
        parts = [PRIMARY_NOTE, "", f"## 1. Format effects found (calibration split, n={self.n_calibration})", ""]
        for d in self.diagnostics:
            parts += [d.table(), ""]
        parts += [f"## 2. Adjustment used for diagnosis: {type(self.adjuster).__name__}", ""]
        params = getattr(self.adjuster, "params", lambda: {})()
        if params:
            parts += ["| parameter | value |", "|---|---|"]
            parts += [f"| {k} | {v:.4f} |" for k, v in params.items()]
            parts.append("")
        parts += [f"## 3. What the adjustment removes, and what it costs (held-out split, n={self.n_test})", "",
                  _format_table(self.format_effects), "",
                  self.alignment.table(), "", self.alignment.message(), "", self.headline()]
        if self.judge_calls is not None:
            parts += ["", f"Judge calls made: {self.judge_calls}"]
        return "\n".join(parts)


def _take(seq: Sequence, idx: np.ndarray) -> list:
    return [seq[i] for i in idx]


def _effect(name: str, D_raw: np.ndarray, D_adj: np.ndarray, X: np.ndarray, n_boot: int, seed: int) -> FormatEffect:
    kw = dict(n_boot=n_boot, seed=seed)
    raw = bootstrap_ci(_slope_through_origin, D_raw, X, **kw)
    adj = bootstrap_ci(_slope_through_origin, D_adj, X, **kw)
    red = bootstrap_ci(
        lambda r, a, x: abs(_slope_through_origin(r, x)) - abs(_slope_through_origin(a, x)),
        D_raw, D_adj, X, **kw,
    )
    return FormatEffect(name, raw, adj, red, len(X))


# --------------------------------------------------------------------------
# Held-out format effects
# --------------------------------------------------------------------------

def format_effect_pointwise(
    judge: PointwiseJudge,
    adjuster: PointwiseAdjuster,
    prompts: Sequence[str],
    answers: Sequence[str],
    raw_scores: Sequence[float],
    *,
    perturbations: Optional[Mapping[str, Perturbation]] = None,
    length_fn: Callable[[str], int] = word_length,
    n_boot: int = 2000,
    seed: int = 0,
) -> List[FormatEffect]:
    """Score per log-length of raw vs adjusted outputs, by the padding experiment."""
    perts = dict(perturbations or default_perturbations())
    raw = np.asarray(raw_scores, float)
    adj_base = adjuster.transform(PointwiseData(prompts, answers, raw))
    base_len = np.array([log_length(a, length_fn) for a in answers])
    Dr, Da, X = [], [], []
    for fn in perts.values():
        padded = [fn(a) for a in answers]
        rp = np.array([to_score(judge(p, a)) for p, a in zip(prompts, padded)])
        ap = adjuster.transform(PointwiseData(prompts, padded, rp))
        Dr.append(rp - raw)
        Da.append(ap - adj_base)
        X.append(np.array([log_length(a, length_fn) for a in padded]) - base_len)
    return [_effect("score per log-length", np.column_stack(Dr), np.column_stack(Da),
                    np.column_stack(X), n_boot, seed)]


def format_effect_pairwise(
    judge: PairwiseJudge,
    adjuster: PairwiseAdjuster,
    prompts: Sequence[str],
    answers_a: Sequence[str],
    answers_b: Sequence[str],
    *,
    check_length: bool = True,
    perturbations: Optional[Mapping[str, Perturbation]] = None,
    length_fn: Callable[[str], int] = word_length,
    n_boot: int = 2000,
    seed: int = 0,
) -> List[FormatEffect]:
    """Order gap and (optionally) preference per log-length, raw vs adjusted.

    Raw means the judge queried once in the given order. The adjusted output
    is recomputed with the pair swapped to measure its own order gap.
    """
    kw = dict(n_boot=n_boot, seed=seed)

    def prefs(a_list, b_list):
        ab = np.array([to_preference(judge(p, a, b)) for p, a, b in zip(prompts, a_list, b_list)])
        ba = np.array([to_preference(judge(p, b, a)) for p, a, b in zip(prompts, a_list, b_list)])
        return ab, ba

    p_ab, p_ba = prefs(answers_a, answers_b)
    adj = adjuster.transform(PairwiseData(prompts, answers_a, answers_b, p_ab, p_ba))
    adj_sw = adjuster.transform(PairwiseData(prompts, answers_b, answers_a, p_ba, p_ab))
    gap_raw = np.abs(p_ab - (1.0 - p_ba))
    gap_adj = np.abs(adj - (1.0 - adj_sw))
    effects = [FormatEffect(
        "order gap",
        bootstrap_ci(np.mean, gap_raw, **kw),
        bootstrap_ci(np.mean, gap_adj, **kw),
        bootstrap_ci(lambda r, a: np.mean(r) - np.mean(a), gap_raw, gap_adj, **kw),
        len(gap_raw),
    )]
    if check_length:
        base_len = np.array([log_length(a, length_fn) for a in answers_a])
        Dr, Da, X = [], [], []
        for fn in dict(perturbations or default_perturbations()).values():
            padded = [fn(a) for a in answers_a]
            q_ab, q_ba = prefs(padded, answers_b)
            adj_p = adjuster.transform(PairwiseData(prompts, padded, answers_b, q_ab, q_ba))
            Dr.append(q_ab - p_ab)
            Da.append(adj_p - adj)
            X.append(np.array([log_length(a, length_fn) for a in padded]) - base_len)
        effects.append(_effect("preference per log-length", np.column_stack(Dr), np.column_stack(Da),
                               np.column_stack(X), n_boot, seed))
    return effects


# --------------------------------------------------------------------------
# Audits
# --------------------------------------------------------------------------

def audit_pointwise(
    judge: PointwiseJudge,
    prompts: Sequence[str],
    answers: Sequence[str],
    human_scores: Sequence[float],
    *,
    adjuster: Optional[PointwiseAdjuster] = None,
    perturbations: Optional[Mapping[str, Perturbation]] = None,
    length_fn: Callable[[str], int] = word_length,
    metric: str = "spearman",
    test_fraction: float = 0.5,
    n_boot: int = 2000,
    seed: int = 0,
) -> AuditReport:
    """Length audit of a pointwise judge.

    Default adjuster: :class:`LengthSlopeAdjust` with its slope from the
    padding experiment on the calibration split.
    """
    n = len(prompts)
    if not (len(answers) == len(human_scores) == n):
        raise ValueError("prompts, answers and human_scores must have the same length.")
    cj = judge if isinstance(judge, CachedJudge) else CachedJudge(judge)
    cal, test = train_test_split(n, test_fraction, seed)
    human = np.asarray(human_scores, float)

    diag = length_sensitivity_pointwise(
        cj, _take(prompts, cal), _take(answers, cal),
        perturbations=perturbations, length_fn=length_fn, n_boot=n_boot, seed=seed,
    )
    if adjuster is None:
        adjuster = LengthSlopeAdjust(source="fixed", slope=float(diag.data["slope"]), length_fn=length_fn)
    cal_data = PointwiseData(_take(prompts, cal), _take(answers, cal), np.asarray(diag.data["base_scores"]))
    adjuster.fit(cal_data, cj)

    tp, ta = _take(prompts, test), _take(answers, test)
    raw = np.array([to_score(cj(p, a)) for p, a in zip(tp, ta)])
    adjusted = adjuster.transform(PointwiseData(tp, ta, raw))
    effects = format_effect_pointwise(cj, adjuster, tp, ta, raw, perturbations=perturbations,
                                      length_fn=length_fn, n_boot=n_boot, seed=seed)
    align = alignment_change(raw, adjusted, human[test], metric=metric, n_boot=n_boot, seed=seed)
    return AuditReport([diag], adjuster, effects, align, len(cal), len(test), cj.calls,
                       {"raw_test": raw, "adjusted_test": adjusted, "test_index": test})


def audit_pairwise(
    judge: PairwiseJudge,
    prompts: Sequence[str],
    answers_a: Sequence[str],
    answers_b: Sequence[str],
    human_prefs: Sequence[float],
    *,
    adjuster: Optional[PairwiseAdjuster] = None,
    perturbations: Optional[Mapping[str, Perturbation]] = None,
    length_fn: Callable[[str], int] = word_length,
    check_length: bool = True,
    metric: str = "expected_agreement",
    test_fraction: float = 0.5,
    n_boot: int = 2000,
    seed: int = 0,
) -> AuditReport:
    """Position (and optionally length) audit of a pairwise judge.

    ``human_prefs``: 1 = humans prefer A, 0 = prefer B, 0.5 = tie.
    ``metric``: ``"expected_agreement"`` (default; a predicted tie earns half
    credit) or ``"agreement"`` (strict verdict match).

    The raw output is the judge queried once in the given order, which is how
    most pipelines use it. Default adjuster: :class:`PositionAverage`,
    followed by :class:`PairwiseLengthAdjust` when ``check_length`` is True.
    """
    n = len(prompts)
    if not (len(answers_a) == len(answers_b) == len(human_prefs) == n):
        raise ValueError("prompts, answers_a, answers_b and human_prefs must have the same length.")
    cj = judge if isinstance(judge, CachedJudge) else CachedJudge(judge)
    cal, test = train_test_split(n, test_fraction, seed)
    human = np.asarray(human_prefs, float)
    cp, ca, cb = _take(prompts, cal), _take(answers_a, cal), _take(answers_b, cal)

    diags = [position_bias(cj, cp, ca, cb, n_boot=n_boot, seed=seed)]
    if check_length:
        diags.append(length_sensitivity_pairwise(
            cj, cp, ca, cb, perturbations=perturbations, length_fn=length_fn, n_boot=n_boot, seed=seed,
        ))
    if adjuster is None:
        if check_length:
            adjuster = Chain(PositionAverage(),
                             PairwiseLengthAdjust(slope=float(diags[1].data["slope"]), length_fn=length_fn))
        else:
            adjuster = PositionAverage()
    pos = diags[0].data
    adjuster.fit(PairwiseData(cp, ca, cb, np.asarray(pos["pref_ab"]), np.asarray(pos["pref_ba"])), cj)

    tp, ta, tb = _take(prompts, test), _take(answers_a, test), _take(answers_b, test)
    p_ab = np.array([to_preference(cj(p, a, b)) for p, a, b in zip(tp, ta, tb)])
    p_ba = np.array([to_preference(cj(p, b, a)) for p, a, b in zip(tp, ta, tb)])
    adjusted = adjuster.transform(PairwiseData(tp, ta, tb, p_ab, p_ba))
    effects = format_effect_pairwise(cj, adjuster, tp, ta, tb, check_length=check_length,
                                     perturbations=perturbations, length_fn=length_fn,
                                     n_boot=n_boot, seed=seed)
    align = alignment_change(p_ab, adjusted, human[test], metric=metric, n_boot=n_boot, seed=seed)
    return AuditReport(diags, adjuster, effects, align, len(cal), len(test), cj.calls,
                       {"raw_test": p_ab, "adjusted_test": adjusted, "test_index": test})
