"""Cross-fitted residualization audit, following arXiv:2609.24194.

"When Residualization Helps an Audit: Format Effects, Slice Gains, and Their
Limits." This module implements the paper's observational audit procedure
(its Algorithm 1) as read from the public arXiv text. The adjusted score it
produces is an AUDIT DIAGNOSTIC reported beside its full-population alignment
cost. It is never a replacement for the raw score.

Inputs per example
------------------
* ``s``: the audited score (judge score, reward, reranker logit).
* ``phi``: prespecified partial-input surface features (position, length,
  one-sided lexical cues, ...), shape (n, d).
* ``y``: a binary construct label from a provenance-separated source
  (for example human labels collected independently of the judge).
* ``groups``: optional cluster ids (query or problem id) for grouped
  cross-fitting and clustered bootstrap.
* ``artifact_cols``: columns of ``phi`` forming the putative-artifact block
  ``phi_a`` used by the surface predictor (default: all of ``phi``). The
  adjustment itself always uses all of ``phi``.

Procedure (outcome names as in the paper)
-----------------------------------------
1. Surface predictor ``a_hat``: out-of-fold logistic prediction of ``y`` from
   ``phi_a``; ``c_hat`` is its logit. If AUC(y, a_hat) < 0.65:
   "no usable slice".
2. Slice: ``tau = Quantile(a_hat, 1 - mean(y))``; slice = examples where
   ``1[a_hat > tau] != y``. Undefined if it lacks either class.
3. Removed component ``g_hat``: out-of-fold ridge prediction of ``s`` from
   ``phi``. Screen: refuse if R^2(phi -> s) < 0.05 or
   A(s) - A_slice(s) < 0.03: "refused at the screen".
4. ``s_adj = s - g_hat`` (Eq. 1).
5. Decorrelation: |corr(s_adj, c_hat)| <= 0.05 on the point estimate,
   reported as a separate met / not-met field with a bootstrap interval.
6. Slice gain ``G = A_slice(s_adj) - A_slice(s)``: established only if its
   clustered bootstrap interval lies entirely above zero; otherwise
   "no gain established".
7. The full-population alignment change A(s_adj) - A(s) is always reported
   beside any slice gain.

Ported from the authors' public reference code (MIT License,
github.com/wdi1024/residualization-audit, commit 34d2982, mainly
grouped_rerun/grouped_full.py), reimplemented on numpy/scipy:

* surface predictor: standardized features, L2 logistic regression with
  penalty equivalent to scikit-learn's default C=1.0, unpenalized intercept;
  ``c_hat`` is its decision function (logit);
* removed component: ridge regression with ``alpha=1.0`` on the features'
  native scale (centred, not standardized), with intercept; sparse feature
  matrices (e.g. TF-IDF blocks) are supported;
* folds: grouped 5-fold, groups assigned largest-first to the lightest fold
  (scikit-learn ``GroupKFold`` without shuffling);
* intervals: 1,000-resample percentile bootstrap clustered by group, seed 0;
  a slice-gain resample draws only the groups that touch the slice and skips
  draws with a single class, as the reference code does.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, lsqr
from scipy.stats import rankdata

from .stats import Interval

NO_USABLE_SLICE = "no usable slice"
SLICE_UNDEFINED = "slice undefined"
REFUSED_AT_SCREEN = "refused at the screen"
NO_GAIN_ESTABLISHED = "no gain established"
SLICE_GAIN = "slice gain measured"


# --------------------------------------------------------------------------
# Small numerical helpers (numpy only)
# --------------------------------------------------------------------------

def auc(y: Sequence[float], u: Sequence[float]) -> float:
    """ROC AUC of score u for binary labels y (ties count half). NaN if one class."""
    y = np.asarray(y).astype(bool)
    u = np.asarray(u, float)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(u)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _standardize(Xtr: np.ndarray, Xte: np.ndarray):
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd[sd == 0] = 1.0
    return (Xtr - mu) / sd, (Xte - mu) / sd


def _ridge_fit_predict(Xtr, ytr, Xte, alpha: float) -> np.ndarray:
    """Ridge with intercept on the native feature scale (X and y centred)."""
    ym = float(np.mean(ytr))
    if sparse.issparse(Xtr):
        Xtr = sparse.csr_matrix(Xtr)
        mu = np.asarray(Xtr.mean(0)).ravel()
        n, d = Xtr.shape
        op = LinearOperator(
            (n, d),
            matvec=lambda w: Xtr @ w - mu @ w,
            rmatvec=lambda r: Xtr.T @ r - mu * r.sum(),
            dtype=float,
        )
        beta = lsqr(op, ytr - ym, damp=np.sqrt(alpha), atol=1e-10, btol=1e-10, iter_lim=5000)[0]
        return ym + sparse.csr_matrix(Xte) @ beta - mu @ beta
    mu = Xtr.mean(0)
    Xc = Xtr - mu
    d = Xc.shape[1]
    beta = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(d), Xc.T @ (ytr - ym))
    return ym + (Xte - mu) @ beta


def _logistic_fit_predict(Xtr, ytr, Xte, C: float = 1.0, iters: int = 200) -> np.ndarray:
    """Standardized L2 logistic regression (scikit-learn objective, C=1); returns the logit for Xte."""
    Xtr, Xte = _standardize(np.asarray(Xtr, float), np.asarray(Xte, float))
    Xtr = np.column_stack([np.ones(len(Xtr)), Xtr])
    Xte = np.column_stack([np.ones(len(Xte)), Xte])
    w = np.zeros(Xtr.shape[1])
    pen = np.eye(len(w)) / C
    pen[0, 0] = 0.0
    for _ in range(iters):
        z = np.clip(Xtr @ w, -30, 30)
        p = 1 / (1 + np.exp(-z))
        grad = Xtr.T @ (p - ytr) + pen @ w
        H = (Xtr * (p * (1 - p))[:, None]).T @ Xtr + pen + 1e-10 * np.eye(len(w))
        step = np.linalg.solve(H, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    return Xte @ w


def group_kfold(groups: np.ndarray, k: int = 5) -> np.ndarray:
    """Fold id per row: groups placed largest first into the lightest fold."""
    uniq, gidx = np.unique(groups, return_inverse=True)
    if k > len(uniq):
        raise ValueError(f"Need at least {k} groups for {k}-fold cross-fitting.")
    sizes = np.bincount(gidx)
    order = np.argsort(sizes, kind="stable")[::-1]
    load = np.zeros(k)
    g2f = np.zeros(len(uniq), int)
    for g in order:
        f = int(np.argmin(load))
        load[f] += sizes[g]
        g2f[g] = f
    return g2f[gidx]


def crossfit(X, target: np.ndarray, groups: np.ndarray, kind: str,
             k: int = 5, alpha: float = 1.0) -> np.ndarray:
    """Out-of-fold predictions; every fold is predicted by a model fit on the others."""
    fold = group_kfold(groups, k)
    out = np.empty(len(target))
    for f in range(k):
        te = np.flatnonzero(fold == f)
        tr = np.flatnonzero(fold != f)
        if kind == "ridge":
            out[te] = _ridge_fit_predict(X[tr], target[tr], X[te], alpha)
        elif kind == "logistic":
            out[te] = _logistic_fit_predict(X[tr], target[tr], X[te])
        else:
            raise ValueError(kind)
    return out


def _cluster_bootstrap(stat, groups: np.ndarray, mask: np.ndarray, n_boot: int,
                       rng: np.random.Generator, alpha: float = 0.05):
    """Percentile interval of stat(idx) over resamples of the groups that touch ``mask``.

    ``idx`` holds only rows inside ``mask``. Non-finite draws are skipped.
    """
    gs = np.unique(groups[mask])
    rows = {g: np.flatnonzero(mask & (groups == g)) for g in gs}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(gs, size=len(gs), replace=True)
        v = stat(np.concatenate([rows[g] for g in pick]))
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


# --------------------------------------------------------------------------
# The audit
# --------------------------------------------------------------------------

@dataclass
class ResidualizationAudit:
    outcome: str
    n: int
    A_surface: float  # A(a_hat)
    slice_size: Optional[int] = None
    r2_phi_to_s: Optional[float] = None
    delta_slice: Optional[float] = None  # A(s) - A_slice(s)
    s_adj: Optional[np.ndarray] = None  # diagnostic only
    decorrelation: Optional[Interval] = None  # |corr(s_adj, c_hat)|
    decorrelation_met: Optional[bool] = None
    slice_alignment_raw: Optional[float] = None
    slice_alignment_adj: Optional[float] = None
    slice_gain: Optional[Interval] = None
    full_alignment_raw: Optional[float] = None
    full_alignment_adj: Optional[float] = None
    full_change: Optional[Interval] = None  # A(s_adj) - A(s): the alignment cost when negative
    gates: Dict[str, float] = field(default_factory=dict)

    def table(self) -> str:
        def f(x):
            return "n/a" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))
        rows = ["| field | value |", "|---|---|",
                f"| outcome | {self.outcome} |",
                f"| n | {self.n} |",
                f"| surface predictor A(a_hat) (gate >= {self.gates.get('min_surface_auc')}) | {f(self.A_surface)} |",
                f"| slice size | {f(self.slice_size)} |",
                f"| R^2(phi -> s) (gate >= {self.gates.get('min_r2')}) | {f(self.r2_phi_to_s)} |",
                f"| A(s) - A_slice(s) (gate >= {self.gates.get('min_delta_slice')}) | {f(self.delta_slice)} |"]
        if self.s_adj is not None:
            rows += [
                f"| decorrelation abs corr(s_adj, c_hat) (met if <= {self.gates.get('max_decorrelation')}) "
                f"| {self.decorrelation.estimate:.3f} [{self.decorrelation.low:.3f}, {self.decorrelation.high:.3f}] "
                f"({'met' if self.decorrelation_met else 'not met'}) |",
                f"| slice alignment raw -> adjusted | {self.slice_alignment_raw:.3f} -> {self.slice_alignment_adj:.3f} |",
                f"| slice gain G | {self.slice_gain} |",
                f"| full-population alignment raw -> adjusted | {self.full_alignment_raw:.3f} -> {self.full_alignment_adj:.3f} |",
                f"| full-population change (cost if negative) | {self.full_change} |",
            ]
        return "\n".join(rows)

    def message(self) -> str:
        base = "The raw score remains the reported score; s_adj is an audit diagnostic."
        if self.outcome in (NO_USABLE_SLICE, SLICE_UNDEFINED, REFUSED_AT_SCREEN):
            return f"Outcome: {self.outcome}. No adjusted score was formed. {base}"
        full = (f"Full-population alignment {self.full_alignment_raw:.3f} -> {self.full_alignment_adj:.3f} "
                f"(change {self.full_change}).")
        if self.outcome == SLICE_GAIN:
            return (f"Outcome: {self.outcome}: slice alignment {self.slice_alignment_raw:.3f} -> "
                    f"{self.slice_alignment_adj:.3f}, G {self.slice_gain}. {full} {base}")
        return f"Outcome: {self.outcome} (G {self.slice_gain}). {full} {base}"


def residualization_audit(
    s: Sequence[float],
    phi,
    y: Sequence[float],
    *,
    groups: Optional[Sequence] = None,
    phi_surface: Optional[np.ndarray] = None,
    artifact_cols: Optional[Sequence[int]] = None,
    k: int = 5,
    ridge_alpha: float = 1.0,
    n_boot: int = 1000,
    seed: int = 0,
    min_surface_auc: float = 0.65,
    min_r2: float = 0.05,
    min_delta_slice: float = 0.03,
    max_decorrelation: float = 0.05,
) -> ResidualizationAudit:
    """Run the observational residualization audit. See the module docstring.

    ``phi`` may be a dense array or a scipy sparse matrix (for example a TF-IDF
    block next to dense cues). The surface predictor uses ``phi_surface`` if
    given, else ``phi[:, artifact_cols]``, else all of ``phi`` (dense only).
    Gate constants default to the paper's heuristic values; the paper says
    new domains should re-measure them.
    """
    s = np.asarray(s, float)
    y = np.asarray(y, float)
    if not sparse.issparse(phi):
        phi = np.asarray(phi, float)
        if phi.ndim == 1:
            phi = phi[:, None]
    else:
        phi = sparse.csr_matrix(phi, dtype=float)
    n = len(s)
    if not (len(y) == phi.shape[0] == n):
        raise ValueError("s, phi and y must have the same length.")
    if not set(np.unique(y)) <= {0.0, 1.0}:
        raise ValueError("y must be binary (0/1).")
    groups = np.arange(n) if groups is None else np.asarray(groups)
    if phi_surface is not None:
        phi_a = np.asarray(phi_surface, float)
        phi_a = phi_a[:, None] if phi_a.ndim == 1 else phi_a
    elif artifact_cols is not None:
        phi_a = phi[:, list(artifact_cols)]
        phi_a = phi_a.toarray() if sparse.issparse(phi_a) else phi_a
    elif sparse.issparse(phi):
        raise ValueError("With a sparse phi, pass phi_surface (the dense cue block) or artifact_cols.")
    else:
        phi_a = phi
    gates = dict(min_surface_auc=min_surface_auc, min_r2=min_r2,
                 min_delta_slice=min_delta_slice, max_decorrelation=max_decorrelation)
    rng = np.random.default_rng(seed)

    # 1. Surface predictor (out of fold).
    c_hat = crossfit(phi_a, y, groups, "logistic", k)
    a_hat = 1 / (1 + np.exp(-np.clip(c_hat, -30, 30)))
    A_surf = auc(y, a_hat)
    if not A_surf >= min_surface_auc:
        return ResidualizationAudit(NO_USABLE_SLICE, n, A_surf, gates=gates)

    # 2. Slice: examples the thresholded surface predictor gets wrong.
    tau = np.quantile(a_hat, 1 - y.mean())
    in_slice = (a_hat > tau) != (y == 1)
    if in_slice.sum() == 0 or len(np.unique(y[in_slice])) < 2:
        return ResidualizationAudit(SLICE_UNDEFINED, n, A_surf, int(in_slice.sum()), gates=gates)

    # 3. Removed component and screen.
    g_hat = crossfit(phi, s, groups, "ridge", k, ridge_alpha)
    r2 = float(1 - np.sum((s - g_hat) ** 2) / np.sum((s - s.mean()) ** 2))
    A_s = auc(y, s)
    A_slice_s = auc(y[in_slice], s[in_slice])
    delta = A_s - A_slice_s
    common = dict(slice_size=int(in_slice.sum()), r2_phi_to_s=r2, delta_slice=delta, gates=gates)
    if r2 < min_r2 or delta < min_delta_slice:
        return ResidualizationAudit(REFUSED_AT_SCREEN, n, A_surf, **common)

    # 4. Adjust (Eq. 1).
    s_adj = s - g_hat
    everyone = np.ones(n, bool)

    # 6. Slice gain and 7. full-population change, clustered bootstrap.
    A_slice_adj = auc(y[in_slice], s_adj[in_slice])
    G = A_slice_adj - A_slice_s
    g_ci = _cluster_bootstrap(lambda i: auc(y[i], s_adj[i]) - auc(y[i], s[i]), groups, in_slice, n_boot, rng)
    A_adj = auc(y, s_adj)
    f_ci = _cluster_bootstrap(lambda i: auc(y[i], s_adj[i]) - auc(y[i], s[i]), groups, everyone, n_boot, rng)

    # 5. Decorrelation: the point estimate decides; the interval is reported beside it.
    dec_pt = abs(float(np.corrcoef(s_adj, c_hat)[0, 1]))
    dec_ci = _cluster_bootstrap(lambda i: abs(float(np.corrcoef(s_adj[i], c_hat[i])[0, 1])),
                                groups, everyone, n_boot, rng)

    outcome = SLICE_GAIN if (G > 0 and g_ci[0] > 0) else NO_GAIN_ESTABLISHED
    return ResidualizationAudit(
        outcome, n, A_surf, s_adj=s_adj,
        decorrelation=Interval(dec_pt, *dec_ci), decorrelation_met=dec_pt <= max_decorrelation,
        slice_alignment_raw=A_slice_s, slice_alignment_adj=A_slice_adj,
        slice_gain=Interval(G, *g_ci),
        full_alignment_raw=A_s, full_alignment_adj=A_adj, full_change=Interval(A_adj - A_s, *f_ci),
        **common,
    )


def qa_surface_features(questions: Sequence[str], answers: Sequence[str], *, tfidf: bool = False):
    """Surface features as in the reference code's QA settings.

    Returns ``(dense, phi)``. ``dense`` has four columns: Jaccard word overlap
    of question and answer, answer length in words, question length in words,
    and their difference; the surface predictor uses this block. ``phi`` is the
    block the adjustment uses: ``dense`` alone, or with ``tfidf=True`` (needs
    scikit-learn) a TF-IDF block over the answer (up to 8,000 uni- and bigrams)
    followed by ``dense``, as in the paper's QA settings.
    """
    def overlap(a: str, b: str) -> float:
        A, B = set(a.lower().split()), set(b.lower().split())
        return len(A & B) / max(1, len(A | B))

    ov = np.array([overlap(q, a) for q, a in zip(questions, answers)])[:, None]
    la = np.array([len(a.split()) for a in answers], float)[:, None]
    lq = np.array([len(q.split()) for q in questions], float)[:, None]
    dense = np.hstack([ov, la, lq, la - lq])
    if not tfidf:
        return dense, dense
    from sklearn.feature_extraction.text import TfidfVectorizer  # optional dependency

    Xa = TfidfVectorizer(max_features=8000, ngram_range=(1, 2)).fit_transform(list(answers))
    return dense, sparse.hstack([Xa, sparse.csr_matrix(dense)]).tocsr()
