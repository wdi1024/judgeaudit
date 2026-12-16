"""judgeaudit: audit LLM judges for format effects (answer order, answer
length) by controlled perturbation, and report what removing those effects
would cost in agreement with human labels.

The raw judge score stays the reported score. Adjusted scores are an audit
diagnostic, always shown next to their alignment change against humans,
never as a replacement (see arXiv:2609.24194 for the framing).

Everything runs locally on your data. The judge is a plain Python callable,
so you bring your own API key or in-house model.
"""
from .adjust import (
    Chain,
    Identity,
    LengthSlopeAdjust,
    PairwiseAdjuster,
    PairwiseData,
    PairwiseLengthAdjust,
    PointwiseAdjuster,
    PointwiseData,
    PositionAverage,
)
from .audit import (
    PRIMARY_NOTE,
    AuditReport,
    FormatEffect,
    audit_pairwise,
    audit_pointwise,
    format_effect_pairwise,
    format_effect_pointwise,
)
from .diagnose import (
    DiagnosticReport,
    Effect,
    length_sensitivity_pairwise,
    length_sensitivity_pointwise,
    position_bias,
    position_bias_from_judgments,
)
from .judges import CachedJudge, to_preference, to_score
from .perturb import default_perturbations, from_pairs, pad_filler, pad_restate, word_length
from .stats import Interval, bootstrap_ci
from .validate import (
    ALIGNMENT_COST,
    ALIGNMENT_GAIN,
    NO_DETECTABLE_CHANGE,
    AlignmentResult,
    alignment_change,
    train_test_split,
)

__version__ = "0.3.0"
from .residualize import (  # noqa: E402
    NO_GAIN_ESTABLISHED,
    NO_USABLE_SLICE,
    REFUSED_AT_SCREEN,
    SLICE_GAIN,
    SLICE_UNDEFINED,
    ResidualizationAudit,
    qa_surface_features,
    residualization_audit,
)
