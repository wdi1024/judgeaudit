import math

import numpy as np
import pytest

from judgeaudit import (
    ALIGNMENT_COST,
    ALIGNMENT_GAIN,
    NO_DETECTABLE_CHANGE,
    CachedJudge,
    Chain,
    LengthSlopeAdjust,
    PairwiseData,
    PairwiseLengthAdjust,
    PRIMARY_NOTE,
    PointwiseData,
    PositionAverage,
    audit_pairwise,
    audit_pointwise,
    bootstrap_ci,
    alignment_change,
    length_sensitivity_pairwise,
    length_sensitivity_pointwise,
    pad_filler,
    pad_restate,
    position_bias,
    to_preference,
    train_test_split,
)
from judgeaudit.stats import expected_agreement
from judgeaudit.synthetic import (
    FakePairwiseJudge,
    FakePointwiseJudge,
    make_pairwise_dataset,
    make_pointwise_dataset,
)

NB = 300  # bootstrap reps in tests: enough for stable verdicts, fast to run


# ---------------------------------------------------------------- judges


@pytest.mark.parametrize(
    "value,expected",
    [("A", 1.0), (" b ", 0.0), ("Tie", 0.5), (True, 1.0), (False, 0.0), (0.7, 0.7), (1, 1.0)],
)
def test_to_preference(value, expected):
    assert to_preference(value) == expected


@pytest.mark.parametrize("bad", ["maybe", 1.5, -0.1])
def test_to_preference_rejects(bad):
    with pytest.raises(ValueError):
        to_preference(bad)


def test_cached_judge_counts_calls():
    calls = []
    j = CachedJudge(lambda p, a: calls.append(1) or 1.0)
    j("p", "x"), j("p", "x"), j("p", "y")
    assert j.calls == 2 and j.hits == 1 and len(calls) == 2


# ---------------------------------------------------------------- perturbations


def test_padding_keeps_original_text_and_adds_words():
    ans = "First sentence. Second sentence."
    for fn in (pad_filler(3), pad_restate()):
        out = fn(ans)
        assert out.startswith(ans)
        assert len(out.split()) > len(ans.split())


# ---------------------------------------------------------------- stats


def test_bootstrap_ci_contains_mean():
    x = np.random.default_rng(0).normal(1.0, 1.0, 500)
    iv = bootstrap_ci(np.mean, x, n_boot=NB)
    assert iv.low < 1.0 < iv.high
    assert iv.low < iv.estimate < iv.high


def test_expected_agreement_half_credit_for_ties():
    assert expected_agreement([0.5, 1.0], [1.0, 1.0]) == pytest.approx(0.75)


def test_split_is_disjoint_and_complete():
    cal, test = train_test_split(101, 0.3, seed=3)
    assert len(set(cal) & set(test)) == 0
    assert sorted(list(cal) + list(test)) == list(range(101))


# ---------------------------------------------------------------- diagnostics


def test_position_bias_detected_and_absent():
    d = make_pairwise_dataset(200, seed=0)
    biased = FakePairwiseJudge(d.quality, position_bias=1.0, length_bias=0.0)
    rep = position_bias(biased, d.prompts, d.answers_a, d.answers_b, n_boot=NB)
    assert rep["first-slot shift"].interval.estimate > 0
    assert rep["first-slot shift"].detected

    fair = FakePairwiseJudge(d.quality, position_bias=0.0, length_bias=0.0, noise=0.0)
    rep = position_bias(fair, d.prompts, d.answers_a, d.answers_b, n_boot=NB)
    assert rep["verdict flip rate"].interval.estimate == 0.0
    assert abs(rep["first-slot shift"].interval.estimate) < 1e-12


def test_length_slope_recovers_injected_bias():
    d = make_pointwise_dataset(200, seed=0)
    judge = FakePointwiseJudge(d.quality, length_bias=1.2, noise=0.1)
    rep = length_sensitivity_pointwise(judge, d.prompts, d.answers, n_boot=NB)
    slope = rep["score per log-length"].interval
    assert slope.low < 1.2 < slope.high


def test_no_length_bias_not_detected():
    d = make_pointwise_dataset(200, seed=0)
    judge = FakePointwiseJudge(d.quality, length_bias=0.0, noise=0.0)
    rep = length_sensitivity_pointwise(judge, d.prompts, d.answers, n_boot=NB)
    assert not rep["score per log-length"].detected


def test_pairwise_length_sensitivity_positive():
    d = make_pairwise_dataset(150, seed=0)
    judge = FakePairwiseJudge(d.quality, position_bias=0.8, length_bias=1.0)
    rep = length_sensitivity_pairwise(judge, d.prompts, d.answers_a, d.answers_b, n_boot=NB)
    assert rep["preference per log-length"].detected
    assert rep["preference per log-length"].interval.estimate > 0


# ---------------------------------------------------------------- adjusters


def test_position_average_symmetric():
    data = PairwiseData(["p"], ["a"], ["b"], np.array([0.9]), np.array([0.7]))
    # pref for a: order 1 -> 0.9, order 2 -> 1 - 0.7 = 0.3; mean 0.6
    assert PositionAverage().transform(data)[0] == pytest.approx(0.6)


def test_position_average_needs_both_orders():
    with pytest.raises(ValueError):
        PositionAverage().transform(PairwiseData(["p"], ["a"], ["b"], np.array([0.9])))


def test_length_slope_adjust_fixed():
    data = PointwiseData(["p", "p"], ["one", "one two three four"], np.array([5.0, 5.0]))
    c = LengthSlopeAdjust(source="fixed", slope=1.0).fit(data)
    out = c.transform(data)
    assert out[0] > out[1]  # the longer answer loses the length bonus
    assert np.mean(out) == pytest.approx(5.0)  # centred on calibration mean length


def test_length_slope_adjust_perturbation_fit_uses_judge():
    d = make_pointwise_dataset(150, seed=0)
    judge = FakePointwiseJudge(d.quality, length_bias=1.0, noise=0.0)
    scores = np.array([judge(p, a) for p, a in zip(d.prompts, d.answers)])
    c = LengthSlopeAdjust().fit(PointwiseData(d.prompts, d.answers, scores), judge)
    assert c.slope == pytest.approx(1.0, abs=0.02)


def test_chain_clips_to_unit_interval():
    data = PairwiseData(["p"], ["a " * 100], ["b"], np.array([0.99]), np.array([0.01]))
    out = Chain(PositionAverage(), PairwiseLengthAdjust(slope=-5.0)).transform(data)
    assert 0.0 <= out[0] <= 1.0


# ---------------------------------------------------------------- alignment cost


def test_compare_verdicts():
    rng = np.random.default_rng(0)
    human = rng.normal(size=300)
    good = human + rng.normal(0, 0.3, 300)
    bad = human + rng.normal(0, 2.0, 300)
    assert alignment_change(bad, good, human, n_boot=NB).verdict == ALIGNMENT_GAIN
    assert alignment_change(good, bad, human, n_boot=NB).verdict == ALIGNMENT_COST
    assert alignment_change(good, good + 1e-6, human, n_boot=NB).verdict == NO_DETECTABLE_CHANGE


def test_compare_rejects_bad_metric():
    with pytest.raises(ValueError):
        alignment_change([1, 2], [1, 2], [1, 2], metric="accuracy@k")


# ---------------------------------------------------------------- audits


def test_audit_pointwise_length_biased_judge():
    d = make_pointwise_dataset(400, seed=1, length_quality_corr=0.4)
    rep = audit_pointwise(FakePointwiseJudge(d.quality, length_bias=1.5),
                          d.prompts, d.answers, d.human_scores, n_boot=NB)
    assert rep.alignment.verdict == ALIGNMENT_GAIN
    assert rep.format_effects[0].reduction.low > 0  # length effect removed
    assert "Report the raw score" in rep.alignment.message()


def test_audit_pointwise_nothing_to_remove():
    d = make_pointwise_dataset(400, seed=1)
    rep = audit_pointwise(FakePointwiseJudge(d.quality, length_bias=0.0),
                          d.prompts, d.answers, d.human_scores, n_boot=NB)
    assert rep.alignment.verdict == NO_DETECTABLE_CHANGE
    assert "No detectable alignment change" in rep.alignment.message()


def test_regression_adjustment_is_not_reported_as_gain():
    d = make_pointwise_dataset(400, seed=1, length_quality_corr=0.4)
    rep = audit_pointwise(FakePointwiseJudge(d.quality, length_bias=1.5),
                          d.prompts, d.answers, d.human_scores,
                          adjuster=LengthSlopeAdjust(source="regression"), n_boot=NB)
    assert rep.alignment.verdict != ALIGNMENT_GAIN


def test_audit_pairwise_reports_effects_and_uses_cache():
    d = make_pairwise_dataset(400, seed=2, length_quality_corr=0.3)
    judge = CachedJudge(FakePairwiseJudge(d.quality, position_bias=0.8, length_bias=1.0))
    rep = audit_pairwise(judge, d.prompts, d.answers_a, d.answers_b, d.human_prefs, n_boot=NB)
    assert rep.alignment.verdict == ALIGNMENT_GAIN
    assert rep.diagnostics[0]["first-slot shift"].detected
    # calibration: 2 orders x (1 + 3 perturbations) per pair; test: 2 orders per pair
    # calibration: 2 orders x (1 + 3 perturbations) per pair; held-out: the same
    assert judge.calls == 200 * 2 * 4 + 200 * 2 * 4
    assert rep.format_effects[0].effect == "order gap"
    assert rep.format_effects[0].reduction.low > 0
    assert math.isfinite(rep.alignment.change.low)


def test_adjusted_never_sees_test_labels():
    """Shuffling the test-split human labels must not change the adjusted scores."""
    d = make_pointwise_dataset(200, seed=4)
    judge = FakePointwiseJudge(d.quality, length_bias=1.0)
    r1 = audit_pointwise(judge, d.prompts, d.answers, d.human_scores, n_boot=50)
    shuffled = d.human_scores.copy()
    test_idx = r1.extra["test_index"]
    shuffled[test_idx] = shuffled[test_idx][::-1]
    r2 = audit_pointwise(judge, d.prompts, d.answers, shuffled, n_boot=50)
    np.testing.assert_allclose(r1.extra["adjusted_test"], r2.extra["adjusted_test"])


def test_summary_states_raw_score_is_primary():
    d = make_pointwise_dataset(150, seed=3)
    rep = audit_pointwise(FakePointwiseJudge(d.quality, length_bias=1.0),
                          d.prompts, d.answers, d.human_scores, n_boot=50)
    text = rep.summary()
    assert text.startswith(PRIMARY_NOTE)
    assert "alignment change" in text and "reduction in size" in text
