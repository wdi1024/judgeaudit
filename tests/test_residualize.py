import numpy as np
import pytest
from scipy import sparse

from judgeaudit.residualize import (
    NO_USABLE_SLICE,
    REFUSED_AT_SCREEN,
    SLICE_GAIN,
    auc,
    crossfit,
    group_kfold,
    qa_surface_features,
    residualization_audit,
)


def _world(n=3000, rho=0.0, artifact_weight=1.2, seed=0):
    """Construct c, artifact a with corr rho; label from c; score = c + w*a + noise."""
    rng = np.random.default_rng(seed)
    c = rng.normal(size=n)
    a = rho * c + np.sqrt(1 - rho**2) * rng.normal(size=n)
    y = (c + 0.5 * rng.normal(size=n) > 0).astype(float)
    s = c + artifact_weight * a + 0.3 * rng.normal(size=n)
    return s, a[:, None], y


def test_auc_basic():
    assert auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auc([0, 1, 0, 1], [1, 1, 1, 1]) == 0.5
    assert np.isnan(auc([1, 1], [0.1, 0.2]))


def test_group_kfold_keeps_groups_together():
    g = np.repeat(np.arange(40), 3)
    f = group_kfold(g, 5)
    for gg in range(40):
        assert len(set(f[g == gg])) == 1
    assert set(f) == set(range(5))


def test_crossfit_ridge_matches_closed_form_on_dense_and_sparse():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3))
    t = X @ [1.0, -2.0, 0.5] + 3 + 0.1 * rng.normal(size=200)
    g = np.arange(200)
    dense = crossfit(X, t, g, "ridge", 5, alpha=1.0)
    sp = crossfit(sparse.csr_matrix(X), t, g, "ridge", 5, alpha=1.0)
    np.testing.assert_allclose(dense, sp, atol=1e-6)
    assert np.corrcoef(dense, t)[0, 1] > 0.99


def test_no_usable_slice_when_surface_cues_do_not_predict_label():
    rng = np.random.default_rng(2)
    y = (rng.random(2000) > 0.5).astype(float)
    phi = rng.normal(size=(2000, 2))
    s = y + phi[:, 0]
    r = residualization_audit(s, phi, y, n_boot=50)
    assert r.outcome == NO_USABLE_SLICE
    assert r.s_adj is None


def test_screen_refuses_when_score_ignores_surface():
    rng = np.random.default_rng(3)
    c = rng.normal(size=2000)
    y = (c > 0).astype(float)
    phi = (c + 0.8 * rng.normal(size=2000))[:, None]  # cue predicts the label...
    s = y + 0.01 * rng.normal(size=2000)  # ...but the score does not use the cue beyond y
    r = residualization_audit(s, phi, y, n_boot=50)
    assert r.outcome in (REFUSED_AT_SCREEN, NO_USABLE_SLICE)
    assert r.s_adj is None


def test_entangled_artifact_slice_gain_comes_with_full_population_cost():
    """Artifact correlated with the construct (rho=0.8): the slice looks repaired,
    while full-population alignment falls. Both must be reported."""
    s, phi, y = _world(rho=0.8)
    r = residualization_audit(s, phi, y, n_boot=200)
    assert r.outcome == SLICE_GAIN
    assert r.slice_gain.low > 0
    assert r.full_change.high < 0
    assert "raw score remains the reported score" in r.message()


def test_qa_surface_features_shape():
    dense, phi = qa_surface_features(["what is x", "who"], ["x is a thing", "someone"])
    assert dense.shape == (2, 4) and phi.shape == (2, 4)
    assert dense[0, 1] == 4 and dense[0, 3] == 4 - 3


def test_rejects_non_binary_labels():
    with pytest.raises(ValueError):
        residualization_audit([1, 2, 3], np.ones((3, 1)), [0, 1, 2])
