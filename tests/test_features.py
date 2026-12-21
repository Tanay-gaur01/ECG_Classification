import numpy as np
import pytest

import config as cfg
from data import beats_from_signal, lead_index
from features import tabular, shape_features

ALL = dict(log_rr=True, ratios=True, shape=True, ctx=True)


def test_rr_normalisation_makes_record_median_one(study):
    train, _ = study
    for rec in np.unique(train["rec"]):
        m = train["rec"] == rec
        norm_pre = tabular({k: v[m] for k, v in train.items()}, rr_norm=True)[:, 0]
        # the median is taken over all intervals of the record; a few beats differ slightly
        assert np.median(norm_pre) == pytest.approx(1.0, abs=0.03)


def test_record_median_is_exactly_one_after_scaling():
    idx = np.cumsum([400, 300, 360, 250, 420, 330, 310, 290])
    x = np.random.default_rng(0).normal(size=idx[-1] + 500)
    d = beats_from_signal(x, idx, np.array(["N"] * len(idx)))
    assert np.median(np.diff(idx) / cfg.FS) / d["rec_med"][0] == pytest.approx(1.0)


def test_uncorrected_features_ignore_record_median(study):
    train, _ = study
    changed = dict(train, rec_med=train["rec_med"] * 3.0)
    np.testing.assert_array_equal(tabular(train, False, **ALL), tabular(changed, False, **ALL))
    assert not np.allclose(tabular(train, True, **ALL), tabular(changed, True, **ALL))


def test_ratio_and_context_features_do_not_depend_on_rr_scale(study):
    train, _ = study
    scaled = dict(train, pre=train["pre"] * 2, post=train["post"] * 2, loc=train["loc"] * 2)
    kw = dict(rr_abs=False, **ALL)
    np.testing.assert_allclose(tabular(train, False, **kw), tabular(scaled, False, **kw))


def test_features_do_not_depend_on_beat_labels():
    """Changing annotation symbols between classes must not change any feature."""
    idx = np.cumsum(np.random.default_rng(1).integers(220, 400, 40))
    x = np.random.default_rng(2).normal(size=idx[-1] + 500)
    a = beats_from_signal(x, idx, np.array(["N"] * len(idx)))
    b = beats_from_signal(x, idx, np.array(["N", "A", "V", "N"] * 10))
    for key in ["wave", "pre", "post", "loc", "prev_ratio", "corr_prev", "rec_med"]:
        np.testing.assert_array_equal(a[key], b[key])


def test_context_uses_only_past_beats():
    rng = np.random.default_rng(3)
    idx = np.cumsum(rng.integers(300, 400, 30))
    x = rng.normal(size=idx[-1] + 500)
    sym = np.array(["N"] * len(idx))
    a = beats_from_signal(x, idx, sym)
    later = x.copy()
    later[idx[20] - cfg.PRE:] += rng.normal(size=len(x) - idx[20] + cfg.PRE)
    b = beats_from_signal(later, idx, sym)
    for key in ["prev_ratio", "corr_prev"]:
        np.testing.assert_allclose(a[key][:15], b[key][:15])


def test_wider_beat_has_larger_width():
    t = np.arange(cfg.WIN) - cfg.PRE
    waves = np.stack([np.exp(-0.5 * (t / w) ** 2) for w in (4, 12)])
    f = shape_features(waves)
    assert f[1, 0] > f[0, 0] and f[1, 1] > f[0, 1]


def test_lead_choice_never_falls_back_silently():
    assert lead_index(["V5", "MLII"], "mitdb") == 1
    with pytest.raises(ValueError):
        lead_index(["V5", "V2"], "mitdb")
