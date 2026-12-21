"""Checks of the evaluation rules: patient-disjoint splits and no use of target labels."""
import numpy as np
from sklearn.metrics import f1_score

import config as cfg
from experiments import GRID, fit_posteriors, predict, evaluate
from metrics import summarize, bootstrap_ci, paired_difference, group_confusions

FEATURES = dict(n_pca=5, log_rr=True, ratios=True, shape=False, ctx=False)


def test_record_lists():
    assert not set(cfg.DS1) & set(cfg.DS2)
    assert not {102, 104, 107, 217} & set(cfg.DS1 + cfg.DS2)
    assert len(cfg.DS1) == len(cfg.DS2) == 22 and len(cfg.INCART) == 75


def test_only_known_shared_subject_is_201_202():
    subject = lambda r: cfg.SAME_SUBJECT.get(r, r)
    assert {subject(r) for r in cfg.DS1} & {subject(r) for r in cfg.DS2} == {201}


def test_models_never_see_target_labels(study, monkeypatch):
    """Target dicts reach the models without 'y', and changing the labels changes nothing."""
    from models import Pipeline
    seen = []
    original = Pipeline.posterior
    monkeypatch.setattr(Pipeline, "posterior", lambda self, d: seen.append("y" in d) or original(self, d))

    train, targets = study
    shuffled = {t: dict(d, y=np.random.default_rng(0).permutation(d["y"])) for t, d in targets.items()}
    runs = []
    for tg in (targets, shuffled):
        fits = fit_posteriors(train, tg, FEATURES, mlp_seeds=[0], log=lambda *_: None)
        runs.append(predict(fits, tg, GRID))
    assert seen and not any(seen)
    for key in runs[0]:
        np.testing.assert_array_equal(runs[0][key][0], runs[1][key][0])

    res = evaluate(runs[0], targets)
    assert "vs_uncorrected" in res["gda|prior only|external"]
    assert "vs_uncorrected" not in res["gda|uncorrected|external"]


def test_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 3, 2000), rng.integers(0, 3, 2000)
    r = summarize(y, p)
    np.testing.assert_allclose(r["f1"], f1_score(y, p, average=None))


def test_fast_bootstrap_matches_resampling_beats():
    rng = np.random.default_rng(1)
    y, p, rec = rng.integers(0, 3, 600), rng.integers(0, 3, 600), rng.integers(0, 6, 600)
    _, cms = group_confusions(y, p, rec)
    pick = np.array([0, 0, 2, 3, 5, 5])
    ix = np.concatenate([np.where(rec == r)[0] for r in pick])
    weights = np.bincount(pick, minlength=6)
    np.testing.assert_array_equal(np.tensordot(weights, cms, axes=1),
                                  np.array(summarize(y[ix], p[ix])["cm"]))
    lo, hi = bootstrap_ci(y, p, rec, n_boot=200)["sveb_f1"]
    assert 0 <= lo <= hi <= 1


def test_paired_difference_of_identical_predictions_is_zero():
    rng = np.random.default_rng(2)
    y, p, rec = rng.integers(0, 3, 300), rng.integers(0, 3, 300), rng.integers(0, 5, 300)
    d = paired_difference(y, p, p, rec, n_boot=100)["sveb_f1"]
    assert d["diff"] == 0 and d["ci"] == [0, 0]
