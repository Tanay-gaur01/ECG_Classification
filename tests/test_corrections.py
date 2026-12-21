import numpy as np
from scipy.stats import norm

from corrections import adjust_prior, em_prior, decide, cost_matrix


def label_shift_sample(prior, n=40000, seed=0):
    """1-D Gaussian classes. Posteriors are exact under a uniform training prior."""
    rng = np.random.default_rng(seed)
    means = np.array([-2.0, 0.0, 2.0])
    y = rng.choice(3, n, p=prior)
    x = rng.normal(means[y], 1.0)
    like = norm.pdf(x[:, None], means, 1.0)
    return like / like.sum(axis=1, keepdims=True), np.full(3, 1 / 3)


def test_em_recovers_known_prior():
    true = [0.7, 0.1, 0.2]
    post, train_prior = label_shift_sample(true)
    adj, est, info = em_prior(post, train_prior)
    assert info["converged"]
    np.testing.assert_allclose(est, true, atol=0.015)
    np.testing.assert_allclose(adj.sum(axis=1), 1.0)


def test_adjusting_to_same_prior_changes_nothing():
    post, train_prior = label_shift_sample([0.5, 0.2, 0.3], n=100)
    np.testing.assert_allclose(adjust_prior(post, train_prior, train_prior), post)


def test_cost_matrix_values():
    C = cost_matrix(5)
    assert C[0, 1] == C[0, 2] == 5          # ectopic called normal
    assert C[1, 0] == C[2, 0] == C[1, 2] == C[2, 1] == 1
    assert np.all(np.diag(C) == 0)


def test_cost_rule_flags_beat_when_its_risk_is_lower():
    post = np.array([[0.75, 0.25, 0.0],     # risk N = 1.25, risk SVEB = 0.75
                     [0.90, 0.10, 0.0]])    # risk N = 0.50, risk SVEB = 0.90
    assert decide(post, use_cost=False).tolist() == [0, 0]
    assert decide(post, use_cost=True).tolist() == [1, 0]


def test_cost_one_equals_largest_posterior():
    post = np.random.default_rng(0).dirichlet(np.ones(3), 500)
    assert (decide(post, True, miss=1.0) == decide(post, False)).all()
