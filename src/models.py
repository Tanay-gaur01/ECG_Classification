"""Shared-covariance Gaussian discriminant (primary) and one MLP (baseline).
Both use the same features: PCA of the waveform plus the groups in features.py."""
import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import config as cfg
from data import subset
from features import tabular
from metrics import confusion, from_confusion


def fit_pca(wave, n):
    return PCA(n, svd_solver="full", random_state=cfg.PCA_SEED).fit(wave.astype(np.float64))


def lda(shrinkage):
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage=shrinkage)


class Pipeline:
    """PCA + feature groups -> standardise -> classifier. Fitted on DS1 only."""

    def __init__(self, features, kind="gda", seed=0, shrinkage=None):
        self.opts = dict(features)
        self.n_pca = self.opts.pop("n_pca")
        self.kind, self.seed, self.shrinkage = kind, seed, shrinkage

    def _raw(self, d, rr_norm):
        z = self.pca.transform(d["wave"].astype(np.float64))
        return np.hstack([z, tabular(d, rr_norm, **self.opts)])

    def _prepare(self, d, rr_norm):
        """Fit PCA and scaler on d and return the transformed matrix."""
        self.pca = fit_pca(d["wave"], self.n_pca)
        z = self._raw(d, rr_norm)
        self.scaler = StandardScaler().fit(z)
        return self.scaler.transform(z)

    def _transform(self, d, rr_norm):
        return self.scaler.transform(self._raw(d, rr_norm))

    def fit(self, train, rr_norm):
        if self.kind == "gda" and self.shrinkage is None:
            self.shrinkage = choose_shrinkage(train, rr_norm, {**self.opts, "n_pca": self.n_pca})
        X, y = self._prepare(train, rr_norm), train["y"]
        if self.kind == "gda":
            self.clf = lda(self.shrinkage).fit(X, y)
        else:
            self.clf = MLPClassifier(cfg.MLP_HIDDEN, alpha=cfg.MLP_ALPHA,
                                     max_iter=cfg.MLP_MAX_ITER, random_state=self.seed)
            with warnings.catch_warnings():     # the iteration cap is a fixed setting
                warnings.simplefilter("ignore", ConvergenceWarning)
                self.clf.fit(X, y)
        self.train_prior = np.bincount(y, minlength=3) / len(y)
        self.rr_norm = rr_norm
        return self

    def posterior(self, d):
        return self.clf.predict_proba(self._transform(d, self.rr_norm))


def cv_confusions(train, rr_norm, features, shrinkages=cfg.SHRINKAGES):
    """Leave-one-patient-out on the training data. PCA and scaler are refitted inside
    every fold. Returns {shrinkage: confusion matrix pooled over the held-out patients}."""
    cms = {s: np.zeros((3, 3), dtype=int) for s in shrinkages}
    for tr, va in LeaveOneGroupOut().split(train["y"], groups=train["patient"]):
        pipe = Pipeline(features)
        X = pipe._prepare(subset(train, tr), rr_norm)
        X_val = pipe._transform(subset(train, va), rr_norm)
        for s in shrinkages:
            pred = lda(s).fit(X, train["y"][tr]).predict(X_val)
            cms[s] += confusion(train["y"][va], pred)
    return cms


def choose_shrinkage(train, rr_norm, features):
    cms = cv_confusions(train, rr_norm, features)
    return max(cms, key=lambda s: from_confusion(cms[s])["macro_f1"])
