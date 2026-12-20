"""Device model (int8 logistic regression), cloud model, novelty model and L2D rejector."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


class Int8LogReg:
    """Class-balanced logistic regression deployed with int8 weights and int8 inputs.

    Inputs are standardised, clipped to +-4 sd and quantised with a fixed scale 4/127;
    weights use a symmetric per-tensor scale. The dot product is accumulated in int32
    and rescaled once by a float before adding the (float) bias.
    """

    CLIP = 4.0

    def __init__(self, C=1.0):
        self.C = C

    def fit(self, X, y):
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-9
        Z = self.standardise(X)
        lr = LogisticRegression(C=self.C, class_weight="balanced", max_iter=2000)
        lr.fit(Z, y)
        w = lr.coef_.ravel()
        self.w_scale = np.abs(w).max() / 127.0 + 1e-12
        self.wq = np.round(w / self.w_scale).astype(np.int8)
        self.x_scale = self.CLIP / 127.0
        self.b = float(lr.intercept_[0])
        self.float_model = lr
        return self

    def standardise(self, X):
        return np.clip((X - self.mu) / self.sd, -self.CLIP, self.CLIP)

    def quantise(self, X):
        return np.round(self.standardise(X) / self.x_scale).astype(np.int8)

    def decision(self, X):
        acc = self.quantise(X).astype(np.int32) @ self.wq.astype(np.int32)
        return acc.astype(np.float64) * (self.w_scale * self.x_scale) + self.b

    def predict_proba1(self, X):
        return sigmoid(self.decision(X))

    @property
    def n_params(self):
        return len(self.wq) + 1

    @property
    def n_bytes(self):
        # int8 weights, float32 bias and rescale, float32 mean and 1/sd per feature
        d = len(self.wq)
        return d + 8 + 8 * d


def fit_cloud(X, y, seed=0):
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                       l2_regularization=1.0, class_weight="balanced", random_state=seed)
    m.fit(X, y)
    return m


class Novelty:
    """Class-conditional Mahalanobis distance with a shrunk shared covariance; returns the
    training-set empirical CDF of the distance (in [0, 1])."""

    def __init__(self, shrink=0.1):
        self.shrink = shrink

    def fit(self, Z, y):
        self.means = np.stack([Z[y == c].mean(0) for c in (0, 1)])
        R = Z - self.means[y]
        S = np.cov(R, rowvar=False)
        d = S.shape[0]
        S = (1 - self.shrink) * S + self.shrink * np.trace(S) / d * np.eye(d)
        self.P = np.linalg.inv(S)
        self.ref = np.sort(self.distance(Z))
        return self

    def distance(self, Z):
        out = []
        for c in (0, 1):
            D = Z - self.means[c]
            out.append(np.einsum("ij,jk,ik->i", D, self.P, D))
        return np.min(np.stack(out), axis=0)

    def cdf(self, Z):
        return np.searchsorted(self.ref, self.distance(Z), side="right") / len(self.ref)

    @property
    def n_bytes(self):
        d = self.means.shape[1]
        # float32 means, precision matrix (upper triangle) and a 64-point CDF table
        return 4 * (2 * d + d * (d + 1) // 2 + 64)


class L2DRejector:
    """Learning-to-defer baseline: a logistic model of the device's error, trained on
    out-of-fold device errors (5 folds) on the training records."""

    def fit(self, Xd, y, seed=0):
        err = np.zeros(len(y))
        skf = StratifiedKFold(5, shuffle=True, random_state=seed)
        for tr, va in skf.split(Xd, y):
            m = Int8LogReg().fit(Xd[tr], y[tr])
            err[va] = (m.predict_proba1(Xd[va]) > 0.5).astype(int) != y[va]
        self.dev = Int8LogReg().fit(Xd, y)
        F = self.features(Xd)
        self.mu, self.sd = F.mean(0), F.std(0) + 1e-9
        self.lr = LogisticRegression(C=1.0, max_iter=2000).fit((F - self.mu) / self.sd, err.astype(int))
        return self

    def features(self, Xd):
        z = self.dev.standardise(Xd)
        p = self.dev.predict_proba1(Xd)
        u = 1 - np.abs(2 * p - 1)
        return np.column_stack([z, z ** 2, p, u])

    def score(self, Xd):
        F = (self.features(Xd) - self.mu) / self.sd
        return self.lr.predict_proba(F)[:, 1]
