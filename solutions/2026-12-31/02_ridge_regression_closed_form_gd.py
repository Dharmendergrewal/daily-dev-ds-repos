"""
Day 1 - Solution 2 (Data Science / Machine Learning From Scratch)
Topic: Vectorized Ridge Regression (Closed-Form Cholesky + Mini-Batch Gradient Descent)

Problem:
Implement L2-regularized linear regression without unpenalized bias shrinkage,
supporting both exact O(D^3 + N*D^2) linear-system solve and O(E*N*D) mini-batch
gradient descent for large-N datasets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(slots=True)
class RidgeRegressor:
    alpha: float = 1.0
    solver: Literal["cholesky", "sgd"] = "cholesky"
    lr: float = 0.05
    epochs: int = 300
    batch_size: int = 32
    seed: int = 42
    weights_: FloatArray | None = None
    bias_: float = 0.0

    def fit(self, X: FloatArray, y: FloatArray) -> RidgeRegressor:
        if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
            raise ValueError("Expected X of shape (N, D) and y of shape (N,).")
        if self.alpha < 0:
            raise ValueError("Regularization strength alpha must be non-negative.")

        n_samples, n_features = X.shape
        x_mean = X.mean(axis=0)
        y_mean = float(y.mean())
        Xc = X - x_mean
        yc = y - y_mean

        if self.solver == "cholesky":
            gram = Xc.T @ Xc + self.alpha * np.eye(n_features, dtype=np.float64)
            self.weights_ = np.linalg.solve(gram, Xc.T @ yc)
        else:
            rng = np.random.default_rng(self.seed)
            w = np.zeros(n_features, dtype=np.float64)
            scale = self.alpha / n_samples
            for _ in range(self.epochs):
                perm = rng.permutation(n_samples)
                for start in range(0, n_samples, self.batch_size):
                    idx = perm[start : start + self.batch_size]
                    xb, yb = Xc[idx], yc[idx]
                    grad = (xb.T @ (xb @ w - yb)) / len(idx) + scale * w
                    w -= self.lr * grad
            self.weights_ = w

        self.bias_ = y_mean - float(x_mean @ self.weights_)
        return self

    def predict(self, X: FloatArray) -> FloatArray:
        if self.weights_ is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        return X @ self.weights_ + self.bias_

    def r2_score(self, X: FloatArray, y: FloatArray) -> float:
        preds = self.predict(X)
        ss_res = float(np.sum((y - preds) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        return 1.0 - (ss_res / ss_tot if ss_tot > 0 else 0.0)


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    X_syn = rng.normal(size=(400, 4))
    true_w = np.array([3.5, -2.0, 0.75, 1.25])
    y_syn = X_syn @ true_w + 4.0 + rng.normal(scale=0.1, size=400)

    exact = RidgeRegressor(alpha=0.1, solver="cholesky").fit(X_syn, y_syn)
    iterative = RidgeRegressor(alpha=0.1, solver="sgd", lr=0.08, epochs=250).fit(X_syn, y_syn)

    assert exact.r2_score(X_syn, y_syn) > 0.999
    assert iterative.r2_score(X_syn, y_syn) > 0.998
    assert np.allclose(exact.weights_, iterative.weights_, atol=5e-2)
    print(
        f"[PASS] 02_ridge_regression_closed_form_gd | R2(exact)={exact.r2_score(X_syn, y_syn):.5f}"
    )
