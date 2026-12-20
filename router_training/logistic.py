"""Logistic regression from scratch: model, loss, gradient, gradient descent.

p = sigmoid(b + w*x)                        how likely is y = 1?
loss = mean(-y log p - (1-y) log(1-p)) + l2/2 * |w|^2
d loss / d w = X^T (p - y) / n + l2 * w     (d/d b: mean(p - y); b isn't punished)
"""

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def sigmoid(z: Array) -> Array:
    return np.asarray(1 / (1 + np.exp(-np.clip(z, -500, 500))))


def predict(x: Array, weights: Array, bias: float) -> Array:
    return sigmoid(x @ weights + bias)


def loss(x: Array, y: Array, weights: Array, bias: float, l2: float) -> float:
    z = x @ weights + bias
    # log(1 + e^z) - y z is the same as the formula above, but never takes log(0).
    return float(np.mean(np.logaddexp(0, z) - y * z) + l2 / 2 * weights @ weights)


def gradient(x: Array, y: Array, weights: Array, bias: float, l2: float) -> tuple[Array, float]:
    error = predict(x, weights, bias) - y
    return x.T @ error / len(y) + l2 * weights, float(error.mean())


def fit(
    x: Array, y: Array, l2: float, tolerance: float = 1e-7, max_steps: int = 200_000
) -> tuple[Array, float]:
    """Gradient descent with momentum, until the slope is practically zero.

    The loss is convex: one valley, so every start leads to the same best weights. Its
    curvature is at most L = largest eigenvalue of X^T X / 4n + l2, and steps of 1/L never
    overshoot.
    """
    with_bias = np.column_stack([x, np.ones(len(y))])
    step = 1 / (np.linalg.norm(with_bias, 2) ** 2 / (4 * len(y)) + l2)
    weights, bias = np.zeros(x.shape[1]), 0.0
    ahead_w, ahead_b, t = weights, bias, 1.0
    for _ in range(max_steps):
        slope_w, slope_b = gradient(x, y, ahead_w, ahead_b, l2)
        if max(np.abs(slope_w).max(initial=0), abs(slope_b)) < tolerance:
            return ahead_w, ahead_b
        new_w, new_b = ahead_w - step * slope_w, ahead_b - step * slope_b
        if slope_w @ (new_w - weights) + slope_b * (new_b - bias) > 0:
            t = 1.0  # momentum carries us uphill: let go of it
        t_next = (1 + np.sqrt(1 + 4 * t * t)) / 2
        pull = (t - 1) / t_next
        ahead_w = new_w + pull * (new_w - weights)
        ahead_b = new_b + pull * (new_b - bias)
        weights, bias, t = new_w, new_b, t_next
    raise RuntimeError("gradient descent did not converge")
