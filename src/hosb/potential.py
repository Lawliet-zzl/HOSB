"""Hypothesis potential V_h(x), linear-head low-rank factorization, and feature standardization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np


def _softmax_np(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax in float64."""
    z = np.asarray(logits, dtype=np.float64)
    z_shift = z - np.max(z, axis=axis, keepdims=True)
    exp_z = np.exp(z_shift)
    return exp_z / np.sum(exp_z, axis=axis, keepdims=True)


def _normalized_entropy_np(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalized Shannon entropy H(p) / log(K) in [0, 1]."""
    k = probs.shape[-1]
    if k < 2:
        raise ValueError(f"Classifier must have at least 2 classes, got K={k}.")
    p = np.clip(probs, eps, 1.0)
    ent = -np.sum(p * np.log(p), axis=-1)
    return ent / np.log(float(k))


def default_grad_scale(weight: np.ndarray, temperature: float = 1.0) -> float:
    """Compute default gradient scale c_g from mean pairwise squared class-weight distance.

    c_g = (1 / (8 * tau^2)) * mean_{c != c'} ||w_c - w_{c'}||_2^2.
    """
    w = np.asarray(weight, dtype=np.float64)
    if w.ndim != 2 or w.shape[0] < 2:
        raise ValueError(f"weight must have shape (K, d) with K >= 2, got {w.shape}.")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}.")

    # ||w_c - w_{c'}||^2 = ||w_c||^2 + ||w_{c'}||^2 - 2 w_c . w_{c'}
    sq_norms = np.sum(w * w, axis=1)
    gram = w @ w.T
    dist_sq = sq_norms[:, None] + sq_norms[None, :] - 2.0 * gram
    dist_sq = np.maximum(dist_sq, 0.0)
    k = w.shape[0]
    mean_pair_sq = float(np.sum(dist_sq) / (k * (k - 1)))
    c_g = mean_pair_sq / (8.0 * temperature * temperature)
    return max(c_g, 1e-12)


@dataclass
class LinearClassifierHead:
    """Frozen linear classifier head h_tau(x) = softmax((W x + b) / tau).

    Precomputes the exact low-rank factorization W W^T = A_W A_W^T (A_W in R^{K x r_W})
    and orthonormal row-space basis Q_W in R^{d x r_W} so bridge sampling and gradient
    potential evaluation reduce from ambient dimension d to rank r_W with zero error.
    """

    weight: np.ndarray  # shape (K, d)
    bias: np.ndarray  # shape (K,)
    temperature: float = 1.0
    rank_tol: float = 1e-10

    def __post_init__(self) -> None:
        self.weight = np.asarray(self.weight, dtype=np.float64)
        self.bias = np.asarray(self.bias, dtype=np.float64).reshape(-1)
        if self.weight.ndim != 2:
            raise ValueError(f"weight must be 2D (K, d), got shape {self.weight.shape}.")
        if self.bias.shape[0] != self.weight.shape[0]:
            raise ValueError(
                f"bias length ({self.bias.shape[0]}) must match K ({self.weight.shape[0]})."
            )
        if self.weight.shape[0] < 2:
            raise ValueError(f"Classifier must have K >= 2 classes, got {self.weight.shape[0]}.")
        if self.temperature <= 0.0:
            raise ValueError(f"temperature must be positive, got {self.temperature}.")

        # Compact SVD: W = U diag(s) Vt => W W^T = A_W A_W^T with A_W = U_r diag(s_r)
        u, s, vt = np.linalg.svd(self.weight, full_matrices=False)
        cutoff = self.rank_tol * (s[0] if s.size > 0 else 1.0)
        r = int(np.sum(s > cutoff))
        r = max(r, 1)
        self.rank: int = r
        self.a_w: np.ndarray = u[:, :r] * s[None, :r]  # (K, r_W)
        self.q_w: np.ndarray = vt[:r, :].T.copy()  # (d, r_W), orthonormal columns

    @property
    def num_classes(self) -> int:
        return int(self.weight.shape[0])

    @property
    def dim(self) -> int:
        return int(self.weight.shape[1])

    def logits(self, x: np.ndarray) -> np.ndarray:
        """Compute raw logits W x + b for input array of shape (..., d)."""
        x_arr = np.asarray(x, dtype=np.float64)
        return x_arr @ self.weight.T + self.bias

    def probs_from_logits(self, logits: np.ndarray) -> np.ndarray:
        """Compute temperature-scaled probabilities softmax(logits / tau)."""
        return _softmax_np(np.asarray(logits, dtype=np.float64) / self.temperature, axis=-1)

    def probs(self, x: np.ndarray) -> np.ndarray:
        """Compute temperature-scaled class probabilities h_tau(x)."""
        return self.probs_from_logits(self.logits(x))

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return argmax class predictions."""
        return np.argmax(self.logits(x), axis=-1)

    def grad_frobenius_sq_from_probs(self, probs: np.ndarray) -> np.ndarray:
        """Exact ||nabla_x h_tau(x)||_F^2 computed in rank-r_W space from probabilities only.

        Since nabla_x p_c = (1/tau) p_c (w_c - sum_k p_k w_k) and W W^T = A_W A_W^T,
        sum_c p_c^2 ||w_c - w_bar||_2^2 = sum_c p_c^2 ||a_c - a_bar||_2^2.
        """
        # a_w: (K, r), probs: (..., K)
        # a_bar: (..., r)
        a_bar = probs @ self.a_w
        # ||a_c - a_bar||^2 = ||a_c||^2 - 2 a_c . a_bar + ||a_bar||^2
        a_sq = np.sum(self.a_w * self.a_w, axis=1)  # (K,)
        bar_sq = np.sum(a_bar * a_bar, axis=-1, keepdims=True)  # (..., 1)
        cross = a_bar @ self.a_w.T  # (..., K)
        diff_sq = np.maximum(a_sq + bar_sq - 2.0 * cross, 0.0)
        return np.sum((probs * probs) * diff_sq, axis=-1) / (self.temperature ** 2)


def standardize_source_features(
    x0: np.ndarray,
    x1: np.ndarray,
    head: Optional[LinearClassifierHead] = None,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray, Optional[LinearClassifierHead], np.ndarray, float]:
    """Source-only isotropic RMS standardization preserving linear-head logits identically.

    Subtrahend is the source mean mu_0; divisor is the source RMS norm
    s_0 = sqrt(mean_i ||x0_i - mu_0||_2^2). Target labels and target statistics
    are never used.

    Returns:
        (x0_std, x1_std, rescaled_head, mean_0, rms_0)
    """
    x0_arr = np.asarray(x0, dtype=np.float64)
    x1_arr = np.asarray(x1, dtype=np.float64)
    mean_0 = np.mean(x0_arr, axis=0)
    centered_0 = x0_arr - mean_0
    rms_0 = float(np.sqrt(np.mean(np.sum(centered_0 * centered_0, axis=1))))
    rms_0 = max(rms_0, eps)

    x0_std = centered_0 / rms_0
    x1_std = (x1_arr - mean_0) / rms_0

    if head is None:
        return x0_std, x1_std, None, mean_0, rms_0

    new_w = head.weight * rms_0
    new_b = head.bias + head.weight @ mean_0
    new_head = LinearClassifierHead(
        weight=new_w,
        bias=new_b,
        temperature=head.temperature,
        rank_tol=head.rank_tol,
    )
    return x0_std, x1_std, new_head, mean_0, rms_0


class HypothesisPotential:
    """Bounded label-free hypothesis potential V_h(x) in [0, 1 + w_grad].

    V_h(x) = H(h_tau(x)) / log(K) + w_grad * tanh(||nabla_x h_tau(x)||_F^2 / c_g).

    Supports either:
      1. A `LinearClassifierHead` (enables exact low-rank logit bridge sampling), or
      2. A general callable `potential_fn(x)` returning values in [0, M_V] for any
         arbitrary (possibly nonlinear) classifier barrier.
    """

    def __init__(
        self,
        head: Optional[LinearClassifierHead] = None,
        w_grad: float = 0.5,
        c_g: Optional[float] = None,
        potential_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> None:
        if (head is None) == (potential_fn is None):
            raise ValueError("Provide exactly one of `head` or `potential_fn`.")
        if w_grad < 0.0:
            raise ValueError(f"w_grad must be non-negative, got {w_grad}.")

        self.head = head
        self.potential_fn = potential_fn
        self.w_grad = float(w_grad)
        if head is not None:
            self.c_g = float(c_g) if c_g is not None else default_grad_scale(head.weight, head.temperature)
            if self.c_g <= 0.0:
                raise ValueError(f"c_g must be positive, got {self.c_g}.")
        else:
            self.c_g = float(c_g) if c_g is not None else 1.0

    @property
    def is_linear_head(self) -> bool:
        return self.head is not None

    @property
    def max_value(self) -> float:
        return 1.0 + self.w_grad

    def eval_logits(self, logits: np.ndarray) -> np.ndarray:
        """Evaluate V_h directly from logits (requires `head`)."""
        if self.head is None:
            raise RuntimeError("eval_logits is only available when initialized with a LinearClassifierHead.")
        probs = self.head.probs_from_logits(logits)
        val = _normalized_entropy_np(probs)
        if self.w_grad > 0.0:
            grad_sq = self.head.grad_frobenius_sq_from_probs(probs)
            val = val + self.w_grad * np.tanh(grad_sq / self.c_g)
        return val

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Evaluate V_h(x) for x of shape (..., d)."""
        x_arr = np.asarray(x, dtype=np.float64)
        if self.head is not None:
            return self.eval_logits(self.head.logits(x_arr))
        assert self.potential_fn is not None
        return np.asarray(self.potential_fn(x_arr), dtype=np.float64)
