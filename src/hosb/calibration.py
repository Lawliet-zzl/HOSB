"""Label-free Kneedle lambda calibration, transport/generative metrics, and paired tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import linalg, stats

from .potential import HypothesisPotential
from .sinkhorn import HOSinkhorn


@dataclass
class KneedleResult:
    """Outputs of label-free Kneedle calibration over a lambda grid."""

    selected_lambda: float
    selected_index: int
    lambdas: np.ndarray
    path_potentials: np.ndarray
    scores: np.ndarray


def select_lambda_kneedle(
    lambdas: Sequence[float],
    path_potentials: Sequence[float],
) -> KneedleResult:
    """Select barrier weight lambda via the label-free Kneedle elbow rule.

    Given monotonically non-increasing empirical path potentials V_hat(lambda) on
    a sorted grid 0 = lambda_0 < ... < lambda_max, maximizes:
        1 - lambda / lambda_max - (V_hat(lambda) - V_hat(lambda_max)) / (V_hat(0) - V_hat(lambda_max)).
    """
    lam_arr = np.asarray(lambdas, dtype=np.float64)
    v_arr = np.asarray(path_potentials, dtype=np.float64)
    if lam_arr.ndim != 1 or v_arr.ndim != 1 or lam_arr.size != v_arr.size:
        raise ValueError("lambdas and path_potentials must be 1D arrays of equal length.")
    if lam_arr.size < 2:
        raise ValueError("Provide at least 2 lambda grid points.")

    order = np.argsort(lam_arr)
    lam_arr = lam_arr[order]
    v_arr = v_arr[order]

    lam_max = float(lam_arr[-1])
    if lam_max <= 0.0:
        raise ValueError("Maximum lambda in grid must be positive.")

    v0 = float(v_arr[0])
    vmax = float(v_arr[-1])
    denom = v0 - vmax
    if denom <= 1e-12:
        scores = np.zeros_like(lam_arr)
        return KneedleResult(
            selected_lambda=float(lam_arr[0]),
            selected_index=0,
            lambdas=lam_arr,
            path_potentials=v_arr,
            scores=scores,
        )

    scores = 1.0 - (lam_arr / lam_max) - (v_arr - vmax) / denom
    idx = int(np.argmax(scores))
    return KneedleResult(
        selected_lambda=float(lam_arr[idx]),
        selected_index=idx,
        lambdas=lam_arr,
        path_potentials=v_arr,
        scores=scores,
    )


def calibrate_lambda_sinkhorn(
    x0: np.ndarray,
    x1: np.ndarray,
    potential: HypothesisPotential,
    eps: float = 0.5,
    lambda_grid: Sequence[float] = (0.0, 2.0, 5.0, 10.0, 20.0, 40.0),
    n_bridges: int = 16,
    n_steps: int = 16,
    seed: int = 0,
) -> KneedleResult:
    """Sweep HO-Sinkhorn over an unlabeled lambda grid and pick lambda via Kneedle."""
    lam_sorted = sorted(float(l) for l in lambda_grid)
    if lam_sorted[0] > 0.0:
        lam_sorted = [0.0] + lam_sorted

    potentials = []
    for lam in lam_sorted:
        solver = HOSinkhorn(
            potential=potential,
            eps=eps,
            lam=lam,
            n_bridges=n_bridges,
            n_steps=n_steps,
            seed=seed,
        )
        res = solver.fit(x0, x1)
        potentials.append(res.expected_path_potential)

    return select_lambda_kneedle(lam_sorted, potentials)


def coupling_metrics(
    coupling: np.ndarray,
    y0_pred: np.ndarray,
    y1_true: np.ndarray,
    h_x0: Optional[np.ndarray] = None,
    y0_true: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute discrete transport metrics for a coupling matrix pi in R_+^{N0 x N1}.

    Metrics:
      - cpl_acc: coupling accuracy under equal-target-weight coupling pi_bar
      - bary_acc: backward probability-barycenter accuracy (when h_x0 is provided)
      - flip_rate: cross-class transport rate (when y0_true is provided)
      - marg_tv: target marginal total variation error
      - src_tv: source marginal total variation error under pi_bar
    """
    pi = np.asarray(coupling, dtype=np.float64)
    n0, n1 = pi.shape
    y0_p = np.asarray(y0_pred).reshape(-1)
    y1_t = np.asarray(y1_true).reshape(-1)

    col_sum = np.sum(pi, axis=0, keepdims=True)
    pi_bwd = pi / np.maximum(col_sum, 1e-15)
    pi_bar = pi_bwd / float(n1)

    match = (y0_p[:, None] == y1_t[None, :]).astype(np.float64)
    cpl_acc = float(np.sum(pi_bar * match))

    marg_tv = 0.5 * float(np.sum(np.abs(np.sum(pi, axis=0) - 1.0 / n1)))
    src_tv = 0.5 * float(np.sum(np.abs(np.sum(pi_bar, axis=1) - 1.0 / n0)))

    out: Dict[str, float] = {
        "cpl_acc": cpl_acc,
        "marg_tv": marg_tv,
        "src_tv": src_tv,
    }
    if h_x0 is not None:
        probs_0 = np.asarray(h_x0, dtype=np.float64)
        bary_probs = pi_bwd.T @ probs_0
        bary_pred = np.argmax(bary_probs, axis=1)
        out["bary_acc"] = float(np.mean(bary_pred == y1_t))
    if y0_true is not None:
        y0_t = np.asarray(y0_true).reshape(-1)
        mismatch = (y0_t[:, None] != y1_t[None, :]).astype(np.float64)
        out["flip_rate"] = float(np.sum(pi_bar * mismatch))
    return out


def effective_sample_size_ratio(log_weights: np.ndarray, axis: int = -1) -> np.ndarray:
    """Compute normalized Effective Sample Size ESS / R in (0, 1] from log-weights."""
    lw = np.asarray(log_weights, dtype=np.float64)
    r = lw.shape[axis]
    lw_shift = lw - np.max(lw, axis=axis, keepdims=True)
    w = np.exp(lw_shift)
    w = w / np.sum(w, axis=axis, keepdims=True)
    ess = 1.0 / np.sum(w * w, axis=axis)
    return ess / float(r)


def latent_frechet_distance(x_gen: np.ndarray, x_ref: np.ndarray, eps: float = 1e-6) -> float:
    """Compute Latent Frechet Distance (LFD) between generated and reference feature clouds."""
    xg = np.asarray(x_gen, dtype=np.float64)
    xr = np.asarray(x_ref, dtype=np.float64)
    mu_g = np.mean(xg, axis=0)
    mu_r = np.mean(xr, axis=0)
    cov_g = np.cov(xg, rowvar=False) + eps * np.eye(xg.shape[1])
    cov_r = np.cov(xr, rowvar=False) + eps * np.eye(xr.shape[1])

    # Exact symmetric PSD trace: tr((cov_g^{1/2} cov_r cov_g^{1/2})^{1/2})
    eig_g, vec_g = np.linalg.eigh(0.5 * (cov_g + cov_g.T))
    sqrt_g = (vec_g * np.sqrt(np.maximum(eig_g, 0.0))[None, :]) @ vec_g.T
    mid = sqrt_g @ cov_r @ sqrt_g
    eig_mid = np.linalg.eigvalsh(0.5 * (mid + mid.T))
    tr_covmean = float(np.sum(np.sqrt(np.maximum(eig_mid, 0.0))))

    diff = mu_g - mu_r
    val = float(diff @ diff + np.trace(cov_g) + np.trace(cov_r) - 2.0 * tr_covmean)
    return max(val, 0.0)


def class_marginal_tv(y_gen: np.ndarray, y_ref: np.ndarray, num_classes: int) -> float:
    """Compute total variation distance ClsTV between predicted class histograms."""
    p_gen = np.bincount(np.asarray(y_gen, dtype=np.int64), minlength=num_classes).astype(np.float64)
    p_ref = np.bincount(np.asarray(y_ref, dtype=np.int64), minlength=num_classes).astype(np.float64)
    p_gen /= max(p_gen.sum(), 1.0)
    p_ref /= max(p_ref.sum(), 1.0)
    return 0.5 * float(np.sum(np.abs(p_gen - p_ref)))


def sliced_wasserstein_2(
    x_a: np.ndarray,
    x_b: np.ndarray,
    n_projections: int = 128,
    seed: int = 0,
) -> float:
    """Estimate sliced 2-Wasserstein distance between two empirical clouds."""
    xa = np.asarray(x_a, dtype=np.float64)
    xb = np.asarray(x_b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(xa.shape[1], n_projections))
    dirs /= np.maximum(np.linalg.norm(dirs, axis=0, keepdims=True), 1e-12)
    pa = np.sort(xa @ dirs, axis=0)
    pb = np.sort(xb @ dirs, axis=0)
    if pa.shape[0] != pb.shape[0]:
        q = np.linspace(0.0, 1.0, max(pa.shape[0], pb.shape[0]))
        pa = np.column_stack([np.interp(q, np.linspace(0.0, 1.0, pa.shape[0]), pa[:, j]) for j in range(n_projections)])
        pb = np.column_stack([np.interp(q, np.linspace(0.0, 1.0, pb.shape[0]), pb[:, j]) for j in range(n_projections)])
    return float(np.sqrt(np.mean((pa - pb) ** 2)))


def paired_t_test(scores_a: Sequence[float], scores_b: Sequence[float]) -> Dict[str, float]:
    """Two-sided paired t-test comparing scores_a vs scores_b."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    diff = a - b
    t_stat, p_val = stats.ttest_rel(a, b)
    return {
        "mean_diff": float(np.mean(diff)),
        "sd_diff": float(np.std(diff, ddof=1)) if diff.size > 1 else 0.0,
        "t_stat": float(t_stat),
        "p_value": float(p_val),
    }


def holm_bonferroni(p_values: Sequence[float]) -> np.ndarray:
    """Compute Holm-Bonferroni step-down adjusted p-values."""
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running_max = max(running_max, val)
        adj[idx] = min(running_max, 1.0)
    return adj
