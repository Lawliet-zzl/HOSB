"""Exact double-precision 1D Strang-split and 2D log-space Feynman-Kac solvers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
from scipy.special import logsumexp

from .sinkhorn import log_domain_sinkhorn


def _log_matmul_np(log_a: np.ndarray, log_b: np.ndarray) -> np.ndarray:
    """Overflow/underflow-safe float64 matrix multiply in log-domain."""
    max_a = np.max(log_a, axis=-1, keepdims=True)
    max_b = np.max(log_b, axis=-2, keepdims=True)
    a_exp = np.exp(log_a - max_a)
    b_exp = np.exp(log_b - max_b)
    prod = np.maximum(a_exp @ b_exp, 1e-300)
    return np.log(prod) + max_a + max_b


def _brownian_log_transition_np(
    x_from: np.ndarray,
    x_to: np.ndarray,
    eps_dt: float,
) -> np.ndarray:
    """Row-normalized discrete Brownian log-transition matrix between point sets."""
    sq_from = np.sum(x_from * x_from, axis=1, keepdims=True)
    sq_to = np.sum(x_to * x_to, axis=1, keepdims=True).T
    dist_sq = np.maximum(sq_from + sq_to - 2.0 * (x_from @ x_to.T), 0.0)
    log_raw = -dist_sq / (2.0 * eps_dt)
    return log_raw - logsumexp(log_raw, axis=1, keepdims=True)


def exact_log_tilted_kernel_1d(
    x_eval: np.ndarray,
    potential_fn: Callable[[np.ndarray], np.ndarray],
    eps: float = 0.5,
    lam: float = 0.0,
    n_steps: int = 24,
    grid_lim: float = 4.2,
    n_space: int = 361,
) -> np.ndarray:
    """Compute exact 1D log k_h(x_i, x_j) via double-precision Strang-split Feynman-Kac propagation.

    Applies symmetric Strang splitting:
        exp(-0.5 * lam * dt * V) -> Gaussian diffusion step -> exp(-0.5 * lam * dt * V)
    across `n_steps` intervals on [-grid_lim, grid_lim] with `n_space` quadrature nodes.
    """
    x_arr = np.asarray(x_eval, dtype=np.float64).reshape(-1)
    dt = 1.0 / float(n_steps)
    y_grid = np.linspace(-grid_lim, grid_lim, n_space, dtype=np.float64)
    dy = float(y_grid[1] - y_grid[0])
    log_dy = float(np.log(dy))
    log_norm = -0.5 * float(np.log(2.0 * np.pi * eps * dt))

    v_y = np.asarray(potential_fn(y_grid), dtype=np.float64).reshape(-1)
    v_eval = np.asarray(potential_fn(x_arr), dtype=np.float64).reshape(-1)
    half_pen_y = -0.5 * lam * dt * v_y
    half_pen_eval = -0.5 * lam * dt * v_eval

    # First step: x_eval -> y_grid
    diff_0y = x_arr[:, None] - y_grid[None, :]
    log_step_0y = (
        log_norm
        - (diff_0y * diff_0y) / (2.0 * eps * dt)
        + half_pen_eval[:, None]
        + half_pen_y[None, :]
    )

    # Interior step: y_grid -> y_grid (with quadrature weight dy)
    diff_yy = y_grid[:, None] - y_grid[None, :]
    log_step_yy = (
        log_norm
        + log_dy
        - (diff_yy * diff_yy) / (2.0 * eps * dt)
        + half_pen_y[:, None]
        + half_pen_y[None, :]
    )

    # Final step: y_grid -> x_eval (with quadrature weight dy)
    diff_y1 = y_grid[:, None] - x_arr[None, :]
    log_step_y1 = (
        log_norm
        + log_dy
        - (diff_y1 * diff_y1) / (2.0 * eps * dt)
        + half_pen_y[:, None]
        + half_pen_eval[None, :]
    )

    log_prop = log_step_0y
    for _ in range(n_steps - 2):
        log_prop = _log_matmul_np(log_prop, log_step_yy)
    log_k = _log_matmul_np(log_prop, log_step_y1)
    return 0.5 * (log_k + log_k.T)


def weighted_log_sinkhorn(
    log_kernel: np.ndarray,
    w0: np.ndarray,
    w1: np.ndarray,
    max_iter: int = 1000,
    tol: float = 1e-13,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted double-precision log-domain Sinkhorn balancing marginals (w0, w1)."""
    a = np.asarray(log_kernel, dtype=np.float64)
    p = np.asarray(w0, dtype=np.float64).reshape(-1)
    q = np.asarray(w1, dtype=np.float64).reshape(-1)
    log_p = np.log(np.maximum(p, 1e-300))
    log_q = np.log(np.maximum(q, 1e-300))

    f = np.zeros_like(p)
    g = np.zeros_like(q)
    for it in range(1, max_iter + 1):
        f = -logsumexp(a + g[None, :] + log_q[None, :], axis=1)
        g = -logsumexp(a + f[:, None] + log_p[:, None], axis=0)
        if it % 10 == 0 or it == max_iter:
            pi = np.exp(a + f[:, None] + g[None, :] + log_p[:, None] + log_q[None, :])
            err = max(float(np.sum(np.abs(pi.sum(axis=1) - p))), float(np.sum(np.abs(pi.sum(axis=0) - q))))
            if err <= tol:
                break

    # Center g with respect to q
    g_mean = float(np.dot(q, g))
    f = f + g_mean
    g = g - g_mean
    pi = np.exp(a + f[:, None] + g[None, :] + log_p[:, None] + log_q[None, :])
    return f, g, pi


def coupling_spectral_gaps(
    pi: np.ndarray,
    cls_labels: Optional[np.ndarray] = None,
) -> dict[str, float]:
    """Compute global spectral gap gamma_* = 1 - lambda_2(T_pi) and within-class gap gamma_in.

    Here T_pi is the reversible two-step Markov operator on the target marginal
    induced by coupling pi: T_pi = P_{1|0}^T P_{0|1}.
    """
    pi_arr = np.asarray(pi, dtype=np.float64)
    w0 = np.maximum(pi_arr.sum(axis=1), 1e-300)
    w1 = np.maximum(pi_arr.sum(axis=0), 1e-300)

    # Symmetrized operator S = diag(w0^{-1/2}) pi diag(w1^{-1/2}); singular values squared are eigenvalues of T_pi
    s_mat = (pi_arr / np.sqrt(w0)[:, None]) / np.sqrt(w1)[None, :]
    svals = np.linalg.svd(s_mat, compute_uv=False)
    eigs = np.sort(np.clip(svals * svals, 0.0, 1.0))[::-1]
    gamma_star = float(max(1.0 - (eigs[1] if eigs.size > 1 else 0.0), 0.0))

    out = {"gamma_star": gamma_star, "lambda_2": float(eigs[1] if eigs.size > 1 else 0.0)}
    if cls_labels is not None:
        labels = np.asarray(cls_labels).reshape(-1)
        in_gaps = []
        for c in np.unique(labels):
            idx = np.where(labels == c)[0]
            sub = pi_arr[np.ix_(idx, idx)]
            total = float(sub.sum())
            if total <= 1e-15 or idx.size < 2:
                continue
            sub = sub / total
            sw0 = np.maximum(sub.sum(axis=1), 1e-300)
            sw1 = np.maximum(sub.sum(axis=0), 1e-300)
            s_sub = (sub / np.sqrt(sw0)[:, None]) / np.sqrt(sw1)[None, :]
            sv_sub = np.linalg.svd(s_sub, compute_uv=False)
            e_sub = np.sort(np.clip(sv_sub * sv_sub, 0.0, 1.0))[::-1]
            in_gaps.append(float(max(1.0 - (e_sub[1] if e_sub.size > 1 else 0.0), 0.0)))
        if in_gaps:
            out["gamma_in"] = float(min(in_gaps))
    return out


def donsker_varadhan_log_perturbation_bound(
    log_k_true: np.ndarray,
    log_k_pert: np.ndarray,
    pi_true: np.ndarray,
) -> float:
    """Compute unconditional Donsker-Varadhan log-perturbation upper bound J_log(rho; pi_hat).

    For rho = log_k_pert - log_k_true:
        J_log = log E_{pi_true}[exp(rho)] + log E_{pi_true}[exp(-rho)].
    """
    rho = np.asarray(log_k_pert, dtype=np.float64) - np.asarray(log_k_true, dtype=np.float64)
    w = np.asarray(pi_true, dtype=np.float64)
    mask = w > 0.0
    log_w = np.log(w[mask])
    term_pos = float(logsumexp(log_w + rho[mask]))
    term_neg = float(logsumexp(log_w - rho[mask]))
    return max(term_pos + term_neg, 0.0)


@dataclass
class Exact2DResult:
    """Solution of the exact 2D log-space Feynman-Kac Schrodinger bridge."""

    coupling: np.ndarray  # (N0, N1)
    f_potential: np.ndarray  # (N0,)
    g_potential: np.ndarray  # (N1,)
    log_kernel: np.ndarray  # (N0, N1)
    log_phi_steps: list[np.ndarray]  # length L+1 backward potentials for Doob sampling
    log_tilde_0z: np.ndarray
    log_tilde_zz: np.ndarray
    log_tilde_z1: np.ndarray
    marginal_tv: float


class Exact2DFeynmanKacSolver:
    """Exact double-precision 2D log-space Feynman-Kac solver on a collocation grid.

    Computes the exact L-step tilted Markov transition kernel on a fine 2D grid,
    balances marginals via double-precision log-domain Sinkhorn, and samples exact
    Doob h-transform trajectories without neural approximation error.
    """

    def __init__(
        self,
        collocation: np.ndarray,
        potential_fn: Callable[[np.ndarray], np.ndarray],
        eps: float = 0.75,
        n_steps: int = 24,
    ) -> None:
        self.z = np.asarray(collocation, dtype=np.float64)
        self.potential_fn = potential_fn
        self.eps = float(eps)
        self.n_steps = int(n_steps)
        self.dt = 1.0 / float(self.n_steps)
        self.eps_dt = self.eps * self.dt
        self.v_z = np.asarray(potential_fn(self.z), dtype=np.float64).reshape(-1)
        self.log_g_zz = _brownian_log_transition_np(self.z, self.z, self.eps_dt)

    def solve(
        self,
        x0: np.ndarray,
        x1: np.ndarray,
        lam: float = 0.0,
        max_sinkhorn_iter: int = 350,
        tol: float = 1e-10,
    ) -> Exact2DResult:
        """Compute exact tilted coupling and backward Doob potentials."""
        x0_arr = np.asarray(x0, dtype=np.float64)
        x1_arr = np.asarray(x1, dtype=np.float64)
        v1 = np.asarray(self.potential_fn(x1_arr), dtype=np.float64).reshape(-1)

        log_g_0z = _brownian_log_transition_np(x0_arr, self.z, self.eps_dt)
        log_g_z1 = _brownian_log_transition_np(self.z, x1_arr, self.eps_dt)

        pen_z = -(lam * self.dt) * self.v_z[None, :]
        pen_1 = -(lam * self.dt) * v1[None, :]

        log_tilde_0z = log_g_0z + pen_z
        log_tilde_zz = self.log_g_zz + pen_z
        log_tilde_z1 = log_g_z1 + pen_1

        log_prop = log_tilde_0z
        for _ in range(self.n_steps - 2):
            log_prop = _log_matmul_np(log_prop, log_tilde_zz)
        log_k = _log_matmul_np(log_prop, log_tilde_z1)

        f, g, pi, _, err = log_domain_sinkhorn(log_k, max_iter=max_sinkhorn_iter, tol=tol)

        # Backward recursion for exact Doob h-transform potentials on the grid:
        # log_phi[L] = g (on x1), log_phi[L-1] on z, ..., log_phi[1] on z
        log_phi_steps: list[np.ndarray] = [np.empty(0)] * (self.n_steps + 1)
        log_phi_steps[self.n_steps] = g.copy()
        log_phi_steps[self.n_steps - 1] = logsumexp(log_tilde_z1 + g[None, :], axis=1)
        for step in range(self.n_steps - 2, 0, -1):
            log_phi_steps[step] = logsumexp(log_tilde_zz + log_phi_steps[step + 1][None, :], axis=1)
        log_phi_steps[0] = logsumexp(log_tilde_0z + log_phi_steps[1][None, :], axis=1)

        return Exact2DResult(
            coupling=pi,
            f_potential=f,
            g_potential=g,
            log_kernel=log_k,
            log_phi_steps=log_phi_steps,
            log_tilde_0z=log_tilde_0z,
            log_tilde_zz=log_tilde_zz,
            log_tilde_z1=log_tilde_z1,
            marginal_tv=err,
        )

    def sample_trajectories(
        self,
        res: Exact2DResult,
        x0: np.ndarray,
        x1: np.ndarray,
        n_traj: int = 500,
        seed: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Sample exact Doob h-transform trajectories (L+1, n_traj, 2) and starting indices."""
        rng = np.random.default_rng(seed)
        x0_arr = np.asarray(x0, dtype=np.float64)
        x1_arr = np.asarray(x1, dtype=np.float64)
        n0 = x0_arr.shape[0]
        start_idx = rng.integers(0, n0, size=n_traj)

        traj = np.empty((self.n_steps + 1, n_traj, 2), dtype=np.float64)
        traj[0] = x0_arr[start_idx]

        # Step 0 -> 1: x0 -> collocation z
        logits_0 = res.log_tilde_0z[start_idx] + res.log_phi_steps[1][None, :]
        logits_0 = logits_0 - logsumexp(logits_0, axis=1, keepdims=True)
        probs_0 = np.exp(logits_0)
        cdf_0 = np.cumsum(probs_0, axis=1)
        u0 = rng.random((n_traj, 1))
        z_idx = np.clip(np.sum(cdf_0 < u0, axis=1), 0, self.z.shape[0] - 1)
        traj[1] = self.z[z_idx]

        # Interior steps 1 -> L-1: z -> z
        for step in range(1, self.n_steps - 1):
            logits_s = res.log_tilde_zz[z_idx] + res.log_phi_steps[step + 1][None, :]
            logits_s = logits_s - logsumexp(logits_s, axis=1, keepdims=True)
            probs_s = np.exp(logits_s)
            cdf_s = np.cumsum(probs_s, axis=1)
            us = rng.random((n_traj, 1))
            z_idx = np.clip(np.sum(cdf_s < us, axis=1), 0, self.z.shape[0] - 1)
            traj[step + 1] = self.z[z_idx]

        # Final step L-1 -> L: z -> x1
        logits_f = res.log_tilde_z1[z_idx] + res.log_phi_steps[self.n_steps][None, :]
        logits_f = logits_f - logsumexp(logits_f, axis=1, keepdims=True)
        probs_f = np.exp(logits_f)
        cdf_f = np.cumsum(probs_f, axis=1)
        uf = rng.random((n_traj, 1))
        end_idx = np.clip(np.sum(cdf_f < uf, axis=1), 0, x1_arr.shape[0] - 1)
        traj[self.n_steps] = x1_arr[end_idx]

        return traj, start_idx
