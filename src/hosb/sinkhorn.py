"""Discrete HO-Sinkhorn (Algorithm 1) and convex fixed-basis L-BFGS solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from .potential import HypothesisPotential


def sample_brownian_bridges(
    n_bridges: int,
    n_steps: int,
    dim: int,
    rng: np.random.Generator,
    antithetic: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample exact standard Brownian bridges Br_t on [0, 1] at midpoint times.

    Midpoint grid: t_l = (l + 0.5) / L for l = 0, ..., L - 1.
    When `antithetic=True` and `n_bridges` is even, pairs {+Br, -Br}.

    Returns:
        times: shape (L,)
        bridges: shape (n_bridges, L, dim)
    """
    if n_bridges < 1:
        raise ValueError(f"n_bridges must be >= 1, got {n_bridges}.")
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}.")
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}.")

    times = (np.arange(n_steps, dtype=np.float64) + 0.5) / float(n_steps)
    # Time increments from 0 -> t_0 -> ... -> t_{L-1} -> 1
    knots = np.concatenate([[0.0], times, [1.0]])
    dt = np.diff(knots)  # shape (L + 1,)
    sqrt_dt = np.sqrt(dt)[None, :, None]  # (1, L + 1, 1)

    if antithetic and (n_bridges % 2 == 0):
        half = n_bridges // 2
        z = rng.standard_normal((half, n_steps + 1, dim))
        bm = np.cumsum(z * sqrt_dt, axis=1)  # (half, L + 1, dim)
        b_end = bm[:, -1:, :]  # (half, 1, dim)
        br_half = bm[:, :-1, :] - times[None, :, None] * b_end
        bridges = np.concatenate([br_half, -br_half], axis=0)
    else:
        z = rng.standard_normal((n_bridges, n_steps + 1, dim))
        bm = np.cumsum(z * sqrt_dt, axis=1)
        b_end = bm[:, -1:, :]
        bridges = bm[:, :-1, :] - times[None, :, None] * b_end

    return times, bridges


def estimate_log_kernel_matrix(
    x0: np.ndarray,
    x1: np.ndarray,
    potential: HypothesisPotential,
    eps: float,
    lam: float,
    n_bridges: int = 16,
    n_steps: int = 16,
    seed: int = 0,
    antithetic: bool = True,
    pair_batch_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate normalized path-tilted log-affinity matrix A_ij and expected path potentials.

    Uses exact low-rank logit bridge sampling whenever `potential` wraps a
    `LinearClassifierHead`, and falls back to ambient Brownian bridge sampling
    for general nonlinear potentials.

    Returns:
        log_kernel: shape (N0, N1), A_ij = -||x1_j - x0_i||^2 / (2 eps) + log W_hat_ij
        mean_path_v: shape (N0, N1), conditional tilted expected path potential E[int V_h dt]
    """
    x0_arr = np.asarray(x0, dtype=np.float64)
    x1_arr = np.asarray(x1, dtype=np.float64)
    if x0_arr.ndim != 2 or x1_arr.ndim != 2 or x0_arr.shape[1] != x1_arr.shape[1]:
        raise ValueError(f"x0 {x0_arr.shape} and x1 {x1_arr.shape} must be 2D with equal dim.")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}.")
    if lam < 0.0:
        raise ValueError(f"lam must be non-negative, got {lam}.")

    n0, dim = x0_arr.shape
    n1 = x1_arr.shape[0]
    rng = np.random.default_rng(seed)

    # Geometric Brownian transition log-density (up to pair-independent additive constant)
    sq0 = np.sum(x0_arr * x0_arr, axis=1, keepdims=True)
    sq1 = np.sum(x1_arr * x1_arr, axis=1, keepdims=True).T
    dist_sq = np.maximum(sq0 + sq1 - 2.0 * (x0_arr @ x1_arr.T), 0.0)
    log_geom = -dist_sq / (2.0 * eps)

    if lam == 0.0:
        # Still evaluate expected unweighted path potential if needed for calibration
        pass

    log_w = np.empty((n0, n1), dtype=np.float64)
    mean_v = np.empty((n0, n1), dtype=np.float64)

    if potential.is_linear_head:
        assert potential.head is not None
        head = potential.head
        z0 = head.logits(x0_arr)  # (N0, K)
        z1 = head.logits(x1_arr)  # (N1, K)
        times, br_low = sample_brownian_bridges(
            n_bridges=n_bridges,
            n_steps=n_steps,
            dim=head.rank,
            rng=rng,
            antithetic=antithetic,
        )
        # Project standard rank-r_W bridges to K-dim logit noise: (M_mc, L, K)
        logit_noise = np.sqrt(eps) * np.einsum("mkr,cr->mkc", br_low, head.a_w)
        w0 = (1.0 - times)[None, None, None, :, None]  # (1, 1, 1, L, 1)
        w1 = times[None, None, None, :, None]

        for i0 in range(0, n0, pair_batch_size):
            i1 = min(i0 + pair_batch_size, n0)
            z0_b = z0[i0:i1]  # (B0, K)
            for j0 in range(0, n1, pair_batch_size):
                j1 = min(j0 + pair_batch_size, n1)
                z1_b = z1[j0:j1]  # (B1, K)
                # (B0, B1, M_mc, L, K)
                z_path = (
                    w0 * z0_b[:, None, None, None, :]
                    + w1 * z1_b[None, :, None, None, :]
                    + logit_noise[None, None, :, :, :]
                )
                v_vals = potential.eval_logits(z_path)  # (B0, B1, M_mc, L)
                path_int = np.mean(v_vals, axis=-1)  # (B0, B1, M_mc)
                neg_lam_int = -lam * path_int
                lse = logsumexp(neg_lam_int, axis=-1)
                log_w[i0:i1, j0:j1] = lse - np.log(float(n_bridges))
                # Tilted conditional expectation E_{Q_h^{x0->x1}}[int V_h dt]
                tilt_w = np.exp(neg_lam_int - lse[..., None])
                mean_v[i0:i1, j0:j1] = np.sum(tilt_w * path_int, axis=-1)
    else:
        times, br_amb = sample_brownian_bridges(
            n_bridges=n_bridges,
            n_steps=n_steps,
            dim=dim,
            rng=rng,
            antithetic=antithetic,
        )
        amb_noise = np.sqrt(eps) * br_amb  # (M_mc, L, d)
        w0 = (1.0 - times)[None, None, None, :, None]
        w1 = times[None, None, None, :, None]

        for i0 in range(0, n0, pair_batch_size):
            i1 = min(i0 + pair_batch_size, n0)
            x0_b = x0_arr[i0:i1]
            for j0 in range(0, n1, pair_batch_size):
                j1 = min(j0 + pair_batch_size, n1)
                x1_b = x1_arr[j0:j1]
                x_path = (
                    w0 * x0_b[:, None, None, None, :]
                    + w1 * x1_b[None, :, None, None, :]
                    + amb_noise[None, None, :, :, :]
                )
                v_vals = potential(x_path)  # (B0, B1, M_mc, L)
                path_int = np.mean(v_vals, axis=-1)
                neg_lam_int = -lam * path_int
                lse = logsumexp(neg_lam_int, axis=-1)
                log_w[i0:i1, j0:j1] = lse - np.log(float(n_bridges))
                tilt_w = np.exp(neg_lam_int - lse[..., None])
                mean_v[i0:i1, j0:j1] = np.sum(tilt_w * path_int, axis=-1)

    return log_geom + log_w, mean_v


def log_domain_sinkhorn(
    log_kernel: np.ndarray,
    max_iter: int = 200,
    tol: float = 1e-9,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, float]:
    """Double-precision log-domain Sinkhorn scaling (Algorithm 1, Step 2).

    Balances row marginals to 1/N0 and column marginals to 1/N1, then centers g
    to zero mean with the matching shift on f.

    Returns:
        f: shape (N0,)
        g: shape (N1,), zero-mean centered
        pi: shape (N0, N1), normalized coupling summing to 1
        iters: number of iterations executed
        marginal_err: max L1 marginal TV residual
    """
    a = np.asarray(log_kernel, dtype=np.float64)
    n0, n1 = a.shape
    log_n0 = np.log(float(n0))
    log_n1 = np.log(float(n1))

    f = np.zeros(n0, dtype=np.float64)
    g = np.zeros(n1, dtype=np.float64)

    iters = 0
    err = float("inf")
    for it in range(1, max_iter + 1):
        iters = it
        f = -logsumexp(a + g[None, :], axis=1) + log_n1
        g = -logsumexp(a + f[:, None], axis=0) + log_n0

        if it % 5 == 0 or it == max_iter:
            log_pi = a + f[:, None] + g[None, :] - log_n0 - log_n1
            pi_tmp = np.exp(log_pi)
            row_tv = 0.5 * float(np.sum(np.abs(np.sum(pi_tmp, axis=1) - 1.0 / n0)))
            col_tv = 0.5 * float(np.sum(np.abs(np.sum(pi_tmp, axis=0) - 1.0 / n1)))
            err = max(row_tv, col_tv)
            if err <= tol:
                break

    # Zero-mean center g and apply compensating shift to f
    g_mean = float(np.mean(g))
    f = f + g_mean
    g = g - g_mean

    pi = np.exp(a + f[:, None] + g[None, :] - log_n0 - log_n1)
    return f, g, pi, iters, err


@dataclass
class HOSinkhornResult:
    """Outputs from fitting HO-Sinkhorn (Algorithm 1)."""

    coupling: np.ndarray  # (N0, N1)
    f_potential: np.ndarray  # (N0,)
    g_potential: np.ndarray  # (N1,)
    log_kernel: np.ndarray  # (N0, N1)
    expected_path_potential: float
    sinkhorn_iters: int
    marginal_tv: float


@dataclass
class OutOfSampleResult:
    """Outputs from out-of-sample mapping (Algorithm 1, Step 3)."""

    g_ext: np.ndarray  # (N_test,)
    backward_weights: np.ndarray  # (N0, N_test), columns sum to 1
    barycenters: np.ndarray  # (N_test, d)


class HOSinkhorn:
    """Nonparametric Hypothesis-Oriented Sinkhorn solver (Algorithm 1).

    Usage:
        solver = HOSinkhorn(potential=V_h, eps=0.5, lam=10.0)
        res = solver.fit(X0_train, X1_train)
        oos = solver.transform(X1_test)
    """

    def __init__(
        self,
        potential: HypothesisPotential,
        eps: float = 0.5,
        lam: float = 10.0,
        n_bridges: int = 16,
        n_steps: int = 16,
        max_sinkhorn_iter: int = 200,
        sinkhorn_tol: float = 1e-9,
        antithetic: bool = True,
        pair_batch_size: int = 128,
        seed: int = 0,
    ) -> None:
        self.potential = potential
        self.eps = float(eps)
        self.lam = float(lam)
        self.n_bridges = int(n_bridges)
        self.n_steps = int(n_steps)
        self.max_sinkhorn_iter = int(max_sinkhorn_iter)
        self.sinkhorn_tol = float(sinkhorn_tol)
        self.antithetic = bool(antithetic)
        self.pair_batch_size = int(pair_batch_size)
        self.seed = int(seed)

        self._x0_train: Optional[np.ndarray] = None
        self._result: Optional[HOSinkhornResult] = None

    @property
    def result(self) -> HOSinkhornResult:
        if self._result is None:
            raise RuntimeError("Call fit(x0, x1) before accessing result.")
        return self._result

    def fit(self, x0: np.ndarray, x1: np.ndarray) -> HOSinkhornResult:
        """Fit tilted coupling on unlabeled source/target pools (Steps 1-2)."""
        x0_arr = np.asarray(x0, dtype=np.float64)
        x1_arr = np.asarray(x1, dtype=np.float64)

        log_k, mean_v = estimate_log_kernel_matrix(
            x0=x0_arr,
            x1=x1_arr,
            potential=self.potential,
            eps=self.eps,
            lam=self.lam,
            n_bridges=self.n_bridges,
            n_steps=self.n_steps,
            seed=self.seed,
            antithetic=self.antithetic,
            pair_batch_size=self.pair_batch_size,
        )
        f, g, pi, iters, err = log_domain_sinkhorn(
            log_k,
            max_iter=self.max_sinkhorn_iter,
            tol=self.sinkhorn_tol,
        )
        exp_path_v = float(np.sum(pi * mean_v))

        self._x0_train = x0_arr.copy()
        self._result = HOSinkhornResult(
            coupling=pi,
            f_potential=f,
            g_potential=g,
            log_kernel=log_k,
            expected_path_potential=exp_path_v,
            sinkhorn_iters=iters,
            marginal_tv=err,
        )
        return self._result

    def transform(
        self,
        x1_new: np.ndarray,
        seed: Optional[int] = None,
    ) -> OutOfSampleResult:
        """Out-of-sample mapping for unseen target points x1_new (Step 3).

        Freezes f^(T_sk) and scores unseen queries against training sources with
        a fresh shared-random-draw normalized bridge kernel.
        """
        if self._x0_train is None or self._result is None:
            raise RuntimeError("Call fit(x0, x1) before transform(x1_new).")

        x1_arr = np.asarray(x1_new, dtype=np.float64)
        ext_seed = (self.seed + 10_000) if seed is None else int(seed)
        log_k_ext, _ = estimate_log_kernel_matrix(
            x0=self._x0_train,
            x1=x1_arr,
            potential=self.potential,
            eps=self.eps,
            lam=self.lam,
            n_bridges=self.n_bridges,
            n_steps=self.n_steps,
            seed=ext_seed,
            antithetic=self.antithetic,
            pair_batch_size=self.pair_batch_size,
        )
        f = self._result.f_potential
        n0 = self._x0_train.shape[0]
        logits = log_k_ext + f[:, None]  # (N0, N_test)
        lse = logsumexp(logits, axis=0)  # (N_test,)
        g_ext = -lse + np.log(float(n0))
        bwd = np.exp(logits - lse[None, :])  # (N0, N_test), columns sum to 1
        bary = bwd.T @ self._x0_train  # (N_test, d)

        return OutOfSampleResult(
            g_ext=g_ext,
            backward_weights=bwd,
            barycenters=bary,
        )


@dataclass
class FixedBasisResult:
    """Outputs from the convex M-basis L-BFGS semi-dual solver."""

    weights: np.ndarray  # (M,)
    anchors: np.ndarray  # (M, d)
    bandwidth: float
    g_train: np.ndarray  # (N1,)
    coupling: np.ndarray  # (N0, N1)
    objective: float
    nit: int


class FixedBasisHOSolver:
    """Convex M-basis fixed-basis semi-dual solver via L-BFGS.

    Parameterizes g_theta(x1) = sum_{m=1}^M theta_m * exp(-||x1 - r_m||^2 / (2 sigma^2))
    and minimizes the strictly convex empirical semi-dual via L-BFGS-B.
    """

    def __init__(
        self,
        potential: HypothesisPotential,
        eps: float = 0.5,
        lam: float = 10.0,
        n_basis: int = 64,
        bandwidth: Optional[float] = None,
        l2_reg: float = 1e-6,
        n_bridges: int = 16,
        n_steps: int = 16,
        seed: int = 0,
    ) -> None:
        self.potential = potential
        self.eps = float(eps)
        self.lam = float(lam)
        self.n_basis = int(n_basis)
        self.bandwidth = bandwidth
        self.l2_reg = float(l2_reg)
        self.n_bridges = int(n_bridges)
        self.n_steps = int(n_steps)
        self.seed = int(seed)
        self._result: Optional[FixedBasisResult] = None

    @staticmethod
    def _rbf_features(x: np.ndarray, anchors: np.ndarray, bandwidth: float) -> np.ndarray:
        sq_x = np.sum(x * x, axis=1, keepdims=True)
        sq_a = np.sum(anchors * anchors, axis=1, keepdims=True).T
        dist_sq = np.maximum(sq_x + sq_a - 2.0 * (x @ anchors.T), 0.0)
        return np.exp(-dist_sq / (2.0 * bandwidth * bandwidth))

    def fit(
        self,
        x0: np.ndarray,
        x1: np.ndarray,
        log_kernel: Optional[np.ndarray] = None,
    ) -> FixedBasisResult:
        """Fit fixed-basis dual weights by L-BFGS on the empirical semi-dual."""
        x0_arr = np.asarray(x0, dtype=np.float64)
        x1_arr = np.asarray(x1, dtype=np.float64)
        n0 = x0_arr.shape[0]
        n1 = x1_arr.shape[0]
        rng = np.random.default_rng(self.seed)

        if log_kernel is None:
            log_k, _ = estimate_log_kernel_matrix(
                x0=x0_arr,
                x1=x1_arr,
                potential=self.potential,
                eps=self.eps,
                lam=self.lam,
                n_bridges=self.n_bridges,
                n_steps=self.n_steps,
                seed=self.seed,
            )
        else:
            log_k = np.asarray(log_kernel, dtype=np.float64)

        m = min(self.n_basis, n1)
        idx = rng.choice(n1, size=m, replace=False)
        anchors = x1_arr[idx].copy()

        if self.bandwidth is None:
            sq = np.sum(anchors * anchors, axis=1, keepdims=True)
            pw = np.maximum(sq + sq.T - 2.0 * (anchors @ anchors.T), 0.0)
            pos = pw[pw > 0.0]
            bw = float(np.sqrt(np.median(pos))) if pos.size > 0 else 1.0
        else:
            bw = float(self.bandwidth)

        phi = self._rbf_features(x1_arr, anchors, bw)  # (N1, M)
        log_n1 = np.log(float(n1))

        def obj_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            g = phi @ theta  # (N1,)
            shifted = log_k + g[None, :]  # (N0, N1)
            lse = logsumexp(shifted, axis=1)  # (N0,)
            cond = np.exp(shifted - lse[:, None])  # (N0, N1), rows sum to 1
            marg_1 = np.mean(cond, axis=0)  # (N1,)

            val = float(np.mean(lse) - log_n1 - np.mean(g) + 0.5 * self.l2_reg * np.dot(theta, theta))
            grad = phi.T @ (marg_1 - 1.0 / n1) + self.l2_reg * theta
            return val, grad

        opt = minimize(
            obj_and_grad,
            x0=np.zeros(m, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
        )
        theta_hat = opt.x
        g_hat = phi @ theta_hat
        g_hat = g_hat - np.mean(g_hat)
        shifted = log_k + g_hat[None, :]
        lse = logsumexp(shifted, axis=1, keepdims=True)
        pi = np.exp(shifted - lse) / float(n0)

        self._result = FixedBasisResult(
            weights=theta_hat,
            anchors=anchors,
            bandwidth=bw,
            g_train=g_hat,
            coupling=pi,
            objective=float(opt.fun),
            nit=int(opt.nit),
        )
        return self._result
