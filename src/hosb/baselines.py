"""Discrete and continuous comparison baselines for HO-SB benchmarks.

Discrete baselines (pure NumPy/SciPy):
  - SinkhornEOT: standard untilted entropic optimal transport (lambda = 0)
  - CORAL: Correlation Alignment (second-order covariance alignment)
  - JDOT: source-labeled Joint Distribution Optimal Transport
  - StaticDJS: endpoint-only Jensen-Shannon divergence penalty on unweighted bridges

Continuous baselines (optional PyTorch):
  - LightSB: untilted Gaussian-mixture Schrodinger bridge (lambda = 0)
  - LightSBM: bridge-matching baseline on fitted coupling
  - DSBM: Diffusion Schrodinger Bridge Matching (Iterative Markovian Fitting, IMF)
  - TerminalPotentialSB: endpoint-only terminal potential penalty (Terminal-V_h)
  - AsymCESB: asymmetric cross-entropy endpoint penalty (Asym-CE)
  - GuidedSDE: unpinned inference-time steering (Guidance, DecayGuide, FK-Steering)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
from scipy import linalg
from scipy.special import logsumexp

from .potential import HypothesisPotential, LinearClassifierHead
from .sde import HOSDERolloutResult, _HAS_TORCH, _require_torch, make_torch_potential
from .sinkhorn import log_domain_sinkhorn

if _HAS_TORCH:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from .sde import GaussianMixturePotential


def _pairwise_sq_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    sq_a = np.sum(a * a, axis=1, keepdims=True)
    sq_b = np.sum(b * b, axis=1, keepdims=True).T
    return np.maximum(sq_a + sq_b - 2.0 * (a @ b.T), 0.0)


def _pairwise_js_divergence(p0: np.ndarray, p1: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Pairwise Jensen-Shannon divergence D_JS(p0_i || p1_j) of shape (N0, N1)."""
    q0 = np.clip(p0, eps, 1.0)
    q1 = np.clip(p1, eps, 1.0)
    m = 0.5 * (q0[:, None, :] + q1[None, :, :])
    kl0 = np.sum(q0[:, None, :] * (np.log(q0[:, None, :]) - np.log(m)), axis=-1)
    kl1 = np.sum(q1[None, :, :] * (np.log(q1[None, :, :]) - np.log(m)), axis=-1)
    return 0.5 * (kl0 + kl1)


# =============================================================================
# Discrete Baselines (NumPy / SciPy)
# =============================================================================


class SinkhornEOT:
    """Standard untilted entropic optimal transport (lambda = 0)."""

    def __init__(self, eps: float = 0.5, max_iter: int = 200, tol: float = 1e-9) -> None:
        self.eps = float(eps)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self._x0: Optional[np.ndarray] = None
        self.f_potential: Optional[np.ndarray] = None
        self.g_potential: Optional[np.ndarray] = None
        self.coupling: Optional[np.ndarray] = None

    def fit(self, x0: np.ndarray, x1: np.ndarray) -> np.ndarray:
        x0_arr = np.asarray(x0, dtype=np.float64)
        x1_arr = np.asarray(x1, dtype=np.float64)
        log_k = -_pairwise_sq_dist(x0_arr, x1_arr) / (2.0 * self.eps)
        f, g, pi, _, _ = log_domain_sinkhorn(log_k, max_iter=self.max_iter, tol=self.tol)
        self._x0 = x0_arr.copy()
        self.f_potential = f
        self.g_potential = g
        self.coupling = pi
        return pi

    def transform_barycenters(self, x1_new: np.ndarray) -> np.ndarray:
        if self._x0 is None or self.f_potential is None:
            raise RuntimeError("Call fit(x0, x1) before transform_barycenters.")
        x1_arr = np.asarray(x1_new, dtype=np.float64)
        log_k = -_pairwise_sq_dist(self._x0, x1_arr) / (2.0 * self.eps)
        logits = log_k + self.f_potential[:, None]
        bwd = np.exp(logits - logsumexp(logits, axis=0, keepdims=True))
        return bwd.T @ self._x0


class StaticDJS:
    """Endpoint-only static Jensen-Shannon divergence penalty added to unweighted bridges."""

    def __init__(
        self,
        prob_fn: Callable[[np.ndarray], np.ndarray],
        eps: float = 0.5,
        lam_js: float = 10.0,
        max_iter: int = 200,
        tol: float = 1e-9,
    ) -> None:
        self.prob_fn = prob_fn
        self.eps = float(eps)
        self.lam_js = float(lam_js)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self._x0: Optional[np.ndarray] = None
        self._p0: Optional[np.ndarray] = None
        self.f_potential: Optional[np.ndarray] = None
        self.coupling: Optional[np.ndarray] = None

    def fit(self, x0: np.ndarray, x1: np.ndarray) -> np.ndarray:
        x0_arr = np.asarray(x0, dtype=np.float64)
        x1_arr = np.asarray(x1, dtype=np.float64)
        p0 = np.asarray(self.prob_fn(x0_arr), dtype=np.float64)
        p1 = np.asarray(self.prob_fn(x1_arr), dtype=np.float64)
        js = _pairwise_js_divergence(p0, p1)
        log_k = -_pairwise_sq_dist(x0_arr, x1_arr) / (2.0 * self.eps) - self.lam_js * js
        f, _, pi, _, _ = log_domain_sinkhorn(log_k, max_iter=self.max_iter, tol=self.tol)
        self._x0 = x0_arr.copy()
        self._p0 = p0.copy()
        self.f_potential = f
        self.coupling = pi
        return pi

    def transform_barycenters(self, x1_new: np.ndarray) -> np.ndarray:
        if self._x0 is None or self._p0 is None or self.f_potential is None:
            raise RuntimeError("Call fit(x0, x1) before transform_barycenters.")
        x1_arr = np.asarray(x1_new, dtype=np.float64)
        p1 = np.asarray(self.prob_fn(x1_arr), dtype=np.float64)
        js = _pairwise_js_divergence(self._p0, p1)
        log_k = -_pairwise_sq_dist(self._x0, x1_arr) / (2.0 * self.eps) - self.lam_js * js
        logits = log_k + self.f_potential[:, None]
        bwd = np.exp(logits - logsumexp(logits, axis=0, keepdims=True))
        return bwd.T @ self._x0


class JDOT:
    """Source-labeled Joint Distribution Optimal Transport (entropic Sinkhorn variant)."""

    def __init__(
        self,
        prob_fn: Callable[[np.ndarray], np.ndarray],
        eps: float = 0.5,
        beta_cls: float = 1.0,
        max_iter: int = 200,
        tol: float = 1e-9,
    ) -> None:
        self.prob_fn = prob_fn
        self.eps = float(eps)
        self.beta_cls = float(beta_cls)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.coupling: Optional[np.ndarray] = None

    def fit(self, x0: np.ndarray, y0_true: np.ndarray, x1: np.ndarray) -> np.ndarray:
        x0_arr = np.asarray(x0, dtype=np.float64)
        x1_arr = np.asarray(x1, dtype=np.float64)
        y0 = np.asarray(y0_true, dtype=np.int64).reshape(-1)
        p1 = np.clip(np.asarray(self.prob_fn(x1_arr), dtype=np.float64), 1e-12, 1.0)
        # Cross-entropy cost -log p1[j, y0[i]]
        cls_cost = -np.log(p1[:, y0]).T  # (N0, N1)
        geom_cost = _pairwise_sq_dist(x0_arr, x1_arr)
        log_k = -(geom_cost + self.beta_cls * cls_cost) / (2.0 * self.eps)
        _, _, pi, _, _ = log_domain_sinkhorn(log_k, max_iter=self.max_iter, tol=self.tol)
        self.coupling = pi
        return pi


class CORAL:
    """Correlation Alignment: aligns target feature covariance to source feature covariance."""

    def __init__(self, reg: float = 1e-3) -> None:
        self.reg = float(reg)
        self._mu0: Optional[np.ndarray] = None
        self._mu1: Optional[np.ndarray] = None
        self._transform: Optional[np.ndarray] = None

    def fit(self, x0: np.ndarray, x1: np.ndarray) -> "CORAL":
        x0_arr = np.asarray(x0, dtype=np.float64)
        x1_arr = np.asarray(x1, dtype=np.float64)
        d = x0_arr.shape[1]
        self._mu0 = np.mean(x0_arr, axis=0)
        self._mu1 = np.mean(x1_arr, axis=0)
        c0 = np.cov(x0_arr, rowvar=False) + self.reg * np.eye(d)
        c1 = np.cov(x1_arr, rowvar=False) + self.reg * np.eye(d)

        e0, v0 = np.linalg.eigh(0.5 * (c0 + c0.T))
        e1, v1 = np.linalg.eigh(0.5 * (c1 + c1.T))
        c0_sqrt = (v0 * np.sqrt(np.maximum(e0, 1e-12))[None, :]) @ v0.T
        c1_inv_sqrt = (v1 * (1.0 / np.sqrt(np.maximum(e1, 1e-12)))[None, :]) @ v1.T
        self._transform = c1_inv_sqrt @ c0_sqrt
        return self

    def transform(self, x1: np.ndarray) -> np.ndarray:
        if self._mu0 is None or self._mu1 is None or self._transform is None:
            raise RuntimeError("Call fit(x0, x1) before transform.")
        x1_arr = np.asarray(x1, dtype=np.float64)
        return (x1_arr - self._mu1) @ self._transform + self._mu0


# =============================================================================
# Continuous Baselines (PyTorch)
# =============================================================================


class LightSB:
    """Standard untilted LightSB continuous bridge (lambda = 0, closed-form backward potential)."""

    def __init__(
        self,
        dim: int,
        eps: float = 0.5,
        n_anchors: int = 64,
        s_min: float = 0.05,
        s_max: float = 1.0,
        init_scale: float = 0.25,
        device: Optional[str] = None,
        seed: int = 0,
    ) -> None:
        _require_torch()
        self.dim = int(dim)
        self.eps = float(eps)
        self.n_anchors = int(n_anchors)
        self.s_min = float(s_min)
        self.s_max = float(s_max)
        self.init_scale = float(init_scale)
        self.seed = int(seed)
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float32
        self.mixture: Optional[GaussianMixturePotential] = None

    def _init_mixture(self, x1_t: "torch.Tensor", learn_anchors: bool = True) -> None:
        g = torch.Generator(device=self.device)
        g.manual_seed(self.seed)
        m = min(self.n_anchors, x1_t.shape[0])
        perm = torch.randperm(x1_t.shape[0], generator=g, device=self.device)[:m]
        self.mixture = GaussianMixturePotential(
            anchors=x1_t[perm].clone(),
            s_min=self.s_min,
            s_max=self.s_max,
            init_scale=self.init_scale,
            learn_anchors=learn_anchors,
        ).to(self.device)

    def log_phi_0(self, x: "torch.Tensor", t: float) -> "torch.Tensor":
        assert self.mixture is not None
        log_c = self.mixture.log_c_m(x, t=t, eps=self.eps)
        return torch.logsumexp(self.mixture.alpha[None, :] + log_c, dim=1)

    def fit(
        self,
        x0: np.ndarray,
        x1: np.ndarray,
        steps: int = 300,
        lr: float = 1e-2,
        batch_size: int = 64,
        learn_anchors: bool = True,
    ) -> list[float]:
        torch.manual_seed(self.seed)
        x0_t = torch.as_tensor(x0, device=self.device, dtype=self.dtype)
        x1_t = torch.as_tensor(x1, device=self.device, dtype=self.dtype)
        self._init_mixture(x1_t, learn_anchors=learn_anchors)
        assert self.mixture is not None
        opt = torch.optim.Adam(self.mixture.parameters(), lr=lr)
        losses = []
        for _ in range(steps):
            i0 = torch.randint(0, x0_t.shape[0], (min(batch_size, x0_t.shape[0]),), device=self.device)
            i1 = torch.randint(0, x1_t.shape[0], (min(batch_size, x1_t.shape[0]),), device=self.device)
            loss = torch.mean(self.log_phi_0(x0_t[i0], t=0.0)) - torch.mean(self.mixture.log_v(x1_t[i1]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        return losses

    def rollout(
        self,
        x0: np.ndarray,
        n_steps: int = 25,
        torch_potential_fn: Optional[Callable[["torch.Tensor"], "torch.Tensor"]] = None,
        denoise_last_step: bool = False,
        seed: Optional[int] = None,
    ) -> HOSDERolloutResult:
        if self.mixture is None:
            raise RuntimeError("Call fit(x0, x1) before rollout.")
        if seed is not None:
            torch.manual_seed(int(seed))
        x_cur = torch.as_tensor(x0, device=self.device, dtype=self.dtype).clone()
        dt = 1.0 / float(n_steps)
        sqrt_eps_dt = float(np.sqrt(self.eps * dt))
        traj = [x_cur.detach().cpu().numpy()]
        v_vals = []
        for k in range(n_steps):
            t_k = k * dt
            x_req = x_cur.detach().requires_grad_(True)
            log_phi = self.log_phi_0(x_req, t=t_k)
            grad = torch.autograd.grad(log_phi.sum(), x_req)[0]
            with torch.no_grad():
                if torch_potential_fn is not None:
                    v_vals.append(float(torch.mean(torch_potential_fn(x_cur)).item()))
                noise = torch.zeros_like(x_cur) if (denoise_last_step and k == n_steps - 1) else torch.randn_like(x_cur)
                x_cur = x_cur + self.eps * grad * dt + sqrt_eps_dt * noise
                traj.append(x_cur.detach().cpu().numpy())
        arr = np.stack(traj, axis=0)
        return HOSDERolloutResult(
            trajectory=arr,
            endpoints=arr[-1],
            mean_path_potential=float(np.mean(v_vals)) if v_vals else 0.0,
            mean_ess_ratio=1.0,
        )


class TerminalPotentialSB(LightSB):
    """Endpoint-only terminal penalty (Terminal-V_h): absorbs exp(-lam V_h(y)) into v_psi.

    Illustrates terminal-potential gauge invariance: optimal interior conditional bridges
    remain unweighted Brownian bridges while endpoint weights shift toward low-V_h regions.
    """

    def __init__(
        self,
        dim: int,
        potential: Optional[HypothesisPotential] = None,
        torch_potential_fn: Optional[Callable[["torch.Tensor"], "torch.Tensor"]] = None,
        eps: float = 0.5,
        lam: float = 10.0,
        n_anchors: int = 64,
        s_min: float = 0.05,
        s_max: float = 1.0,
        init_scale: float = 0.25,
        device: Optional[str] = None,
        seed: int = 0,
    ) -> None:
        super().__init__(dim=dim, eps=eps, n_anchors=n_anchors, s_min=s_min, s_max=s_max, init_scale=init_scale, device=device, seed=seed)
        if (potential is None) == (torch_potential_fn is None):
            raise ValueError("Provide exactly one of `potential` or `torch_potential_fn`.")
        self.lam = float(lam)
        if potential is not None:
            self._v_fn, _ = make_torch_potential(potential, self.device, self.dtype)
        else:
            assert torch_potential_fn is not None
            self._v_fn = torch_potential_fn

    def fit(
        self,
        x0: np.ndarray,
        x1: np.ndarray,
        steps: int = 300,
        lr: float = 1e-2,
        batch_size: int = 64,
        learn_anchors: bool = True,
    ) -> list[float]:
        torch.manual_seed(self.seed)
        x0_t = torch.as_tensor(x0, device=self.device, dtype=self.dtype)
        x1_t = torch.as_tensor(x1, device=self.device, dtype=self.dtype)
        self._init_mixture(x1_t, learn_anchors=learn_anchors)
        assert self.mixture is not None
        opt = torch.optim.Adam(self.mixture.parameters(), lr=lr)
        losses = []
        for _ in range(steps):
            i0 = torch.randint(0, x0_t.shape[0], (min(batch_size, x0_t.shape[0]),), device=self.device)
            i1 = torch.randint(0, x1_t.shape[0], (min(batch_size, x1_t.shape[0]),), device=self.device)
            # Effective tilted terminal weight exp(alpha_m - lam V_h(r_m))
            v_anc = self._v_fn(self.mixture.anchors)
            eff_alpha = self.mixture.alpha - self.lam * v_anc
            log_c = self.mixture.log_c_m(x0_t[i0], t=0.0, eps=self.eps)
            log_phi = torch.logsumexp(eff_alpha[None, :] + log_c, dim=1)
            log_v1 = self.mixture.log_v(x1_t[i1]) - self.lam * self._v_fn(x1_t[i1])
            loss = torch.mean(log_phi) - torch.mean(log_v1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        return losses

    def log_phi_0(self, x: "torch.Tensor", t: float) -> "torch.Tensor":
        assert self.mixture is not None
        v_anc = self._v_fn(self.mixture.anchors)
        eff_alpha = self.mixture.alpha - self.lam * v_anc
        log_c = self.mixture.log_c_m(x, t=t, eps=self.eps)
        return torch.logsumexp(eff_alpha[None, :] + log_c, dim=1)


class AsymCESB(LightSB):
    """Asymmetric cross-entropy endpoint penalty baseline (Asym-CE)."""

    def __init__(
        self,
        dim: int,
        head: LinearClassifierHead,
        eps: float = 0.5,
        lam_ce: float = 5.0,
        n_anchors: int = 64,
        s_min: float = 0.05,
        s_max: float = 1.0,
        init_scale: float = 0.25,
        device: Optional[str] = None,
        seed: int = 0,
    ) -> None:
        super().__init__(dim=dim, eps=eps, n_anchors=n_anchors, s_min=s_min, s_max=s_max, init_scale=init_scale, device=device, seed=seed)
        self.lam_ce = float(lam_ce)
        self._w = torch.as_tensor(head.weight, device=self.device, dtype=self.dtype)
        self._b = torch.as_tensor(head.bias, device=self.device, dtype=self.dtype)
        self._tau = float(head.temperature)

    def _probs(self, x: "torch.Tensor") -> "torch.Tensor":
        return F.softmax(F.linear(x, self._w, self._b) / self._tau, dim=-1).clamp_min(1e-7)

    def fit(
        self,
        x0: np.ndarray,
        x1: np.ndarray,
        steps: int = 300,
        lr: float = 1e-2,
        batch_size: int = 64,
        learn_anchors: bool = True,
    ) -> list[float]:
        torch.manual_seed(self.seed)
        x0_t = torch.as_tensor(x0, device=self.device, dtype=self.dtype)
        x1_t = torch.as_tensor(x1, device=self.device, dtype=self.dtype)
        self._init_mixture(x1_t, learn_anchors=learn_anchors)
        assert self.mixture is not None
        opt = torch.optim.Adam(self.mixture.parameters(), lr=lr)
        losses = []
        for _ in range(steps):
            i0 = torch.randint(0, x0_t.shape[0], (min(batch_size, x0_t.shape[0]),), device=self.device)
            i1 = torch.randint(0, x1_t.shape[0], (min(batch_size, x1_t.shape[0]),), device=self.device)
            xb0 = x0_t[i0]
            p0 = self._probs(xb0)  # (B, K)
            p_anc = self._probs(self.mixture.anchors)  # (M, K)
            # Pairwise cross-entropy H(p0_i, p_anc_m)
            ce = -(p0 @ torch.log(p_anc).T)  # (B, M)
            log_c = self.mixture.log_c_m(xb0, t=0.0, eps=self.eps)
            log_phi = torch.logsumexp(self.mixture.alpha[None, :] + log_c - self.lam_ce * ce, dim=1)
            loss = torch.mean(log_phi) - torch.mean(self.mixture.log_v(x1_t[i1]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        return losses


class GuidedSDE:
    """Unpinned inference-time steering applied to a trained LightSB bridge.

    Supports three steering modes:
      - mode="constant": constant classifier-barrier gradient guidance (-eta * nabla V_h)
      - mode="decay": time-decaying guidance (-eta * (1 - t) * nabla V_h)
      - mode="fk": Feynman-Kac particle resampling (FK-Steering) with `n_particles` particles
    """

    def __init__(
        self,
        base_bridge: LightSB,
        torch_potential_fn: Callable[["torch.Tensor"], "torch.Tensor"],
        mode: str = "constant",
        guidance_scale: float = 2.0,
    ) -> None:
        _require_torch()
        if mode not in ("constant", "decay", "fk"):
            raise ValueError(f"mode must be one of 'constant', 'decay', 'fk'; got {mode!r}.")
        self.base_bridge = base_bridge
        self._v_fn = torch_potential_fn
        self.mode = mode
        self.guidance_scale = float(guidance_scale)

    def rollout(
        self,
        x0: np.ndarray,
        n_steps: int = 25,
        n_particles: int = 6,
        seed: Optional[int] = None,
    ) -> HOSDERolloutResult:
        if seed is not None:
            torch.manual_seed(int(seed))
        device = self.base_bridge.device
        dtype = self.base_bridge.dtype
        eps = self.base_bridge.eps
        dt = 1.0 / float(n_steps)
        sqrt_eps_dt = float(np.sqrt(eps * dt))

        if self.mode in ("constant", "decay"):
            x_cur = torch.as_tensor(x0, device=device, dtype=dtype).clone()
            traj = [x_cur.detach().cpu().numpy()]
            v_vals = []
            for k in range(n_steps):
                t_k = k * dt
                x_req = x_cur.detach().requires_grad_(True)
                log_phi = self.base_bridge.log_phi_0(x_req, t=t_k)
                v_val = self._v_fn(x_req)
                grad_phi = torch.autograd.grad(log_phi.sum(), x_req, retain_graph=True)[0]
                grad_v = torch.autograd.grad(v_val.sum(), x_req)[0]
                scale = self.guidance_scale * ((1.0 - t_k) if self.mode == "decay" else 1.0)
                with torch.no_grad():
                    v_vals.append(float(torch.mean(v_val).item()))
                    drift = eps * grad_phi - scale * grad_v
                    x_cur = x_cur + drift * dt + sqrt_eps_dt * torch.randn_like(x_cur)
                    traj.append(x_cur.detach().cpu().numpy())
            arr = np.stack(traj, axis=0)
            return HOSDERolloutResult(
                trajectory=arr,
                endpoints=arr[-1],
                mean_path_potential=float(np.mean(v_vals)),
                mean_ess_ratio=1.0,
            )

        # FK-Steering: replicate each sample into R particles and resample via exp(-eta dt V_h)
        n = x0.shape[0]
        r = int(n_particles)
        x_p = torch.as_tensor(x0, device=device, dtype=dtype)[:, None, :].repeat(1, r, 1)  # (N, R, d)
        traj = [x_p[:, 0, :].detach().cpu().numpy()]
        v_vals = []
        ess_vals = []

        for k in range(n_steps):
            t_k = k * dt
            flat = x_p.reshape(n * r, -1).detach().requires_grad_(True)
            log_phi = self.base_bridge.log_phi_0(flat, t=t_k)
            grad_phi = torch.autograd.grad(log_phi.sum(), flat)[0].reshape(n, r, -1)
            with torch.no_grad():
                x_p = x_p + eps * grad_phi * dt + sqrt_eps_dt * torch.randn_like(x_p)
                v_step = self._v_fn(x_p)  # (N, R)
                v_vals.append(float(torch.mean(v_step).item()))
                log_w = -self.guidance_scale * dt * v_step
                log_w = log_w - torch.logsumexp(log_w, dim=-1, keepdim=True)
                w = torch.exp(log_w)
                ess = 1.0 / torch.sum(w * w, dim=-1).clamp_min(1e-12)
                ess_vals.append(float(torch.mean(ess).item()) / float(r))
                # Multinomial resampling per trajectory
                idx = torch.multinomial(w, num_samples=r, replacement=True)  # (N, R)
                batch_idx = torch.arange(n, device=device)[:, None].expand(n, r)
                x_p = x_p[batch_idx, idx]
                traj.append(x_p[:, 0, :].detach().cpu().numpy())

        arr = np.stack(traj, axis=0)
        return HOSDERolloutResult(
            trajectory=arr,
            endpoints=arr[-1],
            mean_path_potential=float(np.mean(v_vals)),
            mean_ess_ratio=float(np.mean(ess_vals)),
        )


if _HAS_TORCH:

    class _DriftMLP(nn.Module):
        def __init__(self, dim: int, hidden_dim: int = 128) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(dim + 1, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, dim),
            )

        def forward(self, x: "torch.Tensor", t: "torch.Tensor") -> "torch.Tensor":
            t_col = t.expand(x.shape[0], 1)
            return self.net(torch.cat([x, t_col], dim=-1))


class LightSBM:
    """1-round Bridge Matching baseline (LightSB-M) matching drift to Sinkhorn coupling."""

    def __init__(
        self,
        dim: int,
        eps: float = 0.5,
        hidden_dim: int = 128,
        device: Optional[str] = None,
        seed: int = 0,
    ) -> None:
        _require_torch()
        self.dim = int(dim)
        self.eps = float(eps)
        self.hidden_dim = int(hidden_dim)
        self.seed = int(seed)
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float32
        self.drift: Optional[_DriftMLP] = None

    def fit(
        self,
        x0: np.ndarray,
        x1: np.ndarray,
        steps: int = 250,
        lr: float = 2e-3,
        batch_size: int = 64,
    ) -> list[float]:
        torch.manual_seed(self.seed)
        eot = SinkhornEOT(eps=self.eps).fit(x0, x1)
        rng = np.random.default_rng(self.seed)
        flat_p = eot.ravel()
        flat_p = flat_p / flat_p.sum()
        n0, n1 = eot.shape

        x0_t = torch.as_tensor(x0, device=self.device, dtype=self.dtype)
        x1_t = torch.as_tensor(x1, device=self.device, dtype=self.dtype)
        self.drift = _DriftMLP(self.dim, self.hidden_dim).to(self.device)
        opt = torch.optim.Adam(self.drift.parameters(), lr=lr)
        losses = []

        for _ in range(steps):
            nb = min(batch_size, n0)
            pair_idx = rng.choice(n0 * n1, size=nb, p=flat_p)
            i0 = torch.as_tensor(pair_idx // n1, device=self.device, dtype=torch.long)
            i1 = torch.as_tensor(pair_idx % n1, device=self.device, dtype=torch.long)
            xa = x0_t[i0]
            xb = x1_t[i1]
            t = torch.rand((nb, 1), device=self.device, dtype=self.dtype) * 0.96 + 0.02
            z = torch.randn_like(xa)
            xt = (1.0 - t) * xa + t * xb + torch.sqrt(self.eps * t * (1.0 - t)) * z
            target_drift = (xb - xt) / (1.0 - t)
            pred = self.drift(xt, t)
            loss = torch.mean(torch.sum((pred - target_drift) ** 2, dim=-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        return losses

    def rollout(
        self,
        x0: np.ndarray,
        n_steps: int = 25,
        torch_potential_fn: Optional[Callable[["torch.Tensor"], "torch.Tensor"]] = None,
        seed: Optional[int] = None,
    ) -> HOSDERolloutResult:
        if self.drift is None:
            raise RuntimeError("Call fit(x0, x1) before rollout.")
        if seed is not None:
            torch.manual_seed(int(seed))
        x_cur = torch.as_tensor(x0, device=self.device, dtype=self.dtype).clone()
        dt = 1.0 / float(n_steps)
        sqrt_eps_dt = float(np.sqrt(self.eps * dt))
        traj = [x_cur.detach().cpu().numpy()]
        v_vals = []
        with torch.no_grad():
            for k in range(n_steps):
                t_k = torch.tensor(k * dt, device=self.device, dtype=self.dtype)
                if torch_potential_fn is not None:
                    v_vals.append(float(torch.mean(torch_potential_fn(x_cur)).item()))
                x_cur = x_cur + self.drift(x_cur, t_k) * dt + sqrt_eps_dt * torch.randn_like(x_cur)
                traj.append(x_cur.detach().cpu().numpy())
        arr = np.stack(traj, axis=0)
        return HOSDERolloutResult(
            trajectory=arr,
            endpoints=arr[-1],
            mean_path_potential=float(np.mean(v_vals)) if v_vals else 0.0,
            mean_ess_ratio=1.0,
        )


class DSBM:
    """Diffusion Schrodinger Bridge Matching (Iterative Markovian Fitting, IMF)."""

    def __init__(
        self,
        dim: int,
        eps: float = 0.5,
        n_imf_rounds: int = 4,
        hidden_dim: int = 128,
        device: Optional[str] = None,
        seed: int = 0,
    ) -> None:
        _require_torch()
        self.dim = int(dim)
        self.eps = float(eps)
        self.n_imf_rounds = int(n_imf_rounds)
        self.hidden_dim = int(hidden_dim)
        self.seed = int(seed)
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float32
        self.fwd_net: Optional[_DriftMLP] = None
        self.bwd_net: Optional[_DriftMLP] = None

    def _sample_sde(self, net: "_DriftMLP", x_init: "torch.Tensor", n_steps: int = 20) -> "torch.Tensor":
        dt = 1.0 / float(n_steps)
        sqrt_eps_dt = float(np.sqrt(self.eps * dt))
        x = x_init.clone()
        with torch.no_grad():
            for k in range(n_steps):
                t_k = torch.tensor(k * dt, device=self.device, dtype=self.dtype)
                x = x + net(x, t_k) * dt + sqrt_eps_dt * torch.randn_like(x)
        return x

    def _train_bridge_net(
        self,
        net: "_DriftMLP",
        x_start: "torch.Tensor",
        x_end: "torch.Tensor",
        steps: int,
        lr: float,
        batch_size: int,
    ) -> None:
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        n = x_start.shape[0]
        for _ in range(steps):
            idx = torch.randint(0, n, (min(batch_size, n),), device=self.device)
            xa = x_start[idx]
            xb = x_end[idx]
            t = torch.rand((xa.shape[0], 1), device=self.device, dtype=self.dtype) * 0.96 + 0.02
            z = torch.randn_like(xa)
            xt = (1.0 - t) * xa + t * xb + torch.sqrt(self.eps * t * (1.0 - t)) * z
            target = (xb - xt) / (1.0 - t)
            loss = torch.mean(torch.sum((net(xt, t) - target) ** 2, dim=-1))
            opt.zero_grad()
            loss.backward()
            opt.step()

    def fit(
        self,
        x0: np.ndarray,
        x1: np.ndarray,
        steps_per_round: int = 120,
        lr: float = 2e-3,
        batch_size: int = 64,
    ) -> "DSBM":
        torch.manual_seed(self.seed)
        x0_t = torch.as_tensor(x0, device=self.device, dtype=self.dtype)
        x1_t = torch.as_tensor(x1, device=self.device, dtype=self.dtype)
        n = min(x0_t.shape[0], x1_t.shape[0])
        x0_t = x0_t[:n]
        x1_t = x1_t[:n]

        self.fwd_net = _DriftMLP(self.dim, self.hidden_dim).to(self.device)
        self.bwd_net = _DriftMLP(self.dim, self.hidden_dim).to(self.device)

        # Round 0: independent coupling
        pair_start = x0_t
        pair_end = x1_t[torch.randperm(n, device=self.device)]
        for r in range(self.n_imf_rounds):
            if r % 2 == 0:
                self._train_bridge_net(self.fwd_net, pair_start, pair_end, steps_per_round, lr, batch_size)
                # Generate forward endpoints from x0 for backward fitting
                pair_start = self._sample_sde(self.fwd_net, x0_t)
                pair_end = x0_t
            else:
                self._train_bridge_net(self.bwd_net, pair_start, pair_end, steps_per_round, lr, batch_size)
                # Generate backward endpoints from x1 for forward fitting
                pair_start = self._sample_sde(self.bwd_net, x1_t)
                pair_end = x1_t
        # Ensure forward network is trained on the final pairing
        if self.n_imf_rounds % 2 == 0:
            self._train_bridge_net(self.fwd_net, pair_start, pair_end, steps_per_round, lr, batch_size)
        return self

    def rollout(
        self,
        x0: np.ndarray,
        n_steps: int = 25,
        torch_potential_fn: Optional[Callable[["torch.Tensor"], "torch.Tensor"]] = None,
        seed: Optional[int] = None,
    ) -> HOSDERolloutResult:
        if self.fwd_net is None:
            raise RuntimeError("Call fit(x0, x1) before rollout.")
        if seed is not None:
            torch.manual_seed(int(seed))
        x_cur = torch.as_tensor(x0, device=self.device, dtype=self.dtype).clone()
        dt = 1.0 / float(n_steps)
        sqrt_eps_dt = float(np.sqrt(self.eps * dt))
        traj = [x_cur.detach().cpu().numpy()]
        v_vals = []
        with torch.no_grad():
            for k in range(n_steps):
                t_k = torch.tensor(k * dt, device=self.device, dtype=self.dtype)
                if torch_potential_fn is not None:
                    v_vals.append(float(torch.mean(torch_potential_fn(x_cur)).item()))
                x_cur = x_cur + self.fwd_net(x_cur, t_k) * dt + sqrt_eps_dt * torch.randn_like(x_cur)
                traj.append(x_cur.detach().cpu().numpy())
        arr = np.stack(traj, axis=0)
        return HOSDERolloutResult(
            trajectory=arr,
            endpoints=arr[-1],
            mean_path_potential=float(np.mean(v_vals)) if v_vals else 0.0,
            mean_ess_ratio=1.0,
        )
