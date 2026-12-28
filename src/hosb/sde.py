"""Continuous-time HO-SDE (Algorithm 2): two-stage Girsanov IS and closed-loop rollout.

Requires PyTorch (`pip install "hosb[torch]"` or `pip install torch`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np

from .potential import HypothesisPotential

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False


def _require_torch() -> None:
    if not _HAS_TORCH:
        raise ImportError(
            "PyTorch is required for HOSDE. Install it with `pip install torch` "
            "or `pip install -e \".[torch]\"`."
        )


def make_torch_potential(
    potential: HypothesisPotential,
    device: "torch.device",
    dtype: "torch.dtype",
) -> Tuple[Callable[["torch.Tensor"], "torch.Tensor"], Optional["torch.Tensor"]]:
    """Convert a `HypothesisPotential` with a `LinearClassifierHead` into a differentiable PyTorch callable.

    Returns:
        (torch_v_fn, q_w_tensor) where `q_w_tensor` has shape (d, r_W) for exact low-rank Stage-1 drift.
    """
    _require_torch()
    if not potential.is_linear_head or potential.head is None:
        raise ValueError(
            "Automatic PyTorch conversion requires a LinearClassifierHead. "
            "For nonlinear classifiers, pass a differentiable `torch_potential_fn` directly to HOSDE."
        )

    head = potential.head
    w_t = torch.as_tensor(head.weight, device=device, dtype=dtype)  # (K, d)
    b_t = torch.as_tensor(head.bias, device=device, dtype=dtype)  # (K,)
    a_w_t = torch.as_tensor(head.a_w, device=device, dtype=dtype)  # (K, r_W)
    a_sq_t = torch.sum(a_w_t * a_w_t, dim=1)  # (K,)
    q_w_t = torch.as_tensor(head.q_w, device=device, dtype=dtype)  # (d, r_W)

    tau = float(head.temperature)
    log_k = float(np.log(head.num_classes))
    w_grad = float(potential.w_grad)
    c_g = float(potential.c_g)

    def torch_v_fn(x: "torch.Tensor") -> "torch.Tensor":
        logits = F.linear(x, w_t, b_t) / tau
        probs = F.softmax(logits, dim=-1)
        ent = -torch.sum(probs * torch.log(probs.clamp_min(1e-12)), dim=-1) / log_k
        if w_grad <= 0.0:
            return ent
        a_bar = probs @ a_w_t  # (..., r_W)
        bar_sq = torch.sum(a_bar * a_bar, dim=-1, keepdim=True)
        cross = a_bar @ a_w_t.T
        diff_sq = (a_sq_t + bar_sq - 2.0 * cross).clamp_min(0.0)
        grad_sq = torch.sum((probs * probs) * diff_sq, dim=-1) / (tau * tau)
        return ent + w_grad * torch.tanh(grad_sq / c_g)

    return torch_v_fn, q_w_t


if _HAS_TORCH:

    class SteeringDriftNet(nn.Module):
        """Bounded Stage-1 steering drift b_phi(x, s; r_m) with ||b_phi||_2 <= B_b.

        When `q_w` (shape (d, r_W)) is supplied, confines the steering drift to the
        exact rank-r_W classifier row space: b_phi(x, s; r_m) = Q_W b_tilde(Q_W^T x, s; Q_W^T r_m).
        """

        def __init__(
            self,
            dim: int,
            max_norm: float = 5.0,
            hidden_dim: int = 128,
            q_w: Optional["torch.Tensor"] = None,
        ) -> None:
            super().__init__()
            self.ambient_dim = int(dim)
            self.max_norm = float(max_norm)
            if q_w is not None:
                self.register_buffer("q_w", q_w.clone())
                eff_dim = int(q_w.shape[1])
            else:
                self.q_w = None
                eff_dim = self.ambient_dim

            self.eff_dim = eff_dim
            self.net = nn.Sequential(
                nn.Linear(2 * eff_dim + 1, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, eff_dim),
            )
            # Zero-init final layer so Stage 1 starts smoothly at the unbiased base bridge
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

        def forward(
            self,
            x: "torch.Tensor",
            s: "torch.Tensor",
            r_anchor: "torch.Tensor",
        ) -> "torch.Tensor":
            """Evaluate bounded steering drift b_phi(x, s; r_anchor).

            Args:
                x: (..., d)
                s: scalar or broadcastable (..., 1)
                r_anchor: (..., d)
            """
            if self.q_w is not None:
                x_in = x @ self.q_w
                r_in = r_anchor @ self.q_w
            else:
                x_in = x
                r_in = r_anchor

            s_feat = s.expand(*x_in.shape[:-1], 1)
            inp = torch.cat([x_in, r_in, s_feat], dim=-1)
            raw = self.net(inp)
            # Smooth norm bounding: max_norm * tanh(||raw|| / max_norm) * (raw / ||raw||)
            norm = torch.linalg.norm(raw, dim=-1, keepdim=True).clamp_min(1e-8)
            scale = (self.max_norm * torch.tanh(norm / self.max_norm)) / norm
            b_sub = raw * scale

            if self.q_w is not None:
                return b_sub @ self.q_w.T
            return b_sub


    class GaussianMixturePotential(nn.Module):
        """Gaussian mixture terminal potential v_psi(y) = sum_m exp(alpha_m) N(y; r_m, s_m^2 I_d)."""

        def __init__(
            self,
            anchors: "torch.Tensor",
            s_min: float = 0.05,
            s_max: float = 1.0,
            init_scale: float = 0.25,
            learn_anchors: bool = True,
        ) -> None:
            super().__init__()
            m, d = anchors.shape
            self.num_anchors = int(m)
            self.dim = int(d)
            self.s_min = float(s_min)
            self.s_max = float(s_max)

            self.alpha = nn.Parameter(torch.zeros(m, dtype=anchors.dtype, device=anchors.device))
            if learn_anchors:
                self.anchors = nn.Parameter(anchors.clone())
            else:
                self.register_buffer("anchors", anchors.clone())

            # Parameterize s_m in [s_min, s_max] via sigmoid
            init_frac = float(np.clip((init_scale - s_min) / max(s_max - s_min, 1e-6), 1e-3, 1.0 - 1e-3))
            init_logit = float(np.log(init_frac / (1.0 - init_frac)))
            self.scale_logit = nn.Parameter(
                torch.full((m,), init_logit, dtype=anchors.dtype, device=anchors.device)
            )

        @property
        def scales(self) -> "torch.Tensor":
            return self.s_min + (self.s_max - self.s_min) * torch.sigmoid(self.scale_logit)

        def log_v(self, y: "torch.Tensor") -> "torch.Tensor":
            """Evaluate log v_psi(y) for y of shape (B, d)."""
            s2 = self.scales.pow(2)  # (M,)
            diff = y[:, None, :] - self.anchors[None, :, :]  # (B, M, d)
            sq = torch.sum(diff * diff, dim=-1)  # (B, M)
            log_norm = -0.5 * self.dim * torch.log(2.0 * np.pi * s2)
            log_comp = self.alpha[None, :] + log_norm[None, :] - 0.5 * sq / s2[None, :]
            return torch.logsumexp(log_comp, dim=-1)

        def log_c_m(self, x: "torch.Tensor", t: float, eps: float) -> "torch.Tensor":
            """Evaluate log c_m(x, t) = log N(x; r_m, (s_m^2 + eps * (1 - t)) I_d)."""
            rem = max(1.0 - float(t), 1e-8)
            var = self.scales.pow(2) + eps * rem  # (M,)
            diff = x[:, None, :] - self.anchors[None, :, :]  # (B, M, d)
            sq = torch.sum(diff * diff, dim=-1)  # (B, M)
            log_norm = -0.5 * self.dim * torch.log(2.0 * np.pi * var)
            return log_norm[None, :] - 0.5 * sq / var[None, :]


@dataclass
class HOSDETrainHistory:
    """Training diagnostics returned by `HOSDE.fit`."""

    stage1_losses: list[float]
    stage2_losses: list[float]
    final_ess_ratio: float


@dataclass
class HOSDERolloutResult:
    """Continuous trajectory rollout outputs (Algorithm 2, Inference)."""

    trajectory: np.ndarray  # (S + 1, N, d)
    endpoints: np.ndarray  # (N, d)
    mean_path_potential: float
    mean_ess_ratio: float


class HOSDE:
    """Continuous-time Hypothesis-Oriented Schrodinger Bridge solver (Algorithm 2).

    Set `use_stage1=True` for full two-stage Girsanov IS (`HO-SDE`), or
    `use_stage1=False` to skip Stage 1 (`HO-SDE (base)` with b_phi = 0).
    """

    def __init__(
        self,
        dim: int,
        potential: Optional[HypothesisPotential] = None,
        torch_potential_fn: Optional[Callable[["torch.Tensor"], "torch.Tensor"]] = None,
        q_w: Optional[np.ndarray] = None,
        eps: float = 0.5,
        lam: float = 10.0,
        n_anchors: int = 64,
        s_min: float = 0.05,
        s_max: float = 1.0,
        init_scale: float = 0.25,
        n_bridge_steps: int = 12,
        use_stage1: bool = True,
        drift_max_norm: float = 5.0,
        drift_hidden_dim: int = 128,
        use_lowrank_drift: bool = True,
        device: Optional[str] = None,
        seed: int = 0,
    ) -> None:
        _require_torch()
        if (potential is None) == (torch_potential_fn is None):
            raise ValueError("Provide exactly one of `potential` or `torch_potential_fn`.")

        self.dim = int(dim)
        self.eps = float(eps)
        self.lam = float(lam)
        self.n_anchors = int(n_anchors)
        self.s_min = float(s_min)
        self.s_max = float(s_max)
        self.init_scale = float(init_scale)
        self.n_bridge_steps = int(n_bridge_steps)
        self.use_stage1 = bool(use_stage1)
        self.drift_max_norm = float(drift_max_norm)
        self.drift_hidden_dim = int(drift_hidden_dim)
        self.use_lowrank_drift = bool(use_lowrank_drift)
        self.seed = int(seed)

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.dtype = torch.float32

        if potential is not None:
            self._v_fn, auto_qw = make_torch_potential(potential, self.device, self.dtype)
            self._q_w = auto_qw if (self.use_lowrank_drift and auto_qw is not None) else None
        else:
            assert torch_potential_fn is not None
            self._v_fn = torch_potential_fn
            self._q_w = (
                torch.as_tensor(q_w, device=self.device, dtype=self.dtype)
                if (q_w is not None and self.use_lowrank_drift)
                else None
            )

        self.mixture: Optional[GaussianMixturePotential] = None
        self.drift_net: Optional[SteeringDriftNet] = None

    def _init_models(self, x1_t: "torch.Tensor", learn_anchors: bool = True) -> None:
        g = torch.Generator(device=self.device)
        g.manual_seed(self.seed)
        n1 = x1_t.shape[0]
        m = min(self.n_anchors, n1)
        perm = torch.randperm(n1, generator=g, device=self.device)[:m]
        anchors = x1_t[perm].clone()

        self.mixture = GaussianMixturePotential(
            anchors=anchors,
            s_min=self.s_min,
            s_max=self.s_max,
            init_scale=self.init_scale,
            learn_anchors=learn_anchors,
        ).to(self.device)

        if self.use_stage1 and self.lam > 0.0:
            self.drift_net = SteeringDriftNet(
                dim=self.dim,
                max_norm=self.drift_max_norm,
                hidden_dim=self.drift_hidden_dim,
                q_w=self._q_w,
            ).to(self.device)
        else:
            self.drift_net = None

    def _draw_antithetic_noise(
        self,
        shape_prefix: Tuple[int, ...],
        n_particles: int,
        n_steps: int,
        dim: int,
    ) -> "torch.Tensor":
        """Draw standard Gaussian noise with antithetic pairing when n_particles is even."""
        if n_particles % 2 == 0:
            half = n_particles // 2
            z_half = torch.randn(*shape_prefix, half, n_steps, dim, device=self.device, dtype=self.dtype)
            return torch.cat([z_half, -z_half], dim=len(shape_prefix))
        return torch.randn(*shape_prefix, n_particles, n_steps, dim, device=self.device, dtype=self.dtype)

    def _simulate_anchor_log_weights(
        self,
        x: "torch.Tensor",
        t: float,
        n_particles: int,
        anchors: "torch.Tensor",
        scales: "torch.Tensor",
        use_drift: bool,
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        """Simulate L-step controlled anchor bridges on [t, 1] and compute exact unclipped Girsanov log-weights.

        Args:
            x: (B, d)
            anchors: (M, d)
            scales: (M,)

        Returns:
            log_mean_w: (B, M), log( (1/R) sum_r W_{IS, L}^{(m, r)} )
            ess_ratio: scalar tensor, mean ESS / R across (B, M)
        """
        b_sz = x.shape[0]
        m_sz = anchors.shape[0]
        r_sz = int(n_particles)
        l_sz = self.n_bridge_steps

        rem = max(1.0 - float(t), 1e-6)
        ds = rem / float(l_sz)
        sqrt_eps_ds = float(np.sqrt(self.eps * ds))
        sqrt_ds_over_eps = float(np.sqrt(ds / self.eps))

        xi = self._draw_antithetic_noise((b_sz, m_sz), r_sz, l_sz, self.dim)
        x_cur = x[:, None, None, :].expand(b_sz, m_sz, r_sz, self.dim).clone()
        r_exp = anchors[None, :, None, :].expand(b_sz, m_sz, r_sz, self.dim)
        s2_exp = scales.pow(2)[None, :, None, None]  # (1, M, 1, 1)

        int_v = torch.zeros((b_sz, m_sz, r_sz), device=self.device, dtype=self.dtype)
        log_girs = torch.zeros((b_sz, m_sz, r_sz), device=self.device, dtype=self.dtype)

        for step in range(l_sz):
            s_val = float(t) + step * ds
            int_v = int_v + ds * self._v_fn(x_cur)

            denom = s2_exp + self.eps * max(1.0 - s_val, 1e-8)
            mu_base = -self.eps * (x_cur - r_exp) / denom
            z_step = xi[:, :, :, step, :]

            if use_drift and self.drift_net is not None:
                s_tensor = torch.tensor(s_val, device=self.device, dtype=self.dtype)
                b_phi = self.drift_net(x_cur, s_tensor, r_exp)
                b_sq = torch.sum(b_phi * b_phi, dim=-1)
                b_dot_z = torch.sum(b_phi * z_step, dim=-1)
                log_girs = log_girs - (0.5 * ds / self.eps) * b_sq - sqrt_ds_over_eps * b_dot_z
                x_cur = x_cur + (mu_base + b_phi) * ds + sqrt_eps_ds * z_step
            else:
                x_cur = x_cur + mu_base * ds + sqrt_eps_ds * z_step

        log_w = -self.lam * int_v + log_girs  # (B, M, R)
        log_mean_w = torch.logsumexp(log_w, dim=-1) - float(np.log(r_sz))

        with torch.no_grad():
            lw_norm = log_w - torch.logsumexp(log_w, dim=-1, keepdim=True)
            w_norm = torch.exp(lw_norm)
            ess = 1.0 / torch.sum(w_norm * w_norm, dim=-1).clamp_min(1e-12)
            ess_ratio = torch.mean(ess) / float(r_sz)

        return log_mean_w, ess_ratio

    def _eval_log_phi(
        self,
        x: "torch.Tensor",
        t: float,
        n_particles: int,
        anchor_chunk_size: int = 32,
    ) -> Tuple["torch.Tensor", float]:
        """Evaluate log phi_hat^{IS}_{h, L, R}(x, t) chunked over anchors for memory efficiency."""
        assert self.mixture is not None
        log_c = self.mixture.log_c_m(x, t=t, eps=self.eps)  # (B, M)
        anchors = self.mixture.anchors
        scales = self.mixture.scales
        m_total = anchors.shape[0]
        use_drift = self.drift_net is not None

        log_w_chunks = []
        ess_vals = []
        for m0 in range(0, m_total, anchor_chunk_size):
            m1 = min(m0 + anchor_chunk_size, m_total)
            lw_c, ess_c = self._simulate_anchor_log_weights(
                x=x,
                t=t,
                n_particles=n_particles,
                anchors=anchors[m0:m1],
                scales=scales[m0:m1],
                use_drift=use_drift,
            )
            log_w_chunks.append(lw_c)
            ess_vals.append(float(ess_c.item()))

        log_mean_w = torch.cat(log_w_chunks, dim=1)  # (B, M)
        log_terms = self.mixture.alpha[None, :] + log_c + log_mean_w
        log_phi = torch.logsumexp(log_terms, dim=1)
        return log_phi, float(np.mean(ess_vals))

    def fit(
        self,
        x0: np.ndarray,
        x1: np.ndarray,
        stage1_steps: int = 120,
        stage1_lr: float = 3e-3,
        stage1_batch_size: int = 64,
        stage1_interp_prob: float = 0.0,
        stage2_steps: int = 300,
        stage2_lr: float = 1e-2,
        stage2_alpha_l2: float = 0.0,
        batch_size: int = 64,
        n_particles_train: int = 4,
        learn_anchors: bool = True,
        anchor_chunk_size: int = 32,
        grad_clip: Optional[float] = None,
    ) -> HOSDETrainHistory:
        """Fit Stage-1 steering drift (optional) and Stage-2 mixture potential on unlabeled (x0, x1).

        Args:
            stage1_interp_prob: Fraction of Stage-1 trajectories initialized from mid-trajectory
                unlabeled bridge interpolations t_0 in [0.05, 0.80].
            stage2_alpha_l2: Optional L2 weight decay on log-weights alpha in Stage 2.
            learn_anchors: If False, freeze target-initialized anchors r_m and update only
                (alpha_m, s_m).
            grad_clip: Optional global gradient norm clipping threshold.
        """
        torch.manual_seed(self.seed)
        x0_t = torch.as_tensor(x0, device=self.device, dtype=self.dtype)
        x1_t = torch.as_tensor(x1, device=self.device, dtype=self.dtype)
        self._init_models(x1_t, learn_anchors=learn_anchors)
        assert self.mixture is not None

        n0 = x0_t.shape[0]
        n1 = x1_t.shape[0]

        stage1_losses: list[float] = []
        if self.drift_net is not None and stage1_steps > 0:
            opt1 = torch.optim.Adam(self.drift_net.parameters(), lr=stage1_lr)
            anchors_fixed = self.mixture.anchors.detach()
            scales_fixed = self.mixture.scales.detach()
            m_total = anchors_fixed.shape[0]
            interp_p = float(np.clip(stage1_interp_prob, 0.0, 1.0))

            for _ in range(stage1_steps):
                nb1 = min(stage1_batch_size, n0)
                idx0 = torch.randint(0, n0, (nb1,), device=self.device)
                idxm = torch.randint(0, m_total, (nb1,), device=self.device)
                x_start = x0_t[idx0]
                r_sel = anchors_fixed[idxm]
                s2_sel = scales_fixed[idxm].pow(2)[:, None]

                if interp_p > 0.0:
                    use_interp = torch.rand((nb1, 1), device=self.device, dtype=self.dtype) < interp_p
                    t0 = torch.where(
                        use_interp,
                        0.05 + 0.75 * torch.rand((nb1, 1), device=self.device, dtype=self.dtype),
                        torch.zeros((nb1, 1), device=self.device, dtype=self.dtype),
                    )
                    bridge_std = torch.sqrt((self.eps * t0 * (1.0 - t0)).clamp_min(0.0))
                    x_cur = (1.0 - t0) * x_start + t0 * r_sel + bridge_std * torch.randn_like(x_start)
                else:
                    t0 = torch.zeros((nb1, 1), device=self.device, dtype=self.dtype)
                    x_cur = x_start

                ds = (1.0 - t0) / float(self.n_bridge_steps)
                ds_1d = ds.squeeze(-1)
                sqrt_eps_ds = torch.sqrt((self.eps * ds).clamp_min(1e-12))

                ctrl_energy = torch.zeros(nb1, device=self.device, dtype=self.dtype)
                pot_energy = torch.zeros(nb1, device=self.device, dtype=self.dtype)

                for step in range(self.n_bridge_steps):
                    s_col = t0 + step * ds
                    pot_energy = pot_energy + ds_1d * self._v_fn(x_cur)
                    denom = s2_sel + self.eps * (1.0 - s_col).clamp_min(1e-8)
                    mu_base = -self.eps * (x_cur - r_sel) / denom
                    b_phi = self.drift_net(x_cur, s_col, r_sel)
                    ctrl_energy = ctrl_energy + (0.5 * ds_1d / self.eps) * torch.sum(b_phi * b_phi, dim=-1)
                    z = torch.randn_like(x_cur)
                    x_cur = x_cur + (mu_base + b_phi) * ds + sqrt_eps_ds * z

                loss1 = torch.mean(ctrl_energy + self.lam * pot_energy)
                opt1.zero_grad()
                loss1.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(self.drift_net.parameters(), float(grad_clip))
                opt1.step()
                stage1_losses.append(float(loss1.item()))

            for p in self.drift_net.parameters():
                p.requires_grad_(False)
            self.drift_net.eval()

        opt2 = torch.optim.Adam(self.mixture.parameters(), lr=stage2_lr)
        stage2_losses: list[float] = []
        last_ess = 1.0

        for _ in range(stage2_steps):
            nb0 = min(batch_size, n0)
            nb1 = min(batch_size, n1)
            i0 = torch.randint(0, n0, (nb0,), device=self.device)
            i1 = torch.randint(0, n1, (nb1,), device=self.device)
            xb0 = x0_t[i0]
            xb1 = x1_t[i1]

            log_phi, last_ess = self._eval_log_phi(
                xb0,
                t=0.0,
                n_particles=n_particles_train,
                anchor_chunk_size=anchor_chunk_size,
            )
            log_v1 = self.mixture.log_v(xb1)
            loss2 = torch.mean(log_phi) - torch.mean(log_v1)
            if stage2_alpha_l2 > 0.0:
                loss2 = loss2 + 0.5 * float(stage2_alpha_l2) * torch.mean(self.mixture.alpha.pow(2))

            opt2.zero_grad()
            loss2.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(self.mixture.parameters(), float(grad_clip))
            opt2.step()
            stage2_losses.append(float(loss2.item()))

        return HOSDETrainHistory(
            stage1_losses=stage1_losses,
            stage2_losses=stage2_losses,
            final_ess_ratio=last_ess,
        )

    def rollout(
        self,
        x0: np.ndarray,
        n_steps: int = 25,
        n_particles: int = 6,
        denoise_last_step: bool = False,
        anchor_chunk_size: int = 32,
        seed: Optional[int] = None,
    ) -> HOSDERolloutResult:
        """Closed-loop Euler-Maruyama rollout (Algorithm 2, Inference)."""
        if self.mixture is None:
            raise RuntimeError("Call fit(x0, x1) before rollout(x0).")
        if seed is not None:
            torch.manual_seed(int(seed))

        x_cur = torch.as_tensor(x0, device=self.device, dtype=self.dtype).clone()
        dt = 1.0 / float(n_steps)
        sqrt_eps_dt = float(np.sqrt(self.eps * dt))

        traj = [x_cur.detach().cpu().numpy()]
        path_v_vals = []
        ess_vals = []

        for k in range(n_steps):
            t_k = k * dt
            x_req = x_cur.detach().requires_grad_(True)
            log_phi, ess_k = self._eval_log_phi(
                x_req,
                t=t_k,
                n_particles=n_particles,
                anchor_chunk_size=anchor_chunk_size,
            )
            grad_log_phi = torch.autograd.grad(log_phi.sum(), x_req)[0]
            ess_vals.append(ess_k)

            with torch.no_grad():
                path_v_vals.append(float(torch.mean(self._v_fn(x_cur)).item()))
                noise = torch.randn_like(x_cur)
                if denoise_last_step and (k == n_steps - 1):
                    noise = torch.zeros_like(x_cur)
                x_cur = x_cur + self.eps * grad_log_phi * dt + sqrt_eps_dt * noise
                traj.append(x_cur.detach().cpu().numpy())

        traj_arr = np.stack(traj, axis=0)
        return HOSDERolloutResult(
            trajectory=traj_arr,
            endpoints=traj_arr[-1],
            mean_path_potential=float(np.mean(path_v_vals)),
            mean_ess_ratio=float(np.mean(ess_vals)),
        )
