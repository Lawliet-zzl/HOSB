"""Synthetic benchmarks and optional cached-feature loaders for HO-SB experiments."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np

from .potential import LinearClassifierHead


def get_data_root(override: Optional[str] = None) -> Path:
    """Resolve optional dataset/cache directory via argument or HOSB_DATA_ROOT env var."""
    if override is not None:
        return Path(override)
    env_val = os.environ.get("HOSB_DATA_ROOT")
    if env_val:
        return Path(env_val)
    return Path.cwd() / "data"


def get_output_root(override: Optional[str] = None) -> Path:
    """Resolve experiment output directory via argument or HOSB_OUTPUT_ROOT env var."""
    if override is not None:
        return Path(override)
    env_val = os.environ.get("HOSB_OUTPUT_ROOT")
    if env_val:
        return Path(env_val)
    return Path.cwd() / "outputs"


def make_1d_two_block_support(
    n_per_block: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reflection-symmetric 1D 2-block, 4-submode support for spectral-gap verification.

    Support is U_- U U_+ = [-1.42, -0.38] U [0.38, 1.42] with smooth bimodal density
    inside each block so the within-class spectral gap stays O(1) as lambda grows.
    """
    x_pos = np.linspace(0.38, 1.42, n_per_block, dtype=np.float64)
    x_neg = -x_pos[::-1]
    x_grid = np.concatenate([x_neg, x_pos])

    d_pos = (
        0.5 * np.exp(-0.5 * ((x_pos - 0.65) / 0.14) ** 2)
        + 0.5 * np.exp(-0.5 * ((x_pos - 1.15) / 0.14) ** 2)
    )
    d_pos /= d_pos.sum()
    d_neg = d_pos[::-1]

    weights = 0.5 * np.concatenate([d_neg, d_pos])
    labels = np.concatenate([
        np.zeros(n_per_block, dtype=np.int64),
        np.ones(n_per_block, dtype=np.int64),
    ])
    return x_grid, weights, labels


def hypothesis_potential_1d(x: np.ndarray, alpha_cls: float = 4.0) -> np.ndarray:
    """Binary linear softmax normalized entropy barrier on R."""
    x_arr = np.asarray(x, dtype=np.float64)
    z = np.clip(2.0 * alpha_cls * x_arr, -40.0, 40.0)
    p = 1.0 / (1.0 + np.exp(-z))
    p = np.clip(p, 1e-15, 1.0 - 1e-15)
    ent = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
    return ent / np.log(2.0)


@dataclass
class TwinLane2DData:
    """2D curved Twin-Lane semicircular dataset and smooth classifier barrier."""

    x0_train: np.ndarray
    y0_train: np.ndarray
    x1_train: np.ndarray
    y1_train: np.ndarray
    x0_test: np.ndarray
    y0_test: np.ndarray
    x1_test: np.ndarray
    y1_test: np.ndarray
    collocation: np.ndarray
    outer_radius: float
    inner_radius: float
    ridge_radius: float

    def prob_fn(self, x: np.ndarray, sharpness: float = 5.0) -> np.ndarray:
        """Smooth radial classifier probabilities [P(outer), P(inner)] peaking uncertainty on r = ridge_radius."""
        x_arr = np.asarray(x, dtype=np.float64)
        r = np.sqrt(np.sum(x_arr * x_arr, axis=-1) + 1e-12)
        logit = np.clip(sharpness * (r - self.ridge_radius), -30.0, 30.0)
        p0 = 1.0 / (1.0 + np.exp(-logit))
        return np.stack([p0, 1.0 - p0], axis=-1)

    def predict(self, x: np.ndarray) -> np.ndarray:
        probs = self.prob_fn(x)
        return np.argmax(probs, axis=-1)

    def potential_fn(self, x: np.ndarray, sharpness: float = 5.0, w_grad: float = 0.0) -> np.ndarray:
        """Bounded label-free barrier V_h(x) peaking on the semicircular decision ridge r = ridge_radius."""
        probs = np.clip(self.prob_fn(x, sharpness=sharpness), 1e-12, 1.0)
        ent = -np.sum(probs * np.log(probs), axis=-1) / np.log(2.0)
        if w_grad <= 0.0:
            return ent
        # Exact ||nabla_x p||_F^2 = 2 * (sharpness * p0 * (1 - p0))^2
        p0 = probs[..., 0]
        grad_sq = 2.0 * (sharpness * p0 * (1.0 - p0)) ** 2
        c_g = max(0.25 * (sharpness ** 2), 1e-12)
        return ent + w_grad * np.tanh(grad_sq / c_g)

    def make_torch_potential(self, sharpness: float = 5.0, w_grad: float = 0.0) -> Callable:
        """Differentiable PyTorch version of the curved Twin-Lane barrier."""
        import torch

        ridge = float(self.ridge_radius)
        c_g = max(0.25 * (sharpness ** 2), 1e-12)

        def v_torch(x: "torch.Tensor") -> "torch.Tensor":
            r = torch.sqrt(torch.sum(x * x, dim=-1) + 1e-8)
            logit = torch.clamp(sharpness * (r - ridge), -30.0, 30.0)
            p0 = torch.sigmoid(logit).clamp(1e-7, 1.0 - 1e-7)
            p1 = 1.0 - p0
            ent = -(p0 * torch.log(p0) + p1 * torch.log(p1)) / float(np.log(2.0))
            if w_grad <= 0.0:
                return ent
            grad_sq = 2.0 * (sharpness * p0 * p1) ** 2
            return ent + w_grad * torch.tanh(grad_sq / c_g)

        return v_torch


def make_2d_curved_twin_lane(
    n_train: int = 200,
    n_test: int = 200,
    outer_radius: float = 2.25,
    inner_radius: float = 0.95,
    radial_noise: float = 0.12,
    concentrated_ratio: float = 0.88,
    seed: int = 0,
) -> TwinLane2DData:
    """Generate the 2D Curved Twin-Lane semicircular shift benchmark.

    Class 0 lies on the outer semicircle (R=2.25) and class 1 on the inner semicircle (R=0.95).
    Source mass concentrates on the left wing and target mass on the right wing, so an untilted
    geometric bridge shortcuts across the decision ridge r = (R_0 + R_1)/2.
    """
    rng = np.random.default_rng(seed)

    def sample_domain(n_samples: int, side: str) -> Tuple[np.ndarray, np.ndarray]:
        n0 = n_samples // 2
        n1 = n_samples - n0
        y = np.concatenate([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)])
        is_main = rng.random(n_samples) < concentrated_ratio
        angles = np.empty(n_samples, dtype=np.float64)
        if side == "source":
            angles[is_main] = rng.uniform(np.deg2rad(130.0), np.deg2rad(172.0), size=int(is_main.sum()))
            angles[~is_main] = rng.uniform(np.deg2rad(8.0), np.deg2rad(130.0), size=int((~is_main).sum()))
        else:
            angles[is_main] = rng.uniform(np.deg2rad(8.0), np.deg2rad(50.0), size=int(is_main.sum()))
            angles[~is_main] = rng.uniform(np.deg2rad(50.0), np.deg2rad(172.0), size=int((~is_main).sum()))

        radii = np.where(y == 0, outer_radius, inner_radius) + rng.normal(0.0, radial_noise, size=n_samples)
        radii = np.clip(radii, 0.35, 3.10)
        pts = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=1)
        perm = rng.permutation(n_samples)
        return pts[perm], y[perm]

    x0_tr, y0_tr = sample_domain(n_train, "source")
    x1_tr, y1_tr = sample_domain(n_train, "target")
    x0_te, y0_te = sample_domain(n_test, "source")
    x1_te, y1_te = sample_domain(n_test, "target")

    gx, gy = np.meshgrid(np.linspace(-2.9, 2.9, 45), np.linspace(-0.35, 2.95, 29))
    collocation = np.stack([gx.ravel(), gy.ravel()], axis=1)

    return TwinLane2DData(
        x0_train=x0_tr,
        y0_train=y0_tr,
        x1_train=x1_tr,
        y1_train=y1_tr,
        x0_test=x0_te,
        y0_test=y0_te,
        x1_test=x1_te,
        y1_test=y1_te,
        collocation=collocation,
        outer_radius=outer_radius,
        inner_radius=inner_radius,
        ridge_radius=0.5 * (outer_radius + inner_radius),
    )


def make_gmm_shift(
    n_train: int = 120,
    n_test: int = 80,
    dim: int = 8,
    n_classes: int = 4,
    shift_scale: float = 1.6,
    noise_std: float = 0.45,
    class_prior_target: Optional[np.ndarray] = None,
    seed: int = 0,
) -> dict[str, object]:
    """Generate a d-dimensional multi-class Gaussian mixture shift with linear head."""
    rng = np.random.default_rng(seed)

    # Place class prototypes in the first r = min(n_classes, dim) coordinates
    r = min(n_classes, dim)
    proto = np.zeros((n_classes, dim), dtype=np.float64)
    for c in range(n_classes):
        angle = 2.0 * np.pi * c / n_classes
        proto[c, 0] = 1.8 * np.cos(angle)
        if dim > 1:
            proto[c, 1] = 1.8 * np.sin(angle)
        if c < dim:
            proto[c, c] += 0.9

    # Orthogonal nuisance shift direction (leaves class logits nearly unchanged while moving Euclidean geometry)
    shift_vec = np.zeros(dim, dtype=np.float64)
    if dim > r:
        shift_vec[r:] = rng.normal(size=dim - r)
        shift_vec /= max(np.linalg.norm(shift_vec), 1e-12)
        shift_vec *= shift_scale
    else:
        shift_vec[0] = shift_scale

    if class_prior_target is None:
        p_tgt = np.full(n_classes, 1.0 / n_classes)
    else:
        p_tgt = np.asarray(class_prior_target, dtype=np.float64)
        p_tgt = p_tgt / np.sum(p_tgt)
    p_src = np.full(n_classes, 1.0 / n_classes)

    def draw(n: int, probs: np.ndarray, add_shift: bool) -> Tuple[np.ndarray, np.ndarray]:
        y = rng.choice(n_classes, size=n, p=probs)
        x = proto[y] + rng.normal(0.0, noise_std, size=(n, dim))
        if add_shift:
            x = x + shift_vec[None, :]
        return x, y

    x0_tr, y0_tr = draw(n_train, p_src, add_shift=False)
    x1_tr, y1_tr = draw(n_train, p_tgt, add_shift=True)
    x0_te, y0_te = draw(n_test, p_src, add_shift=False)
    x1_te, y1_te = draw(n_test, p_tgt, add_shift=True)

    # Optimal linear classifier head on source prototypes
    w = proto / (noise_std ** 2)
    b = -0.5 * np.sum(proto * proto, axis=1) / (noise_std ** 2)
    head = LinearClassifierHead(weight=w, bias=b, temperature=1.0)

    return {
        "x0_train": x0_tr,
        "y0_train": y0_tr,
        "x1_train": x1_tr,
        "y1_train": y1_tr,
        "x0_test": x0_te,
        "y0_test": y0_te,
        "x1_test": x1_te,
        "y1_test": y1_te,
        "head": head,
        "prototypes": proto,
    }


def make_corridor_latent_benchmark(
    n_train: int = 160,
    n_test: int = 80,
    dim: int = 24,
    n_classes: int = 10,
    asymmetric_target: bool = False,
    seed: int = 0,
) -> dict[str, object]:
    """Generate a d-dimensional latent translation benchmark (e.g., 24D or 128D) with rank-K linear head.

    Mimics a semantic conditioning or VAE latent space where class identity lives in a
    rank-r_W linear subspace (r_W <= n_classes) while domain/style shift moves samples
    along orthogonal nuisance coordinates.
    """
    rng = np.random.default_rng(seed)
    r_sub = min(n_classes, dim - 2)
    # Random orthonormal class subspace basis
    q_full, _ = np.linalg.qr(rng.normal(size=(dim, r_sub + 2)))
    q_cls = q_full[:, :r_sub]  # (d, r_sub)
    q_style = q_full[:, r_sub:]  # (d, 2)

    # Well-separated class prototypes inside span(q_cls)
    cls_coords = rng.normal(0.0, 1.0, size=(n_classes, r_sub))
    cls_coords /= np.maximum(np.linalg.norm(cls_coords, axis=1, keepdims=True), 1e-8)
    cls_coords *= 2.0
    protos = cls_coords @ q_cls.T  # (K, d)

    # Bidirectional domain style shift along orthogonal style direction
    style_dir = q_style[:, 0]
    p_src = np.full(n_classes, 1.0 / n_classes)
    if asymmetric_target:
        # 80/20 split between even and odd classes (true label shift TV = 0.30)
        p_tgt = np.array([0.8 / (n_classes // 2) if c % 2 == 0 else 0.2 / (n_classes - n_classes // 2) for c in range(n_classes)])
    else:
        p_tgt = p_src.copy()

    def sample_split(n: int, probs: np.ndarray, sign_factor: float) -> Tuple[np.ndarray, np.ndarray]:
        y = rng.choice(n_classes, size=n, p=probs)
        style_sign = np.where(y % 2 == 0, -sign_factor, sign_factor)
        x = protos[y] + (1.8 * style_sign)[:, None] * style_dir[None, :] + rng.normal(0.0, 0.35, size=(n, dim))
        return x, y

    x0_tr, y0_tr = sample_split(n_train, p_src, sign_factor=1.0)
    x1_tr, y1_tr = sample_split(n_train, p_tgt, sign_factor=-1.0)
    x0_te, y0_te = sample_split(n_test, p_src, sign_factor=1.0)
    x1_te, y1_te = sample_split(n_test, p_tgt, sign_factor=-1.0)

    # Linear classifier head with exact rank r_sub <= K
    w = 2.0 * protos
    b = -np.sum(protos * protos, axis=1)
    head = LinearClassifierHead(weight=w, bias=b, temperature=1.0)

    return {
        "x0_train": x0_tr,
        "y0_train": y0_tr,
        "x1_train": x1_tr,
        "y1_train": y1_tr,
        "x0_test": x0_te,
        "y0_test": y0_te,
        "x1_test": x1_te,
        "y1_test": y1_te,
        "head": head,
        "rank": head.rank,
        "style_dir": style_dir,
    }


def load_feature_cache(path: str | Path) -> dict[str, object]:
    """Load user-prepared `.npz` feature cache containing X0, X1, W, b (and optional test/label arrays).

    Expected keys in `.npz`:
      - Required: `x0_train`, `x1_train`, `head_weight`, `head_bias`
      - Optional: `y0_train`, `y1_train`, `x0_test`, `y0_test`, `x1_test`, `y1_test`, `temperature`
    """
    fp = Path(path)
    if not fp.exists():
        raise FileNotFoundError(f"Feature cache not found: {fp}")
    raw = np.load(fp)
    temp = float(raw["temperature"]) if "temperature" in raw else 1.0
    head = LinearClassifierHead(weight=raw["head_weight"], bias=raw["head_bias"], temperature=temp)
    out: dict[str, object] = {
        "x0_train": np.asarray(raw["x0_train"], dtype=np.float64),
        "x1_train": np.asarray(raw["x1_train"], dtype=np.float64),
        "head": head,
    }
    for key in ("y0_train", "y1_train", "x0_test", "y0_test", "x1_test", "y1_test"):
        if key in raw:
            out[key] = np.asarray(raw[key])
    return out
