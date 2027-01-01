"""Standalone pure-NumPy/SciPy quickstart for HO-Sinkhorn and Kneedle calibration.

Constructs a synthetic shifted multi-dimensional two-valley problem separated by
a decision boundary, compares untilted Sinkhorn (lambda=0) against HO-Sinkhorn
with label-free Kneedle calibration, and maps unseen test points out-of-sample.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly from repo root without editable install
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np

from hosb import (
    HOSinkhorn,
    HypothesisPotential,
    LinearClassifierHead,
    calibrate_lambda_sinkhorn,
    coupling_metrics,
    standardize_source_features,
)


def make_shifted_twin_valley(
    n_per_class: int = 40,
    dim: int = 16,
    seed: int = 0,
):
    """Create a shifted two-class problem where nearest Euclidean neighbors cross the boundary.

    Class 0 lives at y > 0, class 1 lives at y < 0.
    The target domain shifts along x0 while keeping classes on their respective sides
    of the decision boundary x1 = 0, so a naive Euclidean bridge crosses the boundary.
    """
    rng = np.random.default_rng(seed)

    def sample_domain(x_shift: float):
        x0_c0 = rng.normal(0.0, 0.35, size=(n_per_class, dim))
        x0_c0[:, 0] += -1.5 + x_shift
        x0_c0[:, 1] += 1.0

        x0_c1 = rng.normal(0.0, 0.35, size=(n_per_class, dim))
        x0_c1[:, 0] += -1.5 + x_shift
        x0_c1[:, 1] += -1.0

        x = np.vstack([x0_c0, x0_c1])
        y = np.concatenate([np.zeros(n_per_class, dtype=int), np.ones(n_per_class, dtype=int)])
        return x, y

    x0_tr, y0_tr = sample_domain(x_shift=0.0)
    x1_tr, y1_tr = sample_domain(x_shift=3.0)
    x1_te, y1_te = sample_domain(x_shift=3.0)

    # Frozen linear classifier separating coordinate 1 (x[:, 1] > 0 -> class 0, < 0 -> class 1)
    w = np.zeros((2, dim), dtype=np.float64)
    w[0, 1] = 2.5
    w[1, 1] = -2.5
    b = np.zeros(2, dtype=np.float64)
    head = LinearClassifierHead(weight=w, bias=b, temperature=1.0)
    return x0_tr, y0_tr, x1_tr, y1_tr, x1_te, y1_te, head


def main() -> None:
    x0_tr, y0_tr, x1_tr, y1_tr, x1_te, y1_te, head = make_shifted_twin_valley(
        n_per_class=40, dim=16, seed=0
    )

    # Source-only isotropic RMS standardization preserving logits identically
    x0_s, x1_s, head_s, mean_0, rms_0 = standardize_source_features(x0_tr, x1_tr, head)
    x1_te_s = (x1_te - mean_0) / rms_0
    assert head_s is not None

    potential = HypothesisPotential(head=head_s, w_grad=0.5)

    # 1. Label-free Kneedle calibration of lambda
    grid = [0.0, 2.0, 5.0, 10.0, 20.0, 40.0]
    calib = calibrate_lambda_sinkhorn(
        x0_s,
        x1_s,
        potential=potential,
        eps=0.5,
        lambda_grid=grid,
        n_bridges=16,
        n_steps=16,
        seed=0,
    )
    print("Label-free Kneedle sweep:")
    for lam, vp, sc in zip(calib.lambdas, calib.path_potentials, calib.scores):
        mark = " <-- selected" if lam == calib.selected_lambda else ""
        print(f"  lambda={lam:5.1f} | E[V_h]={vp:.4f} | knee_score={sc:+.4f}{mark}")

    # 2. Compare untilted Sinkhorn (lambda=0) vs HO-Sinkhorn (lambda=selected)
    y0_pred = head_s.predict(x0_s)
    h_x0 = head_s.probs(x0_s)

    for label, lam in [("Std Sinkhorn (lambda=0)", 0.0), (f"HO-Sinkhorn (lambda={calib.selected_lambda:.1f})", calib.selected_lambda)]:
        solver = HOSinkhorn(potential=potential, eps=0.5, lam=lam, n_bridges=16, n_steps=16, seed=0)
        res = solver.fit(x0_s, x1_s)
        m = coupling_metrics(res.coupling, y0_pred=y0_pred, y1_true=y1_tr, h_x0=h_x0, y0_true=y0_tr)

        # Out-of-sample mapping on unseen target points
        oos = solver.transform(x1_te_s, seed=1)
        oos_pred = head_s.predict(oos.barycenters)
        oos_acc = float(np.mean(oos_pred == y1_te))

        print(f"\n{label}:")
        print(
            f"  CplAcc={100*m['cpl_acc']:.1f}% | BaryAcc={100*m['bary_acc']:.1f}% | "
            f"Flip={100*m['flip_rate']:.1f}% | MargTV={m['marg_tv']:.2e} | "
            f"Path V_h={res.expected_path_potential:.4f} | OOS BaryAcc={100*oos_acc:.1f}%"
        )


if __name__ == "__main__":
    main()
