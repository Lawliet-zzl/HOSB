"""Standalone PyTorch quickstart for continuous-time HO-SDE.

Demonstrates continuous trajectory generation across a 2D two-lane barrier,
comparing standard untilted LightSB (lambda=0), HO-SDE (base, no Stage 1),
and full two-stage HO-SDE with bounded Girsanov steering drift.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly from repo root without editable install
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np

from hosb import HOSDE, HypothesisPotential, LinearClassifierHead


def make_2d_twin_lane(n_per_class: int = 80, seed: int = 0):
    """Generate a 2D two-lane distribution separated by the horizontal ridge y = 0."""
    rng = np.random.default_rng(seed)

    def sample_end(x_mean: float):
        top = np.column_stack([
            rng.normal(x_mean, 0.25, size=n_per_class),
            rng.normal(1.1, 0.22, size=n_per_class),
        ])
        bot = np.column_stack([
            rng.normal(x_mean, 0.25, size=n_per_class),
            rng.normal(-1.1, 0.22, size=n_per_class),
        ])
        x = np.vstack([top, bot])
        y = np.concatenate([np.zeros(n_per_class, dtype=int), np.ones(n_per_class, dtype=int)])
        return x, y

    x0, y0 = sample_end(-1.5)
    x1, y1 = sample_end(1.5)
    x0_test, y0_test = sample_end(-1.5)

    # Linear classifier with ridge along y = 0
    w = np.array([[0.0, 3.0], [0.0, -3.0]], dtype=np.float64)
    b = np.zeros(2, dtype=np.float64)
    head = LinearClassifierHead(weight=w, bias=b, temperature=1.0)
    return x0, y0, x1, y1, x0_test, y0_test, head


def main() -> None:
    x0, _, x1, _, x0_test, y0_test, head = make_2d_twin_lane(n_per_class=80, seed=0)
    potential = HypothesisPotential(head=head, w_grad=0.5)

    configs = [
        ("Std LightSB (lambda=0)", 0.0, False),
        ("HO-SDE (base, lambda=20)", 20.0, False),
        ("HO-SDE (2-stage IS, lambda=20)", 20.0, True),
    ]

    for name, lam, use_s1 in configs:
        model = HOSDE(
            dim=2,
            potential=potential,
            eps=0.5,
            lam=lam,
            n_anchors=32,
            s_min=0.08,
            s_max=0.6,
            init_scale=0.25,
            n_bridge_steps=10,
            use_stage1=use_s1,
            drift_max_norm=5.0,
            drift_hidden_dim=64,
            use_lowrank_drift=True,
            seed=0,
        )
        hist = model.fit(
            x0,
            x1,
            stage1_steps=80 if use_s1 else 0,
            stage2_steps=150,
            batch_size=64,
            n_particles_train=4,
        )
        roll = model.rollout(x0_test[:60], n_steps=20, n_particles=6, seed=1)
        end_pred = head.predict(roll.endpoints)
        sem_acc = float(np.mean(end_pred == y0_test[:60]))
        mid_v = float(np.mean(potential(roll.trajectory[roll.trajectory.shape[0] // 2])))

        print(
            f"{name:32s} | SemAcc={100*sem_acc:5.1f}% | "
            f"Mid V_h={mid_v:.4f} | Path V_h={roll.mean_path_potential:.4f} | "
            f"ESS/R={roll.mean_ess_ratio:.3f} (train={hist.final_ess_ratio:.3f})"
        )


if __name__ == "__main__":
    main()
