"""High-dimensional smooth hypersurface curvature barrier verification.

Compares concentric hyperspheres (curvature kappa_Sigma = 1 / R_b) against a flat
hyperplane control (kappa_Sigma = 0) across dimensions d in {2, 4, 8, 16, 32, 64}.
Uses exact double-precision Strang-split propagation on the radial Bessel operator
to measure WKB decay slope, activation lambda, critical lambda, and linear scaling
of sqrt(lambda) with (d - 1).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from hosb.benchmarks import get_output_root


def _radial_barrier(r: np.ndarray, r_b: float = 1.0, delta_b: float = 0.20, v0: float = 1.0) -> np.ndarray:
    """Smooth bump barrier V(r) = v0 * cos^2(pi (r - r_b) / (2 delta_b)) supported on |r - r_b| <= delta_b."""
    u = np.abs(r - r_b)
    val = np.zeros_like(r, dtype=np.float64)
    mask = u < delta_b
    val[mask] = v0 * (np.cos(0.5 * np.pi * u[mask] / delta_b) ** 2)
    return val


def exact_radial_transmittance(
    dim: int,
    lam: float,
    eps: float = 0.25,
    r_b: float = 1.0,
    delta_b: float = 0.20,
    v0: float = 1.0,
    flat: bool = False,
    n_steps: int = 40,
    n_grid: int = 321,
) -> float:
    """Compute crossing transmittance P_lam(cross) / P_0(cross) across the radial barrier at r = r_b.

    For spherical shells (flat=False), the 1D radial process r(t) = ||X_t||_2 transforms via
    u(r) = r^{(d-1)/2} p(r) into a 1D Schrodinger operator with centrifugal potential:
        V_cent(r) = eps * (d - 1) * (d - 3) / (8 * r^2).
    """
    r_min, r_max = 0.20, 2.20
    r_grid = np.linspace(r_min, r_max, n_grid, dtype=np.float64)
    dr = float(r_grid[1] - r_grid[0])
    dt = 1.0 / float(n_steps)

    # Start inside (r_0 = r_b - 2*delta_b) and end outside (r_1 = r_b + 2*delta_b)
    idx_0 = int(np.argmin(np.abs(r_grid - (r_b - 2.0 * delta_b))))
    idx_1 = int(np.argmin(np.abs(r_grid - (r_b + 2.0 * delta_b))))

    v_bar = _radial_barrier(r_grid, r_b=r_b, delta_b=delta_b, v0=v0)
    if flat:
        v_cent = np.zeros_like(r_grid)
    else:
        v_cent = eps * float((dim - 1) * (dim - 3)) / (8.0 * r_grid * r_grid)

    diff = r_grid[:, None] - r_grid[None, :]
    log_diff_kern = (
        -0.5 * np.log(2.0 * np.pi * eps * dt)
        + np.log(dr)
        - (diff * diff) / (2.0 * eps * dt)
    )

    def propagate_log_amp(lam_val: float) -> float:
        v_tot = lam_val * v_bar + v_cent
        half_pen = -0.5 * dt * v_tot
        log_step = log_diff_kern + half_pen[:, None] + half_pen[None, :]
        # Vector propagation from delta at idx_0
        log_vec = log_step[idx_0].copy()
        for _ in range(n_steps - 1):
            log_vec = logsumexp(log_vec[:, None] + log_step, axis=0)
        return float(log_vec[idx_1])

    log_a_lam = propagate_log_amp(lam)
    log_a_0 = propagate_log_amp(0.0)
    return float(np.exp(min(log_a_lam - log_a_0, 0.0)))


def run(quick: bool = False, output_dir: str | None = None) -> dict:
    dims = [2, 4, 8, 16, 32] if quick else [2, 4, 8, 16, 32, 64]
    eps = 0.25
    r_b = 1.0
    delta_b = 0.20
    v0 = 1.0
    n_steps = 28 if quick else 40
    n_grid = 221 if quick else 321

    # Grid uniform in sqrt(lambda) so WKB slopes -d log P / d sqrt(lambda) are cleanly resolved
    s_grid = np.linspace(0.0, 26.0, 27 if quick else 53)
    lam_grid = s_grid ** 2
    # Theoretical WKB action integral across cos^2 barrier of width 2*delta_b:
    # int_{-delta_b}^{delta_b} sqrt(2 * V(u) / eps) du = (4 * delta_b / pi) * sqrt(2 v0 / eps)
    wkb_slope = (4.0 * delta_b / np.pi) * np.sqrt(2.0 * v0 / eps)

    rows = []
    for flat in (False, True):
        label = "flat" if flat else "shell"
        dims_iter = [2, 16, 32] if (flat and quick) else ([2, 16, 64] if flat else dims)
        for d in dims_iter:
            trans = np.array(
                [
                    exact_radial_transmittance(
                        dim=d, lam=float(l), eps=eps, r_b=r_b, delta_b=delta_b, v0=v0,
                        flat=flat, n_steps=n_steps, n_grid=n_grid,
                    )
                    for l in lam_grid
                ],
                dtype=np.float64,
            )
            log_t = np.log(np.maximum(trans, 1e-300))
            local_slope = -np.diff(log_t) / np.diff(s_grid)
            act_idx = np.where(local_slope >= 0.75 * wkb_slope)[0]
            act_lam = float(lam_grid[act_idx[0] + 1]) if act_idx.size > 0 else float("nan")
            crit_1e3 = np.where(trans <= 1e-3)[0]
            crit_lam = float(lam_grid[crit_1e3[0]]) if crit_1e3.size > 0 else float("nan")
            asym_slope = float(np.mean(local_slope[-4:]))

            rows.append({
                "geometry": label,
                "dim": int(d),
                "activation_lambda": act_lam,
                "critical_lambda_1e3": crit_lam,
                "asymptotic_wkb_slope": asym_slope,
                "transmittance_at_max_lam": float(trans[-1]),
            })

    # Fit sqrt(activation_lambda) = a + b*(d - 1) on curved shells
    shell_rows = [r for r in rows if r["geometry"] == "shell" and np.isfinite(r["activation_lambda"])]
    r2_act = float("nan")
    if len(shell_rows) >= 3:
        x_d = np.array([r["dim"] - 1 for r in shell_rows], dtype=np.float64)
        y_s = np.sqrt(np.array([r["activation_lambda"] for r in shell_rows], dtype=np.float64))
        coef = np.polyfit(x_d, y_s, 1)
        y_hat = np.polyval(coef, x_d)
        ss_res = float(np.sum((y_s - y_hat) ** 2))
        ss_tot = float(np.sum((y_s - np.mean(y_s)) ** 2))
        r2_act = 1.0 - ss_res / max(ss_tot, 1e-12)

    result = {
        "experiment": "highdim_barrier",
        "wkb_theoretical_slope": float(wkb_slope),
        "shell_sqrt_activation_r2": float(r2_act),
        "rows": rows,
    }

    print(f"High-Dimensional Curvature Barrier Verification (WKB slope = {wkb_slope:.3f})")
    print(f"{'Geom':6s} | {'d':>3s} | {'Act. lam':>9s} | {'Crit(1e-3)':>10s} | {'Emp. Slope':>10s}")
    print("-" * 52)
    for r in rows:
        print(
            f"{r['geometry']:6s} | {r['dim']:3d} | {r['activation_lambda']:9.2f} | "
            f"{r['critical_lambda_1e3']:10.2f} | {r['asymptotic_wkb_slope']:10.3f}"
        )
    print(f"Linear fit R^2 for sqrt(Activation lambda) vs (d - 1) on shells: {r2_act:.4f}")

    out_root = get_output_root(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_file = out_root / "exp_highdim_barrier.json"
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved results to {out_file}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="High-dimensional curvature barrier verification.")
    parser.add_argument("--quick", action="store_true", help="Run a fast reduced grid.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for JSON output.")
    args = parser.parse_args()
    run(quick=args.quick, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
