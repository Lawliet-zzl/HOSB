"""1D exact Strang-split spectral-gap scaling & unconditional Donsker-Varadhan audit.

Evaluates the reflection-symmetric 1D 2-block, 4-submode tilted kernel across barrier
strengths lambda, measuring:
  1. Global spectral gap gamma_* vs within-class gap gamma_in
  2. Empirical potential L^2 error scaling (~ gamma_*^{-2} / N) and excess KL (~ gamma_*^{-1} / N)
  3. Bridge MC kernel perturbation KL(pi_hat || pi_tilde) vs unconditional DV upper bound J_log
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.special import logsumexp

from hosb.benchmarks import get_output_root, hypothesis_potential_1d, make_1d_two_block_support
from hosb.exact_grid import (
    coupling_spectral_gaps,
    donsker_varadhan_log_perturbation_bound,
    exact_log_tilted_kernel_1d,
    weighted_log_sinkhorn,
)
from hosb.sinkhorn import sample_brownian_bridges


def _kl_div(p: np.ndarray, q: np.ndarray) -> float:
    mask = p > 1e-300
    return float(np.sum(p[mask] * (np.log(p[mask]) - np.log(np.maximum(q[mask], 1e-300)))))


def _bridge_mc_log_kernel_1d(
    x_grid: np.ndarray,
    eps: float,
    lam: float,
    n_bridges: int,
    n_steps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    diff = x_grid[:, None] - x_grid[None, :]
    log_geom = -0.5 * np.log(2.0 * np.pi * eps) - (diff * diff) / (2.0 * eps)
    times, br = sample_brownian_bridges(n_bridges=n_bridges, n_steps=n_steps, dim=1, rng=rng, antithetic=True)
    br_1d = np.sqrt(eps) * br[:, :, 0]  # (M, L)
    # Path points (N, N, M, L)
    paths = (
        (1.0 - times)[None, None, None, :] * x_grid[:, None, None, None]
        + times[None, None, None, :] * x_grid[None, :, None, None]
        + br_1d[None, None, :, :]
    )
    v_int = np.mean(hypothesis_potential_1d(paths), axis=-1)
    log_w = logsumexp(-lam * v_int, axis=-1) - np.log(float(n_bridges))
    return log_geom + log_w


def run(quick: bool = False, seed: int = 0, output_dir: str | None = None) -> dict:
    eps = 0.50
    x_grid, w_pop, cls_labels = make_1d_two_block_support(n_per_block=16 if quick else 24)
    lambdas = [0.0, 4.0, 8.0, 12.0, 16.0] if quick else [0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0]
    n_samples = 40_000 if quick else 200_000
    n_stat_seeds = 8 if quick else 25
    n_mc_seeds = 4 if quick else 10
    rng = np.random.default_rng(seed)

    rows = []
    dv_violations = 0
    dv_total = 0

    for lam in lambdas:
        log_k = exact_log_tilted_kernel_1d(
            x_grid,
            potential_fn=hypothesis_potential_1d,
            eps=eps,
            lam=lam,
            n_steps=20 if quick else 24,
            n_space=241 if quick else 321,
        )
        _, g_star, pi_star = weighted_log_sinkhorn(log_k, w_pop, w_pop)
        gaps = coupling_spectral_gaps(pi_star, cls_labels=cls_labels)

        # Finite-sample empirical marginal perturbation across seeds
        l2_errs = []
        in_cls_errs = []
        excess_kls = []
        for _ in range(n_stat_seeds):
            c0 = rng.multinomial(n_samples, w_pop) / float(n_samples)
            c1 = rng.multinomial(n_samples, w_pop) / float(n_samples)
            _, g_hat, _ = weighted_log_sinkhorn(log_k, c0, c1, max_iter=500, tol=1e-11)
            diff_g = g_hat - g_star
            diff_g -= float(np.dot(w_pop, diff_g))
            l2_errs.append(float(np.dot(w_pop, diff_g * diff_g)))

            # Within-class centered potential error
            in_err = 0.0
            for c in (0, 1):
                m_c = cls_labels == c
                wc = w_pop[m_c] / np.sum(w_pop[m_c])
                dc = diff_g[m_c] - float(np.dot(wc, diff_g[m_c]))
                in_err += 0.5 * float(np.dot(wc, dc * dc))
            in_cls_errs.append(in_err)

            # Excess semi-dual KL = KL(pi_star || pi_{g_hat})
            log_z = logsumexp(log_k + g_hat[None, :] + np.log(w_pop)[None, :], axis=1)
            log_z_star = logsumexp(log_k + g_star[None, :] + np.log(w_pop)[None, :], axis=1)
            semi_hat = float(np.dot(w_pop, log_z) - np.dot(w_pop, g_hat))
            semi_star = float(np.dot(w_pop, log_z_star) - np.dot(w_pop, g_star))
            excess_kls.append(max(semi_hat - semi_star, 0.0))

        # Bridge MC perturbation check against unconditional DV bound J_log
        mc_kls = []
        dv_bounds = []
        if lam > 0.0:
            for _ in range(n_mc_seeds):
                log_k_mc = _bridge_mc_log_kernel_1d(x_grid, eps=eps, lam=lam, n_bridges=16, n_steps=16, rng=rng)
                _, _, pi_mc = weighted_log_sinkhorn(log_k_mc, w_pop, w_pop, max_iter=500, tol=1e-11)
                kl_val = _kl_div(pi_star, pi_mc)
                j_log = donsker_varadhan_log_perturbation_bound(log_k, log_k_mc, pi_star)
                mc_kls.append(kl_val)
                dv_bounds.append(j_log)
                dv_total += 1
                if kl_val > j_log + 1e-10:
                    dv_violations += 1

        rows.append({
            "lambda": float(lam),
            "gamma_star": gaps["gamma_star"],
            "gamma_in": gaps.get("gamma_in", float("nan")),
            "global_l2_err": float(np.mean(l2_errs)),
            "within_class_l2_err": float(np.mean(in_cls_errs)),
            "excess_kl": float(np.mean(excess_kls)),
            "mc_coupling_kl": float(np.mean(mc_kls)) if mc_kls else 0.0,
            "dv_bound_j_log": float(np.mean(dv_bounds)) if dv_bounds else 0.0,
        })

    # Log-log slope of global L^2 error and excess KL vs gamma_star
    valid = [r for r in rows if r["gamma_star"] > 1e-5 and r["global_l2_err"] > 0 and r["excess_kl"] > 0]
    slope_l2 = float("nan")
    slope_kl = float("nan")
    if len(valid) >= 3:
        lg = np.log([r["gamma_star"] for r in valid])
        slope_l2 = float(np.polyfit(lg, np.log([r["global_l2_err"] for r in valid]), 1)[0])
        slope_kl = float(np.polyfit(lg, np.log([r["excess_kl"] for r in valid]), 1)[0])

    result = {
        "experiment": "spectral_gap_1d",
        "slope_l2_vs_gamma_star": slope_l2,
        "slope_kl_vs_gamma_star": slope_kl,
        "dv_violations": dv_violations,
        "dv_total_checks": dv_total,
        "rows": rows,
    }

    print("1D Exact Strang-Split Spectral-Gap & DV Perturbation Audit")
    print(f"{'lam':>5s} | {'gamma_*':>9s} | {'gamma_in':>8s} | {'Global L2':>10s} | {'In-Cls L2':>10s} | {'Excess KL':>10s} | {'MC KL / J_log':>17s}")
    print("-" * 85)
    for r in rows:
        mc_str = f"{r['mc_coupling_kl']:.2e}/{r['dv_bound_j_log']:.2e}" if r["lambda"] > 0 else "--"
        print(
            f"{r['lambda']:5.1f} | {r['gamma_star']:9.3e} | {r['gamma_in']:8.3f} | "
            f"{r['global_l2_err']:10.3e} | {r['within_class_l2_err']:10.3e} | "
            f"{r['excess_kl']:10.3e} | {mc_str:>17s}"
        )
    print(f"Empirical slopes vs gamma_*: L2={slope_l2:.2f} (theory -2.0), Excess KL={slope_kl:.2f} (theory -1.0)")
    print(f"Donsker-Varadhan bound violations: {dv_violations}/{dv_total}")

    out_root = get_output_root(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_file = out_root / "exp_spectral_gap_1d.json"
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved results to {out_file}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="1D exact Strang-split spectral-gap benchmark.")
    parser.add_argument("--quick", action="store_true", help="Run a fast reduced benchmark.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()
    run(quick=args.quick, seed=args.seed, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
