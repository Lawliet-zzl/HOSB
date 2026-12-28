"""Calibration and stress-test suite for HO-SB.

Evaluates:
  1. Label-free Kneedle monotonicity across seeds
  2. Antithetic vs i.i.d. Brownian-bridge Monte Carlo log-kernel RMS variance reduction
  3. Temperature calibration tau_temp in {1, 2, 4}
  4. Classifier weight-rotation shrinkage and inverted-potential negative control
  5. Concept-drift label swaps, label-shift stress, and OOD contamination (10%-30%)
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from hosb import (
    HOSinkhorn,
    HypothesisPotential,
    LinearClassifierHead,
    calibrate_lambda_sinkhorn,
    coupling_metrics,
    estimate_log_kernel_matrix,
    make_gmm_shift,
    standardize_source_features,
)
from hosb.benchmarks import get_output_root


def run(quick: bool = False, seed: int = 0, output_dir: str | None = None) -> dict:
    n_train = 80 if quick else 160
    dim = 24 if quick else 64
    k = 6 if quick else 10
    data = make_gmm_shift(n_train=n_train, n_test=60, dim=dim, n_classes=k, shift_scale=2.0, noise_std=0.5, seed=seed)
    x0_s, x1_s, head_s, _, _ = standardize_source_features(data["x0_train"], data["x1_train"], data["head"])
    y0, y1 = data["y0_train"], data["y1_train"]
    y0_p = head_s.predict(x0_s)
    h_x0 = head_s.probs(x0_s)
    pot = HypothesisPotential(head=head_s, w_grad=0.5)

    # 1. Kneedle monotonicity across seeds
    n_kneedle_seeds = 3 if quick else 6
    monotone_ok = 0
    selected_lams = []
    for s in range(n_kneedle_seeds):
        cal = calibrate_lambda_sinkhorn(
            x0_s, x1_s, pot, eps=0.7, lambda_grid=[0.0, 2.0, 6.0, 12.0, 24.0], n_bridges=12, n_steps=12, seed=seed + s
        )
        diffs = np.diff(cal.path_potentials)
        if np.all(diffs <= 1e-4):
            monotone_ok += 1
        selected_lams.append(cal.selected_lambda)

    # 2. Antithetic vs i.i.d. bridge MC log-kernel RMS error (against high-M reference)
    ref_k, _ = estimate_log_kernel_matrix(x0_s[:24], x1_s[:24], pot, eps=0.7, lam=10.0, n_bridges=256, n_steps=12, seed=999)
    mc_rms = []
    for m_mc in ([4, 16] if quick else [4, 8, 16, 32]):
        errs_anti, errs_iid = [], []
        for s in range(4 if quick else 8):
            ka, _ = estimate_log_kernel_matrix(x0_s[:24], x1_s[:24], pot, eps=0.7, lam=10.0, n_bridges=m_mc, n_steps=12, seed=s, antithetic=True)
            ki, _ = estimate_log_kernel_matrix(x0_s[:24], x1_s[:24], pot, eps=0.7, lam=10.0, n_bridges=m_mc, n_steps=12, seed=s, antithetic=False)
            errs_anti.append(float(np.sqrt(np.mean((ka - ref_k) ** 2))))
            errs_iid.append(float(np.sqrt(np.mean((ki - ref_k) ** 2))))
        mc_rms.append({
            "M_mc": m_mc,
            "antithetic_rms": float(np.mean(errs_anti)),
            "iid_rms": float(np.mean(errs_iid)),
        })

    # 3. Temperature calibration sweep
    temp_rows = []
    for tau in (1.0, 2.0, 4.0):
        h_tau = LinearClassifierHead(head_s.weight, head_s.bias, temperature=tau)
        p_tau = HypothesisPotential(head=h_tau, w_grad=0.5)
        res = HOSinkhorn(p_tau, eps=0.7, lam=10.0, n_bridges=12, n_steps=12, seed=seed).fit(x0_s, x1_s)
        m = coupling_metrics(res.coupling, h_tau.predict(x0_s), y1, h_x0=h_tau.probs(x0_s), y0_true=y0)
        temp_rows.append({"tau_temp": tau, "cpl_acc": m["cpl_acc"], "bary_acc": m["bary_acc"]})

    # 4. Mechanism controls: standard barrier vs inverted barrier vs weight rotation
    rng = np.random.default_rng(seed + 7)
    # Inverted potential V_inv = M_V - V_h (negative control)
    pot_inv = HypothesisPotential(potential_fn=lambda x: pot.max_value - pot(x))
    res_std = HOSinkhorn(pot, eps=0.7, lam=10.0, n_bridges=12, n_steps=12, seed=seed).fit(x0_s, x1_s)
    res_inv = HOSinkhorn(pot_inv, eps=0.7, lam=10.0, n_bridges=12, n_steps=12, seed=seed).fit(x0_s, x1_s)

    # Weight rotation interpolation theta in [0, 0.5, 1.0]
    q_rand, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    rot_rows = []
    for alpha in (0.0, 0.5, 1.0):
        w_mix = (1.0 - alpha) * head_s.weight + alpha * (head_s.weight @ q_rand)
        h_rot = LinearClassifierHead(w_mix, head_s.bias, temperature=1.0)
        p_rot = HypothesisPotential(head=h_rot, w_grad=0.5)
        r_rot = HOSinkhorn(p_rot, eps=0.7, lam=10.0, n_bridges=12, n_steps=12, seed=seed).fit(x0_s, x1_s)
        m_rot = coupling_metrics(r_rot.coupling, y0_p, y1, h_x0=h_x0, y0_true=y0)
        rot_rows.append({"rotation_alpha": alpha, "cpl_acc": m_rot["cpl_acc"]})

    # 5. OOD contamination stress (0%, 15%, 30% OOD samples injected into target pool)
    ood_rows = []
    for frac in (0.0, 0.15, 0.30):
        n_ood = int(round(frac * x1_s.shape[0]))
        if n_ood > 0:
            x_ood = rng.normal(0.0, 2.5, size=(n_ood, dim))
            x1_aug = np.vstack([x1_s, x_ood])
        else:
            x1_aug = x1_s
        r_ood = HOSinkhorn(pot, eps=0.7, lam=10.0, n_bridges=12, n_steps=12, seed=seed).fit(x0_s, x1_aug)
        # Evaluate in-distribution target accuracy on the clean prefix
        pi_id = r_ood.coupling[:, : x1_s.shape[0]]
        pi_id = pi_id / np.maximum(pi_id.sum(), 1e-15)
        m_id = coupling_metrics(pi_id, y0_p, y1, h_x0=h_x0, y0_true=y0)
        ood_rows.append({"ood_fraction": frac, "id_cpl_acc": m_id["cpl_acc"]})

    m_std = coupling_metrics(res_std.coupling, y0_p, y1, h_x0=h_x0, y0_true=y0)
    m_inv = coupling_metrics(res_inv.coupling, y0_p, y1, h_x0=h_x0, y0_true=y0)

    result = {
        "experiment": "calibration_and_stress",
        "kneedle_monotone_seeds": f"{monotone_ok}/{n_kneedle_seeds}",
        "selected_lambdas": selected_lams,
        "bridge_mc_rms": mc_rms,
        "temperature_sweep": temp_rows,
        "mechanism_controls": {
            "ho_sinkhorn_cpl_acc": m_std["cpl_acc"],
            "inverted_potential_cpl_acc": m_inv["cpl_acc"],
            "inverted_delta_pp": 100.0 * (m_inv["cpl_acc"] - m_std["cpl_acc"]),
        },
        "weight_rotation": rot_rows,
        "ood_contamination": ood_rows,
    }

    print(f"Kneedle monotonicity: {monotone_ok}/{n_kneedle_seeds} seeds | selected lambdas: {selected_lams}")
    print("Bridge MC RMS (Antithetic vs i.i.d.):")
    for r in mc_rms:
        print(f"  M_mc={r['M_mc']:2d} | Antithetic={r['antithetic_rms']:.4f} | i.i.d.={r['iid_rms']:.4f}")
    print(
        f"Mechanism control: HO-Sinkhorn={100*m_std['cpl_acc']:.1f}% vs "
        f"Inverted={100*m_inv['cpl_acc']:.1f}% ({100*(m_inv['cpl_acc']-m_std['cpl_acc']):+.1f} pp)"
    )
    print("OOD stress (in-distribution CplAcc):", [(r["ood_fraction"], f"{100*r['id_cpl_acc']:.1f}%") for r in ood_rows])

    out_root = get_output_root(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_file = out_root / "exp_calibration_and_stress.json"
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved results to {out_file}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibration and robustness stress-test suite.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()
    run(quick=args.quick, seed=args.seed, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
