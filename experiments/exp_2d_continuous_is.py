"""2D Curved Twin-Lane exact Feynman-Kac reference vs continuous bridge baselines.

Evaluates:
  - Exact 2D Feynman-Kac reference (double-precision log-space grid propagator)
  - Std LightSB (lambda = 0)
  - LightSB-M (1-round bridge matching)
  - DSBM (Iterative Markovian Fitting)
  - Terminal-V_h (endpoint-only terminal penalty)
  - Unpinned inference-time steering: Guidance, DecayGuide, FK-Steering
  - HO-SDE (base, b_phi = 0)
  - HO-SDE (full two-stage Girsanov IS)
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from hosb import (
    DSBM,
    Exact2DFeynmanKacSolver,
    GuidedSDE,
    HOSDE,
    LightSB,
    LightSBM,
    TerminalPotentialSB,
    class_marginal_tv,
    make_2d_curved_twin_lane,
    sliced_wasserstein_2,
)
from hosb.benchmarks import get_output_root


def _eval_trajectory(
    traj: np.ndarray,
    y0_true: np.ndarray,
    x1_ref: np.ndarray,
    y1_ref: np.ndarray,
    data,
    ess_ratio: float,
) -> dict:
    endpoints = traj[-1]
    mid = traj[traj.shape[0] // 2]
    pred_end = data.predict(endpoints)
    sem_acc = float(np.mean(pred_end == y0_true))
    mid_v = float(np.mean(data.potential_fn(mid)))
    path_v = float(np.mean(data.potential_fn(traj)))
    w2 = sliced_wasserstein_2(endpoints, x1_ref, n_projections=128, seed=0)
    cls_tv = class_marginal_tv(pred_end, y1_ref, num_classes=2)
    return {
        "acc": sem_acc,
        "mid_v": mid_v,
        "path_v": path_v,
        "target_w2": w2,
        "cls_tv": cls_tv,
        "ess_ratio": float(ess_ratio),
    }


def run(quick: bool = False, seed: int = 0, output_dir: str | None = None) -> dict:
    data = make_2d_curved_twin_lane(
        n_train=120 if quick else 200,
        n_test=80 if quick else 200,
        seed=seed,
    )
    eps = 0.75
    lam = 18.0
    n_roll = 60 if quick else 160
    x0_te = data.x0_test[:n_roll]
    y0_te = data.y0_test[:n_roll]
    x1_ref = data.x1_test
    y1_ref = data.y1_test

    rows = []

    # 1. Exact 2D Feynman-Kac reference (lam = 0 and lam = 18)
    exact_solver = Exact2DFeynmanKacSolver(
        collocation=data.collocation,
        potential_fn=data.potential_fn,
        eps=eps,
        n_steps=16 if quick else 24,
    )
    for tag, lam_ex in [("Exact Std SB (lam=0)", 0.0), (f"Exact HO-SB (lam={lam:.0f})", lam)]:
        ex_res = exact_solver.solve(data.x0_train, data.x1_train, lam=lam_ex, max_sinkhorn_iter=200)
        ex_traj, start_idx = exact_solver.sample_trajectories(
            ex_res, data.x0_train, data.x1_train, n_traj=n_roll, seed=seed
        )
        m = _eval_trajectory(ex_traj, data.y0_train[start_idx], x1_ref, y1_ref, data, ess_ratio=1.0)
        rows.append({"method": tag, **m})

    # 2. PyTorch continuous solvers and baselines
    v_torch = data.make_torch_potential(sharpness=5.0, w_grad=0.0)
    steps_s2 = 100 if quick else 250
    steps_s1 = 60 if quick else 120
    n_roll_steps = 16 if quick else 25

    # Std LightSB
    lsb = LightSB(dim=2, eps=eps, n_anchors=32, s_min=0.08, s_max=0.6, seed=seed)
    lsb.fit(data.x0_train, data.x1_train, steps=steps_s2, batch_size=64)
    r_lsb = lsb.rollout(x0_te, n_steps=n_roll_steps, torch_potential_fn=v_torch, seed=seed + 1)
    rows.append({"method": "Std LightSB", **_eval_trajectory(r_lsb.trajectory, y0_te, x1_ref, y1_ref, data, r_lsb.mean_ess_ratio)})

    # LightSB-M
    lbm = LightSBM(dim=2, eps=eps, hidden_dim=64, seed=seed)
    lbm.fit(data.x0_train, data.x1_train, steps=steps_s2, batch_size=64)
    r_lbm = lbm.rollout(x0_te, n_steps=n_roll_steps, torch_potential_fn=v_torch, seed=seed + 1)
    rows.append({"method": "LightSB-M", **_eval_trajectory(r_lbm.trajectory, y0_te, x1_ref, y1_ref, data, r_lbm.mean_ess_ratio)})

    # DSBM
    dsbm = DSBM(dim=2, eps=eps, n_imf_rounds=2 if quick else 4, hidden_dim=64, seed=seed)
    dsbm.fit(data.x0_train, data.x1_train, steps_per_round=60 if quick else 100, batch_size=64)
    r_dsbm = dsbm.rollout(x0_te, n_steps=n_roll_steps, torch_potential_fn=v_torch, seed=seed + 1)
    rows.append({"method": "DSBM", **_eval_trajectory(r_dsbm.trajectory, y0_te, x1_ref, y1_ref, data, r_dsbm.mean_ess_ratio)})

    # Terminal-V_h
    term = TerminalPotentialSB(dim=2, torch_potential_fn=v_torch, eps=eps, lam=lam, n_anchors=32, s_min=0.08, s_max=0.6, seed=seed)
    term.fit(data.x0_train, data.x1_train, steps=steps_s2, batch_size=64)
    r_term = term.rollout(x0_te, n_steps=n_roll_steps, torch_potential_fn=v_torch, seed=seed + 1)
    rows.append({"method": "Terminal-V_h", **_eval_trajectory(r_term.trajectory, y0_te, x1_ref, y1_ref, data, r_term.mean_ess_ratio)})

    # Unpinned inference-time steering: Guidance, DecayGuide, FK-Steering
    for mode, label, scale in [
        ("constant", "Guidance", 3.5),
        ("decay", "DecayGuide", 3.5),
        ("fk", "FK-Steering", lam),
    ]:
        gd = GuidedSDE(lsb, torch_potential_fn=v_torch, mode=mode, guidance_scale=scale)
        r_gd = gd.rollout(x0_te, n_steps=n_roll_steps, n_particles=6, seed=seed + 1)
        rows.append({"method": label, **_eval_trajectory(r_gd.trajectory, y0_te, x1_ref, y1_ref, data, r_gd.mean_ess_ratio)})

    # HO-SDE (base) vs two-stage HO-SDE
    for use_s1, label in [(False, "HO-SDE (base)"), (True, "HO-SDE (2-stage IS)")]:
        ho = HOSDE(
            dim=2,
            torch_potential_fn=v_torch,
            eps=eps,
            lam=lam,
            n_anchors=32,
            s_min=0.08,
            s_max=0.6,
            n_bridge_steps=8 if quick else 12,
            use_stage1=use_s1,
            drift_hidden_dim=64,
            seed=seed,
        )
        ho.fit(
            data.x0_train,
            data.x1_train,
            stage1_steps=steps_s1 if use_s1 else 0,
            stage1_interp_prob=0.5 if use_s1 else 0.0,
            stage2_steps=steps_s2,
            batch_size=64,
            n_particles_train=4,
            learn_anchors=False,
            grad_clip=25.0,
        )
        r_ho = ho.rollout(x0_te, n_steps=n_roll_steps, n_particles=6, seed=seed + 1)
        rows.append({"method": label, **_eval_trajectory(r_ho.trajectory, y0_te, x1_ref, y1_ref, data, r_ho.mean_ess_ratio)})

    print("2D Curved Twin-Lane Continuous Trajectory Benchmark")
    print(f"{'Method':24s} | {'Acc':>6s} | {'Mid V_h':>8s} | {'Path V_h':>8s} | {'W2':>6s} | {'ClsTV':>6s} | {'ESS/R':>6s}")
    print("-" * 80)
    for r in rows:
        print(
            f"{r['method']:24s} | {100*r['acc']:5.1f}% | {r['mid_v']:8.4f} | "
            f"{r['path_v']:8.4f} | {r['target_w2']:6.3f} | {r['cls_tv']:6.3f} | {r['ess_ratio']:6.3f}"
        )

    result = {"experiment": "2d_continuous_is", "rows": rows}
    out_root = get_output_root(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_file = out_root / "exp_2d_continuous_is.json"
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved results to {out_file}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="2D Curved Twin-Lane continuous bridge benchmark.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()
    run(quick=args.quick, seed=args.seed, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
