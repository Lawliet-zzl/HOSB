"""24D latent continuous bridge stress tests and w_grad ablation.

Covers four regimes on 24D latent spaces (supports user `.npz` Conv-VAE cache or built-in 24D benchmark):
  (a) Moderate barrier (lambda = 22): LightSB, LightSB-M, DSBM, Guidance, DecayGuide, FK-Steering, HO-SDE (base), HO-SDE
  (b) High-barrier stress & Stage-1 repair (lambda = 55, R = 2): HO-SDE (base) vs HO-SDE
  (c) Asymmetric 80/20 target label-shift stress (true TV = 0.30): Guidance vs HO-SDE (base) vs HO-SDE
  (d) Hypothesis-potential gradient weight ablation: w_grad in {0.0, 0.5, 1.0}
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from hosb import (
    DSBM,
    GuidedSDE,
    HOSDE,
    HypothesisPotential,
    LightSB,
    LightSBM,
    class_marginal_tv,
    latent_frechet_distance,
    load_feature_cache,
    make_corridor_latent_benchmark,
    make_torch_potential,
)
from hosb.benchmarks import get_output_root


def _eval_latent_rollout(traj: np.ndarray, y0_true: np.ndarray, x1_ref: np.ndarray, y1_ref: np.ndarray, head, pot, ess: float) -> dict:
    end = traj[-1]
    pred = head.predict(end)
    sem_acc = float(np.mean(pred == y0_true))
    lfd = latent_frechet_distance(end, x1_ref)
    cls_tv = class_marginal_tv(pred, y1_ref, num_classes=head.num_classes)
    mean_v = float(np.mean(pot(traj)))
    return {
        "sem_acc": sem_acc,
        "lfd": lfd,
        "cls_tv": cls_tv,
        "mean_v": mean_v,
        "ess_ratio": float(ess),
    }


def run(quick: bool = False, seed: int = 0, cache_path: str | None = None, output_dir: str | None = None) -> dict:
    if cache_path is not None:
        data = load_feature_cache(cache_path)
        x0_tr, x1_tr, head = data["x0_train"], data["x1_train"], data["head"]
        y0_tr = data.get("y0_train", head.predict(x0_tr))
        y1_tr = data.get("y1_train", head.predict(x1_tr))
        x0_te = data.get("x0_test", x0_tr[:80])
        y0_te = data.get("y0_test", y0_tr[:80])
        x1_te = data.get("x1_test", x1_tr[:80])
        y1_te = data.get("y1_test", y1_tr[:80])
    else:
        data = make_corridor_latent_benchmark(
            n_train=120 if quick else 240,
            n_test=60 if quick else 120,
            dim=24,
            n_classes=10,
            asymmetric_target=False,
            seed=seed,
        )
        x0_tr, y0_tr = data["x0_train"], data["y0_train"]
        x1_tr, y1_tr = data["x1_train"], data["y1_train"]
        x0_te, y0_te = data["x0_test"], data["y0_test"]
        x1_te, y1_te = data["x1_test"], data["y1_test"]
        head = data["head"]

    dim = x0_tr.shape[1]
    eps = 0.6
    n_anc = 24 if quick else 48
    s1_steps = 50 if quick else 100
    s2_steps = 80 if quick else 180
    roll_steps = 12 if quick else 20

    pot = HypothesisPotential(head=head, w_grad=0.5)

    # (a) Moderate barrier (lambda = 22)
    mod_rows = []
    lsb = LightSB(dim=dim, eps=eps, n_anchors=n_anc, seed=seed)
    lsb.fit(x0_tr, x1_tr, steps=s2_steps, batch_size=64)
    v_torch, _ = make_torch_potential(pot, lsb.device, lsb.dtype)
    r_lsb = lsb.rollout(x0_te, n_steps=roll_steps, torch_potential_fn=v_torch, seed=seed + 1)
    mod_rows.append({"method": "Std LightSB", **_eval_latent_rollout(r_lsb.trajectory, y0_te, x1_te, y1_te, head, pot, r_lsb.mean_ess_ratio)})

    lbm = LightSBM(dim=dim, eps=eps, hidden_dim=64, seed=seed)
    lbm.fit(x0_tr, x1_tr, steps=s2_steps, batch_size=64)
    r_lbm = lbm.rollout(x0_te, n_steps=roll_steps, torch_potential_fn=v_torch, seed=seed + 1)
    mod_rows.append({"method": "LightSB-M", **_eval_latent_rollout(r_lbm.trajectory, y0_te, x1_te, y1_te, head, pot, r_lbm.mean_ess_ratio)})

    dsbm = DSBM(dim=dim, eps=eps, n_imf_rounds=2 if quick else 4, hidden_dim=64, seed=seed)
    dsbm.fit(x0_tr, x1_tr, steps_per_round=40 if quick else 80, batch_size=64)
    r_dsbm = dsbm.rollout(x0_te, n_steps=roll_steps, torch_potential_fn=v_torch, seed=seed + 1)
    mod_rows.append({"method": "DSBM", **_eval_latent_rollout(r_dsbm.trajectory, y0_te, x1_te, y1_te, head, pot, r_dsbm.mean_ess_ratio)})

    for mode, label, scale in [("constant", "Guidance", 4.0), ("decay", "DecayGuide", 4.0), ("fk", "FK-Steering", 22.0)]:
        gd = GuidedSDE(lsb, torch_potential_fn=v_torch, mode=mode, guidance_scale=scale)
        r_gd = gd.rollout(x0_te, n_steps=roll_steps, n_particles=4, seed=seed + 1)
        mod_rows.append({"method": label, **_eval_latent_rollout(r_gd.trajectory, y0_te, x1_te, y1_te, head, pot, r_gd.mean_ess_ratio)})

    for use_s1, label in [(False, "HO-SDE (base, lam=22)"), (True, "HO-SDE (lam=22)")]:
        ho = HOSDE(dim=dim, potential=pot, eps=eps, lam=22.0, n_anchors=n_anc, n_bridge_steps=8, use_stage1=use_s1, drift_hidden_dim=64, seed=seed)
        ho.fit(
            x0_tr,
            x1_tr,
            stage1_steps=s1_steps if use_s1 else 0,
            stage1_interp_prob=0.5 if use_s1 else 0.0,
            stage2_steps=s2_steps,
            stage2_alpha_l2=1e-4,
            batch_size=64,
            n_particles_train=4,
            learn_anchors=True,
            grad_clip=8.0,
        )
        r_ho = ho.rollout(x0_te, n_steps=roll_steps, n_particles=4, seed=seed + 1)
        mod_rows.append({"method": label, **_eval_latent_rollout(r_ho.trajectory, y0_te, x1_te, y1_te, head, pot, r_ho.mean_ess_ratio)})

    # (b) High-barrier stress (lambda = 55, R = 2)
    high_rows = []
    for use_s1, label in [(False, "HO-SDE (base, lam=55, R=2)"), (True, "HO-SDE (lam=55, R=2)")]:
        ho_hi = HOSDE(dim=dim, potential=pot, eps=eps, lam=55.0, n_anchors=n_anc, n_bridge_steps=8, use_stage1=use_s1, drift_hidden_dim=64, seed=seed)
        ho_hi.fit(
            x0_tr,
            x1_tr,
            stage1_steps=s1_steps if use_s1 else 0,
            stage1_interp_prob=0.5 if use_s1 else 0.0,
            stage2_steps=s2_steps,
            stage2_alpha_l2=1e-4,
            batch_size=64,
            n_particles_train=2,
            learn_anchors=True,
            grad_clip=8.0,
        )
        r_hi = ho_hi.rollout(x0_te, n_steps=roll_steps, n_particles=2, seed=seed + 1)
        high_rows.append({"method": label, **_eval_latent_rollout(r_hi.trajectory, y0_te, x1_te, y1_te, head, pot, r_hi.mean_ess_ratio)})

    # (c) Asymmetric 80/20 target label-shift stress (true TV = 0.30)
    asym = make_corridor_latent_benchmark(
        n_train=120 if quick else 200, n_test=60 if quick else 100, dim=dim, n_classes=10, asymmetric_target=True, seed=seed + 5
    )
    pot_a = HypothesisPotential(head=asym["head"], w_grad=0.5)
    asym_rows = []
    lsb_a = LightSB(dim=dim, eps=eps, n_anchors=n_anc, seed=seed)
    lsb_a.fit(asym["x0_train"], asym["x1_train"], steps=s2_steps, batch_size=64)
    v_a_t, _ = make_torch_potential(pot_a, lsb_a.device, lsb_a.dtype)
    r_gda = GuidedSDE(lsb_a, torch_potential_fn=v_a_t, mode="constant", guidance_scale=4.0).rollout(asym["x0_test"], n_steps=roll_steps, seed=seed + 1)
    asym_rows.append({"method": "Guidance (unpinned)", **_eval_latent_rollout(r_gda.trajectory, asym["y0_test"], asym["x1_test"], asym["y1_test"], asym["head"], pot_a, r_gda.mean_ess_ratio)})
    r_fka = GuidedSDE(lsb_a, torch_potential_fn=v_a_t, mode="fk", guidance_scale=22.0).rollout(asym["x0_test"], n_steps=roll_steps, n_particles=4, seed=seed + 1)
    asym_rows.append({"method": "FK-Steering (unpinned)", **_eval_latent_rollout(r_fka.trajectory, asym["y0_test"], asym["x1_test"], asym["y1_test"], asym["head"], pot_a, r_fka.mean_ess_ratio)})
    for use_s1, label in [(False, "HO-SDE (base)"), (True, "HO-SDE")]:
        ho_a = HOSDE(dim=dim, potential=pot_a, eps=eps, lam=22.0, n_anchors=n_anc, n_bridge_steps=8, use_stage1=use_s1, drift_hidden_dim=64, seed=seed)
        ho_a.fit(
            asym["x0_train"],
            asym["x1_train"],
            stage1_steps=s1_steps if use_s1 else 0,
            stage1_interp_prob=0.5 if use_s1 else 0.0,
            stage2_steps=s2_steps,
            stage2_alpha_l2=1e-4,
            batch_size=64,
            n_particles_train=2,
            learn_anchors=True,
            grad_clip=8.0,
        )
        r_a = ho_a.rollout(asym["x0_test"], n_steps=roll_steps, n_particles=2, seed=seed + 1)
        asym_rows.append({"method": label, **_eval_latent_rollout(r_a.trajectory, asym["y0_test"], asym["x1_test"], asym["y1_test"], asym["head"], pot_a, r_a.mean_ess_ratio)})

    # (d) w_grad ablation
    wgrad_rows = []
    wgrad_grid = (0.0, 0.5, 1.0) if quick else (0.0, 0.25, 0.5, 1.0)
    for wg in wgrad_grid:
        pot_w = HypothesisPotential(head=head, w_grad=wg)
        ho_w = HOSDE(dim=dim, potential=pot_w, eps=eps, lam=22.0, n_anchors=n_anc, n_bridge_steps=8, use_stage1=False, seed=seed)
        ho_w.fit(
            x0_tr,
            x1_tr,
            stage2_steps=s2_steps,
            stage2_alpha_l2=1e-4,
            batch_size=64,
            n_particles_train=4,
            learn_anchors=True,
            grad_clip=8.0,
        )
        r_w = ho_w.rollout(x0_te, n_steps=roll_steps, n_particles=4, seed=seed + 1)
        wgrad_rows.append({"w_grad": wg, **_eval_latent_rollout(r_w.trajectory, y0_te, x1_te, y1_te, head, pot_w, r_w.mean_ess_ratio)})

    print("(a) 24D Moderate Barrier (lambda=22)")
    for r in mod_rows:
        print(f"  {r['method']:26s} | SemAcc={100*r['sem_acc']:5.1f}% | LFD={r['lfd']:6.3f} | ClsTV={r['cls_tv']:.3f} | ESS/R={r['ess_ratio']:.3f}")
    print("\n(b) 24D High-Barrier Stress (lambda=55, R=2)")
    for r in high_rows:
        print(f"  {r['method']:26s} | SemAcc={100*r['sem_acc']:5.1f}% | LFD={r['lfd']:6.3f} | ESS/R={r['ess_ratio']:.3f}")
    print("\n(c) Asymmetric 80/20 Shift (true TV=0.30)")
    for r in asym_rows:
        print(f"  {r['method']:26s} | SemAcc={100*r['sem_acc']:5.1f}% | ClsTV={r['cls_tv']:.3f} | LFD={r['lfd']:6.3f}")
    print("\n(d) Gradient Weight Ablation (w_grad)")
    for r in wgrad_rows:
        print(f"  w_grad={r['w_grad']:3.1f} | SemAcc={100*r['sem_acc']:5.1f}% | LFD={r['lfd']:6.3f} | ESS/R={r['ess_ratio']:.3f}")

    result = {
        "experiment": "latent_stress_and_ablation",
        "moderate_barrier": mod_rows,
        "high_barrier_stress": high_rows,
        "asymmetric_shift": asym_rows,
        "wgrad_ablation": wgrad_rows,
    }
    out_root = get_output_root(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_file = out_root / "exp_latent_stress_and_ablation.json"
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved results to {out_file}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="24D latent stress tests and w_grad ablation.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cache-path", type=str, default=None, help="Optional .npz latent cache.")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()
    run(quick=args.quick, seed=args.seed, cache_path=args.cache_path, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
