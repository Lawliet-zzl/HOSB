"""128D low-rank logit-subspace continuous HO-SDE benchmark.

Demonstrates scaling Algorithm 2 to 128D latent diffusion conditioning spaces by confining
Stage-1 steering drift to the exact rank-r_W linear classifier row space (r_W = 10 / 128).
Supports either user-supplied 128D `.npz` caches (e.g., OpenCLIP Resampler latents) or the
built-in 128D synthetic corridor benchmark.

Compares:
  - Std LightSB, Terminal-V_h, Asym-CE, Guidance, HO-SDE (base), and low-rank HO-SDE
  - ESS/R scaling across lambda in {10, 20, 35, 50}
  - Paired-t significance test comparing HO-SDE vs HO-SDE (base)
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from hosb import (
    AsymCESB,
    GuidedSDE,
    HOSDE,
    HypothesisPotential,
    LightSB,
    TerminalPotentialSB,
    class_marginal_tv,
    latent_frechet_distance,
    load_feature_cache,
    make_corridor_latent_benchmark,
    make_torch_potential,
    paired_t_test,
)
from hosb.benchmarks import get_output_root


def run(quick: bool = False, seed: int = 0, cache_path: str | None = None, output_dir: str | None = None) -> dict:
    if cache_path is not None:
        data = load_feature_cache(cache_path)
        x0_tr, x1_tr, head = data["x0_train"], data["x1_train"], data["head"]
        y0_tr = data.get("y0_train", head.predict(x0_tr))
        y1_tr = data.get("y1_train", head.predict(x1_tr))
        x0_te = data.get("x0_test", x0_tr[:60])
        y0_te = data.get("y0_test", y0_tr[:60])
        x1_te = data.get("x1_test", x1_tr[:60])
        y1_te = data.get("y1_test", y1_tr[:60])
    else:
        data = make_corridor_latent_benchmark(
            n_train=120 if quick else 240,
            n_test=50 if quick else 100,
            dim=128,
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
    eps = 0.8
    lam_main = 35.0
    n_anc = 24 if quick else 64
    s1_steps = 50 if quick else 100
    s2_steps = 80 if quick else 180
    roll_steps = 12 if quick else 24

    pot = HypothesisPotential(head=head, w_grad=0.5)

    def eval_run(name: str, traj: np.ndarray, ess: float) -> dict:
        end = traj[-1]
        mid = traj[traj.shape[0] // 2]
        pred = head.predict(end)
        return {
            "method": name,
            "sem_acc": float(np.mean(pred == y0_te)),
            "mid_v": float(np.mean(pot(mid))),
            "lfd": latent_frechet_distance(end, x1_te),
            "cls_tv": class_marginal_tv(pred, y1_te, num_classes=head.num_classes),
            "ess_ratio": float(ess),
            "per_sample_correct": (pred == y0_te).astype(float).tolist(),
        }

    # Main comparison at lambda = 35
    rows = []
    lsb = LightSB(dim=dim, eps=eps, n_anchors=n_anc, seed=seed)
    lsb.fit(x0_tr, x1_tr, steps=s2_steps, batch_size=64)
    v_torch, _ = make_torch_potential(pot, lsb.device, lsb.dtype)
    r_lsb = lsb.rollout(x0_te, n_steps=roll_steps, torch_potential_fn=v_torch, seed=seed + 1)
    rows.append(eval_run("Std LightSB", r_lsb.trajectory, r_lsb.mean_ess_ratio))

    term = TerminalPotentialSB(dim=dim, potential=pot, eps=eps, lam=lam_main, n_anchors=n_anc, seed=seed)
    term.fit(x0_tr, x1_tr, steps=s2_steps, batch_size=64)
    r_term = term.rollout(x0_te, n_steps=roll_steps, torch_potential_fn=v_torch, seed=seed + 1)
    rows.append(eval_run("Terminal-V_h", r_term.trajectory, r_term.mean_ess_ratio))

    ace = AsymCESB(dim=dim, head=head, eps=eps, lam_ce=4.0, n_anchors=n_anc, seed=seed)
    ace.fit(x0_tr, x1_tr, steps=s2_steps, batch_size=64)
    r_ace = ace.rollout(x0_te, n_steps=roll_steps, torch_potential_fn=v_torch, seed=seed + 1)
    rows.append(eval_run("Asym-CE", r_ace.trajectory, r_ace.mean_ess_ratio))

    gd = GuidedSDE(lsb, torch_potential_fn=v_torch, mode="constant", guidance_scale=4.0)
    r_gd = gd.rollout(x0_te, n_steps=roll_steps, seed=seed + 1)
    rows.append(eval_run("Guidance", r_gd.trajectory, r_gd.mean_ess_ratio))

    ho_base = HOSDE(dim=dim, potential=pot, eps=eps, lam=lam_main, n_anchors=n_anc, n_bridge_steps=8, use_stage1=False, seed=seed)
    ho_base.fit(
        x0_tr,
        x1_tr,
        stage2_steps=s2_steps,
        stage2_alpha_l2=1e-4,
        batch_size=64,
        n_particles_train=4,
        learn_anchors=False,
        anchor_chunk_size=16,
        grad_clip=8.0,
    )
    r_base = ho_base.rollout(x0_te, n_steps=roll_steps, n_particles=6, anchor_chunk_size=16, seed=seed + 1)
    row_base = eval_run("HO-SDE (base)", r_base.trajectory, r_base.mean_ess_ratio)
    rows.append(row_base)

    ho_full = HOSDE(dim=dim, potential=pot, eps=eps, lam=lam_main, n_anchors=n_anc, n_bridge_steps=8, use_stage1=True, use_lowrank_drift=True, drift_hidden_dim=64, seed=seed)
    ho_full.fit(
        x0_tr,
        x1_tr,
        stage1_steps=s1_steps,
        stage2_steps=s2_steps,
        stage2_alpha_l2=1e-4,
        batch_size=64,
        n_particles_train=4,
        learn_anchors=False,
        anchor_chunk_size=16,
        grad_clip=8.0,
    )
    r_full = ho_full.rollout(x0_te, n_steps=roll_steps, n_particles=6, anchor_chunk_size=16, seed=seed + 1)
    row_full = eval_run(f"HO-SDE (r_W={head.rank}/{dim})", r_full.trajectory, r_full.mean_ess_ratio)
    rows.append(row_full)

    ptest = paired_t_test(row_full["per_sample_correct"], row_base["per_sample_correct"])

    # ESS/R sweep across lambda
    lam_sweep = [10.0, 35.0] if quick else [10.0, 20.0, 35.0, 50.0]
    ess_rows = []
    for lam_val in lam_sweep:
        m_b = HOSDE(dim=dim, potential=pot, eps=eps, lam=lam_val, n_anchors=n_anc, n_bridge_steps=8, use_stage1=False, seed=seed)
        m_b.fit(
            x0_tr,
            x1_tr,
            stage2_steps=40 if quick else 80,
            stage2_alpha_l2=1e-4,
            batch_size=64,
            n_particles_train=4,
            learn_anchors=False,
            anchor_chunk_size=16,
            grad_clip=8.0,
        )
        rb = m_b.rollout(x0_te[:24], n_steps=8, n_particles=6, anchor_chunk_size=16, seed=seed + 2)

        m_f = HOSDE(dim=dim, potential=pot, eps=eps, lam=lam_val, n_anchors=n_anc, n_bridge_steps=8, use_stage1=True, use_lowrank_drift=True, drift_hidden_dim=64, seed=seed)
        m_f.fit(
            x0_tr,
            x1_tr,
            stage1_steps=s1_steps,
            stage2_steps=40 if quick else 80,
            stage2_alpha_l2=1e-4,
            batch_size=64,
            n_particles_train=4,
            learn_anchors=False,
            anchor_chunk_size=16,
            grad_clip=8.0,
        )
        rf = m_f.rollout(x0_te[:24], n_steps=8, n_particles=6, anchor_chunk_size=16, seed=seed + 2)

        ess_rows.append({
            "lambda": lam_val,
            "base_ess_ratio": rb.mean_ess_ratio,
            "stage1_ess_ratio": rf.mean_ess_ratio,
            "ess_gain_factor": rf.mean_ess_ratio / max(rb.mean_ess_ratio, 1e-8),
        })

    print(f"128D Low-Rank Logit-Subspace Benchmark (r_W = {head.rank}/{dim}, lambda = {lam_main:.0f})")
    print(f"{'Method':24s} | {'SemAcc':>7s} | {'Mid V_h':>8s} | {'LFD':>7s} | {'ClsTV':>6s} | {'ESS/R':>6s}")
    print("-" * 74)
    for r in rows:
        print(
            f"{r['method']:24s} | {100*r['sem_acc']:6.1f}% | {r['mid_v']:8.4f} | "
            f"{r['lfd']:7.3f} | {r['cls_tv']:6.3f} | {r['ess_ratio']:6.3f}"
        )
    print(f"Paired-t (HO-SDE vs base): diff={100*ptest['mean_diff']:+.1f} pp, p={ptest['p_value']:.4f}")
    print("ESS/R sweep across lambda:")
    for e in ess_rows:
        print(f"  lambda={e['lambda']:4.0f} | base={e['base_ess_ratio']:.3f} | HO-SDE={e['stage1_ess_ratio']:.3f} ({e['ess_gain_factor']:.2f}x)")

    # Strip per-sample binary vectors before saving compact JSON
    clean_rows = [{k: v for k, v in r.items() if k != "per_sample_correct"} for r in rows]
    result = {
        "experiment": "lowrank_highdim_sde",
        "dim": dim,
        "classifier_rank": head.rank,
        "rows": clean_rows,
        "paired_t_vs_base": ptest,
        "ess_sweep": ess_rows,
    }
    out_root = get_output_root(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_file = out_root / "exp_lowrank_highdim_sde.json"
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved results to {out_file}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="128D low-rank logit-subspace HO-SDE benchmark.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cache-path", type=str, default=None, help="Optional .npz 128D latent cache.")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()
    run(quick=args.quick, seed=args.seed, cache_path=args.cache_path, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
