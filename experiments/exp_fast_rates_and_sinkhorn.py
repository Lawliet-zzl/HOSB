"""Discrete HO-Sinkhorn fast-rate verification and high-dimensional representation audit.

Part A: Finite-sample semi-dual convergence on d in {8, 16} GMM shifts comparing
        nonparametric HO-Sinkhorn against the convex M-basis FixedBasisHOSolver (L-BFGS).
Part B: High-dimensional representation transport audit comparing HO-Sinkhorn
        (transductive + out-of-sample), Sinkhorn EOT, Static-D_JS, JDOT, and CORAL.
        Supports either synthetic representation shifts or user-provided `.npz` caches.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from hosb import (
    CORAL,
    FixedBasisHOSolver,
    HOSinkhorn,
    HypothesisPotential,
    JDOT,
    SinkhornEOT,
    StaticDJS,
    coupling_metrics,
    load_feature_cache,
    make_gmm_shift,
    standardize_source_features,
)
from hosb.benchmarks import get_output_root


def _part_a_fast_rates(quick: bool, seed: int) -> list[dict]:
    dims = [8] if quick else [8, 16]
    n_list = [40, 80, 160] if quick else [60, 120, 240, 480]
    n_seeds = 2 if quick else 3
    rows = []

    for dim in dims:
        for n in n_list:
            sk_tvs, fb_tvs, sk_times, fb_times, sk_acc, fb_acc = [], [], [], [], [], []
            for s in range(n_seeds):
                data = make_gmm_shift(n_train=n, n_test=40, dim=dim, n_classes=4, seed=seed + 100 * s)
                x0, y0 = data["x0_train"], data["y0_train"]
                x1, y1 = data["x1_train"], data["y1_train"]
                head = data["head"]
                x0_s, x1_s, head_s, _, _ = standardize_source_features(x0, x1, head)
                pot = HypothesisPotential(head=head_s, w_grad=0.5)

                t0 = time.perf_counter()
                sk_res = HOSinkhorn(pot, eps=0.6, lam=6.0, n_bridges=16, n_steps=12, seed=s).fit(x0_s, x1_s)
                sk_times.append(time.perf_counter() - t0)

                t1 = time.perf_counter()
                fb_res = FixedBasisHOSolver(pot, eps=0.6, lam=6.0, n_basis=min(32, n), seed=s).fit(
                    x0_s, x1_s, log_kernel=sk_res.log_kernel
                )
                fb_times.append(time.perf_counter() - t1)

                y0_p = head_s.predict(x0_s)
                m_sk = coupling_metrics(sk_res.coupling, y0_p, y1, h_x0=head_s.probs(x0_s), y0_true=y0)
                m_fb = coupling_metrics(fb_res.coupling, y0_p, y1, h_x0=head_s.probs(x0_s), y0_true=y0)
                sk_tvs.append(m_sk["marg_tv"])
                fb_tvs.append(m_fb["marg_tv"])
                sk_acc.append(m_sk["cpl_acc"])
                fb_acc.append(m_fb["cpl_acc"])

            rows.append({
                "dim": dim,
                "N": n,
                "ho_sinkhorn_cpl_acc": float(np.mean(sk_acc)),
                "ho_sinkhorn_marg_tv": float(np.mean(sk_tvs)),
                "ho_sinkhorn_time_s": float(np.mean(sk_times)),
                "fixed_basis_cpl_acc": float(np.mean(fb_acc)),
                "fixed_basis_marg_tv": float(np.mean(fb_tvs)),
                "fixed_basis_time_s": float(np.mean(fb_times)),
            })
    return rows


def _part_b_discrete_audit(quick: bool, seed: int, cache_path: str | None) -> list[dict]:
    if cache_path is not None:
        data = load_feature_cache(cache_path)
        x0_tr, x1_tr, head = data["x0_train"], data["x1_train"], data["head"]
        y0_tr = data.get("y0_train", head.predict(x0_tr))
        y1_tr = data.get("y1_train", head.predict(x1_tr))
        x1_te = data.get("x1_test", x1_tr)
        y1_te = data.get("y1_test", y1_tr)
    else:
        data = make_gmm_shift(
            n_train=100 if quick else 200,
            n_test=80 if quick else 160,
            dim=64 if quick else 128,
            n_classes=10,
            shift_scale=2.2,
            noise_std=0.55,
            seed=seed,
        )
        x0_tr, y0_tr = data["x0_train"], data["y0_train"]
        x1_tr, y1_tr = data["x1_train"], data["y1_train"]
        x1_te, y1_te = data["x1_test"], data["y1_test"]
        head = data["head"]

    x0_s, x1_s, head_s, mean_0, rms_0 = standardize_source_features(x0_tr, x1_tr, head)
    x1_te_s = (x1_te - mean_0) / rms_0
    pot = HypothesisPotential(head=head_s, w_grad=0.5)
    y0_p = head_s.predict(x0_s)
    h_x0 = head_s.probs(x0_s)

    rows = []

    # 1. Source-Only
    rows.append({
        "method": "Source-Only",
        "cpl_acc": float(np.mean(head_s.predict(x1_s) == y1_tr)),
        "oos_acc": float(np.mean(head_s.predict(x1_te_s) == y1_te)),
        "marg_tv": float("nan"),
    })

    # 2. CORAL
    coral = CORAL().fit(x0_s, x1_s)
    rows.append({
        "method": "CORAL",
        "cpl_acc": float(np.mean(head_s.predict(coral.transform(x1_s)) == y1_tr)),
        "oos_acc": float(np.mean(head_s.predict(coral.transform(x1_te_s)) == y1_te)),
        "marg_tv": float("nan"),
    })

    # 3. Sinkhorn EOT (lambda = 0)
    eot = SinkhornEOT(eps=0.8)
    pi_eot = eot.fit(x0_s, x1_s)
    m_eot = coupling_metrics(pi_eot, y0_p, y1_tr, h_x0=h_x0, y0_true=y0_tr)
    oos_eot = float(np.mean(head_s.predict(eot.transform_barycenters(x1_te_s)) == y1_te))
    rows.append({"method": "Sinkhorn EOT", "cpl_acc": m_eot["cpl_acc"], "bary_acc": m_eot["bary_acc"], "oos_acc": oos_eot, "marg_tv": m_eot["marg_tv"]})

    # 4. Static-D_JS
    sdjs = StaticDJS(prob_fn=head_s.probs, eps=0.8, lam_js=10.0)
    pi_js = sdjs.fit(x0_s, x1_s)
    m_js = coupling_metrics(pi_js, y0_p, y1_tr, h_x0=h_x0, y0_true=y0_tr)
    oos_js = float(np.mean(head_s.predict(sdjs.transform_barycenters(x1_te_s)) == y1_te))
    rows.append({"method": "Static-D_JS", "cpl_acc": m_js["cpl_acc"], "bary_acc": m_js["bary_acc"], "oos_acc": oos_js, "marg_tv": m_js["marg_tv"]})

    # 5. JDOT (uses source labels)
    jdot = JDOT(prob_fn=head_s.probs, eps=0.8, beta_cls=1.0)
    pi_jdot = jdot.fit(x0_s, y0_tr, x1_s)
    m_jdot = coupling_metrics(pi_jdot, y0_p, y1_tr, h_x0=h_x0, y0_true=y0_tr)
    rows.append({"method": "JDOT (src-labeled)", "cpl_acc": m_jdot["cpl_acc"], "bary_acc": m_jdot["bary_acc"], "oos_acc": float("nan"), "marg_tv": m_jdot["marg_tv"]})

    # 6. HO-Sinkhorn (Algorithm 1, low-rank logit bridges)
    hosk = HOSinkhorn(pot, eps=0.8, lam=12.0, n_bridges=16, n_steps=16, seed=seed)
    res_ho = hosk.fit(x0_s, x1_s)
    m_ho = coupling_metrics(res_ho.coupling, y0_p, y1_tr, h_x0=h_x0, y0_true=y0_tr)
    oos_ho = hosk.transform(x1_te_s, seed=seed + 1)
    oos_ho_acc = float(np.mean(head_s.predict(oos_ho.barycenters) == y1_te))
    rows.append({"method": "HO-Sinkhorn", "cpl_acc": m_ho["cpl_acc"], "bary_acc": m_ho["bary_acc"], "oos_acc": oos_ho_acc, "marg_tv": m_ho["marg_tv"]})

    return rows


def run(quick: bool = False, seed: int = 0, cache_path: str | None = None, output_dir: str | None = None) -> dict:
    part_a = _part_a_fast_rates(quick=quick, seed=seed)
    part_b = _part_b_discrete_audit(quick=quick, seed=seed, cache_path=cache_path)

    print("Part A: Finite-Sample HO-Sinkhorn vs Fixed-Basis (L-BFGS)")
    print(f"{'d':>3s} | {'N':>4s} | {'HO-Sk Acc':>9s} | {'HO-Sk TV':>9s} | {'FB Acc':>8s} | {'FB TV':>9s}")
    print("-" * 56)
    for r in part_a:
        print(
            f"{r['dim']:3d} | {r['N']:4d} | {100*r['ho_sinkhorn_cpl_acc']:8.1f}% | "
            f"{r['ho_sinkhorn_marg_tv']:9.2e} | {100*r['fixed_basis_cpl_acc']:7.1f}% | "
            f"{r['fixed_basis_marg_tv']:9.3f}"
        )

    print("\nPart B: High-Dimensional Discrete Representation Audit")
    print(f"{'Method':20s} | {'CplAcc':>8s} | {'OOS Acc':>8s} | {'MargTV':>9s}")
    print("-" * 55)
    for r in part_b:
        oos_str = f"{100*r['oos_acc']:7.1f}%" if np.isfinite(r["oos_acc"]) else "     -- "
        tv_str = f"{r['marg_tv']:9.2e}" if np.isfinite(r["marg_tv"]) else "       --"
        print(f"{r['method']:20s} | {100*r['cpl_acc']:7.1f}% | {oos_str} | {tv_str}")

    result = {"experiment": "fast_rates_and_sinkhorn", "part_a": part_a, "part_b": part_b}
    out_root = get_output_root(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_file = out_root / "exp_fast_rates_and_sinkhorn.json"
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved results to {out_file}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Discrete HO-Sinkhorn fast-rate and baseline audit.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cache-path", type=str, default=None, help="Optional .npz feature cache.")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()
    run(quick=args.quick, seed=args.seed, cache_path=args.cache_path, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
