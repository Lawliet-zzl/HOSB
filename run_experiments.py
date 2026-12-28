"""Unified CLI runner for all HO-SB experiments and environment self-checks.

Examples:
    python run_experiments.py --check-env
    python run_experiments.py --list
    python run_experiments.py --exp barrier --quick
    python run_experiments.py --exp all --quick
    python run_experiments.py --exp lowrank_sde --cache-path path/to/latents.npz
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

# Allow running directly from repo root without editable install
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
_ROOT_DIR = Path(__file__).resolve().parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))


EXPERIMENTS = {
    "barrier": {
        "module": "experiments.exp_highdim_barrier",
        "requires_torch": False,
        "desc": "High-dimensional smooth hypersurface curvature barrier scaling (d=2..64)",
    },
    "spectral_1d": {
        "module": "experiments.exp_spectral_gap_1d",
        "requires_torch": False,
        "desc": "1D exact Strang-split spectral-gap scaling & Donsker-Varadhan perturbation audit",
    },
    "sinkhorn": {
        "module": "experiments.exp_fast_rates_and_sinkhorn",
        "requires_torch": False,
        "desc": "Discrete HO-Sinkhorn fast-rate scaling & high-dim baseline audit (EOT, CORAL, JDOT, Static-D_JS)",
    },
    "stress": {
        "module": "experiments.exp_calibration_and_stress",
        "requires_torch": False,
        "desc": "Label-free Kneedle monotonicity, antithetic bridge MC variance, temperature/rotation/OOD stress",
    },
    "twin_lane_2d": {
        "module": "experiments.exp_2d_continuous_is",
        "requires_torch": True,
        "desc": "2D Curved Twin-Lane: Exact 2D Feynman-Kac vs LightSB, LightSB-M, DSBM, Guidance, FK-Steering, HO-SDE",
    },
    "latent_stress": {
        "module": "experiments.exp_latent_stress_and_ablation",
        "requires_torch": True,
        "desc": "24D latent continuous stress suite (moderate, high-barrier repair, 80/20 shift, w_grad ablation)",
    },
    "lowrank_sde": {
        "module": "experiments.exp_lowrank_highdim_sde",
        "requires_torch": True,
        "desc": "128D low-rank logit-subspace HO-SDE vs Terminal-V_h, Asym-CE, Guidance + ESS/R sweep",
    },
}


def check_env() -> None:
    print("Environment self-check:")
    print(f"  Python: {sys.version.split()[0]}")
    for pkg in ("numpy", "scipy", "torch"):
        try:
            mod = importlib.import_module(pkg)
            extra = ""
            if pkg == "torch":
                extra = f" (cuda={mod.cuda.is_available()})"
            print(f"  {pkg:6s}: {getattr(mod, '__version__', 'installed')}{extra}")
        except ImportError:
            tag = "optional (needed for continuous HO-SDE)" if pkg == "torch" else "REQUIRED"
            print(f"  {pkg:6s}: NOT INSTALLED [{tag}]")
    import hosb  # noqa: F401
    print("  hosb  : import OK")


def list_experiments() -> None:
    print("Available experiments:")
    for key, meta in EXPERIMENTS.items():
        req = "[PyTorch]" if meta["requires_torch"] else "[NumPy/SciPy]"
        print(f"  {key:14s} {req:13s} {meta['desc']}")


def run_one(name: str, quick: bool, seed: int, cache_path: str | None, output_dir: str | None) -> None:
    meta = EXPERIMENTS[name]
    if meta["requires_torch"]:
        try:
            import torch  # noqa: F401
        except ImportError:
            print(f"[SKIP] {name}: requires PyTorch (`pip install torch`).")
            return
    print(f"\n==================== Running: {name} ====================")
    mod = importlib.import_module(meta["module"])
    kwargs = {"quick": quick, "output_dir": output_dir}
    if name != "barrier":
        kwargs["seed"] = seed
    if name in ("sinkhorn", "latent_stress", "lowrank_sde"):
        kwargs["cache_path"] = cache_path
    mod.run(**kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified CLI runner for HO-SB experiments.")
    parser.add_argument("--check-env", action="store_true", help="Print environment and import status.")
    parser.add_argument("--list", action="store_true", help="List all available experiments.")
    parser.add_argument(
        "--exp",
        type=str,
        default=None,
        choices=list(EXPERIMENTS.keys()) + ["all", "discrete", "continuous"],
        help="Experiment name, or 'discrete' / 'continuous' / 'all'.",
    )
    parser.add_argument("--quick", action="store_true", help="Run fast reduced-size configurations.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--cache-path", type=str, default=None, help="Optional .npz feature cache path.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for output JSON files.")
    args = parser.parse_args()

    if args.check_env:
        check_env()
        return
    if args.list or args.exp is None:
        list_experiments()
        return

    if args.exp == "all":
        targets = list(EXPERIMENTS.keys())
    elif args.exp == "discrete":
        targets = [k for k, v in EXPERIMENTS.items() if not v["requires_torch"]]
    elif args.exp == "continuous":
        targets = [k for k, v in EXPERIMENTS.items() if v["requires_torch"]]
    else:
        targets = [args.exp]

    for t in targets:
        run_one(t, quick=args.quick, seed=args.seed, cache_path=args.cache_path, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
