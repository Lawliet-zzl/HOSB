# Hypothesis-Oriented Schrödinger Bridges (HO-SB)

**Hypothesis-Oriented Schrödinger Bridges (HO-SB)** is a complete, self-contained Python library and experiment suite for label-free, boundary-safe distribution transport using a frozen classifier $h$.

Given unlabeled source samples $\mu_0$, unlabeled target samples $\mu_1$, and a frozen classifier $h$, HO-SB turns classifier decision ridges into a bounded static spatial barrier:

$$V_h(x) = \frac{H(h_{\tau_{\mathrm{temp}}}(x))}{\log K} + w_{\mathrm{grad}} \tanh\!\left(\frac{\|\nabla_x h_{\tau_{\mathrm{temp}}}(x)\|_F^2}{c_g}\right)$$

and solves the single-stage convex tilted Schrödinger bridge problem without requiring any target labels, following a modular two-solver architecture (Section 2, Figure 2):

- **Discrete solver (pure NumPy/SciPy)**:
  - `HOSinkhorn` (Algorithm 1, Section 2.2): three sequential steps — (1) score pairwise bridges via antithetic ambient or exact low-rank logit-subspace Brownian-bridge Monte Carlo, (2) balance marginals via double-precision log-domain Sinkhorn scaling, and (3) map unseen queries out-of-sample via valley barycentric projection.
  - `FixedBasisHOSolver`: convex $M$-basis RBF semi-dual parameterization solved by L-BFGS.
  - `Exact2DFeynmanKacSolver` & `exact_log_tilted_kernel_1d`: exact double-precision 1D Strang-split and 2D grid Feynman–Kac propagators with exact Doob $h$-transform sampling and spectral-gap diagnostics.
- **Continuous generative solver (optional PyTorch)**:
  - `HOSDE` (Algorithm 2, Section 2.3): three non-alternating steps — (1) Stage 1 learns and freezes a bounded steering drift (supporting exact rank-$r_W$ logit-subspace projection for linear heads and mid-trajectory unlabeled bridge interpolations), (2) Stage 2 fits the Gaussian-mixture potential $v_\psi$ via unclipped discrete Girsanov importance sampling (supporting both frozen and learnable anchors), and (3) Inference rolls out closed-loop Euler–Maruyama trajectories (`use_stage1=False` recovers `HO-SDE (base)`).
- **Comparison baselines included**:
  - Discrete: `SinkhornEOT`, `CORAL`, `JDOT`, `StaticDJS`.
  - Continuous: `LightSB`, `LightSBM`, `DSBM` (Iterative Markovian Fitting), `TerminalPotentialSB` (`Terminal-V_h`), `AsymCESB` (`Asym-CE`), and unpinned `GuidedSDE` (`Guidance`, `DecayGuide`, `FK-Steering`).
- **Calibration, metrics, and experiment CLI**:
  - Label-free Kneedle $\lambda$ calibration (`calibrate_lambda_sinkhorn`, `select_lambda_kneedle`), transport/generative metrics (`CplAcc`, `BaryAcc`, `Flip`, `MargTV`, `SrcTV`, `ClsTV`, `LFD`, sliced $W_2$, `ESS/R`, paired-$t$, Holm–Bonferroni), and a unified experiment runner (`run_experiments.py`).

---

## 1. Installation

Python 3.10+ is required.

Core installation (`numpy` and `scipy` only — sufficient for `HOSinkhorn`, `FixedBasisHOSolver`, exact 1D/2D grid solvers, discrete baselines, and calibration):

```bash
pip install -e .
```

Include PyTorch for continuous `HOSDE` and continuous baselines:

```bash
pip install -e ".[torch]"
```

Verify your environment:

```bash
python run_experiments.py --check-env
```

---

## 2. Library Quickstart

### A. Discrete Matching, Kneedle Calibration, and Out-of-Sample Mapping (`HOSinkhorn`)

```python
import numpy as np
from hosb import (
    HOSinkhorn,
    HypothesisPotential,
    LinearClassifierHead,
    calibrate_lambda_sinkhorn,
    standardize_source_features,
)

# 1. Clean-domain (source-fitted) isotropic RMS standardization preserving linear-head logits identically
head = LinearClassifierHead(weight=W, bias=b, temperature=1.0)
X0_std, X1_std, head_std, mean_0, rms_0 = standardize_source_features(X0, X1, head)

# 2. Construct bounded two-term hypothesis potential V_h(x)
potential = HypothesisPotential(head=head_std, w_grad=0.5)

# 3. Label-free Kneedle calibration of lambda
calib = calibrate_lambda_sinkhorn(
    X0_std,
    X1_std,
    potential=potential,
    eps=0.5,
    lambda_grid=[0.0, 2.0, 5.0, 10.0, 20.0, 40.0],
)

# 4. Fit HO-Sinkhorn coupling and map unseen target queries out-of-sample
solver = HOSinkhorn(potential=potential, eps=0.5, lam=calib.selected_lambda, n_bridges=16, n_steps=16)
res = solver.fit(X0_std, X1_std)

X1_test_std = (X1_test - mean_0) / rms_0
oos = solver.transform(X1_test_std)
barycenters = oos.barycenters  # shape: (N_test, d)
```

For general nonlinear classifiers or arbitrary bounded spatial barriers, pass a callable directly:

```python
potential = HypothesisPotential(potential_fn=my_barrier_fn)
```

### B. Continuous Generative Trajectories (`HOSDE`, PyTorch)

```python
from hosb import HOSDE, HypothesisPotential, LinearClassifierHead

head = LinearClassifierHead(weight=W, bias=b, temperature=1.0)
potential = HypothesisPotential(head=head, w_grad=0.5)

# Set use_stage1=True for full two-stage Girsanov IS (HO-SDE),
# or use_stage1=False for HO-SDE (base) under moderate barriers.
model = HOSDE(
    dim=X0.shape[1],
    potential=potential,
    eps=0.5,
    lam=20.0,
    n_anchors=64,
    n_bridge_steps=12,
    use_stage1=True,
    use_lowrank_drift=True,  # confines Stage-1 drift to exact rank-r_W row space
)

history = model.fit(
    X0,
    X1,
    stage1_steps=120,
    stage1_interp_prob=0.5,  # mid-trajectory unlabeled bridge interpolations
    stage2_steps=300,
    stage2_alpha_l2=1e-4,
    batch_size=64,
    n_particles_train=4,
    learn_anchors=False,     # freeze target-initialized anchors r_m (set True to jointly update)
    grad_clip=8.0,
)

rollout = model.rollout(X0_test, n_steps=25, n_particles=6)
trajectories = rollout.trajectory  # shape: (n_steps + 1, N_test, d)
endpoints = rollout.endpoints      # shape: (N_test, d)
```

### C. Exact 1D / 2D Feynman–Kac Grid Reference

```python
from hosb import Exact2DFeynmanKacSolver, make_2d_curved_twin_lane

data = make_2d_curved_twin_lane(n_train=200, n_test=200)
exact = Exact2DFeynmanKacSolver(collocation=data.collocation, potential_fn=data.potential_fn, eps=0.75, n_steps=24)
res = exact.solve(data.x0_train, data.x1_train, lam=18.0)
traj, start_idx = exact.sample_trajectories(res, data.x0_train, data.x1_train, n_traj=200)
```

---

## 3. Running Standalone Examples & Full Experiment Suite

### Minimal Quickstart Examples

```bash
python examples/quickstart_ho_sinkhorn.py   # Pure NumPy/SciPy
python examples/quickstart_ho_sde.py        # PyTorch continuous trajectories
```

### Unified Experiment CLI (`run_experiments.py`)

List all 7 built-in experiment scripts:

```bash
python run_experiments.py --list
```

Run individual experiments (add `--quick` for a fast reduced run; results are saved as JSON in `outputs/` or `HOSB_OUTPUT_ROOT`):

```bash
# Pure NumPy/SciPy experiments
python run_experiments.py --exp barrier --quick         # High-dim curvature barrier (d=2..64)
python run_experiments.py --exp spectral_1d --quick     # 1D Strang-split spectral gap & DV bound
python run_experiments.py --exp sinkhorn --quick        # Fast rates & discrete baseline audit
python run_experiments.py --exp stress --quick          # Kneedle, bridge MC RMS, temp/rotation/OOD stress

# PyTorch continuous experiments
python run_experiments.py --exp twin_lane_2d --quick    # 2D Curved Twin-Lane exact vs continuous baselines
python run_experiments.py --exp latent_stress --quick   # 24D moderate, high-barrier repair, 80/20 shift, w_grad ablation
python run_experiments.py --exp lowrank_sde --quick     # 128D low-rank logit-subspace HO-SDE & ESS/R sweep

# Or run all discrete / continuous / full experiments at once:
python run_experiments.py --exp discrete --quick
python run_experiments.py --exp continuous --quick
python run_experiments.py --exp all --quick
```

For complete paper preprocessing recipes, synthetic benchmark definitions, exact per-benchmark hyperparameter tables, random-seed protocols, and matched baseline specifications (expanding the summary in Appendix E, Table 6 of the manuscript), see [docs/EXPERIMENT_CONFIGS.md](docs/EXPERIMENT_CONFIGS.md).

### Downloading Real Datasets & Preparing Feature Caches

No raw datasets or copyrighted images are stored in this repository. All synthetic/analytic benchmarks are generated on the fly with zero downloads, while all real-domain benchmarks are either **auto-downloaded** by [`scripts/prepare_datasets.py`](scripts/prepare_datasets.py) or accompanied by exact official download instructions:

| Benchmark | Acquisition Mode | Command / Source |
|---|---|---|
| 1D Spectral, 2D Curved Twin-Lane, Curved Shell ($d=2\dots 64$), 4D Doob SDE | Built-in (zero download) | `python run_experiments.py --exp all --quick` |
| **Colored-MNIST (24D Conv-VAE)** | **Auto-download** (`torchvision` MNIST) | `python scripts/prepare_datasets.py --dataset mnist_cmnist --extract-cache` |
| **CIFAR-10 & CIFAR-10-C (64D RN56)** | **Auto-download** (Toronto + Zenodo `2535967` + `torch.hub` RN56) | `python scripts/prepare_datasets.py --dataset cifar10c --extract-cache` |
| **CIFAR-100 & CIFAR-100-C (64D RN56)** | **Auto-download** (Toronto + Zenodo `3555552` + `torch.hub` RN56) | `python scripts/prepare_datasets.py --dataset cifar100c --extract-cache` |
| **ImageNet-R** | **Auto-download** (`people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar`) | `python scripts/prepare_datasets.py --dataset imagenet_r` |
| **ImageNet-C** | **Auto-download** (Zenodo `2235448`, ~20 GB per archive) | `python scripts/prepare_datasets.py --dataset imagenet_c --corruptions blur --confirm-large` |
| **ImageNet-1K (clean target/train)** | **Manual official download** (license-gated) | Register at https://www.image-net.org/download.php and place `val/` WNID subfolders (`python scripts/prepare_datasets.py --dataset imagenet1k` prints full steps) |
| **ViT-B/16 (768D) & SDXL + IP-Adapter-Plus (128D)** | **Auto-download** pretrained weights (`torchvision` / Hugging Face) + local ImageNet-1K | `python scripts/prepare_datasets.py --dataset imagenet_r --extract-cache --imagenet-root /path/to/imagenet/val` and `--dataset sdxl_10cls --extract-cache --imagenet-root /path/to/imagenet/val` |

Inspect all upstream URLs and options at any time:

```bash
python scripts/prepare_datasets.py --list
```

### Running on Prepared `.npz` Feature / Latent Caches

The `sinkhorn`, `latent_stress`, and `lowrank_sde` experiments accept `--cache-path path/to/cache.npz` (as produced by `scripts/prepare_datasets.py --extract-cache`, or your own `.npz`) containing:
- Required arrays: `x0_train` `(N0, d)`, `x1_train` `(N1, d)`, `head_weight` `(K, d)`, `head_bias` `(K,)`
- Optional arrays: `y0_train`, `y1_train`, `x0_test`, `y0_test`, `x1_test`, `y1_test`, `temperature`

Output and data directories can also be overridden via environment variables `HOSB_DATA_ROOT` and `HOSB_OUTPUT_ROOT`.

---

## 4. Running Tests

Works with either `pytest` or standard-library `unittest`:

```bash
pytest -v
# or without pytest:
python -m unittest discover -s tests -v
```

---

## 5. Repository Structure

```text
.
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── run_experiments.py                           # Unified CLI & environment self-check
├── scripts/
│   └── prepare_datasets.py                      # Auto-downloader, ImageNet-1K guide & .npz feature-cache builder
├── docs/
│   └── EXPERIMENT_CONFIGS.md                    # Preprocessing, architectures, optimizer & benchmark hyperparameters
├── src/
│   └── hosb/
│       ├── __init__.py                          # Top-level public API
│       ├── potential.py                         # LinearClassifierHead, HypothesisPotential (V_h), standardization
│       ├── exact_grid.py                        # Exact 1D Strang-split & 2D log-space Feynman-Kac solvers
│       ├── sinkhorn.py                          # HOSinkhorn (discrete solver) & FixedBasisHOSolver (L-BFGS)
│       ├── sde.py                               # HOSDE (continuous two-stage Girsanov IS solver, PyTorch)
│       ├── baselines.py                         # SinkhornEOT, CORAL, JDOT, StaticDJS, LightSB, LightSBM, DSBM, Terminal-V_h, Asym-CE, GuidedSDE
│       ├── calibration.py                       # Kneedle lambda calibration, metrics (CplAcc/BaryAcc/LFD/ClsTV/W2/ESS), paired tests
│       └── benchmarks.py                        # 1D/2D/high-dim benchmark generators & .npz feature cache loader
├── experiments/
│   ├── exp_highdim_barrier.py                   # High-dim curvature barrier scaling (concentric shells vs flat)
│   ├── exp_spectral_gap_1d.py                   # 1D exact Strang-split spectral-gap & DV perturbation audit
│   ├── exp_fast_rates_and_sinkhorn.py           # Finite-sample fast rates & discrete baseline comparison
│   ├── exp_calibration_and_stress.py            # Kneedle monotonicity, bridge MC RMS, temp/rotation/OOD stress
│   ├── exp_2d_continuous_is.py                  # 2D Curved Twin-Lane exact reference vs continuous baselines
│   ├── exp_latent_stress_and_ablation.py        # 24D latent stress tests, asymmetric shift & w_grad ablation
│   └── exp_lowrank_highdim_sde.py               # 128D low-rank logit-subspace HO-SDE & ESS/R sweep
├── examples/
│   ├── quickstart_ho_sinkhorn.py                # Minimal pure-NumPy/SciPy quickstart
│   └── quickstart_ho_sde.py                     # Minimal PyTorch continuous quickstart
└── tests/
    └── test_hosb.py                             # Unit tests covering core solvers, exact grids, baselines, and metrics
```
