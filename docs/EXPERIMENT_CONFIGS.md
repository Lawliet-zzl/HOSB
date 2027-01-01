# Experiment Configurations and Implementation Details

This document records the complete preprocessing recipes, synthetic benchmark definitions, network architectures, optimization schedules, exact paper hyperparameter tables, random-seed protocols, and matched baseline specifications supporting the manuscript *Hypothesis-Oriented Schrödinger Bridges* (HO-SB) and the `hosb` library.

---

## 1. Feature Preprocessing and Potential Calibration

### Clean-Domain (Classifier-Domain) Isotropic RMS Standardization

In vision embedding spaces (CIFAR-10/100-C, ImageNet-R, ImageNet-C-200), both domains undergo strictly clean-domain (classifier-domain) isotropic RMS standardization using mean $\bar{z}_{\mathrm{cl}}$ and scalar RMS norm scale

$$\sigma_{\mathrm{cl},\mathrm{rms}} = \sqrt{\frac{1}{N}\sum_{i=1}^{N}\|z_{\mathrm{cl}}^{(i)} - \bar{z}_{\mathrm{cl}}\|_2^2}, \qquad x = \frac{z - \bar{z}_{\mathrm{cl}}}{\sigma_{\mathrm{cl},\mathrm{rms}}},$$

while linear classifier heads $(W_z, b_z)$ are rescaled identically to

$$W_x = \sigma_{\mathrm{cl},\mathrm{rms}} W_z, \qquad b_x = b_z + W_z \bar{z}_{\mathrm{cl}}.$$

This transformation preserves classifier logits identically ($W_x x + b_x \equiv W_z z + b_z$) with zero shifted-domain or target-label leakage regardless of transport direction. All vision splits are strictly disjoint with zero cross-domain overlap.

### Latent Encoders and Conditioning Projections

- **24D Colored-MNIST**: $64 \times 64$ images are encoded by a 4-stage convolutional VAE trained on unlabeled source and target images (zero target labels), paired with a frozen color-agnostic digit classifier.
- **128D SDXL**: Conditioning latents are formed by clean-domain (classifier-domain ImageNet-1K) PCA projection of the $16 \times 2048$ OpenCLIP Resampler tokens of SDXL + IP-Adapter-Plus onto $\mathbb{R}^{128}$, paired with a frozen 10-class linear head ($r_W = 10$, exact orthonormal row-space basis $Q_W \in \mathbb{R}^{128 \times 10}$).

### Gradient Sensitivity Scale $c_g$

For a linear head $W_x \in \mathbb{R}^{K \times d}$ with row $y$ denoted $(W_x)_y$ at temperature $\tau_{\mathrm{temp}} > 0$, `HypothesisPotential` sets the default gradient scale $c_g$ to

$$c_g = \frac{1}{8\tau_{\mathrm{temp}}^2 K(K - 1)} \sum_{y \ne y'} \|(W_x)_y - (W_x)_{y'}\|_2^2.$$

### Exact Low-Rank Subspace Projection

When $h_{\tau_{\mathrm{temp}}}(x) = \mathrm{softmax}((W_x x + b_x)/\tau_{\mathrm{temp}})$ has rank $r_W \le \min(K, d)$, `LinearClassifierHead` computes an orthonormal row-space basis $Q_W \in \mathbb{R}^{d \times r_W}$ and Gram factor $A_W \in \mathbb{R}^{K \times r_W}$ ($W_x W_x^\top = A_W A_W^\top$).

- In `HOSinkhorn`, Brownian bridges are sampled directly in $\mathbb{R}^{r_W}$, matching ambient bridge distributions identically at $\mathcal{O}(M_{\mathrm{mc}} L K r_W)$ cost per pair.
- In `HOSDE`, Stage-1 steering drift is parameterized as $b_\phi(x, s; r_m) = Q_W u_\phi(Q_W^\top x, s; Q_W^\top r_m)$, confining steering to $\operatorname{span}(Q_W)$ with zero approximation error on $V_h$ ($\max |V_h^{128\mathrm{D}} - V_h^{10\mathrm{D}}| < 10^{-6}$).

---

## 2. Solver Architectures and Optimization Schedules

### Discrete Solver (`HOSinkhorn`)

| Parameter | Paper Range / Default | Description |
|---|---|---|
| `eps` ($\varepsilon$) | `0.05` – `0.50` | Brownian reference diffusivity |
| `lam` ($\lambda$) | Selected via Kneedle or swept (`0` – `60`) | Spatial barrier weight |
| `w_grad` | `0.0` (synthetic), `0.5`–`1.0` (vision) | Input-gradient sensitivity term weight |
| `n_bridges` ($M_{\mathrm{mc}}$) | `16` (antithetic pairs; `256` for reference audits) | Monte Carlo bridges per source–target pair |
| `n_steps` ($L$) | `8` (Vision DV), `24` (1D Spectral); CLI default `16` | Midpoint quadrature nodes on $[0, 1]$ |
| `n_sinkhorn` ($T_{\mathrm{sk}}$) | $\le 250$ (double-precision `float64`) | Log-domain Sinkhorn iterations |
| Kneedle search grid | Coarse log/linear grid up to $\lambda_{\max} = 60$ (vision) or $50$ (SDXL) | Label-free elbow calibration (`calibrate_lambda_sinkhorn`) |

### Continuous Solver (`HOSDE`, PyTorch)

- **Stage-1 steering network (`SteeringDriftNet`)**: 2-layer `128`-unit SiLU MLP (`96`-unit on the paper 2D Twin-Lane suite; configurable via `drift_hidden_dim`) conditioned on $(x_{\mathrm{proj}}, r_{m,\mathrm{proj}}, s)$ (and on $s_m$ when mixture widths vary) with bounded `tanh` output ($\|b_\phi\|_2 \le B_b$).
- **Stage-1 training**: Adam optimizer with cosine learning-rate decay, gradient-norm clipping (`grad_clip = 8.0` on Colored-MNIST and SDXL; `10.0` in Stage 1 and `25.0` in Stage 2 on 2D Twin-Lane), and `50%` mid-trajectory unlabeled bridge interpolations (`stage1_interp_prob = 0.5`).
- **Stage-2 mixture potential**: $M$-component isotropic Gaussian mixture initialized from unlabeled target samples; scales clamped to $[s_{\min}, s_{\max}]$ with $L \ge \lceil \varepsilon / s_{\min}^2 \rceil$; unclipped discrete Girsanov weights with antithetic pairing for even $R_{\mathrm{tr}}$; Adam with cosine annealing and $\ell_2$ log-weight regularization `stage2_alpha_l2 = 1e-4` (zero-mean centering on 2D).
- **Batch sizes & anchor policy**: Batch sizes are `192` in Stage 1, `64` for standard `LightSB`, `48` for Colored-MNIST `HO-SDE (base)`, and `32` for SDXL `HO-SDE (base)` and Stage-2 `HO-SDE` (evaluating the top-`48` of $M = 96$ nearest anchors per step in Colored-MNIST Stage 2). `learn_anchors=False` freezes target-initialized anchors $r_m$ (2D Twin-Lane and 128D SDXL); `learn_anchors=True` jointly updates $(\alpha_m, r_m, s_m)$ (24D Colored-MNIST).
- **Inference rollout & complexity**: $S$ Euler–Maruyama steps with $R_{\mathrm{inf}}$ shared-noise controlled particles per step (`use_stage1=False` recovers `HO-SDE (base)`). Training scales as $\mathcal{O}(T_{\mathrm{tr}} N_{\mathrm{b}} M R_{\mathrm{tr}} L)$ and inference performs $S M R_{\mathrm{inf}} L$ inner-step barrier evaluations per rollout, whereas `LightSB` performs $S M$ closed-form mixture evaluations per rollout with zero barrier queries, `FK-Steering` performs $8 S$ particle barrier evaluations per rollout, and `2D GSBM` trains over `6` alternating outer rounds.

---

## 3. Analytic Synthetic Benchmark Definitions

1. **Curved Hyperspherical Shell (Section 3.3, Figure 3)**: Concentric boundary sphere $\Sigma = \{\|x\|_2 = R_b\}$ with $R_b = 1.0$, barrier half-width $\delta_b = 0.20$, $\varepsilon = 0.25$, $v_0 = 1.0$ ($4c_\varepsilon = 1.131$), solved across $d \in \{2, \dots, 64\}$ by the exact 1D radial PDE $\partial_t u = \frac{\varepsilon}{2}(u_{rr} + \frac{d-1}{r} u_r) - \lambda V(r) u$ against flat $\kappa_\Sigma = 0$ controls, with interior crossing probabilities estimated via unbiased guided sequential Monte Carlo.
2. **1D Two-Block Four-Submode (Section 4.3, Figure 5)**: Reflection-symmetric support $[-1.42, -0.38] \cup [0.38, 1.42]$ ($64$ grid nodes) with bimodal within-block density centered at $\pm 0.65, \pm 1.15$ ($\sigma = 0.14$), linear binary softmax barrier ($\alpha_{\mathrm{cls}} = 4.0$, $w_{\mathrm{grad}} = 0$), $\varepsilon = 0.50$, and double-precision Strang-split exact kernel ($M_{\mathrm{mc}} = 16, L = 24$ for noisy DV audits).
3. **2D Curved Twin-Lane (Section 5.3, Figures 1 and 6, Table 7)**: Concentric semicircular lanes at outer radius $2.25$ and inner radius $0.95$.
   - *Paper suite*: radial Gaussian noise `0.14`, $N_{\mathrm{tr}} = 400$ per domain ($5 \times 400 = 2{,}000$ evaluation paths), frozen source-trained 64-unit 2D MLP classifier ($\tau_{\mathrm{temp}} = 1.6, w_{\mathrm{grad}} = 0.08$, ridge near $r = 1.60$), $\varepsilon = 0.75$; exact reference via double-precision $45 \times 29$ log-grid propagation ($L = 30$); continuous `HO-SDE` uses $M = 400$ frozen anchors, $R_{\mathrm{tr}}/R_{\mathrm{inf}} = 4/6$, $L = 8$ during training, $S = 30$ rollout steps, and Stage-1/2 steps `800/500`.
   - *Lightweight standalone CLI preset (`benchmarks.py`)*: radial noise `0.12` with analytic radial classifier $p_0(x) = \mathrm{sigmoid}(5.0(\|x\|_2 - 1.60))$.
4. **4D Doob SDE Inference Audit (Section 5.3, Figure 7)**: $d = 4$, $\varepsilon = 0.40$, $\lambda = 6.0$, smooth 4-class linear softmax barrier ($w_{\mathrm{grad}} = 0$), fixed $M = 16$ isotropic mixture ($s_m \equiv 0.35$, $L = 8$), antithetic shared-noise rollouts over $R_{\mathrm{inf}} \in [2, 64]$ and $S \in [5, 80]$.

---

## 4. Paper Benchmark Hyperparameter Summary

All multi-seed paper suites follow the zero-target-label protocol across three fixed random seeds—`{42, 123, 2027}` for Vision DV and `{42, 43, 44}` for Colored-MNIST and SDXL—reporting unbiased sample standard deviations (SD), while the ViT-B/16 trajectory diagnostic (Figure 8) evaluates seed `42` across `200` unseen pairs with half across-pair SD shading. Abbreviations: $R = R_{\mathrm{tr}}/R_{\mathrm{inf}}$ denotes training/inference particle budgets; Stage-1/2 step pairs use cosine-annealed Adam.

| Benchmark Suite | Dim ($d$) / $K$ | Pool ($N_{\mathrm{tr}}$ / $N_{\mathrm{ev}}$) | $\varepsilon$ | $\lambda$ / $w_{\mathrm{grad}}$ | Bridge / Rollout | Solver | Anchors / Optimization |
|---|---|---|---|---|---|---|---|
| Curved Shell (Sec. 3.3) | `2–64` / `2` | Exact PDE | `0.25` | Sweep / `0.0` | Radial PDE + SMC | Exact | $R_b = 1.0, \delta_b = 0.20, v_0 = 1.0$ |
| 1D Spectral (Sec. 4.3) | `1` / `2` | $\le 2 \times 10^6$ (`20–120` seeds) | `0.50` | `0–20` / `0.0` | $M_{\mathrm{mc}} = 16, L = 24$ | `HO-Sinkhorn` | $T_{\mathrm{sk}} \le 250$ (`float64`) |
| Vision DV (Sec. 4.3) | `64–768` / `10–200` | `596–1000` / disjoint | `0.05–0.12` | `12–15` / `0.5–1.0`\* | $M_{\mathrm{mc}} \in \{4, 8, 16, 32, 64\}, L = 8$ | `HO-Sinkhorn` | vs. `256`-bridge ref. |
| 2D Twin-Lane (Sec. 5.3) | `2` / `2` | `400` / `2000` paths | `0.75` | `120, 240` / `0.08` | $R = 4/6, L = 8, S = 30$ | `HO-SDE` | $M = 400$, frozen $r_m$; `800/500` steps; grid $L = 30$ |
| 4D Doob SDE (Sec. 5.3) | `4` / `4` | Fixed $v_\psi$ ($M = 16$) | `0.40` | `6.0` / `0.0` | $R_{\mathrm{inf}} \in [2, 64], S \in [5, 80]$ | Doob EM | $s_m \equiv 0.35, L = 8$ |
| ViT-B/16 (Sec. 6.2) | `768` / `200` | `1000` / `200` pairs | `0.05` | `12.0` / `1.0` | $S = 20$, `32` cond. bridges | `HO-SDE (base)` | $M = 128$ ($L = 8, M_{\mathrm{mc}} = 16$); clean RMS |
| Colored-MNIST (Sec. 6.3) | `24` / `10` | `2500` / `1000` | `0.08` | `22, 55` / `0.5` | $R \in \{2/2, 4/4\}, L = 6, S = 30$ | `HO-SDE` | $M = 96$, learn $r_m$; `360/450` steps |
| SDXL (Sec. 6.4) | `128` ($r_W = 10$) / `10` | Task A: `600/200`; Task B: `64/46`\*\* | `0.02` | `20, 35` / `0.5` | $R = 4/6, L = 5, S = 36$ | `HO-SDE` | $M = 300$ (clean IN-1K), frozen $r_m$; `400/320` steps |

\* Vision DV uses $w_{\mathrm{grad}} = 0.5$ (CIFAR-10-C), $0.8$ (CIFAR-100-C), and $1.0$ (ImageNet-R, ImageNet-C-200); barrier ablations over $w_{\mathrm{grad}}$ on Colored-MNIST and SDXL appear in Table 8 of Appendix E.  
\*\* SDXL decodes `40` test images per seed in Table 4 (`100` on expanded Task A with two-sided paired $t$-tests over per-image 3-seed means, and `30` per seed across six timesteps for Task B mid-trajectory curves in Figure 12(c)); `Pool` lists shifted-source splits while both tasks share the clean ImageNet-1K target pool supplying the $M = 300$ frozen anchors.

---

## 5. Comparison Baseline Specifications

All baselines are evaluated under matched batch sizes, diffusivities, and zero-target-label protocols:

| Baseline Family | Method | Formulation and Matched Evaluation Budget |
|---|---|---|
| **Untilted Bridges** | `Std LightSB` (Korotin et al., 2024) | $\lambda = 0$ Gaussian-mixture semi-dual with matched $(M, \varepsilon, S)$ and Adam schedule. |
| | `LightSB-M` (Gushchin et al., 2024) | Single-round bridge-matching neural drift from the fitted `LightSB` coupling (24D Colored-MNIST). |
| | `DSBM` (Shi et al., 2023) | 4-round Iterative Markovian Fitting (`IMF-4`) with matched MLP drift and batch size (24D Colored-MNIST). |
| **Endpoint-Only** | `Static-D_JS` | Pairwise endpoint Jensen–Shannon penalty $\lambda D_{\mathrm{JS}}(h(x_0), h(x_1))$ with unweighted interior bridges. |
| | `Asym-CE` | Asymmetric endpoint cross-entropy reweighting on the semi-dual mixture with unweighted interior bridges. |
| | `Terminal-V_h` | Terminal-only barrier $\lambda V_h(X_1)$ testing gauge invariance at matched $(M, \lambda)$. |
| **Unpinned Steering** | `Guidance` (Dhariwal & Nichol, 2021) | Adds $-\eta \nabla_x V_h(X_t)$ to the `Std LightSB` rollout drift without re-enforcing $\mathbb{P}_1 = \mu_1$. |
| | `DecayGuide` | Linearly time-decaying classifier guidance $-\eta(1 - t) \nabla_x V_h(X_t)$ on the `Std LightSB` drift. |
| | `FK-Steering` (Singhal et al., 2025) | Inference-time Feynman–Kac particle resampling ($R = 8$) on the `Std LightSB` rollout without bilateral pinning. |
| **Multi-Round Cost** | `2D GSBM` (Liu et al., 2024) | 6-round alternating neural SDE/spline bridge matching with matched state cost $\lambda V_h$ (2D Twin-Lane). |

---

## 6. Standalone Repository CLI Mapping (`run_experiments.py`)

| CLI Flag (`--exp ...`) | Script | Built-in Standalone Scope |
|---|---|---|
| `barrier` | `experiments/exp_highdim_barrier.py` | Curved hyperspherical shell vs. flat control ($d \in \{2, \dots, 64\}$) |
| `spectral_1d` | `experiments/exp_spectral_gap_1d.py` | 1D Strang-split exact kernel, spectral gap & DV bound tightness |
| `sinkhorn` | `experiments/exp_fast_rates_and_sinkhorn.py` | Synthetic GMMs or external `.npz` vision embeddings (`HOSinkhorn`, baselines) |
| `stress` | `experiments/exp_calibration_and_stress.py` | Kneedle calibration, antithetic bridge MC, temperature/label-shift/OOD stress |
| `twin_lane_2d` | `experiments/exp_2d_continuous_is.py` | 2D Curved Twin-Lane exact grid vs. continuous baselines & `HOSDE` |
| `latent_stress` | `experiments/exp_latent_stress_and_ablation.py` | 24D moderate, high-barrier repair, 80/20 shift, and $w_{\mathrm{grad}}$ ablation |
| `lowrank_sde` | `experiments/exp_lowrank_highdim_sde.py` | 128D low-rank logit-subspace `HOSDE`, `ESS/R` sweep, and paired-$t$ audit |

---

## 7. Dataset Acquisition and Custom Latent Cache Format

No raw datasets or copyrighted images are redistributed in this repository. Use `scripts/prepare_datasets.py` to inspect upstream URLs (`--list`), automatically download freely redistributable benchmarks (MNIST, CIFAR-10/100, CIFAR-10-C, CIFAR-100-C, ImageNet-R, ImageNet-C) and pretrained backbones (`chenyaofo/pytorch-cifar-models` RN56, `torchvision` ViT-B/16 & RN50, Hugging Face `stabilityai/stable-diffusion-xl-base-1.0` & `h94/IP-Adapter`), or view manual download instructions for license-gated ImageNet-1K (`--dataset imagenet1k`, https://www.image-net.org/download.php).

For running on external vision representations, Conv-VAE latents, or diffusion conditioning latents (either generated by `scripts/prepare_datasets.py --extract-cache` or prepared externally), save a compressed `.npz` archive and pass `--cache-path path/to/cache.npz` to `sinkhorn`, `latent_stress`, or `lowrank_sde`:

- **Required keys**: `x0_train` `(N0, d)`, `x1_train` `(N1, d)`, `head_weight` `(K, d)`, `head_bias` `(K,)`.
- **Optional evaluation keys** (post-hoc metrics only, never used in training or calibration): `y0_train`, `y1_train`, `x0_test`, `y0_test`, `x1_test`, `y1_test`, `temperature`.
- **Multi-seed protocol**: All CLI scripts accept `--seed <int>` and report unbiased sample standard deviations across seeds.
