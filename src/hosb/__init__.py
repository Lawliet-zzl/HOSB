"""Hypothesis-Oriented Schrodinger Bridges (HO-SB)."""

from .baselines import (
    AsymCESB,
    CORAL,
    DSBM,
    GuidedSDE,
    JDOT,
    LightSB,
    LightSBM,
    SinkhornEOT,
    StaticDJS,
    TerminalPotentialSB,
)
from .benchmarks import (
    TwinLane2DData,
    get_data_root,
    get_output_root,
    hypothesis_potential_1d,
    load_feature_cache,
    make_1d_two_block_support,
    make_2d_curved_twin_lane,
    make_corridor_latent_benchmark,
    make_gmm_shift,
)
from .calibration import (
    KneedleResult,
    calibrate_lambda_sinkhorn,
    class_marginal_tv,
    coupling_metrics,
    effective_sample_size_ratio,
    holm_bonferroni,
    latent_frechet_distance,
    paired_t_test,
    select_lambda_kneedle,
    sliced_wasserstein_2,
)
from .exact_grid import (
    Exact2DFeynmanKacSolver,
    Exact2DResult,
    coupling_spectral_gaps,
    donsker_varadhan_log_perturbation_bound,
    exact_log_tilted_kernel_1d,
    weighted_log_sinkhorn,
)
from .potential import (
    HypothesisPotential,
    LinearClassifierHead,
    default_grad_scale,
    standardize_source_features,
)
from .sde import HOSDE, HOSDERolloutResult, HOSDETrainHistory, make_torch_potential
from .sinkhorn import (
    FixedBasisHOSolver,
    FixedBasisResult,
    HOSinkhorn,
    HOSinkhornResult,
    OutOfSampleResult,
    estimate_log_kernel_matrix,
    log_domain_sinkhorn,
    sample_brownian_bridges,
)

__all__ = [
    # Potential & standardization
    "HypothesisPotential",
    "LinearClassifierHead",
    "default_grad_scale",
    "standardize_source_features",
    # Discrete HO-Sinkhorn & fixed-basis L-BFGS
    "HOSinkhorn",
    "HOSinkhornResult",
    "OutOfSampleResult",
    "FixedBasisHOSolver",
    "FixedBasisResult",
    "sample_brownian_bridges",
    "estimate_log_kernel_matrix",
    "log_domain_sinkhorn",
    # Exact 1D / 2D grid solvers & spectral diagnostics
    "Exact2DFeynmanKacSolver",
    "Exact2DResult",
    "exact_log_tilted_kernel_1d",
    "weighted_log_sinkhorn",
    "coupling_spectral_gaps",
    "donsker_varadhan_log_perturbation_bound",
    # Continuous HO-SDE
    "HOSDE",
    "HOSDETrainHistory",
    "HOSDERolloutResult",
    "make_torch_potential",
    # Baselines (discrete & continuous)
    "SinkhornEOT",
    "CORAL",
    "JDOT",
    "StaticDJS",
    "LightSB",
    "LightSBM",
    "DSBM",
    "TerminalPotentialSB",
    "AsymCESB",
    "GuidedSDE",
    # Calibration & metrics
    "KneedleResult",
    "select_lambda_kneedle",
    "calibrate_lambda_sinkhorn",
    "coupling_metrics",
    "effective_sample_size_ratio",
    "latent_frechet_distance",
    "class_marginal_tv",
    "sliced_wasserstein_2",
    "paired_t_test",
    "holm_bonferroni",
    # Benchmarks & loaders
    "TwinLane2DData",
    "get_data_root",
    "get_output_root",
    "make_1d_two_block_support",
    "hypothesis_potential_1d",
    "make_2d_curved_twin_lane",
    "make_gmm_shift",
    "make_corridor_latent_benchmark",
    "load_feature_cache",
]
