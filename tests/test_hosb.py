"""Comprehensive unit tests for Hypothesis-Oriented Schrodinger Bridges (hosb).

Compatible with both `pytest -v` and `python -m unittest discover -s tests -v`.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

# Allow running tests directly from repo root without editable install
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np

from hosb import (
    AsymCESB,
    CORAL,
    DSBM,
    Exact2DFeynmanKacSolver,
    FixedBasisHOSolver,
    GuidedSDE,
    HOSDE,
    HOSinkhorn,
    HypothesisPotential,
    JDOT,
    LightSB,
    LightSBM,
    LinearClassifierHead,
    SinkhornEOT,
    StaticDJS,
    TerminalPotentialSB,
    calibrate_lambda_sinkhorn,
    class_marginal_tv,
    coupling_metrics,
    coupling_spectral_gaps,
    donsker_varadhan_log_perturbation_bound,
    effective_sample_size_ratio,
    exact_log_tilted_kernel_1d,
    holm_bonferroni,
    hypothesis_potential_1d,
    latent_frechet_distance,
    make_1d_two_block_support,
    make_2d_curved_twin_lane,
    make_torch_potential,
    paired_t_test,
    select_lambda_kneedle,
    sliced_wasserstein_2,
    standardize_source_features,
    weighted_log_sinkhorn,
)
from hosb.sde import _HAS_TORCH


def _make_toy_linear_problem(n: int = 30, dim: int = 12, k: int = 3, seed: int = 0):
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 1.0, size=(k, dim))
    b = rng.normal(0.0, 0.2, size=(k,))
    head = LinearClassifierHead(weight=w, bias=b, temperature=1.2)
    x0 = rng.normal(-0.8, 0.5, size=(n, dim))
    x1 = rng.normal(0.8, 0.5, size=(n, dim))
    return x0, x1, head


class TestHOSB(unittest.TestCase):
    def test_linear_head_lowrank_factorization_and_grad_exactness(self) -> None:
        rng = np.random.default_rng(42)
        dim, k = 32, 4
        w = rng.normal(0.0, 1.0, size=(k, dim))
        b = rng.normal(0.0, 0.3, size=(k,))
        tau = 1.5
        head = LinearClassifierHead(weight=w, bias=b, temperature=tau)

        np.testing.assert_allclose(head.a_w @ head.a_w.T, w @ w.T, atol=1e-10)
        np.testing.assert_allclose(head.q_w.T @ head.q_w, np.eye(head.rank), atol=1e-10)

        x = rng.normal(size=(5, dim))
        probs = head.probs(x)
        grad_sq_lowrank = head.grad_frobenius_sq_from_probs(probs)

        eps_fd = 1e-6
        grad_sq_fd = np.zeros(5, dtype=np.float64)
        for idx in range(5):
            jac = np.zeros((k, dim), dtype=np.float64)
            for j in range(dim):
                e = np.zeros(dim)
                e[j] = eps_fd
                jac[:, j] = (head.probs(x[idx] + e) - head.probs(x[idx] - e)) / (2.0 * eps_fd)
            grad_sq_fd[idx] = np.sum(jac * jac)

        np.testing.assert_allclose(grad_sq_lowrank, grad_sq_fd, rtol=1e-5, atol=1e-7)

    def test_standardize_source_features_preserves_logits(self) -> None:
        x0, x1, head = _make_toy_linear_problem(n=40, dim=10, k=4, seed=1)
        x0_s, x1_s, head_s, mean_0, rms_0 = standardize_source_features(x0, x1, head)
        assert head_s is not None
        np.testing.assert_allclose(np.mean(x0_s, axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(np.mean(np.sum(x0_s * x0_s, axis=1)), 1.0, atol=1e-12)
        np.testing.assert_allclose(head_s.logits(x0_s), head.logits(x0), atol=1e-11)
        np.testing.assert_allclose(head_s.logits(x1_s), head.logits(x1), atol=1e-11)
        self.assertGreater(rms_0, 0.0)
        self.assertEqual(mean_0.shape, (10,))

    def test_potential_bounds_and_ambient_vs_lowrank_consistency(self) -> None:
        from hosb.sinkhorn import sample_brownian_bridges

        x0, x1, head = _make_toy_linear_problem(n=16, dim=12, k=3, seed=2)
        pot_lr = HypothesisPotential(head=head, w_grad=0.5)
        vals = pot_lr(x0)
        self.assertTrue(bool(np.all(vals >= 0.0)))
        self.assertTrue(bool(np.all(vals <= pot_lr.max_value + 1e-12)))

        _, br_amb = sample_brownian_bridges(32, 12, head.dim, np.random.default_rng(0))
        amb_logit_noise = np.einsum("mld,kd->mlk", br_amb, head.weight)
        lr_logit_noise = np.einsum("mlr,kr->mlk", br_amb @ head.q_w, head.a_w)
        np.testing.assert_allclose(lr_logit_noise, amb_logit_noise, atol=1e-12)

        pot_amb = HypothesisPotential(potential_fn=lambda x: pot_lr(x))
        s_lr = HOSinkhorn(pot_lr, eps=0.6, lam=3.0, n_bridges=512, n_steps=12, seed=0)
        s_amb = HOSinkhorn(pot_amb, eps=0.6, lam=3.0, n_bridges=512, n_steps=12, seed=1)
        r_lr = s_lr.fit(x0[:6], x1[:6])
        r_amb = s_amb.fit(x0[:6], x1[:6])
        np.testing.assert_allclose(r_lr.log_kernel, r_amb.log_kernel, atol=0.12)

    def test_ho_sinkhorn_marginals_monotonicity_and_oos(self) -> None:
        x0, x1, head = _make_toy_linear_problem(n=24, dim=8, k=3, seed=3)
        pot = HypothesisPotential(head=head, w_grad=0.5)

        res0 = HOSinkhorn(pot, eps=0.5, lam=0.0, n_bridges=16, n_steps=12, seed=0).fit(x0, x1)
        solver = HOSinkhorn(pot, eps=0.5, lam=15.0, n_bridges=16, n_steps=12, seed=0)
        res1 = solver.fit(x0, x1)

        self.assertLess(res1.marginal_tv, 1e-7)
        np.testing.assert_allclose(np.sum(res1.coupling, axis=0), 1.0 / len(x1), atol=1e-7)
        np.testing.assert_allclose(np.sum(res1.coupling, axis=1), 1.0 / len(x0), atol=1e-7)
        np.testing.assert_allclose(np.mean(res1.g_potential), 0.0, atol=1e-12)
        self.assertLessEqual(res1.expected_path_potential, res0.expected_path_potential + 1e-6)

        oos = solver.transform(x1[:5], seed=99)
        self.assertEqual(oos.g_ext.shape, (5,))
        self.assertEqual(oos.backward_weights.shape, (len(x0), 5))
        self.assertEqual(oos.barycenters.shape, (5, x0.shape[1]))
        np.testing.assert_allclose(np.sum(oos.backward_weights, axis=0), 1.0, atol=1e-12)

    def test_exact_1d_and_2d_feynman_kac_solvers(self) -> None:
        # 1D Strang-split spectral gap shrinks as lambda increases while gamma_in stays O(1)
        x_grid, w_pop, labels = make_1d_two_block_support(n_per_block=12)
        lk0 = exact_log_tilted_kernel_1d(x_grid, hypothesis_potential_1d, eps=0.5, lam=0.0, n_steps=16, n_space=161)
        lk1 = exact_log_tilted_kernel_1d(x_grid, hypothesis_potential_1d, eps=0.5, lam=10.0, n_steps=16, n_space=161)
        _, _, pi0 = weighted_log_sinkhorn(lk0, w_pop, w_pop)
        _, _, pi1 = weighted_log_sinkhorn(lk1, w_pop, w_pop)
        g0 = coupling_spectral_gaps(pi0, cls_labels=labels)
        g1 = coupling_spectral_gaps(pi1, cls_labels=labels)
        self.assertLess(g1["gamma_star"], g0["gamma_star"])
        self.assertGreater(g1["gamma_in"], 0.1)

        # Unconditional DV bound check
        j_log = donsker_varadhan_log_perturbation_bound(lk1, lk1 + 0.05 * np.eye(len(x_grid)), pi1)
        self.assertGreaterEqual(j_log, 0.0)

        # 2D exact Feynman-Kac solver on Curved Twin-Lane
        d2 = make_2d_curved_twin_lane(n_train=30, n_test=20, seed=0)
        ex2 = Exact2DFeynmanKacSolver(d2.collocation, d2.potential_fn, eps=0.75, n_steps=10)
        res2 = ex2.solve(d2.x0_train, d2.x1_train, lam=12.0, max_sinkhorn_iter=150)
        self.assertLess(res2.marginal_tv, 1e-6)
        traj, idx = ex2.sample_trajectories(res2, d2.x0_train, d2.x1_train, n_traj=20, seed=0)
        self.assertEqual(traj.shape, (11, 20, 2))
        self.assertEqual(idx.shape, (20,))

    def test_discrete_baselines_and_metrics(self) -> None:
        x0, x1, head = _make_toy_linear_problem(n=24, dim=6, k=3, seed=4)
        pot = HypothesisPotential(head=head, w_grad=0.5)
        y0 = head.predict(x0)
        y1 = head.predict(x1)

        # Fixed-basis L-BFGS
        fb = FixedBasisHOSolver(pot, eps=0.6, lam=8.0, n_basis=12, seed=0).fit(x0, x1)
        np.testing.assert_allclose(np.sum(fb.coupling, axis=1), 1.0 / 24.0, atol=1e-10)

        # Discrete baselines
        eot = SinkhornEOT(eps=0.6)
        pi_eot = eot.fit(x0, x1)
        self.assertEqual(eot.transform_barycenters(x1[:4]).shape, (4, 6))
        self.assertLess(coupling_metrics(pi_eot, y0, y1, h_x0=head.probs(x0), y0_true=y0)["marg_tv"], 1e-7)

        sdjs = StaticDJS(prob_fn=head.probs, eps=0.6, lam_js=5.0)
        pi_js = sdjs.fit(x0, x1)
        self.assertEqual(sdjs.transform_barycenters(x1[:4]).shape, (4, 6))
        self.assertAlmostEqual(float(pi_js.sum()), 1.0, places=6)

        pi_jdot = JDOT(prob_fn=head.probs, eps=0.6, beta_cls=1.0).fit(x0, y0, x1)
        self.assertAlmostEqual(float(pi_jdot.sum()), 1.0, places=6)

        coral_x = CORAL().fit(x0, x1).transform(x1)
        self.assertEqual(coral_x.shape, x1.shape)

        # Calibration & metric utilities
        kr = select_lambda_kneedle([0.0, 2.0, 5.0, 10.0, 20.0], [0.5, 0.25, 0.14, 0.10, 0.085])
        self.assertIn(kr.selected_lambda, (5.0, 10.0))
        cal = calibrate_lambda_sinkhorn(x0, x1, pot, eps=0.6, lambda_grid=[0.0, 5.0, 15.0], n_bridges=8, n_steps=8)
        self.assertIn(cal.selected_lambda, (0.0, 5.0, 15.0))
        np.testing.assert_allclose(effective_sample_size_ratio(np.zeros((3, 8))), 1.0, atol=1e-12)
        self.assertGreaterEqual(latent_frechet_distance(x0, x1), 0.0)
        self.assertGreaterEqual(sliced_wasserstein_2(x0, x1), 0.0)
        self.assertTrue(0.0 <= class_marginal_tv(y0, y1, num_classes=3) <= 1.0)
        pt = paired_t_test([0.8, 0.9, 0.85], [0.6, 0.65, 0.62])
        self.assertGreater(pt["mean_diff"], 0.0)
        adj = holm_bonferroni([0.01, 0.04, 0.20])
        self.assertTrue(bool(np.all((adj >= 0.0) & (adj <= 1.0))))

    @unittest.skipUnless(_HAS_TORCH, "PyTorch not installed")
    def test_ho_sde_and_continuous_baselines(self) -> None:
        import torch

        x0, x1, head = _make_toy_linear_problem(n=24, dim=8, k=3, seed=5)
        pot = HypothesisPotential(head=head, w_grad=0.5)

        # HO-SDE (base and 2-stage low-rank IS)
        for use_stage1 in (False, True):
            model = HOSDE(
                dim=8,
                potential=pot,
                eps=0.5,
                lam=8.0,
                n_anchors=8,
                n_bridge_steps=6,
                use_stage1=use_stage1,
                drift_hidden_dim=32,
                use_lowrank_drift=True,
                device="cpu",
                seed=0,
            )
            hist = model.fit(
                x0,
                x1,
                stage1_steps=8 if use_stage1 else 0,
                stage2_steps=10,
                batch_size=12,
                n_particles_train=4,
                anchor_chunk_size=4,
            )
            self.assertEqual(len(hist.stage2_losses), 10)
            self.assertTrue(bool(np.all(np.isfinite(hist.stage2_losses))))

            if use_stage1:
                assert model.drift_net is not None
                xt = torch.randn(4, 8)
                rt = torch.randn(4, 8)
                st = torch.tensor(0.3)
                b_out = model.drift_net(xt, st, rt)
                qw = torch.as_tensor(head.q_w, dtype=b_out.dtype)
                torch.testing.assert_close(b_out, (b_out @ qw) @ qw.T, atol=1e-5, rtol=1e-5)

            roll = model.rollout(x0[:6], n_steps=6, n_particles=4, anchor_chunk_size=4, seed=1)
            self.assertEqual(roll.trajectory.shape, (7, 6, 8))
            self.assertTrue(bool(np.all(np.isfinite(roll.trajectory))))

        # Frozen-anchor Stage 2 + mid-trajectory Stage-1 bridge interpolations
        frozen_model = HOSDE(
            dim=8,
            potential=pot,
            eps=0.5,
            lam=8.0,
            n_anchors=8,
            n_bridge_steps=6,
            use_stage1=True,
            drift_hidden_dim=32,
            use_lowrank_drift=True,
            device="cpu",
            seed=0,
        )
        hist_f = frozen_model.fit(
            x0,
            x1,
            stage1_steps=8,
            stage1_interp_prob=0.5,
            stage2_steps=10,
            stage2_alpha_l2=1e-4,
            batch_size=12,
            n_particles_train=4,
            learn_anchors=False,
            anchor_chunk_size=4,
            grad_clip=8.0,
        )
        assert frozen_model.mixture is not None
        self.assertFalse(frozen_model.mixture.anchors.requires_grad)
        self.assertTrue(bool(np.all(np.isfinite(hist_f.stage1_losses))))
        self.assertTrue(bool(np.all(np.isfinite(hist_f.stage2_losses))))

        # Continuous baselines: LightSB, GuidedSDE (constant/decay/fk), TerminalPotentialSB, AsymCESB, LightSBM, DSBM
        lsb = LightSB(dim=8, eps=0.5, n_anchors=8, device="cpu", seed=0)
        lsb.fit(x0, x1, steps=10, batch_size=12)
        v_torch, _ = make_torch_potential(pot, lsb.device, lsb.dtype)
        self.assertEqual(lsb.rollout(x0[:4], n_steps=5, torch_potential_fn=v_torch).trajectory.shape, (6, 4, 8))

        for mode in ("constant", "decay", "fk"):
            gd = GuidedSDE(lsb, torch_potential_fn=v_torch, mode=mode, guidance_scale=2.0)
            self.assertEqual(gd.rollout(x0[:4], n_steps=5, n_particles=4, seed=0).trajectory.shape, (6, 4, 8))

        term = TerminalPotentialSB(dim=8, potential=pot, eps=0.5, lam=5.0, n_anchors=8, device="cpu", seed=0)
        term.fit(x0, x1, steps=10, batch_size=12)
        self.assertEqual(term.rollout(x0[:4], n_steps=5, torch_potential_fn=v_torch).trajectory.shape, (6, 4, 8))

        ace = AsymCESB(dim=8, head=head, eps=0.5, lam_ce=2.0, n_anchors=8, device="cpu", seed=0)
        ace.fit(x0, x1, steps=10, batch_size=12)
        self.assertEqual(ace.rollout(x0[:4], n_steps=5, torch_potential_fn=v_torch).trajectory.shape, (6, 4, 8))

        lbm = LightSBM(dim=8, eps=0.5, hidden_dim=32, device="cpu", seed=0)
        lbm.fit(x0, x1, steps=10, batch_size=12)
        self.assertEqual(lbm.rollout(x0[:4], n_steps=5, torch_potential_fn=v_torch).trajectory.shape, (6, 4, 8))

        dsbm = DSBM(dim=8, eps=0.5, n_imf_rounds=2, hidden_dim=32, device="cpu", seed=0)
        dsbm.fit(x0, x1, steps_per_round=8, batch_size=12)
        self.assertEqual(dsbm.rollout(x0[:4], n_steps=5, torch_potential_fn=v_torch).trajectory.shape, (6, 4, 8))

    def test_prepare_datasets_cli(self) -> None:
        import io
        import importlib.util
        from contextlib import redirect_stdout

        script_path = Path(__file__).resolve().parents[1] / "scripts" / "prepare_datasets.py"
        self.assertTrue(script_path.exists())
        spec = importlib.util.spec_from_file_location("prepare_datasets", script_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        self.assertEqual(len(mod.ICONIC_10_CLASSES), 10)
        buf = io.StringIO()
        with redirect_stdout(buf):
            mod.main(["--list"])
            mod.main(["--dataset", "imagenet1k"])
            mod.main(["--dataset", "imagenet_c", "--corruptions", "blur"])
            mod.main(["--dataset", "sdxl_10cls"])
        out = buf.getvalue()
        self.assertIn("zenodo.org/records/2535967", out)
        self.assertIn("image-net.org/download.php", out)
        self.assertIn("--confirm-large", out)
        self.assertIn("stabilityai/stable-diffusion-xl-base-1.0", out)


if __name__ == "__main__":
    unittest.main()
