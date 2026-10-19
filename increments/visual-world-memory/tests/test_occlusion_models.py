"""Effective-kernel, initialization, state-budget, and learning checks."""

import unittest

import torch

from fvm.models import state_nbytes
from fvm.occlusion_models import METHODS, build_occlusion_model


class OcclusionMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def model(self, method="fractional", **kwargs):
        cfg = {"world_size": 16, "patch_size": 8, "channels": 2, "modes": 4}
        cfg.update(kwargs)
        return build_occlusion_model(method, cfg)

    def test_effective_kernels_are_positive_and_unit_at_zero(self):
        for method in METHODS:
            with self.subTest(method=method):
                model = self.model(method)
                weights = model.spectrum_weights()
                kernel = model.impulse_kernel(torch.arange(97))
                self.assertTrue(bool((weights > 0).all()))
                self.assertAlmostEqual(weights.sum().item(), 1.0, places=6)
                self.assertAlmostEqual(kernel[0].item(), 1.0, places=6)
                self.assertTrue(bool((kernel > 0).all()))
                self.assertTrue(bool((kernel[1:] < kernel[:-1]).all()))
        model = self.model()
        target = (1 + torch.arange(97)).float().pow(-0.5)
        self.assertLess((model.impulse_kernel(torch.arange(97)) / target - 1).abs().max().item(), 0.03)

    def test_uniform_means_equal_effective_exponential_masses(self):
        model = self.model("uniform")
        ages = torch.arange(97)
        torch.testing.assert_close(model.spectrum_weights(), torch.full((4,), 0.25))
        expected = model.rho[:, None].pow(ages[None]).mean(0)
        torch.testing.assert_close(model.impulse_kernel(ages), expected)
        torch.manual_seed(18)
        fixed = self.model("uniform")
        torch.manual_seed(18)
        free = self.model("free_uniform")
        torch.testing.assert_close(fixed.impulse_kernel(ages), free.impulse_kernel(ages))

    def test_common_networks_have_identical_seeded_initialization(self):
        networks = []
        for method in ("fractional", "free", "uniform", "free_uniform"):
            torch.manual_seed(31)
            model = self.model(method)
            networks.append({key: value for key, value in model.state_dict().items()
                             if key.startswith(("writer.", "decoder."))})
        for candidate in networks[1:]:
            for key, expected in networks[0].items():
                self.assertTrue(torch.equal(expected, candidate[key]))

    def test_fractional_and_free_start_with_equal_predictions(self):
        torch.manual_seed(123)
        fixed = self.model()
        torch.manual_seed(123)
        free = self.model("free")
        first, second = fixed.init_state(2), free.init_state(2)
        for _ in range(5):
            patch = torch.rand(2, 1, 8, 8)
            action = torch.randint(-1, 2, (2, 2))
            first = fixed.advance(fixed.observe(first, patch), action)
            second = free.advance(free.observe(second, patch), action)
        for _ in range(12):
            action = torch.randint(-1, 2, (2, 2))
            first, second = fixed.advance(first, action), free.advance(second, action)
            torch.testing.assert_close(fixed.read(first), free.read(second), atol=2e-6, rtol=2e-6)

    def test_actual_state_budget_matches_single_matched(self):
        fractional = self.model()
        single = self.model("single")
        matched = self.model("single_matched")
        self.assertEqual(single.channels, 2)
        self.assertEqual(matched.channels, 11)
        self.assertEqual(single.modes, 1)
        self.assertEqual(matched.modes, 1)
        self.assertEqual(fractional.state_per_sample_bytes, matched.state_per_sample_bytes)
        self.assertEqual(fractional.state_per_sample_bytes, 4 * single.state_per_sample_bytes)
        for model in (fractional, single, matched):
            self.assertEqual(state_nbytes(model.init_state(3)), 3 * model.state_per_sample_bytes)

    def test_only_free_variants_learn_four_extra_kernel_logits(self):
        fixed_parameters = sum(p.numel() for p in self.model().parameters())
        for method in ("fractional", "uniform", "single", "single_matched"):
            model = self.model(method)
            self.assertIsNone(model.weight_logits)
            self.assertNotIn("weight_logits", dict(model.named_parameters()))
        for method in ("free", "free_uniform"):
            model = self.model(method)
            self.assertEqual(model.weight_logits.numel(), 4)
            self.assertEqual(sum(p.numel() for p in model.parameters()), fixed_parameters + 4)

    def test_free_kernel_receives_finite_nonzero_prediction_gradient(self):
        for method in ("free", "free_uniform"):
            with self.subTest(method=method):
                torch.manual_seed(31)
                model = self.model(method)
                state = model.init_state(2)
                for _ in range(4):
                    state = model.observe(state, torch.rand(2, 1, 8, 8))
                    state = model.advance(state, torch.randint(-1, 2, (2, 2)))
                losses = []
                for _ in range(5):
                    state = model.advance(state, torch.randint(-1, 2, (2, 2)))
                    prediction = model.read(state)
                    losses.append((prediction - torch.rand_like(prediction)).square().mean())
                torch.stack(losses).mean().backward()
                self.assertTrue(bool(torch.isfinite(model.weight_logits.grad).all()))
                self.assertGreater(model.weight_logits.grad.abs().sum().item(), 1e-9)
                self.assertGreater(model.writer[0].weight.grad.abs().sum().item(), 0)

    def test_unit_gain_is_identical_across_modes_and_preserves_old_state(self):
        for method in METHODS:
            model = self.model(method)
            state = model.init_state(1)
            patch = torch.rand(1, 1, 8, 8)
            updated = model.observe(state, patch)
            self.assertEqual(state["values"].abs().sum().item(), 0)
            self.assertEqual(state["evidence"].abs().sum().item(), 0)
            for mode in range(1, model.modes):
                self.assertTrue(torch.equal(updated["values"][:, 0], updated["values"][:, mode]))
                self.assertTrue(torch.equal(updated["evidence"][:, 0], updated["evidence"][:, mode]))
            evidence = updated["evidence"][0, 0, :, 0].sum(0)
            expected = torch.zeros(16, 16)
            expected[4:12, 4:12] = 1
            torch.testing.assert_close(evidence, expected)

    def test_scalar_timescales_are_selected_independently(self):
        cfg = {"single_timescale": 6.0, "matched_single_timescale": 32.0}
        single = self.model("single", **cfg)
        matched = self.model("single_matched", **cfg)
        torch.testing.assert_close(single.rho, torch.exp(torch.tensor([-1 / 6])))
        torch.testing.assert_close(matched.rho, torch.exp(torch.tensor([-1 / 32])))

    def test_state_remains_float32_under_autocast(self):
        model = self.model()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            state = model.observe(model.init_state(1), torch.rand(1, 1, 8, 8))
            state = model.advance(state, torch.tensor([[1, -1]]))
            prediction = model.read(state)
        self.assertTrue(all(tensor.dtype == torch.float32 for tensor in state.values()))
        self.assertTrue(bool(torch.isfinite(prediction).all()))


if __name__ == "__main__":
    unittest.main()
