"""Gradient, state, and kernel checks for the visual-memory pilot."""

import unittest

import torch

from fvm.models import build_model, state_detach, state_nbytes


class VisualMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def model(self, name="fractional_aligned", **kwargs):
        return build_model(name, world_size=16, patch_size=8, channels=2, **kwargs)

    def test_persistent_overwrites_only_visible_area(self):
        model = self.model("persistent_aligned")
        state = model.init_state(2)
        state["values"].fill_(0.75)
        state["evidence"].fill_(0.5)
        updated = model.observe(state, torch.zeros(2, 1, 8, 8))
        self.assertTrue(torch.equal(updated["values"][..., :4, :], state["values"][..., :4, :]))
        self.assertEqual(updated["values"][:, :, :, 0, 4:12, 4:12].abs().sum().item(), 0.0)
        # Assimilation is functional and must not alter a saved context state.
        self.assertEqual(state["values"].min().item(), 0.75)

    def test_fractional_and_free_have_identical_initial_prediction(self):
        torch.manual_seed(123)
        fractional = self.model()
        torch.manual_seed(123)
        free = self.model("free_aligned")
        patch = torch.rand(2, 1, 8, 8)
        action = torch.tensor([[1, 0], [-1, 2]])
        first = fractional.advance(fractional.observe(fractional.init_state(2), patch), action)
        second = free.advance(free.observe(free.init_state(2), patch), action)
        torch.testing.assert_close(fractional.read(first), free.read(second), atol=2e-6, rtol=2e-6)
        self.assertEqual(state_nbytes(first), state_nbytes(second))
        self.assertEqual(first["values"].shape, second["values"].shape)

    def test_power_kernel_fits_the_prescribed_interval(self):
        model = self.model()
        ages = torch.arange(model.kernel_fit_horizon + 1)
        kernel = model.impulse_kernel(ages)
        normalized = kernel / kernel[0]
        target = (1.0 + ages).pow(model.alpha - 1.0)
        self.assertLess((normalized / target - 1.0).abs().max().item(), 0.03)
        self.assertTrue(bool((kernel[1:] < kernel[:-1]).all()))
        self.assertTrue(bool((model.spectrum_weights() > 0).all()))

    def test_open_loop_has_finite_gradients_through_writer_and_spectrum(self):
        torch.manual_seed(31)
        model = self.model("free_aligned")
        state = model.init_state(2)
        for _ in range(4):
            state = model.observe(state, torch.rand(2, 1, 8, 8))
            state = model.advance(state, torch.randint(-2, 3, (2, 2)))
        losses = []
        for _ in range(5):
            state = model.advance(state, torch.randint(-2, 3, (2, 2)))
            prediction = model.read(state)
            losses.append((prediction - torch.rand_like(prediction)).square().mean())
        torch.stack(losses).mean().backward()
        self.assertTrue(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()))
        self.assertGreater(model.writer[0].weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.weight_logits.grad.abs().sum().item(), 1e-9)
        self.assertGreaterEqual(prediction.min().item(), 0)
        self.assertLessEqual(prediction.max().item(), 1)

    def test_no_observation_rollout_is_functional_and_detachable(self):
        model = self.model()
        state = model.observe(model.init_state(1), torch.rand(1, 1, 8, 8))
        saved = {key: value.clone() for key, value in state.items()}
        detached = state_detach(state)
        advanced = model.advance(detached, torch.tensor([[2, -1]]))
        self.assertTrue(all(not v.requires_grad for v in detached.values()))
        self.assertTrue(all(torch.equal(state[k], saved[k]) for k in state))
        self.assertNotEqual(advanced["values"].data_ptr(), state["values"].data_ptr())

    def test_persistent_state_remains_float32_under_autocast(self):
        model = self.model()
        state = model.init_state(1)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            state = model.observe(state, torch.rand(1, 1, 8, 8))
            state = model.advance(state, torch.tensor([[1, -1]]))
            prediction = model.read(state)
        self.assertTrue(all(v.dtype == torch.float32 for v in state.values()))
        self.assertTrue(bool(torch.isfinite(prediction).all()))
        self.assertEqual(state_nbytes(state), model.state_per_sample_bytes)

    def test_actual_storage_is_reported_for_single_mode_references(self):
        fractional = self.model()
        for name in ("exponential_aligned", "persistent_aligned"):
            reference = self.model(name)
            self.assertEqual(reference.modes, 1)
            self.assertEqual(reference.state_per_sample_bytes * 4, fractional.state_per_sample_bytes)
            state = reference.init_state(3)
            self.assertEqual(state_nbytes(state), 3 * reference.state_per_sample_bytes)


if __name__ == "__main__":
    unittest.main()
