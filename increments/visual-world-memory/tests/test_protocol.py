"""Independent checks of the memory experiment's causal and resource contracts."""

import unittest

import torch

from fvm.models import VisualMemory, state_nbytes
from fvm.experiment import evaluate, pixel_metrics, predict_future


class MemoryProtocol(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def make_model(self, kernel="fractional", aligned=True):
        return VisualMemory(world_size=12, patch_size=6, channels=2,
                            hidden_channels=4, kernel=kernel, aligned=aligned)

    def test_actual_persistent_bytes_include_evidence(self):
        model = VisualMemory()
        state = model.init_state(2)
        expected = 2 * 4 * 9 * 3 * 48 * 48 * 4
        self.assertEqual(state_nbytes(state), expected)
        self.assertEqual(model.state_per_sample_bytes * 2, expected)
        self.assertTrue(all(tensor.dtype == torch.float32 for tensor in state.values()))
        for kernel in ("exponential", "persistent"):
            smaller = VisualMemory(kernel=kernel)
            self.assertEqual(smaller.modes, 1)
            self.assertEqual(smaller.state_per_sample_bytes * 4,
                             model.state_per_sample_bytes)

    def test_camera_action_has_opposite_image_motion(self):
        model = self.make_model()
        state = model.init_state(2)
        generator = torch.Generator().manual_seed(19)
        for name, tensor in state.items():
            state[name] = torch.randn(tensor.shape, generator=generator)
        originals = {name: tensor.clone() for name, tensor in state.items()}
        actions = torch.tensor([[1, -1], [-1, 0]])
        after = model.advance(state, actions)
        for name, tensor in state.items():
            expected = torch.empty_like(tensor)
            for batch in range(2):
                for bank, velocity in enumerate(model.velocities):
                    shift = tuple((velocity - actions[batch]).tolist())
                    expected[batch, :, bank] = torch.roll(
                        tensor[batch, :, bank], shift, dims=(-2, -1))
            expected *= model.rho.view(1, -1, 1, 1, 1, 1)
            torch.testing.assert_close(after[name], expected, rtol=0, atol=0)
            torch.testing.assert_close(state[name], originals[name], rtol=0, atol=0)

    def test_unaligned_ablation_changes_only_camera_compensation(self):
        aligned = self.make_model()
        unaligned = self.make_model(aligned=False)
        unaligned.load_state_dict(aligned.state_dict())
        state = aligned.init_state(1)
        state["values"][..., 2, 8] = 1
        state["evidence"][..., 2, 8] = 1
        no_camera = aligned.advance(state, torch.zeros(1, 2, dtype=torch.long))
        ignored_camera = unaligned.advance(state, torch.tensor([[1, -1]]))
        for name in state:
            torch.testing.assert_close(no_camera[name], ignored_camera[name], rtol=0, atol=0)

    def test_blind_steps_age_all_traces_without_observations(self):
        model = self.make_model()
        state = model.init_state(1)
        state = {name: torch.ones_like(tensor) for name, tensor in state.items()}
        for _ in range(13):
            state = model.advance(state, torch.tensor([[1, 0]]))
        expected = model.rho.pow(13).view(1, -1, 1, 1, 1, 1)
        for tensor in state.values():
            torch.testing.assert_close(tensor, expected.expand_as(tensor))

    def test_observation_preserves_unseen_cells(self):
        for kernel in ("fractional", "free", "exponential", "persistent"):
            with self.subTest(kernel=kernel):
                model = self.make_model(kernel)
                state = model.init_state(1)
                state = {name: torch.ones_like(tensor) for name, tensor in state.items()}
                output = model.observe(state, torch.zeros(1, 1, 6, 6))
                visible = torch.zeros(12, 12, dtype=torch.bool)
                visible[3:9, 3:9] = True
                for name in state:
                    torch.testing.assert_close(output[name][..., ~visible],
                                               state[name][..., ~visible], rtol=0, atol=0)

    def test_reported_impulse_includes_actual_write_gain(self):
        model = self.make_model()
        # Equal velocity gates allow an independent impulse measurement in the
        # zero-velocity bank; only the advance operation is called thereafter.
        for parameter in model.writer.parameters():
            torch.nn.init.zeros_(parameter)
        state = model.observe(model.init_state(1), torch.ones(1, 1, 6, 6))
        ages = torch.tensor([0, 1, 8, 48])
        actual = []
        for age in range(49):
            if age in ages.tolist():
                center_evidence = state["evidence"][0, :, 4, 0, 6, 6]
                actual.append((model.spectrum_weights() * center_evidence).sum() * 9)
            state = model.advance(state, torch.zeros(1, 2, dtype=torch.long))
        torch.testing.assert_close(torch.stack(actual), model.impulse_kernel(ages))

    def test_fractional_and_free_start_with_same_capacity_and_prediction(self):
        torch.manual_seed(103)
        fractional = self.make_model("fractional")
        torch.manual_seed(103)
        free = self.make_model("free")
        self.assertEqual(fractional.state_per_sample_bytes, free.state_per_sample_bytes)
        torch.testing.assert_close(fractional.rho, free.rho, rtol=0, atol=0)
        torch.testing.assert_close(fractional.spectrum_weights(), free.spectrum_weights())
        generator = torch.Generator().manual_seed(31)
        fstate, lstate = fractional.init_state(1), free.init_state(1)
        for _ in range(4):
            patch = torch.rand(1, 1, 6, 6, generator=generator)
            action = torch.tensor([[1, -1]])
            fstate = fractional.advance(fractional.observe(fstate, patch), action)
            lstate = free.advance(free.observe(lstate, patch), action)
        torch.testing.assert_close(fractional.read(fstate), free.read(lstate))
        free.read(lstate).square().mean().backward()
        self.assertGreater(free.weight_logits.grad.abs().max().item(), 0)

    def test_rollout_observes_prefix_once_and_uses_correct_action_order(self):
        class RecordingModel:
            def __init__(self):
                self.observed, self.advanced = [], []

            def init_state(self, batch, device):
                return torch.zeros(batch, 1, 1, 1, device=device)

            def observe(self, state, patch):
                self.observed.append(float(patch.item()))
                return patch.clone()

            def advance(self, state, action):
                self.advanced.append(int(action[0, 0]))
                return state + action[:, 0, None, None, None]

            def read(self, state):
                return state

        model = RecordingModel()
        context = torch.tensor([1., 2., 3.]).reshape(1, 3, 1, 1, 1)
        actions = torch.tensor([[[1, 0], [2, 0], [3, 0], [4, 0], [5, 0]]])
        prediction, prefix, _ = predict_future(model, context, actions, 3,
                                               return_context=True)
        self.assertEqual(model.observed, [1, 2, 3])
        self.assertEqual(model.advanced, [1, 2, 3, 4, 5])
        self.assertEqual(prefix.flatten().tolist(), [2, 4])
        self.assertEqual(prediction.flatten().tolist(), [6, 10, 15])

    def test_evaluation_targets_and_oracle_fields_cannot_change_predictions(self):
        model = self.make_model()
        generator = torch.Generator().manual_seed(61)
        observation = torch.rand(2, 6, 1, 6, 6, generator=generator)
        observation[:, 3:] = 0
        observation[:, 3:, :, 2, 2] = .5
        data = {"observation": observation,
                "action": torch.zeros(2, 6, 2, dtype=torch.long),
                "oracle_velocity": torch.zeros(2, 2)}
        cfg = {"context_frames": 3, "batch_size": 2,
               "foreground_threshold": .15, "foreground_weight": 5.}
        changed = {name: tensor.clone() for name, tensor in data.items()}
        changed["observation"][:, 3:] = 1
        changed["oracle_velocity"][:] = 1000
        first, _, prediction = evaluate(model, data, cfg, torch.device("cpu"),
                                         horizon=3, save_examples=2)
        second, _, repeated = evaluate(model, changed, cfg, torch.device("cpu"),
                                        horizon=3, save_examples=2)
        torch.testing.assert_close(torch.from_numpy(prediction), torch.from_numpy(repeated),
                                   rtol=0, atol=0)
        self.assertNotEqual(first["weighted_mse"], second["weighted_mse"])

    def test_empty_foreground_is_not_scored_as_perfect_foreground_prediction(self):
        target = torch.zeros(1, 2, 1, 2, 2)
        target[:, 1, :, 0, 0] = 1
        prediction = torch.zeros_like(target)
        metrics = pixel_metrics(prediction, target)
        self.assertTrue(torch.isnan(metrics["foreground_mse"][0, 0]))
        self.assertEqual(metrics["foreground_mse"][0, 1].item(), 1.)
        self.assertEqual(metrics["iou"].tolist(), [[1., 0.]])


if __name__ == "__main__":
    unittest.main()
