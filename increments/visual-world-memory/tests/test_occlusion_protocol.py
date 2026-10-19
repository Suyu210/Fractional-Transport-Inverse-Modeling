"""Independent causal, temporal, and selection checks for occlusion transfer."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from fvm.occlusion_experiment import (
    evaluate_gap, loss_parts, predict_occlusion, prepare, score_images, train_one,
)


class RecordingModel(torch.nn.Module):
    """A transparent recurrence: an observation replaces memory, an action adds."""

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))
        self.observed, self.advanced = [], []

    def init_state(self, batch, device):
        return torch.zeros(batch, 1, 1, 1, device=device)

    def observe(self, state, image):
        self.observed.append(image.detach().clone())
        return image

    def advance(self, state, action):
        self.advanced.append(action.detach().clone())
        return state + action[:, 0, None, None, None]

    def read(self, state):
        return state * self.scale

    def spectrum_weights(self):
        return torch.ones(1)

    @property
    def rho(self):
        return torch.ones(1)


class OcclusionProtocol(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg = dict(context_frames=3, recovery_frames=3, batch_size=2,
                        foreground_threshold=.15, foreground_weight=5.,
                        prefix_loss_weight=.25, recovery_loss_weight=.25,
                        primary_tail_frames=2)

    @staticmethod
    def frames(values):
        return torch.tensor(values, dtype=torch.float32).view(1, -1, 1, 1, 1)

    @staticmethod
    def actions(length):
        actions = torch.zeros(1, length, 2, dtype=torch.long)
        actions[0, :, 0] = torch.arange(1, length + 1)
        return actions

    def data(self, length=12):
        return {"observation": self.frames(np.arange(length) / 20),
                "action": torch.zeros(1, length, 2, dtype=torch.long),
                "known_foreground": torch.ones(1, length, 1, 1, 1, dtype=torch.bool),
                "seen_object_count": torch.ones(1, dtype=torch.long)}

    def test_exact_blind_and_recovery_transition_order(self):
        model = RecordingModel()
        result = predict_occlusion(model, self.frames([10, 20, 30]),
                                   self.actions(7), 2, self.frames([100, 200]), True)
        self.assertEqual(result["prefix"].flatten().tolist(), [11., 22.])
        self.assertEqual(result["blind"].flatten().tolist(), [33., 37.])
        self.assertEqual(result["recovery"].flatten().tolist(), [42., 106., 207.])
        self.assertEqual([float(v.item()) for v in model.observed], [10, 20, 30, 100, 200])
        self.assertEqual([int(v[0, 0]) for v in model.advanced], list(range(1, 8)))

    def test_reappearance_is_predicted_before_assimilating_its_image(self):
        inputs = (self.frames([.1, .2, .3]), self.actions(7), 2)
        a = predict_occlusion(RecordingModel(), *inputs, self.frames([.4, .5]))
        b = predict_occlusion(RecordingModel(), *inputs, self.frames([8., .5]))
        torch.testing.assert_close(a["blind"], b["blind"], rtol=0, atol=0)
        torch.testing.assert_close(a["recovery"][:, :1], b["recovery"][:, :1], rtol=0, atol=0)
        self.assertFalse(torch.equal(a["recovery"][:, 1], b["recovery"][:, 1]))

    def test_maximum_gap_stops_at_frame_47_and_action_46(self):
        model = RecordingModel()
        result = predict_occlusion(model, self.frames(range(12)), self.actions(47),
                                   32, self.frames([44, 45, 46]), True)
        self.assertEqual(result["blind"].shape[1], 32)
        self.assertEqual(result["recovery"].shape[1], 4)
        self.assertEqual([float(v.item()) for v in model.observed], list(range(12)) + [44, 45, 46])
        self.assertEqual([int(v[0, 0]) for v in model.advanced], list(range(1, 48)))
        self.assertEqual(float(result["recovery"][0, -1].item()), 93.)

    def test_short_and_long_gaps_share_identical_blind_prefix(self):
        context = self.frames([.1, .2, .3])
        actions = self.actions(20)
        short = predict_occlusion(RecordingModel(), context, actions, 4, self.frames([8., 9.]), True)
        long = predict_occlusion(RecordingModel(), context, actions, 12, self.frames([2., 3.]), True)
        torch.testing.assert_close(short["blind"], long["blind"][:, :4], rtol=0, atol=0)
        torch.testing.assert_close(short["prefix"], long["prefix"], rtol=0, atol=0)

    def test_actions_after_a_prediction_cannot_change_it(self):
        actions = self.actions(12)
        changed = actions.clone()
        changed[:, 5:] = 999
        a = predict_occlusion(RecordingModel(), self.frames([.1, .2, .3]), actions, 6, self.frames([.7, .8]))
        b = predict_occlusion(RecordingModel(), self.frames([.1, .2, .3]), changed, 6, self.frames([.7, .8]))
        torch.testing.assert_close(a["blind"][:, :3], b["blind"][:, :3], rtol=0, atol=0)
        self.assertFalse(torch.equal(a["blind"][:, 3], b["blind"][:, 3]))

    def test_missing_images_and_oracle_fields_never_change_predictions(self):
        data = self.data()
        changed = {key: value.clone() for key, value in data.items()}
        changed["observation"][:, 3:7] = .99
        changed["oracle_velocity"] = torch.full((1, 2), 999)
        first, a = evaluate_gap(RecordingModel(), data, self.cfg, 4, torch.device("cpu"), examples=1)
        second, b = evaluate_gap(RecordingModel(), changed, self.cfg, 4, torch.device("cpu"), examples=1)
        np.testing.assert_array_equal(a["prediction_blind"], b["prediction_blind"])
        np.testing.assert_array_equal(a["prediction_recovery"], b["prediction_recovery"])
        self.assertNotEqual(first["blind_weighted_mse"], second["blind_weighted_mse"])

    def test_evaluation_mask_changes_only_stratified_metrics(self):
        data = self.data()
        changed = {key: value.clone() for key, value in data.items()}
        changed["known_foreground"].zero_()
        changed["seen_object_count"].zero_()
        first, a = evaluate_gap(RecordingModel(), data, self.cfg, 4, torch.device("cpu"), examples=1)
        second, b = evaluate_gap(RecordingModel(), changed, self.cfg, 4, torch.device("cpu"), examples=1)
        np.testing.assert_array_equal(a["prediction_blind"], b["prediction_blind"])
        np.testing.assert_array_equal(a["prediction_recovery"], b["prediction_recovery"])
        self.assertEqual(first["blind_weighted_mse"], second["blind_weighted_mse"])
        self.assertIsNone(second["blind_known_foreground_mse"])
        self.assertEqual(second["known_foreground_frame_fraction"], 0.)

    def test_each_loss_phase_is_normalized_independently_of_gap_length(self):
        for gap in (1, 2, 4, 12):
            with self.subTest(gap=gap):
                obs = torch.zeros(2, 3 + gap + 3, 1, 1, 1)
                output = {"blind": torch.ones(2, gap, 1, 1, 1),
                          "recovery": torch.full((2, 3, 1, 1, 1), 2.),
                          "prefix": torch.full((2, 2, 1, 1, 1), 3.)}
                total, parts = loss_parts(output, obs, gap, self.cfg)
                self.assertEqual({key: float(v) for key, v in parts.items()},
                                 {"blind": 1., "recovery": 4., "prefix": 9.})
                self.assertEqual(float(total), 4.25)

    def test_known_foreground_missing_frames_are_not_zero_error(self):
        target = torch.ones(1, 2, 1, 2, 2)
        prediction = torch.zeros_like(target)
        mask = torch.zeros_like(target, dtype=torch.bool)
        mask[:, 1, :, 0, 0] = True
        result = score_images(prediction, target, mask, self.cfg)
        self.assertTrue(torch.isnan(result["known_foreground_mse"][0, 0]))
        self.assertEqual(float(result["known_foreground_mse"][0, 1]), 1.)
        self.assertEqual(result["known_foreground_pixels"].tolist(), [[0, 1]])

    def test_prepare_keeps_test_length_and_data_location_explicit(self):
        cfg = dict(context_frames=12, recovery_frames=4, train_gaps=[1, 2, 4],
                   validation_gap=4, test_gaps=[4, 8, 16, 32],
                   train_episodes=2, val_episodes=1, test_episodes=1)
        calls = []
        def fake_cache(root, split, count, config, length):
            calls.append((root, split, count, length))
            return {"split": split}
        with patch("fvm.occlusion_experiment.cache_occlusion_split", side_effect=fake_cache):
            train, val, test = prepare(Path("project"), cfg)
        self.assertEqual(calls, [(Path("project/data/mnist"), "train", 2, 20),
                                 (Path("project/data/mnist"), "validation", 1, 20),
                                 (Path("project/data/mnist"), "test", 1, 48)])
        calls.clear()
        with patch("fvm.occlusion_experiment.cache_occlusion_split", side_effect=fake_cache):
            _, _, test = prepare(Path("project"), cfg, include_test=False)
        self.assertIsNone(test)
        self.assertEqual([entry[1] for entry in calls], ["train", "validation"])

    def test_best_checkpoint_uses_only_the_requested_short_validation_gap(self):
        cfg = dict(self.cfg, train_steps=3, train_gaps=[1, 2], validation_gap=2,
                   validation_every=1, learning_rate=.01)
        data = self.data()
        validation = self.data()
        scores = iter([.3, .1, .2])
        calls = []
        def fake_evaluate(model, actual_data, actual_cfg, gap, device):
            self.assertIs(actual_data, validation)
            calls.append(gap)
            return {"blind_weighted_mse": next(scores)}, {}
        with tempfile.TemporaryDirectory() as folder, \
                patch("fvm.occlusion_experiment.build_occlusion_model", return_value=RecordingModel()), \
                patch("fvm.occlusion_experiment.evaluate_gap", side_effect=fake_evaluate), \
                patch("fvm.occlusion_experiment.measure_latency", return_value={}):
            model, result = train_one("fractional", 17, cfg, data, validation,
                                      Path(folder), torch.device("cpu"))
            saved = torch.load(Path(folder) / "model.pt", weights_only=True)
            torch.testing.assert_close(model.scale, saved["weights"]["scale"])
        self.assertEqual(calls, [2, 2, 2])
        self.assertEqual(result["best_step"], 2)
        self.assertEqual(result["best_validation_weighted_mse"], .1)

    def test_insufficient_actions_fail_before_rollout(self):
        with self.assertRaisesRegex(ValueError, "Insufficient actions"):
            predict_occlusion(RecordingModel(), self.frames([1., 2., 3.]),
                              self.actions(6), 2, self.frames([4., 5.]))


if __name__ == "__main__":
    unittest.main()
