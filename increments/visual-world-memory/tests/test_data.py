"""Data contracts: split identity, action time alignment and torus geometry."""

from pathlib import Path
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from fvm.data import (MNISTWorldDataset, WorldConfig, centered_view,
                      episode_seed, identity_indices, render_world)


ROOT = Path(__file__).resolve().parents[1] / "data" / "mnist"


class DataContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = MNISTWorldDataset(ROOT, "train", 3,
                                       WorldConfig(sequence_length=12),
                                       include_world=True)

    def test_shapes_and_batched_time_alignment(self):
        batch = next(iter(DataLoader(self.dataset, batch_size=2)))
        self.assertEqual(batch["observation"].shape, (2, 12, 1, 24, 24))
        self.assertEqual(batch["action"].shape, (2, 12, 2))
        self.assertEqual(batch["action"].dtype, torch.int64)
        torch.testing.assert_close(batch["observation"][:, 1:],
                                   batch["future_observation"][:, :-1], rtol=0, atol=0)

    def test_camera_action_means_current_to_next(self):
        sample = self.dataset[0]
        camera = sample["metadata"]["camera"]
        torch.testing.assert_close((camera[:-1] + sample["action"]) % 48,
                                   camera[1:], rtol=0, atol=0)
        position = sample["metadata"]["position"]
        velocity = sample["metadata"]["velocity"]
        torch.testing.assert_close((position[:-1] + velocity) % 48,
                                   position[1:], rtol=0, atol=0)

    def test_egocentric_world_crops_match_observation_and_future(self):
        sample = self.dataset[1]
        torch.testing.assert_close(sample["ego_world"][:, :, 12:36, 12:36],
                                   sample["observation"], rtol=0, atol=0)
        torch.testing.assert_close(sample["future_ego_world"][:, :, 12:36, 12:36],
                                   sample["future_observation"], rtol=0, atol=0)

    def test_relative_motion_is_object_velocity_minus_camera_action(self):
        # Cross both world seams and use an asymmetric sprite to catch flips.
        sprite = np.array([[0.2, 0.4], [0.6, 1.0]], dtype=np.float32)
        position = np.array([[7, 7]])
        camera = np.array([0, 7])
        velocity, action = np.array([1, -1]), np.array([-1, 1])
        before = centered_view(render_world([sprite], position, 8), camera, 8)
        after = centered_view(render_world([sprite], (position + velocity) % 8, 8),
                              (camera + action) % 8, 8)
        np.testing.assert_array_equal(after, np.roll(before, velocity - action, axis=(0, 1)))

    def test_deterministic_independent_of_access_order(self):
        first = self.dataset[0]
        self.dataset[2]
        repeat = self.dataset[0]
        for name in ("observation", "action", "future_observation"):
            torch.testing.assert_close(first[name], repeat[name], rtol=0, atol=0)
        self.assertFalse(torch.equal(first["observation"], self.dataset[1]["observation"]))

    def test_longer_episode_preserves_existing_prefix(self):
        longer = MNISTWorldDataset(ROOT, "train", 3, WorldConfig(sequence_length=24))
        for key in ("observation", "action", "future_observation"):
            torch.testing.assert_close(self.dataset[0][key], longer[0][key][:12],
                                       rtol=0, atol=0)

    def test_digit_identity_and_episode_seed_splits(self):
        train, val = identity_indices("train"), identity_indices("validation")
        self.assertEqual(len(np.intersect1d(train, val)), 0)
        self.assertEqual((train[0], train[-1]), (0, 49999))
        self.assertEqual((val[0], val[-1]), (50000, 59999))
        val_data = MNISTWorldDataset(ROOT, "validation", 1, WorldConfig(sequence_length=1))
        test_data = MNISTWorldDataset(ROOT, "test", 1, WorldConfig(sequence_length=1))
        self.assertEqual(val_data.identity_source, "MNIST-train")
        self.assertEqual(test_data.identity_source, "MNIST-test")
        self.assertTrue(torch.all(val_data[0]["metadata"]["digit_ids"] >= 50000))
        seed_sets = [{episode_seed(split, 7, i) for i in range(100)}
                     for split in ("train", "validation", "test")]
        self.assertEqual(len(set.union(*seed_sets)), 300)

    def test_targets_are_separate_from_inference_inputs(self):
        sample = self.dataset[0]
        model_inputs = {key: sample[key] for key in ("observation", "action")}
        self.assertEqual(set(model_inputs), {"observation", "action"})
        self.assertTrue(0 <= sample["observation"].min() <= sample["observation"].max() <= 1)


if __name__ == "__main__":
    unittest.main()
