"""Occlusion data contracts: prefix-only eligibility and fixed test episodes."""

from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from fvm.data import (MNISTWorldDataset, WorldConfig, centered_view, episode_seed,
                      render_world)
from fvm.occlusion_data import cache_occlusion_split, known_foreground_mask


ROOT = Path(__file__).resolve().parents[1] / "data" / "mnist"
CFG = {"context_frames": 12, "data_seed": 10419}


def refresh_observation(dataset, sample):
    metadata = sample["metadata"]
    sprites = [dataset._sprite(i) for i in metadata["digit_ids"].tolist()]
    for time in range(len(sample["observation"])):
        world = render_world(sprites, metadata["position"][time].numpy(),
                             dataset.config.world_size)
        view = centered_view(world, metadata["camera"][time].numpy(),
                             dataset.config.patch_size)
        sample["observation"][time, 0] = torch.from_numpy(view)


def synthetic_scene():
    """One observed object and one object that only enters after the context."""
    dataset = SimpleNamespace(
        config=WorldConfig(world_size=16, patch_size=8, sprite_size=2,
                           n_objects=2, sequence_length=6),
        _sprite=lambda _: np.ones((2, 2), dtype=np.float32))
    positions = torch.tensor([[[5, 5], [0, 0]]] * 7)
    positions[3:, 1] = torch.tensor([9, 9])
    sample = {
        "observation": torch.zeros(6, 1, 8, 8),
        "metadata": {
            "digit_ids": torch.tensor([10, 20]),
            "position": positions,
            "camera": torch.tensor([[8, 8]] * 7),
        },
    }
    refresh_observation(dataset, sample)
    return dataset, sample


class OcclusionDataContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.short = cache_occlusion_split(ROOT, "test", 4, CFG, 20)
        cls.long = cache_occlusion_split(ROOT, "test", 4, CFG, 48)

    def test_shapes_types_and_evaluation_fields(self):
        self.assertEqual(set(self.long), {"observation", "action",
                                         "known_foreground", "seen_object_count"})
        self.assertEqual(self.long["observation"].shape, (4, 48, 1, 24, 24))
        self.assertEqual(self.long["action"].shape, (4, 48, 2))
        self.assertEqual(self.long["known_foreground"].dtype, torch.bool)
        self.assertEqual(self.long["seen_object_count"].dtype, torch.int64)
        self.assertTrue(all(value.device.type == "cpu" for value in self.long.values()))

    def test_length_change_preserves_prefix_and_eligibility(self):
        for key in ("observation", "action", "known_foreground"):
            torch.testing.assert_close(self.short[key], self.long[key][:, :20],
                                       rtol=0, atol=0)
        torch.testing.assert_close(self.short["seen_object_count"],
                                   self.long["seen_object_count"], rtol=0, atol=0)

    def test_real_mask_is_nonempty_and_contains_only_scene_foreground(self):
        mask = self.long["known_foreground"]
        self.assertTrue(mask.any())
        self.assertTrue(torch.all(self.long["observation"][mask] > 0.15))
        self.assertTrue(torch.all((self.long["seen_object_count"] >= 0)
                                  & (self.long["seen_object_count"] <= 3)))

    def test_base_identity_and_seed_splits_are_preserved(self):
        samples = {}
        for split in ("train", "validation", "test"):
            dataset = MNISTWorldDataset(ROOT, split, 2, WorldConfig(sequence_length=20),
                                       seed=CFG["data_seed"])
            sample = dataset[0]
            cache = cache_occlusion_split(ROOT, split, 2, CFG, 20)
            for key in ("observation", "action"):
                torch.testing.assert_close(cache[key][0], sample[key], rtol=0, atol=0)
            samples[split] = sample["metadata"]
            self.assertEqual(sample["metadata"]["episode_seed"],
                             episode_seed(split, CFG["data_seed"], 0))
        self.assertTrue(torch.all(samples["train"]["digit_ids"] < 50000))
        self.assertTrue(torch.all(samples["validation"]["digit_ids"] >= 50000))
        self.assertEqual(samples["test"]["identity_source"], "MNIST-test")
        self.assertEqual(len({v["episode_seed"] for v in samples.values()}), 3)

    def test_future_visibility_does_not_qualify_a_new_object(self):
        dataset, sample = synthetic_scene()
        mask, seen_count = known_foreground_mask(dataset, sample, 3)
        self.assertEqual(seen_count, 1)
        self.assertTrue(torch.all(mask[:, 0, 1:3, 1:3]))
        self.assertFalse(mask[:, 0, 5:7, 5:7].any())
        sample["metadata"]["position"][3:, 1] = torch.tensor([5, 9])
        refresh_observation(dataset, sample)
        revised, revised_count = known_foreground_mask(dataset, sample, 3)
        self.assertEqual(revised_count, seen_count)
        torch.testing.assert_close(revised, mask, rtol=0, atol=0)

    def test_two_distinct_context_frames_are_required(self):
        dataset, sample = synthetic_scene()
        sample["metadata"]["position"][1:3, 0] = torch.tensor([0, 0])
        refresh_observation(dataset, sample)
        mask, seen_count = known_foreground_mask(dataset, sample, 3)
        self.assertEqual(seen_count, 0)
        self.assertFalse(mask.any())

    def test_half_sprite_intensity_per_frame_qualifies(self):
        dataset, sample = synthetic_scene()
        # View rows start at 4: one of two rows of the sprite is visible.
        sample["metadata"]["position"][:3, 0] = torch.tensor([3, 5])
        refresh_observation(dataset, sample)
        mask, seen_count = known_foreground_mask(dataset, sample, 3)
        self.assertEqual(seen_count, 1)
        self.assertEqual(mask[0].sum().item(), 2)

    def test_brighter_overlap_excludes_hidden_object_from_qualification(self):
        dataset, sample = synthetic_scene()
        dataset._sprite = lambda i: np.full((2, 2), 0.5 if i == 10 else 1.0,
                                            dtype=np.float32)
        sample["metadata"]["position"][:, 1] = torch.tensor([5, 5])
        refresh_observation(dataset, sample)
        mask, seen_count = known_foreground_mask(dataset, sample, 3)
        # The 0.5-valued sprite is fully hidden behind the 1.0-valued sprite.
        self.assertEqual(seen_count, 1)
        self.assertTrue(torch.all(mask[:, 0, 1:3, 1:3]))

    def test_new_bright_object_hides_previously_known_foreground(self):
        dataset, sample = synthetic_scene()
        dataset._sprite = lambda i: np.full((2, 2), 0.5 if i == 10 else 1.0,
                                            dtype=np.float32)
        sample["metadata"]["position"][3:, 1] = torch.tensor([5, 5])
        refresh_observation(dataset, sample)
        mask, seen_count = known_foreground_mask(dataset, sample, 3)
        self.assertEqual(seen_count, 1)
        self.assertTrue(torch.all(mask[:3, 0, 1:3, 1:3]))
        self.assertFalse(mask[3:].any())

    def test_initial_full_world_repeat_is_excluded(self):
        self.assertEqual(self.long["observation"].shape[1] - 1, 47)
        with self.assertRaisesRegex(ValueError, "length <= world_size"):
            cache_occlusion_split(ROOT, "test", 1, CFG, 49)
        with self.assertRaisesRegex(ValueError, "context_frames"):
            cache_occlusion_split(ROOT, "test", 1, CFG, 11)


if __name__ == "__main__":
    unittest.main()
