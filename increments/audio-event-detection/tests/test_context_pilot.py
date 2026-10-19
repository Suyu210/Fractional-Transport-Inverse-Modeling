"""Prevent history, recording, label-availability, and selection leakage."""
import contextlib
import copy
import importlib.util
import io
from pathlib import Path
import unittest

PROJECT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("context_pilot", PROJECT / "scripts/run_context_pilot.py")
pilot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pilot)
np = pilot.np


def toy_folds():
    ids = [f"scene_{i:02d}" for i in range(5)]
    return {str(i + 1): {"test": [ids[i]], "val": [ids[(i + 1) % 5]],
            "train": [r for r in ids if r not in (ids[i], ids[(i + 1) % 5])]}
            for i in range(5)}


class ContextPilotTests(unittest.TestCase):
    def test_history_excludes_current_and_future(self):
        x = np.arange(70, dtype=float)[:, None]
        original = pilot.context_features(x, 5)
        self.assertEqual(original[0, 0], 30)
        self.assertEqual(original[0, 1], 27)
        changed = x.copy()
        changed[40:] += 10000
        altered = pilot.context_features(changed, 5)
        np.testing.assert_array_equal(original[:10], altered[:10])
        self.assertEqual(original[10, 1], altered[10, 1])
        self.assertNotEqual(original[10, 0], altered[10, 0])

    def test_all_contexts_share_thirty_second_crop(self):
        x = np.arange(35 * 2, dtype=float).reshape(35, 2)
        for h in pilot.CONTEXTS:
            features = pilot.context_features(x, h)
            self.assertEqual(features.shape, (5, 4))
            np.testing.assert_array_equal(features[:, :2], x[30:])
            expected = np.zeros(2) if h == 0 else x[30 - h:30].mean(axis=0)
            np.testing.assert_array_equal(features[0, 2:], expected)
        # Separate calls cannot carry the preceding recording into a new one.
        second = pilot.context_features(np.ones((35, 2)) * 100, 30)
        np.testing.assert_array_equal(second[:, 2:], np.ones((5, 2)) * 100)

    def test_fold_overlap_or_repeated_test_id_fails(self):
        folds = toy_folds()
        expected = {f"scene_{i:02d}" for i in range(5)}
        pilot.validate_folds(folds, expected)
        leaked = copy.deepcopy(folds)
        leaked["1"]["train"].append(leaked["1"]["test"][0])
        with self.assertRaisesRegex(ValueError, "leakage"):
            pilot.validate_folds(leaked, expected)
        repeated = copy.deepcopy(folds)
        repeated["5"] = copy.deepcopy(repeated["4"])
        with self.assertRaisesRegex(ValueError, "exactly one test"):
            pilot.validate_folds(repeated, expected)

    def test_unoffered_class_is_not_a_negative(self):
        y, mask, clips = pilot.label_arrays([(0, "speech", 1.00000003)], 2,
                                             ["speech", "birds"], {"speech"})
        np.testing.assert_array_equal(mask, [[True, False], [True, False]])
        self.assertEqual(y[0, 0], 1)
        self.assertEqual(clips, 1)
        a, b = y.copy(), y.copy()
        a[:, 1], b[:, 1] = 0, 1
        self.assertEqual(pilot.macro_brier(y, a, mask), pilot.macro_brier(y, b, mask))
        self.assertEqual(pilot.macro_brier(y, b, mask), 0)
        with self.assertRaisesRegex(ValueError, "outside"):
            pilot.label_arrays([(2, "speech", 0.5)], 2, ["speech"], {"speech"})

    def test_intercept_is_unpenalized_and_normalization_is_training_only(self):
        x = np.arange(80, dtype=float).reshape(20, 4)
        y = np.full((20, 2), [0.2, 0.8])
        mask = np.ones_like(y, dtype=bool)
        models = pilot.fit_ridge_candidates(x, y, mask)
        for model in models:
            np.testing.assert_array_equal(model["mean"], x.mean(axis=0))
            p = pilot.predict(model, x + 100000)
            np.testing.assert_allclose(p, np.tile([0.2, 0.8], (20, 1)), atol=1e-9)
        changed_mask = mask.copy()
        changed_mask[:10, 1] = False
        poison = y.copy()
        poison[:10, 1] = 999
        clean = pilot.fit_ridge_candidates(x, y, changed_mask)[0]
        masked = pilot.fit_ridge_candidates(x, poison, changed_mask)[0]
        np.testing.assert_array_equal(clean["w"], masked["w"])
        np.testing.assert_array_equal(clean["b"], masked["b"])

    def test_scene_prior_uses_training_targets_only(self):
        records = {"train": {"scene": "room", "y": np.array([[0.2], [0.4]]),
                              "mask": np.ones((2, 1), dtype=bool)},
                   "test": {"scene": "room", "y": np.array([[0.99]]),
                             "mask": np.ones((1, 1), dtype=bool)}}
        before = pilot.scene_prior(records, ["train"], ["test"])["test"]
        records["test"]["y"][:] = 0
        after = pilot.scene_prior(records, ["train"], ["test"])["test"]
        np.testing.assert_array_equal(before, after)
        np.testing.assert_allclose(before, [[0.3]])

    def test_small_complete_run_preserves_out_of_fold_alignment(self):
        rng = np.random.default_rng(920)
        classes = list(pilot.SHARED_CLASSES)
        records = {}
        for i in range(5):
            raw = rng.normal(size=(38, 2))
            features = {h: pilot.context_features(raw, h) for h in pilot.CONTEXTS}
            y = np.clip(0.5 + 0.2 * raw[30:, :1] + rng.normal(0, 0.1, (8, 3)), 0, 1)
            records[f"scene_{i:02d}"] = {"features": features, "y": y,
                "mask": np.ones((8, 3), dtype=bool), "scene": "scene", "end_times": np.arange(31, 39)}
        with contextlib.redirect_stdout(io.StringIO()):
            metrics, rows, paired, saved = pilot.run_pilot(records, toy_folds(), classes)
        self.assertEqual(saved["predictions"].shape, (8, 40, 3))
        self.assertEqual(len(rows), 40)
        self.assertEqual(len(paired), 5)
        for recording, record in records.items():
            positions = saved["recording_ids"] == recording
            self.assertEqual(positions.sum(), 8)
            self.assertEqual(len(set(saved["fold_ids"][positions])), 1)
            np.testing.assert_array_equal(saved["end_times"][positions], record["end_times"])
            np.testing.assert_allclose(saved["targets"][positions], record["y"], atol=3e-8)
        for fold in metrics["folds"].values():
            self.assertIn(fold["selected_short"]["context_seconds"], (1, 5))
            self.assertIn(fold["selected_long"]["context_seconds"], (15, 30))
            for h in pilot.CONTEXTS:
                options = fold[f"H{h}"]["all_lambda_validation_brier"]
                self.assertEqual(fold[f"H{h}"]["validation_macro_class_brier"], min(options.values()))

    def test_bootstrap_is_reproducible_and_descriptive(self):
        delta = np.array([-0.1, -0.2, -0.3])
        a = pilot.bootstrap_difference(delta)
        self.assertEqual(a, pilot.bootstrap_difference(delta))
        self.assertLess(a["ci95_high"], 0)
        self.assertIn("no refitting", a["interpretation"])


if __name__ == "__main__":
    unittest.main()
