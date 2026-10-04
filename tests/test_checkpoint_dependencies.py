"""Fresh results must not reuse trajectories computed with different inputs."""

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ftim import validate_ke_time_memory_pde as memory
from ftim import validate_spatial_grid_direction as grid
from ftim import validate_spatial_mechanism_directions as mechanism
from ftim import validate_time_fractional_staged as staged


class CheckpointDependencyTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory()))
        self.paths = {}
        for name in ("solver", "common", "field", "protocol", "driver"):
            path = self.root / name
            path.write_text(name, encoding="utf-8")
            self.paths[name] = path
        for name in ("spatial_multiscale_models.py", "ke_time_memory_pde.py",
                     "fractional_reduced_model.py"):
            path = self.root / name
            path.write_text(name, encoding="utf-8")
            self.paths[name] = path
        for module in (grid, mechanism, memory, staged):
            values = {
                "SOLVER_FILE": self.paths["solver"],
                "FIELD_FILE": self.paths["field"],
                "PROTOCOL_FILE": self.paths["protocol"],
                "SOURCE_ROOT": self.root,
                "__file__": str(self.paths["driver"]),
            }
            common_name = ("COMMON_RESULT_FILE" if module in (grid, mechanism)
                           else "COMMON_FILE")
            values[common_name] = self.paths["common"]
            self.stack.enter_context(patch.multiple(module, **values))
        self.stack.enter_context(patch.object(
            staged, "MEMORY_FILE", self.paths["ke_time_memory_pde.py"]))
        self.stack.enter_context(patch.object(
            grid, "CHECKPOINT_FILE", self.root / "grid.json"))
        self.stack.enter_context(patch.object(
            mechanism, "PDE_CHECKPOINT", self.root / "mechanism.json"))

    @staticmethod
    def spatial_cases():
        return (
            (grid, grid.write_checkpoint, grid.load_checkpoint,
             grid.CHECKPOINT_FILE),
            (mechanism, mechanism.write_pde_checkpoint,
             mechanism.load_pde_checkpoint, mechanism.PDE_CHECKPOINT),
        )

    def test_unchanged_spatial_inputs_reuse_saved_records(self):
        records = {"example": {"rates": [1.0, 0.5]}}
        for module, write, load, _ in self.spatial_cases():
            with self.subTest(module=module.__name__):
                write(records)
                self.assertEqual(records, load())

    def test_legacy_two_hash_spatial_checkpoint_is_rejected(self):
        for module, _, load, path in self.spatial_cases():
            with self.subTest(module=module.__name__):
                hashes = module.checkpoint_hashes()
                path.write_text(json.dumps({
                    "solver_sha256": hashes["solver_sha256"],
                    "protocol_sha256": hashes["protocol_sha256"],
                    "records": {"stale": [1.0]},
                }), encoding="utf-8")
                self.assertEqual({}, load())

    def test_spatial_checkpoint_rejects_changed_inputs_and_code(self):
        for module, write, load, _ in self.spatial_cases():
            names = ["solver", "common", "field", "protocol", "driver"]
            if module is mechanism:
                names.append("spatial_multiscale_models.py")
            for name in names:
                with self.subTest(module=module.__name__, changed=name):
                    path = self.paths[name]
                    original = path.read_bytes()
                    write({"old-parameter-rates": [1.0, 0.5]})
                    path.write_bytes(original + b" changed")
                    self.assertEqual({}, load())
                    path.write_bytes(original)

    def test_memory_pde_signatures_track_inputs_and_driver(self):
        settings = {"grid": {"nx": 2, "ny": 2}, "end_day": 5.0,
                    "dt_day": 5.0, "well_cell": [1, 1]}
        signatures = (
            ("memory", lambda: memory.pde_signature(
                {"id": "case"}, "well", [1, 1], 5.0, 5.0)),
            ("staged", lambda: staged.run_signature(
                {"id": "space"}, {"id": "time"}, settings)),
        )
        for label, signature in signatures:
            for name in ("solver", "common", "field", "protocol", "driver",
                         "ke_time_memory_pde.py"):
                with self.subTest(module=label, changed=name):
                    path = self.paths[name]
                    original = path.read_bytes()
                    before = signature()
                    self.assertEqual(before, signature())
                    path.write_bytes(original + b" changed")
                    self.assertNotEqual(before, signature())
                    path.write_bytes(original)

    def test_desorption_rejects_legacy_signature_and_code_changes(self):
        settings = {"random_seed": 7}
        legacy = hashlib.sha256(json.dumps({
            "version": "desorption-screen-v1",
            "settings": settings,
            "reduced_sha256": memory.sha256(
                self.paths["fractional_reduced_model.py"]),
        }, sort_keys=True).encode("utf-8")).hexdigest()
        self.assertNotEqual(legacy, memory.desorption_signature(settings))
        for name in ("driver", "fractional_reduced_model.py"):
            with self.subTest(changed=name):
                path = self.paths[name]
                original = path.read_bytes()
                before = memory.desorption_signature(settings)
                path.write_bytes(original + b" changed")
                self.assertNotEqual(before, memory.desorption_signature(settings))
                path.write_bytes(original)
        self.assertNotEqual(memory.desorption_signature(settings),
                            memory.desorption_signature({"random_seed": 8}))


if __name__ == "__main__":
    unittest.main()
