"""Small, deterministic moving-digit worlds with action-conditioned partial views.

This is this project's controlled pilot, inspired by the 2D MNIST World task
in FloWM. It is not the official FloWM benchmark or generator.
Coordinates and vectors always use image order (row, column), i.e. (dy, dx).
"""

from dataclasses import dataclass
import gzip
import hashlib
from pathlib import Path
import struct
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MNIST_FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
VELOCITIES = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
SPLIT_CODE = {"train": 0, "validation": 1, "test": 2}


@dataclass(frozen=True)
class WorldConfig:
    world_size: int = 48
    patch_size: int = 24
    sprite_size: int = 10
    n_objects: int = 3
    sequence_length: int = 64
    camera_dwell: int = 8
    dynamic: bool = True

    def __post_init__(self):
        if not 0 < self.sprite_size <= self.patch_size <= self.world_size:
            raise ValueError("Require 0 < sprite_size <= patch_size <= world_size")
        if (self.world_size - self.patch_size) % 2:
            raise ValueError("World and patch sizes must have the same parity")
        if min(self.sequence_length, self.n_objects, self.camera_dwell) < 1:
            raise ValueError("Sequence length, object count and dwell must be positive")


def ensure_mnist(root, download=False):
    """Verify original compressed IDX archives; only download when requested."""
    root = Path(root)
    for filename, expected in MNIST_FILES.items():
        path = root / filename
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"Missing {path}; call ensure_mnist(root, download=True)")
            root.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(path.suffix + ".part")
            urllib.request.urlretrieve(MNIST_URL + filename, temporary)
            if hashlib.md5(temporary.read_bytes()).hexdigest() != expected:
                temporary.unlink()
                raise ValueError(f"MNIST checksum mismatch: {filename}")
            temporary.replace(path)
        if hashlib.md5(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"MNIST checksum mismatch: {filename}")
    return root


def _read_idx(path):
    with gzip.open(path, "rb") as handle:
        magic, = struct.unpack(">I", handle.read(4))
        if magic not in (2049, 2051):
            raise ValueError(f"Unsupported IDX header in {path}")
        ndim = magic & 255
        shape = struct.unpack(">" + "I" * ndim, handle.read(4 * ndim))
        data = np.frombuffer(handle.read(), dtype=np.uint8)
    return data.reshape(shape).copy()


def identity_indices(split):
    """Return original MNIST image indices, not digit-class labels."""
    if split == "train":
        return np.arange(0, 50_000, dtype=np.int64)
    if split == "validation":
        return np.arange(50_000, 60_000, dtype=np.int64)
    if split == "test":
        return np.arange(0, 10_000, dtype=np.int64)
    raise ValueError(f"Unknown split: {split}")


def episode_seed(split, seed, index):
    """Interleaved, disjoint split seed namespaces, independent of loader order."""
    if index < 0 or seed < 0 or index >= 2**32:
        raise ValueError("Require nonnegative seed and 0 <= episode index < 2**32")
    return int(3 * (int(seed) * 2**32 + int(index)) + SPLIT_CODE[split])


def centered_view(world, camera, size):
    """Extract a camera-centred toroidal view in row/column order."""
    n = world.shape[-1]
    rows = (np.arange(size) + int(camera[0]) - size // 2) % n
    cols = (np.arange(size) + int(camera[1]) - size // 2) % n
    return world[np.ix_(rows, cols)]


def render_world(sprites, positions, world_size):
    """Place top-left-anchored sprites, wrapping edges and taking max overlaps."""
    canvas = np.zeros((world_size, world_size), dtype=np.float32)
    for sprite, position in zip(sprites, positions):
        side = sprite.shape[-1]
        rows = (int(position[0]) + np.arange(side)) % world_size
        cols = (int(position[1]) + np.arange(side)) % world_size
        ix = np.ix_(rows, cols)
        canvas[ix] = np.maximum(canvas[ix], sprite)
    return canvas


class MNISTWorldDataset(Dataset):
    """On-demand episodes; DataLoader adds the leading batch dimension.

    observation[t] is the current partial view; action[t] moves the camera
    from t to t+1; future_observation[t] is the view after that action and
    one object-motion step. The last action therefore also has a valid target.

    Only observation and action are model inputs. Metadata, full worlds and
    future observations are supervision/evaluation fields, never inputs.
    """

    def __init__(self, root, split, n_episodes, config=None, seed=0,
                 include_world=False, download=False):
        self.config = config or WorldConfig()
        self.split = {"val": "validation"}.get(split, split)
        self.indices = identity_indices(self.split)
        self.n_episodes = int(n_episodes)
        if self.n_episodes < 1:
            raise ValueError("n_episodes must be positive")
        self.seed = int(seed)
        self.include_world = include_world
        self.root = ensure_mnist(root, download=download)
        prefix = "t10k" if self.split == "test" else "train"
        self.images = _read_idx(self.root / f"{prefix}-images-idx3-ubyte.gz")
        self.labels = _read_idx(self.root / f"{prefix}-labels-idx1-ubyte.gz")
        self.identity_source = "MNIST-test" if self.split == "test" else "MNIST-train"
        self._sprite_cache = {}

    def __len__(self):
        return self.n_episodes

    def _sprite(self, index):
        index = int(index)
        if index not in self._sprite_cache:
            image = torch.from_numpy(self.images[index]).float()[None, None] / 255
            resized = F.interpolate(image, size=(self.config.sprite_size,) * 2,
                                    mode="bilinear", align_corners=False,
                                    antialias=True)
            self._sprite_cache[index] = resized[0, 0].numpy()
        return self._sprite_cache[index]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        cfg = self.config
        seed = episode_seed(self.split, self.seed, index)
        rng = np.random.default_rng(seed)
        digit_ids = rng.choice(self.indices, cfg.n_objects, replace=False)
        sprites = [self._sprite(i) for i in digit_ids]
        velocity_ids = rng.integers(0, len(VELOCITIES), cfg.n_objects)
        velocities = np.asarray(VELOCITIES, dtype=np.int64)[velocity_ids]
        if not cfg.dynamic:
            velocities[:] = 0
        positions0 = rng.integers(0, cfg.world_size, (cfg.n_objects, 2))
        camera0 = rng.integers(0, cfg.world_size, 2)
        n_blocks = (cfg.sequence_length + cfg.camera_dwell - 1) // cfg.camera_dwell
        camera_choices = np.asarray(VELOCITIES, dtype=np.int64)
        block_actions = camera_choices[rng.integers(0, len(camera_choices), n_blocks)]
        actions = np.repeat(block_actions, cfg.camera_dwell, axis=0)[:cfg.sequence_length]
        cameras = np.empty((cfg.sequence_length + 1, 2), dtype=np.int64)
        cameras[0] = camera0
        cameras[1:] = (camera0 + np.cumsum(actions, axis=0)) % cfg.world_size
        times = np.arange(cfg.sequence_length + 1)[:, None, None]
        positions = (positions0[None] + times * velocities[None]) % cfg.world_size
        views = np.empty((cfg.sequence_length + 1, 1, cfg.patch_size, cfg.patch_size),
                         dtype=np.float32)
        worlds = []
        ego_worlds = []
        for t in range(cfg.sequence_length + 1):
            world = render_world(sprites, positions[t], cfg.world_size)
            views[t, 0] = centered_view(world, cameras[t], cfg.patch_size)
            if self.include_world:
                worlds.append(world[None])
                ego_worlds.append(centered_view(world, cameras[t], cfg.world_size)[None])
        result = {
            "observation": torch.from_numpy(views[:-1].copy()),
            "action": torch.from_numpy(actions.copy()),
            "future_observation": torch.from_numpy(views[1:].copy()),
            "metadata": {
                "episode_seed": seed,
                "digit_ids": torch.from_numpy(digit_ids),
                "digit_labels": torch.from_numpy(self.labels[digit_ids].astype(np.int64)),
                "identity_source": self.identity_source,
                "position": torch.from_numpy(positions),
                "velocity": torch.from_numpy(velocities.copy()),
                "camera": torch.from_numpy(cameras),
            },
        }
        if self.include_world:
            result["world"] = torch.from_numpy(np.stack(worlds[:-1]))
            result["ego_world"] = torch.from_numpy(np.stack(ego_worlds[:-1]))
            result["future_ego_world"] = torch.from_numpy(np.stack(ego_worlds[1:]))
        return result
