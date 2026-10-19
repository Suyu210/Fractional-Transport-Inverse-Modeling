"""Episode caches and evaluation masks for short-context occlusion experiments.

Only ``observation`` and ``action`` are inference inputs. The foreground mask
identifies objects sufficiently observed in the initial context; neither that
mask nor the object-identity metadata is supplied to the model.
"""

import numpy as np
import torch

from .data import MNISTWorldDataset, WorldConfig, centered_view, render_world


def known_foreground_mask(dataset, sample, context_frames, threshold=0.15):
    """Return a boolean mask and the count of context-observed objects.

    An object qualifies when at least two context frames each contain at least
    half of its full sprite intensity. Only pixels contributing to the maximum
    composite count as visible: a brighter overlapping object hides the dimmer
    one. Qualification uses the context only. At every scored frame, the mask
    is the union of qualifying objects' contributing pixels above ``threshold``
    in the current camera view. Equal-valued maxima count for both objects.
    """
    cfg = dataset.config
    length = sample["observation"].shape[0]
    if not 2 <= context_frames <= length:
        raise ValueError("Require 2 <= context_frames <= episode length")
    if not 0 <= threshold < 1:
        raise ValueError("Require 0 <= foreground threshold < 1")
    metadata = sample["metadata"]
    positions = metadata["position"].numpy()
    cameras = metadata["camera"].numpy()
    composite_views = sample["observation"][:, 0].numpy()
    mask = np.zeros((length, 1, cfg.patch_size, cfg.patch_size), dtype=bool)
    seen_count = 0
    for object_index, digit_id in enumerate(metadata["digit_ids"].tolist()):
        sprite = dataset._sprite(digit_id)
        full_intensity = float(sprite.sum(dtype=np.float64))
        if full_intensity <= 0:
            continue
        object_views = []
        for time in range(length):
            world = render_world([sprite], [positions[time, object_index]],
                                 cfg.world_size)
            object_views.append(centered_view(world, cameras[time], cfg.patch_size))
        object_views = np.stack(object_views)
        contributes = object_views >= composite_views - 1e-7
        visible_intensity = np.where(contributes[:context_frames],
                                     object_views[:context_frames], 0).sum(
                                         axis=(1, 2), dtype=np.float64)
        if np.count_nonzero(visible_intensity >= 0.5 * full_intensity) < 2:
            continue
        seen_count += 1
        mask[:, 0] |= (object_views > threshold) & contributes
    return torch.from_numpy(mask), seen_count


def cache_occlusion_split(root, split, count, cfg, length):
    """Materialize a deterministic CPU cache, preserving the base split rules.

    ``root`` is the directory containing the verified MNIST gzip archives;
    downloads are disabled. ``cfg`` is an experiment configuration mapping.
    The returned tensors have episode/time leading dimensions. ``length`` is
    bounded by the world size so the first frame's full-world repeat at time
    ``world_size`` never enters a scored episode.

    Returns observation [N,T,1,P,P], action [N,T,2], known_foreground
    [N,T,1,P,P] (bool), and seen_object_count [N] (int64). The last two fields
    are evaluation metadata, and all episodes are retained regardless of count.
    """
    context = int(cfg["context_frames"])
    world_size = int(cfg.get("world_size", 48))
    length = int(length)
    if not 2 <= context <= length <= world_size:
        raise ValueError("Require 2 <= context_frames <= length <= world_size")
    world_config = WorldConfig(
        world_size=world_size,
        patch_size=int(cfg.get("patch_size", 24)),
        sprite_size=int(cfg.get("sprite_size", 10)),
        n_objects=int(cfg.get("n_objects", 3)),
        sequence_length=length,
        camera_dwell=int(cfg.get("camera_dwell", 8)),
        dynamic=True,
    )
    dataset = MNISTWorldDataset(root, split, count, world_config,
                                seed=int(cfg.get("data_seed", 10419)),
                                include_world=False, download=False)
    observations, actions, masks, counts = [], [], [], []
    for index in range(len(dataset)):
        sample = dataset[index]
        mask, seen_count = known_foreground_mask(
            dataset, sample, context, float(cfg.get("foreground_threshold", 0.15)))
        observations.append(sample["observation"])
        actions.append(sample["action"])
        masks.append(mask)
        counts.append(seen_count)
    return {
        "observation": torch.stack(observations),
        "action": torch.stack(actions),
        "known_foreground": torch.stack(masks),
        "seen_object_count": torch.tensor(counts, dtype=torch.int64),
    }
