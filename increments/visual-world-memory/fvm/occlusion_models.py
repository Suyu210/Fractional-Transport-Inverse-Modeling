"""Comparable memory kernels for short-training, long-occlusion prediction.

Every temporal trace receives the same unit-gain observation. The positive
summary weights are the actual exponential masses, so the injected kernel is
``k(age) = sum(c[j] * rho[j]**age)`` and ``k(0) = 1`` for every method. The
spatial transport, writer, evidence normalization, and decoder are inherited
from the first pilot.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .models import MemoryState, VisualMemory, _positive_power_masses


METHODS = ("fractional", "free", "uniform", "free_uniform", "single", "single_matched")


class OcclusionMemory(VisualMemory):
    """Motion-aligned memory with directly comparable effective kernel masses.

    ``free`` starts at the fixed fractional masses; ``free_uniform`` starts at
    uniform masses. The two free variants learn only the mixture weights, with
    the same fixed poles as the other multi-scale variants. ``single_matched``
    spends the multi-scale state budget on extra feature channels instead.
    """

    def __init__(self, method: str, cfg: Mapping[str, Any]) -> None:
        if method not in METHODS:
            raise ValueError(f"Unknown occlusion method: {method}")
        channels = int(cfg.get("channels", 2))
        modes = int(cfg.get("modes", 4))
        is_single = method in {"single", "single_matched"}
        if method == "single_matched":
            channels = modes * (channels + 1) - 1
        timescale_key = "matched_single_timescale" if method == "single_matched" else "single_timescale"
        timescale = float(cfg.get(timescale_key, cfg.get("single_timescale", 8.0)))
        if timescale <= 0:
            raise ValueError("The single-scale time constant must be positive")

        super().__init__(
            world_size=int(cfg.get("world_size", 48)),
            patch_size=int(cfg.get("patch_size", 24)),
            channels=channels,
            modes=modes,
            aligned=True,
            kernel="exponential" if is_single else "fractional",
            alpha=float(cfg.get("alpha", 0.5)),
            hidden_channels=24,
            max_timescale=float(cfg.get("max_timescale", 256.0)),
            exponential_timescale=timescale,
            kernel_fit_horizon=int(cfg.get("kernel_fit_horizon", 96)),
        )
        self.method = method
        self.kernel = method
        if method in {"fractional", "free"}:
            masses = _positive_power_masses(self.rho, self.alpha, self.kernel_fit_horizon)
            weights = masses / masses.sum()
        else:
            weights = torch.full((self.modes,), 1.0 / self.modes)
        self.fixed_weights = weights
        if method in {"free", "free_uniform"}:
            self.weight_logits = nn.Parameter(weights.clamp_min(1e-12).log())

    def impulse_kernel(self, ages: Tensor) -> Tensor:
        """Unit-at-zero injected kernel before evidence normalization."""
        ages = ages.to(device=self.rho.device, dtype=torch.float32)
        return (self.spectrum_weights()[:, None] * self.rho[:, None].pow(ages[None])).sum(0)

    def observe(self, state: Mapping[str, Tensor], patch: Tensor) -> MemoryState:
        """Add the current visible evidence with unit gain to every mode."""
        if patch.shape[-3:] != (1, self.patch_size, self.patch_size):
            raise ValueError("patch must have shape [batch, 1, patch_size, patch_size]")
        bank, _, _ = self._bank_input(state)
        encoded = self.writer(torch.cat((patch.float(), bank), dim=1))
        gate = encoded[:, : self.n_velocities].float().softmax(dim=1).unsqueeze(2)
        if self.channels == 1:
            features = patch.float()
        else:
            features = torch.cat((patch.float(), encoded[:, self.n_velocities :].float().tanh()), dim=1)
        offset = (self.world_size - self.patch_size) // 2
        padding = (offset, offset, offset, offset)
        values = F.pad(gate * features[:, None], padding)[:, None]
        evidence = F.pad(gate, padding)[:, None]
        return {
            "values": state["values"] + values,
            "evidence": state["evidence"] + evidence,
        }


def build_occlusion_model(
    method: str,
    cfg: Mapping[str, Any],
    device: torch.device | str | None = None,
) -> OcclusionMemory:
    """Create an occlusion model with the same recurrence API as the pilot."""
    model = OcclusionMemory(method, cfg)
    return model if device is None else model.to(device)
