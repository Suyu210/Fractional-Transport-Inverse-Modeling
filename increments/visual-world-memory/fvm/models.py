"""Causal spatial memories with a shared visual writer and prediction head.

All positions and actions use image coordinates (dy, dx). A velocity bank is a
fixed set of hypotheses, never an input from the simulator. Temporal modes are
combined before either learned network sees them, so a separate output matrix
cannot cancel the spectral weights. Persistent tensors remain float32 under
automatic mixed precision.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F


MemoryState = dict[str, Tensor]


def _positive_power_masses(rho: Tensor, alpha: float, horizon: int) -> Tensor:
    """Fit a prescribed kernel, with no images, labels, or validation data.

    The small fixed dictionary permits exact active-set enumeration for
    nonnegative least squares. Relative-error weighting covers both recent
    and older history. Four modes require only fifteen least-squares solves.
    """
    if len(rho) > 10:
        raise ValueError("The pilot's exact positive kernel fit supports at most 10 modes")
    ages = torch.arange(horizon + 1, dtype=torch.float64)
    target = (1.0 + ages).pow(alpha - 1.0)
    basis = rho.double()[None].pow(ages[:, None]) / target[:, None]
    ones = torch.ones_like(target)
    best_error = float("inf")
    best_mass = torch.zeros(len(rho), dtype=torch.float64)
    for size in range(1, len(rho) + 1):
        for active in combinations(range(len(rho)), size):
            active_basis = basis[:, active]
            solution = torch.linalg.lstsq(active_basis, ones).solution
            if bool((solution < 0).any()):
                continue
            error = float((active_basis @ solution - ones).square().sum())
            if error < best_error:
                best_error = error
                best_mass.zero_()
                best_mass[list(active)] = solution
    return best_mass.float()


def state_nbytes(state: Mapping[str, Tensor]) -> int:
    """Bytes in all persistent tensors, including the batch dimension."""
    return sum(value.numel() * value.element_size() for value in state.values())


def state_detach(state: Mapping[str, Tensor]) -> MemoryState:
    return {name: value.detach() for name, value in state.items()}


class VisualMemory(nn.Module):
    """Finite exponential traces transported in camera-relative coordinates.

    Call observe(state, image_t), then advance(state, action_t), then read(state)
    to predict image_(t+1). During an open-loop rollout only advance/read are
    called. advance ages the traces even when no image is observed.

    Fractional/free models share poles and state dimensions. The exponential
    and persistent references use one actual temporal mode, without padding
    their storage to the multi-mode budget. `alpha` is the fractional integral
    order; the regularized power kernel decays with exponent 1-alpha.
    """

    def __init__(
        self,
        world_size: int = 48,
        patch_size: int = 24,
        channels: int = 2,
        modes: int = 4,
        aligned: bool = True,
        kernel: str = "fractional",
        alpha: float = 0.5,
        hidden_channels: int = 24,
        max_timescale: float = 256.0,
        exponential_timescale: float = 8.0,
        kernel_fit_horizon: int = 96,
    ) -> None:
        super().__init__()
        if kernel not in {"fractional", "free", "exponential", "persistent"}:
            raise ValueError(f"Unknown kernel: {kernel}")
        if not (0 < alpha < 1):
            raise ValueError("alpha must be between zero and one")
        if channels < 1 or modes < 1 or patch_size > world_size:
            raise ValueError("Invalid state or patch dimensions")
        if (world_size - patch_size) % 2:
            raise ValueError("world_size and patch_size must have equal parity")
        self.world_size = int(world_size)
        self.patch_size = int(patch_size)
        self.channels = int(channels)
        self.modes = 1 if kernel in {"exponential", "persistent"} else int(modes)
        self.aligned = bool(aligned)
        self.kernel = kernel
        self.alpha = float(alpha)
        self.kernel_fit_horizon = int(kernel_fit_horizon)
        self.n_velocities = 9
        self.register_buffer(
            "velocities",
            torch.tensor([(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)], dtype=torch.long),
        )
        if kernel == "persistent":
            rho = torch.ones(1)
        elif kernel == "exponential":
            rho = torch.exp(torch.tensor([-1.0 / exponential_timescale]))
        else:
            timescales = torch.logspace(0, math.log10(max_timescale), self.modes)
            rho = torch.exp(-1.0 / timescales)
        self.register_buffer("rho", rho)
        # A regularized power kernel (1+t)^(-beta) has positive Laplace density.
        # Fit its positive exponential masses on a prescribed age interval.
        # Divide by the write gain so that the effective injected impulse
        # kernel, not merely the list of stored-state weights, matches the fit.
        if kernel in {"fractional", "free"}:
            mass = _positive_power_masses(rho, alpha, self.kernel_fit_horizon)
            initial_weights = mass / (1.0 - rho)
            initial_weights /= initial_weights.sum()
        else:
            initial_weights = torch.ones(1)
        self.register_buffer("fixed_weights", initial_weights)
        if kernel == "free":
            self.weight_logits = nn.Parameter(initial_weights.clamp_min(1e-8).log())
        else:
            self.register_parameter("weight_logits", None)

        bank_channels = self.n_velocities * (self.channels + 1)
        self.writer = nn.Sequential(
            nn.Conv2d(1 + bank_channels, hidden_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, self.n_velocities + self.channels - 1, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(bank_channels, hidden_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, 1, 1),
        )
        # Start from the transported image estimate; learn a local correction.
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def spectrum_weights(self) -> Tensor:
        return self.fixed_weights if self.weight_logits is None else self.weight_logits.softmax(0)

    def impulse_kernel(self, ages: Tensor) -> Tensor:
        """The unnormalized discrete kernel before evidence normalization."""
        ages = ages.to(device=self.rho.device, dtype=torch.float32)
        gains = torch.ones_like(self.rho) if self.kernel == "persistent" else 1.0 - self.rho
        return (self.spectrum_weights()[:, None] * gains[:, None] * self.rho[:, None].pow(ages[None])).sum(0)

    def init_state(self, batch: int, device: torch.device | str | None = None) -> MemoryState:
        device = self.rho.device if device is None else device
        shape = (int(batch), self.modes, self.n_velocities)
        return {
            "values": torch.zeros(*shape, self.channels, self.world_size, self.world_size, device=device, dtype=torch.float32),
            "evidence": torch.zeros(*shape, 1, self.world_size, self.world_size, device=device, dtype=torch.float32),
        }

    @property
    def state_per_sample_bytes(self) -> int:
        return self.modes * self.n_velocities * (self.channels + 1) * self.world_size**2 * 4

    @staticmethod
    def state_nbytes(state: Mapping[str, Tensor]) -> int:
        return state_nbytes(state)

    def _crop(self, image: Tensor) -> Tensor:
        offset = (self.world_size - self.patch_size) // 2
        return image[..., offset : offset + self.patch_size, offset : offset + self.patch_size]

    def _summary(self, state: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
        weights = self.spectrum_weights().float().view(1, self.modes, 1, 1, 1, 1)
        values = (state["values"] * weights).sum(dim=1)
        evidence = (state["evidence"] * weights).sum(dim=1)
        features = values / evidence.clamp_min(1e-6)
        return features, evidence

    def _bank_input(self, state: Mapping[str, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        features, evidence = self._summary(state)
        features, evidence = self._crop(features), self._crop(evidence)
        confidence = evidence / (1.0 + evidence)
        bank = torch.cat((features, confidence), dim=2).flatten(1, 2)
        return bank, features, evidence

    def observe(self, state: Mapping[str, Tensor], patch: Tensor) -> MemoryState:
        """Assimilate only the current visible patch; preserve unobserved cells."""
        if patch.shape[-3:] != (1, self.patch_size, self.patch_size):
            raise ValueError("patch must have shape [batch, 1, patch_size, patch_size]")
        bank, _, _ = self._bank_input(state)
        encoded = self.writer(torch.cat((patch.float(), bank), dim=1))
        gate = encoded[:, : self.n_velocities].float().softmax(dim=1).unsqueeze(2)
        # Channel zero explicitly preserves observed intensity. Other channels
        # are learned visual features; all modes receive exactly the same write.
        if self.channels == 1:
            features = patch.float()
        else:
            features = torch.cat((patch.float(), encoded[:, self.n_velocities :].float().tanh()), dim=1)
        write_values = gate * features[:, None]
        offset = (self.world_size - self.patch_size) // 2
        padding = (offset, offset, offset, offset)
        values = F.pad(write_values, padding)[:, None]
        evidence = F.pad(gate, padding)[:, None]
        if self.kernel == "persistent":
            mask = F.pad(torch.ones_like(patch[:, None]), padding)[:, None]
            return {
                "values": state["values"] * (1.0 - mask) + values,
                "evidence": state["evidence"] * (1.0 - mask) + evidence,
            }
        gain = (1.0 - self.rho).view(1, self.modes, 1, 1, 1, 1)
        return {
            "values": state["values"] + gain * values,
            "evidence": state["evidence"] + gain * evidence,
        }

    def advance(self, state: Mapping[str, Tensor], action: Tensor) -> MemoryState:
        """Move each hypothesis by v-action, then age it by one time step."""
        batch = state["values"].shape[0]
        if action.shape != (batch, 2):
            raise ValueError("action must have shape [batch, 2] in (dy, dx) order")
        camera = action.to(device=self.rho.device, dtype=torch.long)
        if not self.aligned:
            camera = torch.zeros_like(camera)
        shifts = self.velocities[None] - camera[:, None]
        axis = torch.arange(self.world_size, device=self.rho.device)
        rows = (axis[None, None, :, None] - shifts[:, :, 0, None, None]) % self.world_size
        cols = (axis[None, None, None, :] - shifts[:, :, 1, None, None]) % self.world_size
        indices = (rows * self.world_size + cols).flatten(-2)[:, None, :, None]
        decay = self.rho.view(1, self.modes, 1, 1, 1, 1)
        moved = {}
        for name, value in state.items():
            flat = value.flatten(-2)
            moved[name] = flat.gather(-1, indices.expand_as(flat)).reshape_as(value) * decay
        return moved

    def read_logits(self, state: Mapping[str, Tensor]) -> Tensor:
        bank, features, evidence = self._bank_input(state)
        intensity = (features[:, :, :1] * evidence).sum(1) / evidence.sum(1).clamp_min(1e-6)
        base = intensity.clamp(0.01, 0.99)
        return torch.logit(base) + self.decoder(bank).float()

    def read(self, state: Mapping[str, Tensor]) -> Tensor:
        """Return the predicted local image in [0, 1]."""
        return self.read_logits(state).sigmoid()


def build_model(
    method: str,
    world_size: int = 48,
    patch_size: int = 24,
    channels: int = 2,
    modes: int = 4,
    alpha: float = 0.5,
    **kwargs,
) -> VisualMemory:
    """Construct e.g. fractional_aligned or exponential_unaligned."""
    try:
        kernel, alignment = method.rsplit("_", 1)
    except ValueError as exc:
        raise ValueError("method must have the form kernel_aligned or kernel_unaligned") from exc
    if alignment not in {"aligned", "unaligned"}:
        raise ValueError(f"Unknown alignment: {alignment}")
    return VisualMemory(
        world_size=world_size,
        patch_size=patch_size,
        channels=channels,
        modes=modes,
        aligned=alignment == "aligned",
        kernel=kernel,
        alpha=alpha,
        **kwargs,
    )
