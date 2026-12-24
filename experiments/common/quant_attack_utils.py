"""Utilities for fixed-cell quantization attacks and boundary analysis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from src.protocol.encoding import QuantizationConfig, encode_activation


@dataclass(frozen=True)
class NominalCellConstraint:
    """Finite same-bin interval under a fixed registered encoding config."""

    encoding: str
    effective_mode: str
    quant_config: QuantizationConfig
    reference_encoded: bytes
    lower: torch.Tensor
    upper: torch.Tensor
    raw_lower: torch.Tensor
    raw_upper: torch.Tensor

    def project(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.maximum(torch.minimum(tensor, self.upper), self.lower)

    def encode(self, tensor: torch.Tensor) -> bytes:
        return encode_activation(tensor.detach().cpu(), mode=self.quant_config)

    def preserves_encoding(self, tensor: torch.Tensor) -> bool:
        return self.encode(tensor) == self.reference_encoded

    def normalized_distances(self, tensor: torch.Tensor) -> np.ndarray:
        distance = torch.minimum(tensor - self.raw_lower, self.raw_upper - tensor).clamp_min(0.0)
        half_width = self.half_width_tensor()
        return (distance / half_width).detach().cpu().numpy().astype(np.float32, copy=False)

    def half_width_tensor(self) -> torch.Tensor:
        return ((self.raw_upper - self.raw_lower) * 0.5).abs().clamp_min(1e-8)

    def mean_half_width(self) -> float:
        return float(self.half_width_tensor().mean().item())

    def intersect_linf_box(self, reference: torch.Tensor, epsilon: torch.Tensor | float) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(epsilon, torch.Tensor):
            eps = epsilon.to(reference.device, dtype=reference.dtype)
            if bool(torch.all(eps <= 0.0)):
                return reference.detach().clone(), reference.detach().clone()
        else:
            if epsilon <= 0.0:
                return reference.detach().clone(), reference.detach().clone()
            eps = torch.full_like(reference, float(epsilon))
        ref_lower = reference - eps
        ref_upper = reference + eps
        lower = torch.maximum(self.lower, ref_lower)
        upper = torch.minimum(self.upper, ref_upper)
        empty = lower > upper
        lower = torch.where(empty, reference, lower)
        upper = torch.where(empty, reference, upper)
        return lower, upper


@dataclass(frozen=True)
class AttackResult:
    output_drift_linf: float
    output_drift_l2: float
    relative_drift: float
    label_flip: int
    encoding_preserved: int


def _effective_mode(encoding: str, tensor: torch.Tensor) -> str:
    if encoding != "mixed":
        return encoding
    return "int8" if tensor.ndim >= 3 else "fp16"


def _int8_nominal_constraint(reference: torch.Tensor, encoding: str) -> NominalCellConstraint:
    arr = reference.detach().cpu().numpy().astype(np.float32, copy=False)
    max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
    scale = max_abs / 127.0 if max_abs > 0 else 1.0
    quant_config = QuantizationConfig(
        mode="int8",
        num_bits=8,
        scale=scale,
        zero_point=0,
        granularity="per_tensor",
        channel_axis=1,
    )
    q = np.clip(np.round(arr / scale), -128, 127).astype(np.int16, copy=False)
    center = q.astype(np.float32, copy=False) * scale
    raw_lower = center - 0.5 * scale
    raw_upper = center + 0.5 * scale
    margin = max(scale * 1e-4, 1e-7)
    lower = raw_lower + margin
    upper = raw_upper - margin
    lower_t = torch.from_numpy(lower).to(reference.device, dtype=reference.dtype)
    upper_t = torch.from_numpy(upper).to(reference.device, dtype=reference.dtype)
    raw_lower_t = torch.from_numpy(raw_lower).to(reference.device, dtype=reference.dtype)
    raw_upper_t = torch.from_numpy(raw_upper).to(reference.device, dtype=reference.dtype)
    return NominalCellConstraint(
        encoding=encoding,
        effective_mode="int8",
        quant_config=quant_config,
        reference_encoded=encode_activation(reference.detach().cpu(), mode=quant_config),
        lower=lower_t,
        upper=upper_t,
        raw_lower=raw_lower_t,
        raw_upper=raw_upper_t,
    )


def _fp16_nominal_constraint(reference: torch.Tensor, encoding: str) -> NominalCellConstraint:
    arr = reference.detach().cpu().numpy().astype(np.float32, copy=False)
    q16 = arr.astype(np.float16)
    q32 = q16.astype(np.float32, copy=False)
    neg_inf = np.full_like(q16, -np.inf, dtype=np.float16)
    pos_inf = np.full_like(q16, np.inf, dtype=np.float16)
    prev32 = np.nextafter(q16, neg_inf).astype(np.float32, copy=False)
    next32 = np.nextafter(q16, pos_inf).astype(np.float32, copy=False)
    raw_lower = (prev32 + q32) * 0.5
    raw_upper = (next32 + q32) * 0.5
    width = np.maximum(raw_upper - raw_lower, 1e-8)
    margin = width * 1e-4
    lower = raw_lower + margin
    upper = raw_upper - margin
    lower_t = torch.from_numpy(lower).to(reference.device, dtype=reference.dtype)
    upper_t = torch.from_numpy(upper).to(reference.device, dtype=reference.dtype)
    raw_lower_t = torch.from_numpy(raw_lower).to(reference.device, dtype=reference.dtype)
    raw_upper_t = torch.from_numpy(raw_upper).to(reference.device, dtype=reference.dtype)
    quant_config = QuantizationConfig(mode="fp16", num_bits=16, scale=None, zero_point=0, granularity="per_tensor")
    return NominalCellConstraint(
        encoding=encoding,
        effective_mode="fp16",
        quant_config=quant_config,
        reference_encoded=encode_activation(reference.detach().cpu(), mode=quant_config),
        lower=lower_t,
        upper=upper_t,
        raw_lower=raw_lower_t,
        raw_upper=raw_upper_t,
    )


def build_nominal_constraint(reference: torch.Tensor, encoding: str) -> NominalCellConstraint:
    effective_mode = _effective_mode(encoding, reference)
    if effective_mode == "int8":
        return _int8_nominal_constraint(reference, encoding)
    if effective_mode == "fp16":
        return _fp16_nominal_constraint(reference, encoding)
    raise ValueError(f"Unsupported encoding for nominal-cell analysis: {encoding}")


def boundary_statistics(constraint: NominalCellConstraint, reference: torch.Tensor) -> dict[str, float]:
    distances = constraint.normalized_distances(reference).reshape(-1)
    return {
        "distance_min": float(np.min(distances)) if distances.size else 0.0,
        "distance_mean": float(np.mean(distances)) if distances.size else 0.0,
        "distance_p05": float(np.quantile(distances, 0.05)) if distances.size else 0.0,
        "distance_p50": float(np.quantile(distances, 0.50)) if distances.size else 0.0,
        "boundary_frac_0p10": float(np.mean(distances <= 0.10)) if distances.size else 0.0,
        "boundary_frac_0p25": float(np.mean(distances <= 0.25)) if distances.size else 0.0,
    }


def collect_device_activations(shards: list[nn.Module], x_input: torch.Tensor) -> list[torch.Tensor]:
    activations: list[torch.Tensor] = []
    current = x_input
    for shard in shards:
        with torch.no_grad():
            current = shard(current)
        activations.append(current.detach().clone())
    return activations


def build_suffix_model(shards: list[nn.Module], target_hop: int) -> nn.Module:
    if target_hop < 1 or target_hop >= len(shards):
        raise ValueError(f"target_hop must be in [1, {len(shards) - 1}]")
    return nn.Sequential(*shards[target_hop:]).eval()


def projected_drift_attack(
    reference_activation: torch.Tensor,
    suffix_model: nn.Module,
    lower: torch.Tensor,
    upper: torch.Tensor,
    *,
    restarts: int = 4,
    steps: int = 24,
    step_size: float | None = None,
) -> tuple[torch.Tensor, AttackResult]:
    suffix_model.eval()
    reference = reference_activation.detach()
    with torch.no_grad():
        reference_output = suffix_model(reference).detach()

    span = (upper - lower).abs()
    span_mean = float(span.mean().item())
    resolved_step = step_size if step_size is not None else max(span_mean * 0.35, 1e-6)
    best_candidate = reference
    best_metrics = AttackResult(0.0, 0.0, 0.0, 0, 0)

    for _ in range(max(restarts, 1)):
        if span_mean > 0.0:
            init_noise = (torch.rand_like(reference) * 2.0 - 1.0) * span * 0.5
            candidate = torch.maximum(torch.minimum(reference + init_noise, upper), lower).detach()
        else:
            candidate = reference.clone()
        for _ in range(max(steps, 1)):
            candidate.requires_grad_(True)
            output = suffix_model(candidate)
            loss = (output - reference_output).pow(2).mean()
            grad = torch.autograd.grad(loss, candidate)[0]
            candidate = candidate.detach() + resolved_step * grad.sign()
            candidate = torch.maximum(torch.minimum(candidate, upper), lower)
        with torch.no_grad():
            attacked_output = suffix_model(candidate).detach()
        delta = attacked_output - reference_output
        drift_linf = float(delta.abs().max().item())
        drift_l2 = float(delta.norm().item())
        denom = max(float(reference_output.abs().max().item()), 1e-6)
        relative_drift = drift_linf / denom
        flat_ref = reference_output.reshape(reference_output.shape[0], -1)
        flat_att = attacked_output.reshape(attacked_output.shape[0], -1)
        label_flip = int((flat_ref.argmax(dim=1) != flat_att.argmax(dim=1)).any().item())
        metrics = AttackResult(
            output_drift_linf=drift_linf,
            output_drift_l2=drift_l2,
            relative_drift=relative_drift,
            label_flip=label_flip,
            encoding_preserved=0,
        )
        if metrics.relative_drift > best_metrics.relative_drift:
            best_candidate = candidate.detach().clone()
            best_metrics = metrics

    return best_candidate, best_metrics


def sample_honest_rejection_rate(
    reference_activation: torch.Tensor,
    constraint: NominalCellConstraint,
    epsilon: torch.Tensor | float,
    *,
    trials: int = 4,
) -> float:
    if isinstance(epsilon, torch.Tensor):
        eps = epsilon.to(reference_activation.device, dtype=reference_activation.dtype)
        if bool(torch.all(eps <= 0.0)):
            return 0.0
    else:
        if epsilon <= 0.0:
            return 0.0
        eps = torch.full_like(reference_activation, float(epsilon))
    reject_count = 0
    for _ in range(max(trials, 1)):
        noise = (torch.rand_like(reference_activation) * 2.0 - 1.0) * eps
        perturbed = reference_activation + noise
        if not constraint.preserves_encoding(perturbed):
            reject_count += 1
    return reject_count / max(trials, 1)
