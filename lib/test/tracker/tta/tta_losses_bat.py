"""
Tracking-oriented utilities for BAT/CG3T test-time adaptation.

These losses operate on BAT response maps instead of classification logits.
They are used by SAR-style, MM-TTA-style and READ-style adapters.
"""

import math
from typing import Iterable, List

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from timm.layers import DropPath
except ImportError:  # older timm
    from timm.models.layers import DropPath


def disable_stochastic_layers(module: nn.Module) -> nn.Module:
    """Disable dropout/drop-path while keeping the requested train/eval state."""
    for m in module.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
        if isinstance(m, DropPath):
            m.drop_prob = 0.0
    return module


def iter_batchnorm_affine(module: nn.Module):
    """Yield BatchNorm2d affine parameters and names."""
    for nm, m in module.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            for pn, p in m.named_parameters(recurse=False):
                if pn in ("weight", "bias"):
                    yield f"{nm}.{pn}" if nm else pn, p


def configure_bn_for_tta(module: nn.Module) -> None:
    """Enable BN affine adaptation and force current-batch statistics."""
    for m in module.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.requires_grad_(True)
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None


def softmax_entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Per-sample entropy of softmax(logits), shape [B]."""
    probs = logits.softmax(dim=1)
    log_probs = logits.log_softmax(dim=1)
    return -(probs * log_probs).sum(dim=1)


def spatial_entropy(score_map: torch.Tensor) -> torch.Tensor:
    """Per-sample flat spatial entropy of a response map, shape [B]."""
    logits = score_map.flatten(1)
    return softmax_entropy_from_logits(logits)


def marginal_xy_entropy(score_map: torch.Tensor) -> torch.Tensor:
    """
    Per-sample entropy of x/y marginal response distributions.

    BAT/Tent-style response maps are not class logits. Summing along the two
    spatial axes gives two 1-D localization distributions whose entropy is a
    stable tracking uncertainty proxy.
    """
    b = score_map.shape[0]
    x_logits = score_map.sum(dim=2).view(b, -1)
    y_logits = score_map.sum(dim=3).view(b, -1)
    return softmax_entropy_from_logits(x_logits) + softmax_entropy_from_logits(y_logits)


def score_map_to_prob(score_map: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalize a non-negative score map to a flat probability vector [B, HW]."""
    flat = score_map.flatten(1).clamp_min(eps)
    return flat / (flat.sum(dim=1, keepdim=True) + eps)


def entropy_from_prob(prob: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Per-sample entropy for a normalized probability vector [B, N]."""
    prob = prob.clamp_min(eps)
    return -(prob * prob.log()).sum(dim=1)


def soft_cross_entropy_from_prob(pred_prob: torch.Tensor, target_prob: torch.Tensor,
                                 eps: float = 1e-8) -> torch.Tensor:
    """Per-sample soft cross entropy H(target, pred), both [B, N]."""
    return -(target_prob.detach() * (pred_prob.clamp_min(eps)).log()).sum(dim=1)


def symmetric_kl_from_prob(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Per-sample symmetric KL between normalized probability vectors [B, N]."""
    p = p.clamp_min(eps)
    q = q.clamp_min(eps)
    kl_pq = (p * (p.log() - q.log())).sum(dim=1)
    kl_qp = (q * (q.log() - p.log())).sum(dim=1)
    return 0.5 * (kl_pq + kl_qp)


def peak_confidence(score_map: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Raw peak confidence of a response map, shape [B].

    Center heads already sigmoid the score map. For READ-style confidence-aware
    adaptation, raw peak confidence is more appropriate than softmax peak because
    softmax peaks over 16x16 positions are usually much smaller than e^-1.
    """
    return score_map.flatten(1).max(dim=1).values.clamp(min=eps, max=1.0 - eps)


def confidence_aware_loss(score_map: torch.Tensor, gamma: float = math.exp(-1)) -> torch.Tensor:
    """
    READ confidence-aware loss adapted to tracking response maps.

    L = p * log(e * gamma / p), where p is the raw peak response confidence.
    Its derivative w.r.t. p is log(gamma) - log(p): high-confidence responses
    p > gamma are amplified; low-confidence responses p < gamma are suppressed.
    """
    p = peak_confidence(score_map)
    gamma_t = torch.as_tensor(float(gamma), dtype=p.dtype, device=p.device).clamp(min=1e-6, max=1.0 - 1e-6)
    return (p * torch.log(math.e * gamma_t / p)).mean()


def response_balance_loss(score_map: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Optional READ-style balance term on the spatial response distribution.

    For tracking this term should usually be small or disabled because a highly
    concentrated target response is desirable. Use only for explicit ablations.
    """
    prob = score_map_to_prob(score_map, eps=eps).mean(dim=0)
    return (prob.clamp_min(eps) * prob.clamp_min(eps).log()).sum()


def make_soft_pseudo_target(score_maps: List[torch.Tensor], temperature: float = 1.0,
                            eps: float = 1e-8):
    """
    Build an MM-TTA-style soft pseudo target from multiple branch response maps.

    Reliability is estimated by negative entropy. Lower entropy branches obtain
    larger weights. Returns: target_prob [B, N], weights [B, M], entropies [B, M].
    """
    probs = [score_map_to_prob(s, eps=eps) for s in score_maps]
    entropies = torch.stack([entropy_from_prob(p, eps=eps) for p in probs], dim=1)  # [B, M]
    weights = torch.softmax(-entropies / max(float(temperature), eps), dim=1)       # [B, M]
    target = 0.0
    for i, p in enumerate(probs):
        target = target + weights[:, i:i + 1] * p.detach()
    target = target / (target.sum(dim=1, keepdim=True) + eps)
    return target.detach(), weights.detach(), entropies.detach()


def make_hard_pseudo_target(score_maps: List[torch.Tensor], eps: float = 1e-8):
    """
    Select the lowest-entropy branch as the pseudo target for each sample.
    Returns: target_prob [B, N], selected_idx [B], entropies [B, M].
    """
    probs = [score_map_to_prob(s, eps=eps) for s in score_maps]
    entropies = torch.stack([entropy_from_prob(p, eps=eps) for p in probs], dim=1)
    selected_idx = entropies.argmin(dim=1)
    b = selected_idx.shape[0]
    stacked = torch.stack(probs, dim=1)  # [B, M, N]
    target = stacked[torch.arange(b, device=selected_idx.device), selected_idx]
    return target.detach(), selected_idx.detach(), entropies.detach()
