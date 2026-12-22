"""
BAT-compatible SAR-style test-time adaptation.

This is a tracking adaptation of SAR. The classification entropy is replaced by
an x/y marginal response-map entropy. The update uses a SAM-style two-step
perturb-and-update procedure on BatchNorm affine parameters of the fused head.
"""

from copy import deepcopy
import math

import torch
import torch.nn as nn

from .tta_losses_bat import (
    configure_bn_for_tta,
    disable_stochastic_layers,
    iter_batchnorm_affine,
    marginal_xy_entropy,
)


class SAR(nn.Module):
    def __init__(self, model, optimizer, steps=1, episodic=False,
                 e_margin=None, rho=0.05, grad_clip_norm=0.0):
        super().__init__()
        self.model = model
        self.box_head = model.box_head
        self.optimizer = optimizer
        self.steps = max(1, int(steps))
        self.episodic = episodic
        self.e_margin = e_margin
        self.rho = float(rho)
        self.grad_clip_norm = float(grad_clip_norm)
        self.model_state, self.optimizer_state = copy_model_and_optimizer(self.model, self.optimizer)

    def forward(self, x):
        if self.episodic:
            self.reset()
        outputs = None
        for _ in range(self.steps):
            outputs = forward_and_adapt_sar(
                x=x,
                model=self.model,
                optimizer=self.optimizer,
                e_margin=self.e_margin,
                rho=self.rho,
                grad_clip_norm=self.grad_clip_norm,
            )
        return outputs

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise RuntimeError("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer, self.model_state, self.optimizer_state)


@torch.enable_grad()
def forward_and_adapt_sar(x, model, optimizer, e_margin=None, rho=0.05, grad_clip_norm=0.0):
    outputs = model(**x)
    entropies = marginal_xy_entropy(outputs["score_map"])

    if e_margin is None:
        # Max marginal entropy is about 2*log(feat_sz). Keep the threshold loose
        # enough for single-frame tracking updates.
        feat_len = outputs["score_map"].flatten(1).shape[1]
        e_margin = 0.75 * math.log(float(feat_len))

    reliable = entropies < float(e_margin)
    if reliable.sum().item() == 0:
        optimizer.zero_grad(set_to_none=True)
        return outputs

    loss = entropies[reliable].mean()
    loss.backward()

    if grad_clip_norm and grad_clip_norm > 0:
        torch.nn.utils.clip_grad_norm_(_optimizer_params(optimizer), grad_clip_norm)

    grad_norm = _grad_norm(optimizer)
    if not torch.isfinite(grad_norm) or grad_norm.item() <= 0:
        optimizer.zero_grad(set_to_none=True)
        return outputs

    # First SAM step: perturb weights along gradient direction.
    e_ws = []
    scale = float(rho) / (grad_norm + 1e-12)
    with torch.no_grad():
        for group in optimizer.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    e_ws.append((p, None))
                    continue
                e_w = p.grad * scale.to(p.device) if torch.is_tensor(scale) else p.grad * scale
                p.add_(e_w)
                e_ws.append((p, e_w))

    optimizer.zero_grad(set_to_none=True)

    # Second SAM step: optimize entropy at perturbed weights.
    outputs_perturbed = model(**x)
    entropies_perturbed = marginal_xy_entropy(outputs_perturbed["score_map"])
    reliable_perturbed = entropies_perturbed < float(e_margin)
    if reliable_perturbed.sum().item() > 0:
        loss_perturbed = entropies_perturbed[reliable_perturbed].mean()
        loss_perturbed.backward()

    # Restore original weights before the optimizer step.
    with torch.no_grad():
        for p, e_w in e_ws:
            if e_w is not None:
                p.sub_(e_w)

    if reliable_perturbed.sum().item() > 0:
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return outputs


def _optimizer_params(optimizer):
    params = []
    for group in optimizer.param_groups:
        params.extend(group["params"])
    return params


def _grad_norm(optimizer):
    norms = []
    for p in _optimizer_params(optimizer):
        if p.grad is not None:
            norms.append(torch.norm(p.grad.detach(), p=2))
    if len(norms) == 0:
        device = _optimizer_params(optimizer)[0].device
        return torch.zeros([], device=device)
    return torch.norm(torch.stack(norms), p=2)


def collect_params(module):
    params, names = [], []
    for name, p in iter_batchnorm_affine(module):
        params.append(p)
        names.append(name)
    return params, names


def configure_model(model):
    model.box_head.train()
    model.requires_grad_(False)
    disable_stochastic_layers(model)
    configure_bn_for_tta(model.box_head)
    return model


def copy_model_and_optimizer(model, optimizer):
    return deepcopy(model.state_dict()), deepcopy(optimizer.state_dict())


def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)
