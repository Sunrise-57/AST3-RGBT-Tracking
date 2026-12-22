"""
BAT-compatible READ-style test-time adaptation.

The current BAT implementation uses convolutional RGB-T fusion
(tbsi_fuse_search) rather than READ's original self-adaptive attention fusion
layer. Therefore this module implements READ-style robust adaptation: it applies
READ's confidence-aware loss to the fused response map and updates only fused
fusion/head parameters.
"""

from copy import deepcopy
import math

import torch
import torch.nn as nn

from .tta_losses_bat import (
    confidence_aware_loss,
    disable_stochastic_layers,
    response_balance_loss,
)


class READ(nn.Module):
    def __init__(self, model, optimizer, steps=1, episodic=False,
                 gamma=math.exp(-1), balance_weight=0.0, grad_clip_norm=0.0,
                 update_interval=1):
        super().__init__()
        self.model = model
        self.box_head = model.box_head
        self.optimizer = optimizer
        self.steps = max(1, int(steps))
        self.episodic = episodic
        self.gamma = float(gamma)
        self.balance_weight = float(balance_weight)
        self.grad_clip_norm = float(grad_clip_norm)
        self.update_interval = max(1, int(update_interval))
        self.forward_id = 0
        self.model_state, self.optimizer_state = copy_model_and_optimizer(self.model, self.optimizer)

    def forward(self, x):
        if self.episodic:
            self.reset()
        outputs = None
        for _ in range(self.steps):
            self.forward_id += 1
            outputs = forward_and_adapt_read(
                x=x,
                model=self.model,
                optimizer=self.optimizer,
                gamma=self.gamma,
                balance_weight=self.balance_weight,
                grad_clip_norm=self.grad_clip_norm,
                do_update=(self.forward_id % self.update_interval == 0),
            )
        return outputs

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise RuntimeError("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer, self.model_state, self.optimizer_state)
        self.forward_id = 0


@torch.enable_grad()
def forward_and_adapt_read(x, model, optimizer, gamma=math.exp(-1), balance_weight=0.0,
                           grad_clip_norm=0.0, do_update=True):
    outputs = model(**x)
    score_map = outputs["score_map"]

    loss = confidence_aware_loss(score_map, gamma=gamma)
    if balance_weight and balance_weight > 0:
        loss = loss + float(balance_weight) * response_balance_loss(score_map)

    loss.backward()

    if do_update:
        if grad_clip_norm and grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(_optimizer_params(optimizer), grad_clip_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return outputs


def _optimizer_params(optimizer):
    params = []
    for group in optimizer.param_groups:
        params.extend(group["params"])
    return params


def collect_params(model):
    """Collect fusion and fused-head parameters only."""
    params, names = [], []
    allowed_prefixes = ("tbsi_fuse_search", "box_head")
    for name, p in model.named_parameters():
        if name.startswith(allowed_prefixes):
            params.append(p)
            names.append(name)
    return params, names


def configure_model(model):
    model.requires_grad_(False)
    disable_stochastic_layers(model)
    # READ-style: update only fused fusion/head parameters. Backbones and
    # unimodal heads remain frozen; final prediction remains fused RGBT.
    for module_name in ["tbsi_fuse_search", "box_head"]:
        module = getattr(model, module_name, None)
        if module is not None:
            module.train()
            for p in module.parameters():
                p.requires_grad_(True)
    return model


def copy_model_and_optimizer(model, optimizer):
    return deepcopy(model.state_dict()), deepcopy(optimizer.state_dict())


def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)
