"""
BAT-compatible MM-TTA-style test-time adaptation.

This is adapted from MM-TTA to RGBT tracking. Instead of semantic pseudo-labels,
it builds a pseudo response distribution from the fused/RGB/TIR response maps.
The final tracker output remains the fused RGBT prediction; the pseudo response
only supervises online adaptation.
"""

from copy import deepcopy
import math

import torch
import torch.nn as nn

from .tta_losses_bat import (
    configure_bn_for_tta,
    disable_stochastic_layers,
    entropy_from_prob,
    iter_batchnorm_affine,
    make_hard_pseudo_target,
    make_soft_pseudo_target,
    score_map_to_prob,
    soft_cross_entropy_from_prob,
)


class MMTTA(nn.Module):
    def __init__(self, model, optimizer, steps=1, episodic=False,
                 selection="soft", temperature=1.0, entropy_margin=None,
                 update_interval=1, grad_clip_norm=0.0):
        super().__init__()
        self.model = model
        self.box_head = model.box_head
        self.optimizer = optimizer
        self.steps = max(1, int(steps))
        self.episodic = episodic
        self.selection = selection
        self.temperature = float(temperature)
        self.entropy_margin = entropy_margin
        self.update_interval = max(1, int(update_interval))
        self.grad_clip_norm = float(grad_clip_norm)
        self.forward_id = 0
        self.model_state, self.optimizer_state = copy_model_and_optimizer(self.model, self.optimizer)

    def forward(self, x):
        if self.episodic:
            self.reset()
        outputs = None
        for _ in range(self.steps):
            self.forward_id += 1
            outputs = forward_and_adapt_mmtta(
                x=x,
                model=self.model,
                optimizer=self.optimizer,
                selection=self.selection,
                temperature=self.temperature,
                entropy_margin=self.entropy_margin,
                do_update=(self.forward_id % self.update_interval == 0),
                grad_clip_norm=self.grad_clip_norm,
            )
        return outputs

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise RuntimeError("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer, self.model_state, self.optimizer_state)
        self.forward_id = 0


@torch.enable_grad()
def forward_and_adapt_mmtta(x, model, optimizer, selection="soft", temperature=1.0,
                            entropy_margin=None, do_update=True, grad_clip_norm=0.0):
    outputs = model(**x)

    score_maps = [
        outputs["score_map"],
        outputs["rgb"]["score_map"],
        outputs["tir"]["score_map"],
    ]

    if selection == "hard":
        target_prob, _, entropies = make_hard_pseudo_target(score_maps)
    else:
        target_prob, _, entropies = make_soft_pseudo_target(score_maps, temperature=temperature)

    branch_probs = [score_map_to_prob(s) for s in score_maps]
    per_branch_losses = [soft_cross_entropy_from_prob(p, target_prob) for p in branch_probs]
    loss_vec = sum(per_branch_losses) / float(len(per_branch_losses))

    if entropy_margin is None:
        feat_len = score_maps[0].flatten(1).shape[1]
        entropy_margin = 0.85 * math.log(float(feat_len))
    reliable = entropies.min(dim=1).values < float(entropy_margin)

    if reliable.sum().item() == 0:
        optimizer.zero_grad(set_to_none=True)
        return outputs

    loss = loss_vec[reliable].mean()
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
    """Collect BN affine parameters from fused, RGB, TIR heads and fusion conv."""
    params, names = [], []
    modules = [
        ("tbsi_fuse_search", getattr(model, "tbsi_fuse_search", None)),
        ("box_head", getattr(model, "box_head", None)),
        ("box_head_rgb", getattr(model, "box_head_rgb", None)),
        ("box_head_tir", getattr(model, "box_head_tir", None)),
    ]
    for prefix, module in modules:
        if module is None:
            continue
        for name, p in iter_batchnorm_affine(module):
            params.append(p)
            names.append(f"{prefix}.{name}")
    return params, names


def configure_model(model):
    model.requires_grad_(False)
    disable_stochastic_layers(model)
    for module_name in ["tbsi_fuse_search", "box_head", "box_head_rgb", "box_head_tir"]:
        module = getattr(model, module_name, None)
        if module is not None:
            module.train()
            configure_bn_for_tta(module)
    return model


def copy_model_and_optimizer(model, optimizer):
    return deepcopy(model.state_dict()), deepcopy(optimizer.state_dict())


def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)
