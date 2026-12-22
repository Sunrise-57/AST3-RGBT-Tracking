"""
BAT-compatible EATA wrapper.

This is adapted from the uploaded TBSI-oriented eata.py. The only behavioral
change is that the update gate no longer assumes x['search'] is a list whose
second item is the TIR tensor. BAT passes a single 6-channel search tensor, so
we gate the optimizer step directly on whether EATA selected any entropy samples.
"""

from copy import deepcopy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class EATA(nn.Module):
    """EATA adapts a model by entropy minimization during testing."""

    def __init__(self, model, optimizer, fishers=None, fisher_alpha=2000.0, steps=1, episodic=False,
                 e_margin=math.log(1000) / 2 - 1, d_margin=0.05):
        super().__init__()
        self.model = model
        self.box_head = model.box_head
        self.optimizer = optimizer
        self.steps = steps
        assert steps > 0, 'EATA requires >= 1 step(s) to forward and update'
        self.episodic = episodic

        self.num_samples_update_1 = 0
        self.num_samples_update_2 = 0
        self.e_margin = e_margin
        self.d_margin = d_margin
        self.current_model_probs = None
        self.fishers = fishers
        self.fisher_alpha = fisher_alpha
        self.model_state, self.optimizer_state = copy_model_and_optimizer(self.model, self.optimizer)

    def forward(self, x):
        if self.episodic:
            self.reset()
        if self.steps > 0:
            for _ in range(self.steps):
                outputs, num_counts_2, num_counts_1, updated_probs = forward_and_adapt_eata(
                    x, self.model, self.optimizer, self.fishers, self.e_margin,
                    self.current_model_probs, fisher_alpha=self.fisher_alpha,
                    num_samples_update=self.num_samples_update_2, d_margin=self.d_margin
                )
                self.num_samples_update_2 += num_counts_2
                self.num_samples_update_1 += num_counts_1
                self.reset_model_probs(updated_probs)
        else:
            self.model.eval()
            with torch.no_grad():
                outputs = self.model(**x)
        return outputs

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception('cannot reset without saved model/optimizer state')
        load_model_and_optimizer(self.model, self.optimizer, self.model_state, self.optimizer_state)

    def reset_steps(self, new_steps):
        self.steps = new_steps

    def reset_model_probs(self, probs):
        self.current_model_probs = probs


@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    temperature = 1.0
    x = x / temperature
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


@torch.enable_grad()
def forward_and_adapt_eata(x, model, optimizer, fishers, e_margin, current_model_probs, fisher_alpha=50.0,
                           d_margin=0.05, scale_factor=2, num_samples_update=0):
    out_dict = model(**x)
    outputs = out_dict['score_map'].view(1, -1)

    entropys = softmax_entropy(outputs)

    filter_ids_1 = torch.where(entropys < e_margin)
    reliable_outputs = outputs[filter_ids_1]
    entropys = entropys[filter_ids_1]
    num_reliable = filter_ids_1[0].size(0)

    if current_model_probs is not None and reliable_outputs.size(0) > 0:
        cosine_similarities = F.cosine_similarity(
            current_model_probs.unsqueeze(dim=0), reliable_outputs.softmax(1), dim=1
        )
        filter_ids_2 = torch.where(torch.abs(cosine_similarities) < d_margin)
        entropys = entropys[filter_ids_2]
        selected_outputs = reliable_outputs[filter_ids_2]
        updated_probs = update_model_probs(current_model_probs, selected_outputs.softmax(1))
    else:
        selected_outputs = reliable_outputs
        updated_probs = update_model_probs(current_model_probs, selected_outputs.softmax(1))

    num_selected = selected_outputs.size(0)

    if num_selected > 0:
        coeff = 1 / (torch.exp(entropys.clone().detach() - e_margin))
        loss = entropys.mul(coeff).mean(0)

        if fishers is not None:
            ewc_loss = 0
            for name, param in model.named_parameters():
                if name in fishers:
                    ewc_loss += fisher_alpha * (fishers[name][0] * (param - fishers[name][1]) ** 2).sum()
            loss += ewc_loss

        loss.backward()
        optimizer.step()

    optimizer.zero_grad()
    return out_dict, int(num_selected), int(num_reliable), updated_probs


def update_model_probs(current_model_probs, new_probs):
    if current_model_probs is None:
        if new_probs.size(0) == 0:
            return None
        with torch.no_grad():
            return new_probs.mean(0)
    else:
        if new_probs.size(0) == 0:
            with torch.no_grad():
                return current_model_probs
        with torch.no_grad():
            return 0.9 * current_model_probs + 0.1 * new_probs.mean(0)


def collect_params(model):
    params = []
    names = []
    for nm, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            for np, p in m.named_parameters():
                if np in ['weight', 'bias']:
                    params.append(p)
                    names.append(f'{nm}.{np}')
    return params, names


def copy_model_and_optimizer(model, optimizer):
    model_state = deepcopy(model.state_dict())
    optimizer_state = deepcopy(optimizer.state_dict())
    return model_state, optimizer_state


def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)


def configure_model(model):
    model.box_head.train()
    model.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.requires_grad_(True)
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None
    return model


def check_model(model):
    is_training = model.training
    assert is_training, 'eata needs train mode: call model.train()'
    param_grads = [p.requires_grad for p in model.parameters()]
    assert any(param_grads), 'eata needs params to update: check which require grad'
    assert not all(param_grads), 'eata should not update all params: check which require grad'
    has_bn = any(isinstance(m, nn.BatchNorm2d) for m in model.modules())
    assert has_bn, 'eata needs normalization for its optimization'
