import math
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lib.models.bat import build_batrack_two_b
from lib.test.tracker.basetracker import BaseTracker
from lib.test.tracker.data_utils import PreprocessorMM
from lib.test.utils.hann import hann2d
from lib.train.data.processing_utils import sample_target
from lib.utils.box_ops import clip_box
from lib.utils.box_ops import box_cxcywh_to_xyxy
from lib.utils.box_ops import giou_loss


class BATTrack(BaseTracker):
    """
    TTA-ablation tracker for BAT/CG3T.

    Design:
    1) remove first-frame supervised initialization fine-tuning;
    2) remove dynamic template update;
    3) keep the same double-template inference interface by setting dy_t = init_t;
    4) compare different TTA methods under the same checkpoint and final RGBT output.
    """

    SUPPORTED_TTA = {'none', 'cg3t', 'pura', 'adabn', 'tent', 'eata', 'sar', 'mmtta', 'read'}

    def __init__(self, params, tta_method='cg3t', update_frames=1, update_lr=4e-6,
                 top_k_ratio=0.1, tent_lr=1e-3, eata_lr=2.5e-4,
                 sar_lr=1e-3, sar_rho=0.05, mmtta_lr=1e-4, mmtta_selection='soft',
                 mmtta_temperature=1.0, read_lr=1e-5, read_gamma=math.exp(-1),
                 read_balance_weight=0.0):
        super(BATTrack, self).__init__(params)

        if tta_method not in self.SUPPORTED_TTA:
            raise ValueError(f'Unsupported TTA method: {tta_method}. Supported: {sorted(self.SUPPORTED_TTA)}')

        network = build_batrack_two_b(params.cfg, training=False)
        misskey, unexpectkey = network.load_state_dict(
            torch.load(self.params.checkpoint, map_location='cpu')['net'], strict=False
        )
        print('miss', misskey)
        print('unexpect', unexpectkey)

        self.cfg = params.cfg
        self.core_network = network.cuda()
        self.core_network.eval()
        self.network = self.core_network

        self.preprocessor = PreprocessorMM()
        self.state = None
        self.state_rgbt = None
        self.state_rgb = None
        self.state_tir = None

        self.feat_sz = self.cfg.TEST.SEARCH_SIZE // self.cfg.MODEL.BACKBONE.STRIDE
        self.output_window = hann2d(torch.tensor([self.feat_sz, self.feat_sz]).long(), centered=True).cuda()

        if getattr(params, 'debug', None) is None:
            setattr(params, 'debug', 0)
        self.debug = params.debug
        self.frame_id = 0
        self.save_all_boxes = params.save_all_boxes

        self.tta_method = tta_method
        self.batch_size = max(1, int(update_frames))
        self.lr = float(update_lr)
        # Method-specific hyperparameters.
        # Do not let Tent inherit CG3T's UPDATE_LR. PURA/AdaBN do not use optimizer LR.
        self.tent_lr = float(tent_lr)
        self.eata_lr = float(eata_lr)
        self.sar_lr = float(sar_lr)
        self.sar_rho = float(sar_rho)
        self.mmtta_lr = float(mmtta_lr)
        self.mmtta_selection = str(mmtta_selection)
        self.mmtta_temperature = float(mmtta_temperature)
        self.read_lr = float(read_lr)
        self.read_gamma = float(read_gamma)
        self.read_balance_weight = float(read_balance_weight)
        self.top_k_ratio = float(top_k_ratio)
        self.consistency_loss = nn.MSELoss()
        self.modality = 'rgbt'
        self.optimizers = None

        self._setup_tta()
        print(f'[TTA Ablation] method={self.tta_method} | cg3t_update_frames={self.batch_size} '
              f'| cg3t_update_lr={self.lr} | top_k_ratio={self.top_k_ratio} '
              f'| tent_lr={self.tent_lr} | eata_lr={self.eata_lr} '
              f'| sar_lr={self.sar_lr} | sar_rho={self.sar_rho} '
              f'| mmtta_lr={self.mmtta_lr} | mmtta_selection={self.mmtta_selection} '
              f'| read_lr={self.read_lr} | read_gamma={self.read_gamma} '
              f'| no_init_finetune=True | no_dynamic_template=True')

    # ---------------------------------------------------------------------
    # TTA setup
    # ---------------------------------------------------------------------
    def _count_bn(self, module):
        return sum(1 for m in module.modules() if isinstance(m, nn.BatchNorm2d))

    def _freeze_all(self):
        self.core_network.requires_grad_(False)

    def _setup_tta(self):
        if self.tta_method == 'none':
            self._freeze_all()
            self.core_network.eval()
            return

        if self.tta_method == 'pura':
            from lib.test.tracker.tta import pura
            bn_before = self._count_bn(self.core_network.box_head)
            pura.replace_batchnorm(self.core_network.box_head)
            pura.configure_model(self.core_network)
            bn_after = self._count_bn(self.core_network.box_head)
            print(f'[PURA] scope=box_head BatchNorm2d | bn_before={bn_before} | bn_after={bn_after}')
            if bn_before == 0:
                print('[PURA WARNING] No BatchNorm2d found in box_head. PURA will be equivalent to source-only.')
            return

        if self.tta_method == 'adabn':
            from lib.test.tracker.tta import adabn
            bn_before = self._count_bn(self.core_network.box_head)
            adabn.replace_batchnorm(self.core_network.box_head)
            adabn.configure_model(self.core_network)
            bn_after = self._count_bn(self.core_network.box_head)
            print(f'[AdaBN] scope=box_head BatchNorm2d | bn_before={bn_before} | bn_after={bn_after}')
            if bn_before == 0:
                print('[AdaBN WARNING] No BatchNorm2d found in box_head. AdaBN will be equivalent to source-only.')
            return

        if self.tta_method == 'tent':
            from lib.test.tracker.tta import tent
            model = tent.configure_model(self.core_network)
            tta_params, tta_param_names = tent.collect_params(model)
            if len(tta_params) == 0:
                print('[Tent WARNING] No BatchNorm2d affine parameters collected. Falling back to source-only.')
                self.tta_method = 'none'
                self._freeze_all()
                self.core_network.eval()
                return
            # Avoid storing gradients for all non-adapted parameters.
            model.requires_grad_(False)
            for p in tta_params:
                p.requires_grad_(True)
            optimizer = torch.optim.AdamW(tta_params, lr=self.tent_lr)
            self.network = tent.Tent(model, optimizer)
            print(f'[Tent] scope=collect_params(model)=BatchNorm2d affine | num_params={len(tta_param_names)} | lr={self.tent_lr}')
            return

        if self.tta_method == 'eata':
            # This BAT-compatible variant fixes the original TBSI-oriented x["search"][1] check.
            from lib.test.tracker.tta import eata_bat as eata
            model = eata.configure_model(self.core_network)
            tta_params, tta_param_names = eata.collect_params(model.box_head)
            if len(tta_params) == 0:
                print('[EATA WARNING] No BatchNorm2d affine parameters collected. Falling back to source-only.')
                self.tta_method = 'none'
                self._freeze_all()
                self.core_network.eval()
                return
            model.requires_grad_(False)
            for p in tta_params:
                p.requires_grad_(True)
            optimizer = torch.optim.SGD(tta_params, lr=self.eata_lr, momentum=0.9)
            self.network = eata.EATA(model, optimizer, e_margin=math.log(1000) * 0.40, d_margin=0.05)
            print(f'[EATA] scope=box_head BatchNorm2d affine | num_params={len(tta_param_names)} | lr={self.eata_lr} | momentum=0.9 | e_margin=log(1000)*0.40 | d_margin=0.05')
            return

        if self.tta_method == 'sar':
            from lib.test.tracker.tta import sar_bat as sar
            model = sar.configure_model(self.core_network)
            tta_params, tta_param_names = sar.collect_params(model.box_head)
            if len(tta_params) == 0:
                print('[SAR WARNING] No BatchNorm2d affine parameters collected. Falling back to source-only.')
                self.tta_method = 'none'
                self._freeze_all()
                self.core_network.eval()
                return
            model.requires_grad_(False)
            for p in tta_params:
                p.requires_grad_(True)
            optimizer = torch.optim.SGD(tta_params, lr=self.sar_lr, momentum=0.9)
            e_margin = math.log(float(self.feat_sz * self.feat_sz)) * 0.75
            self.network = sar.SAR(model, optimizer, e_margin=e_margin, rho=self.sar_rho,
                                   grad_clip_norm=getattr(self.cfg.TRAIN, 'GRAD_CLIP_NORM', 0.0))
            print(f'[SAR] scope=box_head BatchNorm2d affine | num_params={len(tta_param_names)} '
                  f'| lr={self.sar_lr} | momentum=0.9 | rho={self.sar_rho} | e_margin={e_margin:.4f}')
            return

        if self.tta_method == 'mmtta':
            from lib.test.tracker.tta import mmtta_bat as mmtta
            model = mmtta.configure_model(self.core_network)
            tta_params, tta_param_names = mmtta.collect_params(model)
            if len(tta_params) == 0:
                print('[MMTTA WARNING] No BatchNorm2d affine parameters collected. Falling back to source-only.')
                self.tta_method = 'none'
                self._freeze_all()
                self.core_network.eval()
                return
            model.requires_grad_(False)
            for p in tta_params:
                p.requires_grad_(True)
            optimizer = torch.optim.AdamW(
                tta_params, lr=self.mmtta_lr, weight_decay=self.params.cfg.TRAIN.WEIGHT_DECAY
            )
            entropy_margin = math.log(float(self.feat_sz * self.feat_sz)) * 0.85
            self.network = mmtta.MMTTA(
                model, optimizer, selection=self.mmtta_selection, temperature=self.mmtta_temperature,
                entropy_margin=entropy_margin, update_interval=1,
                grad_clip_norm=getattr(self.cfg.TRAIN, 'GRAD_CLIP_NORM', 0.0)
            )
            print(f'[MMTTA] scope=tbsi_fuse_search + three heads BatchNorm2d affine '
                  f'| num_params={len(tta_param_names)} | lr={self.mmtta_lr} '
                  f'| selection={self.mmtta_selection} | temperature={self.mmtta_temperature} '
                  f'| entropy_margin={entropy_margin:.4f}')
            return

        if self.tta_method == 'read':
            from lib.test.tracker.tta import read_bat as read
            model = read.configure_model(self.core_network)
            tta_params, tta_param_names = read.collect_params(model)
            if len(tta_params) == 0:
                print('[READ WARNING] No fusion/head parameters collected. Falling back to source-only.')
                self.tta_method = 'none'
                self._freeze_all()
                self.core_network.eval()
                return
            optimizer = torch.optim.AdamW(
                tta_params, lr=self.read_lr, weight_decay=self.params.cfg.TRAIN.WEIGHT_DECAY
            )
            self.network = read.READ(
                model, optimizer, gamma=self.read_gamma, balance_weight=self.read_balance_weight,
                grad_clip_norm=getattr(self.cfg.TRAIN, 'GRAD_CLIP_NORM', 0.0), update_interval=1
            )
            print(f'[READ-style] scope=tbsi_fuse_search + fused box_head parameters '
                  f'| num_params={len(tta_param_names)} | lr={self.read_lr} '
                  f'| gamma={self.read_gamma} | balance_weight={self.read_balance_weight}')
            return

        if self.tta_method == 'cg3t':
            # Match the original CG3T inference behavior: keep dropout/drop-path inactive while enabling gradients.
            self.core_network.eval()
            self._setup_cg3t_optimizers()
            print('[CG3T-only] scope=rgb/rgbt/tir branch parameter groups | no init fine-tune | no dynamic template')
            return

    def _setup_cg3t_optimizers(self):
        self.branch_params = {'rgbt': [], 'rgb': [], 'tir': []}
        for name, param in self.core_network.named_parameters():
            param.requires_grad_(True)
            if 'backbone_rgb' in name or 'box_head_rgb' in name:
                self.branch_params['rgb'].append(param)
            elif 'backbone_tir' in name or 'box_head_tir' in name:
                self.branch_params['tir'].append(param)
            else:
                self.branch_params['rgbt'].append(param)

        self.optimizers = {
            'rgbt': torch.optim.AdamW(self.branch_params['rgbt'], lr=self.lr,
                                      weight_decay=self.params.cfg.TRAIN.WEIGHT_DECAY),
            'rgb': torch.optim.AdamW(self.branch_params['rgb'], lr=self.lr,
                                     weight_decay=self.params.cfg.TRAIN.WEIGHT_DECAY),
            'tir': torch.optim.AdamW(self.branch_params['tir'], lr=self.lr,
                                     weight_decay=self.params.cfg.TRAIN.WEIGHT_DECAY),
        }
        for opt in self.optimizers.values():
            opt.zero_grad(set_to_none=True)

    # ---------------------------------------------------------------------
    # Initialization: no first-frame supervised fine-tuning
    # ---------------------------------------------------------------------
    def initialize(self, image, info: dict):
        z_patch_arr, resize_factor, z_amask_arr = sample_target(
            image, info['init_bbox'], self.params.template_factor, output_sz=self.params.template_size
        )
        self.z_patch_arr = z_patch_arr
        template = self.preprocessor.process(z_patch_arr)

        self.state = list(info['init_bbox'])
        self.state_rgbt = list(info['init_bbox'])
        self.state_rgb = list(info['init_bbox'])
        self.state_tir = list(info['init_bbox'])

        with torch.no_grad():
            self.z_init_tensor = template.detach().clone()
            # Keep the two-template inference API unchanged, but remove dynamic template updates.
            self.z_dynamic_tensor = template.detach().clone()
            self.z_tensor = {
                'init_t': self.z_init_tensor,
                'dy_t': self.z_dynamic_tensor,
            }

        self.frame_id = 0
        self.modality = 'rgbt'
        if self.optimizers is not None:
            for opt in self.optimizers.values():
                opt.zero_grad(set_to_none=True)

        if self.save_all_boxes:
            all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
            return {'all_boxes': all_boxes_save}

    # ---------------------------------------------------------------------
    # Tracking
    # ---------------------------------------------------------------------
    def track(self, image, info: dict = None):
        H, W, _ = image.shape
        self.frame_id += 1
        x_patch_arr, resize_factor, x_amask_arr = sample_target(
            image, self.state, self.params.search_factor, output_sz=self.params.search_size
        )
        search = self.preprocessor.process(x_patch_arr)
        x_tensor = search

        if self.tta_method in {'none', 'pura', 'adabn'}:
            with torch.no_grad():
                out_dict = self.core_network.forward(template=self.z_tensor, search=x_tensor)
        elif self.tta_method in {'tent', 'eata', 'sar', 'mmtta', 'read'}:
            model_inputs = {'template': self.z_tensor, 'search': x_tensor}
            out_dict = self.network(model_inputs)
        elif self.tta_method == 'cg3t':
            with torch.enable_grad():
                out_dict = self.core_network.forward(template=self.z_tensor, search=x_tensor)
            self._tta_step_cg3t(out_dict)
        else:
            raise RuntimeError(f'Unexpected TTA method: {self.tta_method}')

        pred_score_map = out_dict['score_map']
        response = self.output_window * pred_score_map
        pred_boxes, best_score = self.core_network.box_head.cal_bbox(
            response, out_dict['size_map'], out_dict['offset_map'], return_score=True
        )
        max_score = best_score[0][0].item()

        pred_score_map_rgb = out_dict['rgb']['score_map']
        response_rgb = self.output_window * pred_score_map_rgb
        pred_boxes_rgb, best_score_rgb = self.core_network.box_head_rgb.cal_bbox(
            response_rgb, out_dict['rgb']['size_map'], out_dict['rgb']['offset_map'], return_score=True
        )

        pred_score_map_tir = out_dict['tir']['score_map']
        response_tir = self.output_window * pred_score_map_tir
        pred_boxes_tir, best_score_tir = self.core_network.box_head_tir.cal_bbox(
            response_tir, out_dict['tir']['size_map'], out_dict['tir']['offset_map'], return_score=True
        )

        pred_boxes = pred_boxes.view(-1, 4)
        pred_box = (pred_boxes.mean(dim=0) * self.params.search_size / resize_factor).tolist()
        self.state_rgbt = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)

        pred_boxes_rgb = pred_boxes_rgb.view(-1, 4)
        pred_box_rgb = (pred_boxes_rgb.mean(dim=0) * self.params.search_size / resize_factor).tolist()
        self.state_rgb = clip_box(self.map_box_back(pred_box_rgb, resize_factor), H, W, margin=10)

        pred_boxes_tir = pred_boxes_tir.view(-1, 4)
        pred_box_tir = (pred_boxes_tir.mean(dim=0) * self.params.search_size / resize_factor).tolist()
        self.state_tir = clip_box(self.map_box_back(pred_box_tir, resize_factor), H, W, margin=10)

        # Final tracking output is always the fused RGBT prediction.
        self.state = self.state_rgbt

        # For non-CG3T methods, record the lowest-PE branch only for analysis labels.
        if self.tta_method != 'cg3t':
            self.modality = self._select_lowest_pe_modality(
                pred_score_map.detach(), pred_score_map_rgb.detach(), pred_score_map_tir.detach()
            )

        if self.debug == 1:
            x1, y1, w, h = self.state
            image_bgr = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2BGR)
            cv2.rectangle(image_bgr, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), color=(0, 0, 255), thickness=2)
            cv2.putText(image_bgr, 'max_score:' + str(round(max_score, 3)), (40, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.imshow('debug_vis', image_bgr)
            cv2.waitKey(1)

        if self.save_all_boxes:
            all_boxes = self.map_box_back_batch(pred_boxes * self.params.search_size / resize_factor, resize_factor)
            all_boxes_save = all_boxes.view(-1).tolist()
            return {'target_bbox': self.state, 'all_boxes': all_boxes_save, 'best_score': max_score}
        else:
            return {'target_bbox': self.state, 'best_score': max_score, 'pred_argmax': self.modality}

    def _select_lowest_pe_modality(self, pred_score_map, pred_score_map_rgb, pred_score_map_tir):
        spe_rgbt = self.compute_principal_entropy(pred_score_map)
        spe_rgb = self.compute_principal_entropy(pred_score_map_rgb)
        spe_tir = self.compute_principal_entropy(pred_score_map_tir)
        idx = torch.argmin(torch.stack([spe_rgbt, spe_rgb, spe_tir], dim=1), dim=1).item()
        if idx == 0:
            return 'rgbt'
        if idx == 1:
            return 'rgb'
        return 'tir'

    def _tta_step_cg3t(self, out_dict):
        pred_score_map = out_dict['score_map']
        pred_score_map_rgb = out_dict['rgb']['score_map']
        pred_score_map_tir = out_dict['tir']['score_map']

        spe_rgbt = self.compute_principal_entropy(pred_score_map)
        spe_rgb = self.compute_principal_entropy(pred_score_map_rgb)
        spe_tir = self.compute_principal_entropy(pred_score_map_tir)
        idx = torch.argmin(torch.stack([spe_rgbt, spe_rgb, spe_tir], dim=1), dim=1).item()

        if idx == 0:
            self.modality = 'rgbt'
            loss = self.consistency_loss(pred_score_map_rgb, pred_score_map.detach()) + \
                   self.consistency_loss(pred_score_map_tir, pred_score_map.detach())
        elif idx == 1:
            self.modality = 'rgb'
            loss = self.consistency_loss(pred_score_map, pred_score_map_rgb.detach()) + \
                   self.consistency_loss(pred_score_map_tir, pred_score_map_rgb.detach())
        else:
            self.modality = 'tir'
            loss = self.consistency_loss(pred_score_map, pred_score_map_tir.detach()) + \
                   self.consistency_loss(pred_score_map_rgb, pred_score_map_tir.detach())

        loss.backward()

        if self.frame_id % self.batch_size == 0:
            if self.cfg.TRAIN.GRAD_CLIP_NORM > 0:
                torch.nn.utils.clip_grad_norm_(self.core_network.parameters(), self.cfg.TRAIN.GRAD_CLIP_NORM)
            for branch in ['rgbt', 'rgb', 'tir']:
                self.optimizers[branch].step()
                self.optimizers[branch].zero_grad(set_to_none=True)

    # ---------------------------------------------------------------------
    # Utility
    # ---------------------------------------------------------------------
    def map_box_back(self, pred_box: list, resize_factor: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]

    def map_box_back_batch(self, pred_box: torch.Tensor, resize_factor: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box.unbind(-1)
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return torch.stack([cx_real - 0.5 * w, cy_real - 0.5 * h, w, h], dim=-1)

    def compute_principal_entropy(self, score_map, eps=1e-8):
        B = score_map.shape[0]
        flat_map = score_map.view(B, -1)
        probs = flat_map
        N = probs.shape[-1]
        K = max(1, int(N * self.top_k_ratio))
        top_probs, _ = torch.topk(probs, K, dim=-1)
        top_probs = top_probs / (top_probs.sum(dim=-1, keepdim=True) + eps)
        entropy = -(top_probs * torch.log(top_probs + eps)).sum(dim=-1)
        return entropy


def get_tracker_class():
    return BATTrack
