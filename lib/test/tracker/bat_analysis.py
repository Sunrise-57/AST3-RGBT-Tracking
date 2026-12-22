# 融合 bat_pri_e_nosfm.py 的 PE 计算 + bat_gt.py 的 GT IoU 计算
# 在同一次前向中同时获取 PE、Max Score、IoU
import copy
import math
from lib.models.bat import build_batrack, build_batrack_two_b
from lib.test.tracker.basetracker import BaseTracker
import torch
from lib.test.tracker.vis_utils import gen_visualization
from lib.test.utils.hann import hann2d
from lib.train.data.processing_utils import sample_target, transform_image_to_crop, jittered_center_crop
import cv2
import os
import json
from lib.test.tracker.data_utils import PreprocessorMM
from lib.utils.box_ops import clip_box
from lib.utils.ce_utils import generate_mask_cond
from lib.utils.box_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from lib.utils.heapmap_utils import generate_heatmap
import lib.train.data.processing_utils as prutils
import cv2 as cv
import torchvision.utils as vutils
import lib.train.data.transforms as tfm
from torchvision.ops import generalized_box_iou
from lib.utils.box_ops import giou_loss


class BATTrackAnalysis(BaseTracker):
    def __init__(self, params, update_frames=1, update_lr=4e-6, top_k_ratio=0.1):
        super(BATTrackAnalysis, self).__init__(params)
        network = build_batrack_two_b(params.cfg, training=False)
        misskey, unexpectkey = network.load_state_dict(
            torch.load(self.params.checkpoint, map_location='cpu')['net'], strict=False)
        print("miss", misskey)
        print("unexpect", unexpectkey)

        self.cfg = params.cfg
        self.network = network.cuda()
        self.network.eval()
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

        # TTT 参数 (保持原逻辑)
        self.batch_size = update_frames
        self.lr = update_lr
        self.top_k_ratio = top_k_ratio
        self.total_loss = torch.tensor(0., dtype=torch.float).cuda()
        self.optimizer = torch.optim.AdamW(
            self.network.parameters(), lr=self.lr, weight_decay=params.cfg.TRAIN.WEIGHT_DECAY)
        self.consistency_loss = nn.MSELoss()
        self.modality = 'rgbt'

        print(f'[Analysis] initialized | update_frames: {self.batch_size} | lr: {self.lr} | top_k_ratio: {self.top_k_ratio}')

    def initialize(self, image, info: dict):
        z_patch_arr, resize_factor, z_amask_arr = sample_target(
            image, info['init_bbox'], self.params.template_factor, output_sz=self.params.template_size)
        self.z_patch_arr = z_patch_arr
        template = self.preprocessor.process(z_patch_arr)
        with torch.no_grad():
            self.z_tensor = template
        self.box_mask_z = None
        self.state = info['init_bbox']
        self.frame_id = 0
        if self.save_all_boxes:
            all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
            return {"all_boxes": all_boxes_save}

    def track(self, image, gt):
        """
        gt: 当前帧的真值 bbox [x, y, w, h]，用于计算 IoU（仅分析用，不影响跟踪逻辑）
        """
        self.network.eval()
        H, W, _ = image.shape
        self.frame_id += 1

        x_patch_arr, resize_factor, x_amask_arr = sample_target(
            image, self.state, self.params.search_factor, output_sz=self.params.search_size)
        search = self.preprocessor.process(x_patch_arr)

        with torch.enable_grad():
            x_tensor = search
            out_dict = self.network.forward(template=self.z_tensor, search=x_tensor)

        # ===================== RGBT 分支 =====================
        pred_score_map = out_dict['score_map']
        response = self.output_window * pred_score_map
        pred_boxes, best_score = self.network.box_head.cal_bbox(
            response, out_dict['size_map'], out_dict['offset_map'], return_score=True)
        max_score = best_score[0][0].item()

        # ===================== RGB 分支 =====================
        pred_score_map_rgb = out_dict['rgb']['score_map']
        response_rgb = self.output_window * pred_score_map_rgb
        pred_boxes_rgb, best_score_rgb = self.network.box_head.cal_bbox(
            response_rgb, out_dict['rgb']['size_map'], out_dict['rgb']['offset_map'], return_score=True)
        max_score_rgb = best_score_rgb[0][0].item()

        # ===================== TIR 分支 =====================
        pred_score_map_tir = out_dict['tir']['score_map']
        response_tir = self.output_window * pred_score_map_tir
        pred_boxes_tir, best_score_tir = self.network.box_head.cal_bbox(
            response_tir, out_dict['tir']['size_map'], out_dict['tir']['offset_map'], return_score=True)
        max_score_tir = best_score_tir[0][0].item()

        # ===================== 解码预测框 =====================
        pred_boxes = pred_boxes.view(-1, 4)
        pred_box = (pred_boxes.mean(dim=0) * self.params.search_size / resize_factor).tolist()
        self.state_rgbt = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)

        pred_boxes_rgb = pred_boxes_rgb.view(-1, 4)
        pred_box_rgb = (pred_boxes_rgb.mean(dim=0) * self.params.search_size / resize_factor).tolist()
        self.state_rgb = clip_box(self.map_box_back(pred_box_rgb, resize_factor), H, W, margin=10)

        pred_boxes_tir = pred_boxes_tir.view(-1, 4)
        pred_box_tir = (pred_boxes_tir.mean(dim=0) * self.params.search_size / resize_factor).tolist()
        self.state_tir = clip_box(self.map_box_back(pred_box_tir, resize_factor), H, W, margin=10)

        # ===================== 计算 PE =====================
        spe_rgbt = self.compute_principal_entropy(pred_score_map)
        spe_rgb = self.compute_principal_entropy(pred_score_map_rgb)
        spe_tir = self.compute_principal_entropy(pred_score_map_tir)

        # ===================== 计算 IoU (与 GT) =====================
        pred_xyxy_rgbt = box_xywh_to_xyxy(torch.tensor(self.state_rgbt).unsqueeze(0)).squeeze(0)
        pred_xyxy_rgb = box_xywh_to_xyxy(torch.tensor(self.state_rgb).unsqueeze(0)).squeeze(0)
        pred_xyxy_tir = box_xywh_to_xyxy(torch.tensor(self.state_tir).unsqueeze(0)).squeeze(0)
        gt_xyxy = box_xywh_to_xyxy(torch.tensor(gt).unsqueeze(0).to(pred_xyxy_rgbt.device)).squeeze(0)

        _, iou_rgbt = giou_loss(pred_xyxy_rgbt.unsqueeze(0), gt_xyxy.unsqueeze(0))
        _, iou_rgb = giou_loss(pred_xyxy_rgb.unsqueeze(0), gt_xyxy.unsqueeze(0))
        _, iou_tir = giou_loss(pred_xyxy_tir.unsqueeze(0), gt_xyxy.unsqueeze(0))

        # ===================== PE 选模态 (保持原逻辑) =====================
        spe_all = torch.stack([spe_rgbt, spe_rgb, spe_tir], dim=1)
        best_modality_idx = torch.argmin(spe_all, dim=1)
        idx = best_modality_idx.item()

        if idx == 0:
            self.modality = 'rgbt'
        elif idx == 1:
            self.modality = 'rgb'
        else:
            self.modality = 'tir'

        # ===================== TTT 更新 (保持原逻辑) =====================
        self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)

        if self.modality == 'rgb':
            location_loss_rgbt = self.consistency_loss(out_dict['score_map'], out_dict['rgb']['score_map'].detach())
            location_loss_tir = self.consistency_loss(out_dict['tir']['score_map'], out_dict['rgb']['score_map'].detach())
            loss = location_loss_rgbt + location_loss_tir
            self.total_loss = self.total_loss + loss
        elif self.modality == 'tir':
            location_loss_rgb = self.consistency_loss(out_dict['rgb']['score_map'], out_dict['tir']['score_map'].detach())
            location_loss_rgbt = self.consistency_loss(out_dict['score_map'], out_dict['tir']['score_map'].detach())
            loss = location_loss_rgbt + location_loss_rgb
            self.total_loss = self.total_loss + loss
        elif self.modality == 'rgbt':
            location_loss_rgb = self.consistency_loss(out_dict['rgb']['score_map'], out_dict['score_map'].detach())
            location_loss_tir = self.consistency_loss(out_dict['tir']['score_map'], out_dict['score_map'].detach())
            loss = location_loss_rgb + location_loss_tir
            self.total_loss = self.total_loss + loss

        if self.frame_id % self.batch_size == 0:
            self.optimizer.zero_grad()
            self.total_loss.backward()
            if self.cfg.TRAIN.GRAD_CLIP_NORM > 0:
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.cfg.TRAIN.GRAD_CLIP_NORM)
            self.optimizer.step()
            self.total_loss = torch.tensor(0., dtype=torch.float).cuda()

        # ===================== 返回全部数据 =====================
        return {
            "target_bbox": self.state,
            "best_score": max_score,
            "pred_argmax": self.modality,
            # === 分析数据 ===
            "pe_rgb": spe_rgb.item(),
            "pe_tir": spe_tir.item(),
            "pe_rgbt": spe_rgbt.item(),
            "score_rgb": max_score_rgb,
            "score_tir": max_score_tir,
            "score_rgbt": max_score,
            "iou_rgb": iou_rgb.item(),
            "iou_tir": iou_tir.item(),
            "iou_rgbt": iou_rgbt.item(),
        }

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
    return BATTrackAnalysis