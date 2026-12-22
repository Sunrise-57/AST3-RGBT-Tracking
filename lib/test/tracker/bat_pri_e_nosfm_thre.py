import copy
import math
from lib.models.bat import build_batrack, build_batrack_two_b
from lib.test.tracker.basetracker import BaseTracker
import torch
from lib.test.tracker.vis_utils import gen_visualization
from lib.test.utils.hann import hann2d
from lib.train.data.processing_utils import sample_target, transform_image_to_crop, jittered_center_crop
# for debug
import cv2
import os
import json
# import vot
from lib.test.tracker.data_utils import PreprocessorMM
from lib.utils.box_ops import clip_box
from lib.utils.ce_utils import generate_mask_cond
from lib.utils.box_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from lib.utils.heapmap_utils import generate_heatmap  # ← 新增，高斯图生成
import lib.train.data.processing_utils as prutils
import cv2 as cv
import torchvision.utils as vutils
import lib.train.data.transforms as tfm
from torchvision.ops import generalized_box_iou
from lib.utils.box_ops import giou_loss


class BATTrack(BaseTracker):
    def __init__(self, params, update_frames=1, update_lr=4e-6, top_k_ratio=0.1, thre=0.5):
        super(BATTrack, self).__init__(params)
        # network = build_batrack(params.cfg, training=False)
        network = build_batrack_two_b(params.cfg, training=False)
        misskey, unexpectkey = network.load_state_dict(
            torch.load(self.params.checkpoint, map_location='cpu')['net'], strict=False
        )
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
        self.thre = thre  # 主熵阈值（PE越小越可靠）

        self.feat_sz = self.cfg.TEST.SEARCH_SIZE // self.cfg.MODEL.BACKBONE.STRIDE
        # motion constrain
        self.output_window = hann2d(
            torch.tensor([self.feat_sz, self.feat_sz]).long(), centered=True
        ).cuda()

        # for debug
        if getattr(params, 'debug', None) is None:
            setattr(params, 'debug', 0)
        self.debug = params.debug
        self.frame_id = 0
        # for save boxes from all queries
        self.save_all_boxes = params.save_all_boxes

        # NOTE: test-time training (TTT) 参数
        self.batch_size = update_frames
        self.lr = update_lr
        self.top_k_ratio = top_k_ratio
        self.total_loss = torch.tensor(0., dtype=torch.float).cuda()

        # 优化器与损失函数
        self.optimizer = torch.optim.AdamW(
            self.network.parameters(), lr=self.lr, weight_decay=params.cfg.TRAIN.WEIGHT_DECAY
        )
        self.consistency_loss = nn.MSELoss()

        print(f'[TTT] test-time training initialized | update frames: {self.batch_size} | lr: {self.lr}, top_k_ratio: {self.top_k_ratio}, thre: {self.thre}')
        self.modality = 'rgbt'  # initial modality

    def initialize(self, image, info: dict):
        # 采样模板帧
        z_patch_arr, resize_factor, z_amask_arr = sample_target(
            image, info['init_bbox'], self.params.template_factor, output_sz=self.params.template_size
        )
        self.z_patch_arr = z_patch_arr

        template = self.preprocessor.process(z_patch_arr)
        with torch.no_grad():
            self.z_tensor = template

        self.box_mask_z = None
        # 保存初始状态
        self.state = info['init_bbox']
        self.frame_id = 0

        if self.save_all_boxes:
            '''保存所有预测框'''
            all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
            return {"all_boxes": all_boxes_save}

    def track(self, image, info: dict):
        self.network.eval()
        H, W, _ = image.shape
        self.frame_id += 1

        # 采样搜索区域
        x_patch_arr, resize_factor, x_amask_arr = sample_target(
            image, self.state, self.params.search_factor, output_sz=self.params.search_size
        )
        search = self.preprocessor.process(x_patch_arr)

        with torch.enable_grad():
            x_tensor = search
            # 前向推理
            out_dict = self.network.forward(template=self.z_tensor, search=x_tensor)

        # 添加汉宁窗并获取各模态响应图与预测框
        pred_score_map = out_dict['score_map']
        response = self.output_window * pred_score_map
        pred_boxes, best_score = self.network.box_head.cal_bbox(
            response, out_dict['size_map'], out_dict['offset_map'], return_score=True
        )
        max_score = best_score[0][0].item()

        pred_score_map_rgb = out_dict['rgb']['score_map']
        response_rgb = self.output_window * pred_score_map_rgb
        pred_boxes_rgb, best_score_rgb = self.network.box_head.cal_bbox(
            response_rgb, out_dict['rgb']['size_map'], out_dict['rgb']['offset_map'], return_score=True
        )
        max_score_rgb = best_score_rgb[0][0].item()

        pred_score_map_tir = out_dict['tir']['score_map']
        response_tir = self.output_window * pred_score_map_tir
        pred_boxes_tir, best_score_tir = self.network.box_head.cal_bbox(
            response_tir, out_dict['tir']['size_map'], out_dict['tir']['offset_map'], return_score=True
        )
        max_score_tir = best_score_tir[0][0].item()

        # 从 patch 映射回原图坐标系
        pred_boxes = pred_boxes.view(-1, 4)
        pred_box = (pred_boxes.mean(dim=0) * self.params.search_size / resize_factor).tolist()
        self.state_rgbt = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)

        pred_boxes_rgb = pred_boxes_rgb.view(-1, 4)
        pred_box_rgb = (pred_boxes_rgb.mean(dim=0) * self.params.search_size / resize_factor).tolist()
        self.state_rgb = clip_box(self.map_box_back(pred_box_rgb, resize_factor), H, W, margin=10)

        pred_boxes_tir = pred_boxes_tir.view(-1, 4)
        pred_box_tir = (pred_boxes_tir.mean(dim=0) * self.params.search_size / resize_factor).tolist()
        self.state_tir = clip_box(self.map_box_back(pred_box_tir, resize_factor), H, W, margin=10)

        # ---------- 计算三个模态的主熵 ----------
        spe_rgbt = self.compute_principal_entropy(pred_score_map)
        spe_rgb = self.compute_principal_entropy(pred_score_map_rgb)
        spe_tir = self.compute_principal_entropy(pred_score_map_tir)

        spe_all = torch.stack([spe_rgbt, spe_rgb, spe_tir], dim=1)   # [B, 3]
        best_modality_idx = torch.argmin(spe_all, dim=1)             # 主熵最小者最优
        idx = best_modality_idx.item()

        # 获取当前最优模态的主熵值
        current_pe = spe_all[0, idx].item()

        # 根据索引确定模态
        if idx == 0:
            self.modality = 'rgbt'
        elif idx == 1:
            self.modality = 'rgb'
        else:
            self.modality = 'tir'

        # 最终跟踪结果使用所选模态对应的预测框（此处以 RGBN 分支为主，可自行调整）
        # 这里我们根据模态选择对应预测框：
        if self.modality == 'rgbt':
            self.state = self.state_rgbt
        elif self.modality == 'rgb':
            self.state = self.state_rgb
        else:
            self.state = self.state_tir

        # ---------- 带主熵阈值的损失累加 ----------
        # 仅当最优模态的主熵小于阈值时，才将该帧的跨模态一致性损失计入总损失
        if current_pe < self.thre:
            if self.modality == 'rgb':
                location_loss_rgbt = self.consistency_loss(
                    out_dict['score_map'], out_dict['rgb']['score_map'].detach()
                )
                location_loss_tir = self.consistency_loss(
                    out_dict['tir']['score_map'], out_dict['rgb']['score_map'].detach()
                )
                loss = location_loss_rgbt + location_loss_tir
            elif self.modality == 'tir':
                location_loss_rgb = self.consistency_loss(
                    out_dict['rgb']['score_map'], out_dict['tir']['score_map'].detach()
                )
                location_loss_rgbt = self.consistency_loss(
                    out_dict['score_map'], out_dict['tir']['score_map'].detach()
                )
                loss = location_loss_rgbt + location_loss_rgb
            elif self.modality == 'rgbt':
                location_loss_rgb = self.consistency_loss(
                    out_dict['rgb']['score_map'], out_dict['score_map'].detach()
                )
                location_loss_tir = self.consistency_loss(
                    out_dict['tir']['score_map'], out_dict['score_map'].detach()
                )
                loss = location_loss_rgb + location_loss_tir
            else:
                loss = torch.tensor(0., device=self.total_loss.device)

            self.total_loss = self.total_loss + loss
        # -----------------------------------------

        # 定期更新参数（仅当累计损失非零）
        if self.frame_id % self.batch_size == 0 and self.total_loss.item() > 0:
            self.optimizer.zero_grad()
            self.total_loss.backward()
            if self.cfg.TRAIN.GRAD_CLIP_NORM > 0:
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.cfg.TRAIN.GRAD_CLIP_NORM)
            self.optimizer.step()
            self.total_loss = torch.tensor(0., dtype=torch.float).cuda()

        # 调试可视化
        if self.debug == 1:
            x1, y1, w, h = self.state
            image_BGR = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2BGR)
            cv2.rectangle(image_BGR, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)),
                          color=(0, 0, 255), thickness=2)
            cv2.putText(image_BGR, 'max_score:' + str(round(max_score, 3)), (40, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.imshow('debug_vis', image_BGR)
            cv2.waitKey(1)

        if self.save_all_boxes:
            '''保存所有预测框'''
            all_boxes = self.map_box_back_batch(
                pred_boxes * self.params.search_size / resize_factor, resize_factor
            )
            all_boxes_save = all_boxes.view(-1).tolist()
            return {
                "target_bbox": self.state,
                "all_boxes": all_boxes_save,
                "best_score": max_score
            }
        else:
            return {
                "target_bbox": self.state,
                "best_score": max_score,
                "pred_argmax": self.modality
            }

    def map_box_back(self, pred_box: list, resize_factor: float):
        cx_prev = self.state[0] + 0.5 * self.state[2]
        cy_prev = self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]

    def map_box_back_batch(self, pred_box: torch.Tensor, resize_factor: float):
        cx_prev = self.state[0] + 0.5 * self.state[2]
        cy_prev = self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box.unbind(-1)
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return torch.stack([cx_real - 0.5 * w, cy_real - 0.5 * h, w, h], dim=-1)

    def compute_principal_entropy(self, score_map, eps=1e-8):
        """
        计算主熵 (Principal Entropy)
        score_map: Tensor, shape [B, 1, H, W] 或 [B, H, W]，假设已为 Sigmoid 输出 (0~1)
        """
        B = score_map.shape[0]
        flat_map = score_map.view(B, -1)      # [B, N]
        probs = flat_map                      # 直接使用 sigmoid 值作为强度

        N = probs.shape[-1]
        K = max(1, int(N * self.top_k_ratio))

        # 取 Top-K 响应
        top_probs, _ = torch.topk(probs, K, dim=-1)   # [B, K]

        # 局部归一化构成概率分布
        top_probs = top_probs / (top_probs.sum(dim=-1, keepdim=True) + eps)

        # 计算熵
        entropy = -(top_probs * torch.log(top_probs + eps)).sum(dim=-1)  # [B]
        return entropy


def get_tracker_class():
    return BATTrack