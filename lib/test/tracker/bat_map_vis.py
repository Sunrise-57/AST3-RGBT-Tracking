# bat_ori.py (modified with score map saving and keyframe logging)
import copy
import math
import os
import cv2
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.utils as vutils

from lib.models.bat import build_batrack
from lib.models.bat.ostrack_two_b import build_batrack_two_b
from lib.test.tracker.basetracker import BaseTracker
from lib.test.tracker.vis_utils import gen_visualization
from lib.test.utils.hann import hann2d
from lib.train.data.processing_utils import sample_target, transform_image_to_crop, jittered_center_crop
from lib.test.tracker.data_utils import PreprocessorMM
from lib.utils.box_ops import clip_box
from lib.utils.ce_utils import generate_mask_cond
from lib.utils.box_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy
from lib.utils.heapmap_utils import generate_heatmap
import lib.train.data.processing_utils as prutils
import lib.train.data.transforms as tfm
from torchvision.ops import generalized_box_iou
from lib.utils.box_ops import giou_loss


class BATTrack(BaseTracker):
    def __init__(self, params):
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

        self.feat_sz = self.cfg.TEST.SEARCH_SIZE // self.cfg.MODEL.BACKBONE.STRIDE
        # motion constrain
        self.output_window = hann2d(torch.tensor([self.feat_sz, self.feat_sz]).long(), centered=True).cuda()

        # for debug
        if getattr(params, 'debug', None) is None:
            setattr(params, 'debug', 0)
        self.debug = params.debug
        self.frame_id = 0
        # for save boxes from all queries
        self.save_all_boxes = params.save_all_boxes

        # ------------------- 新增：可视化保存配置 -------------------
        self.save_root = getattr(params, 'vis_save_dir', 'track_vis_results')
        self.video_name = getattr(params, 'video_name', 'default_video')
        self.save_dir = Path(self.save_root) / self.video_name
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # PE 计算超参（与参考文件保持一致）
        self.top_k_ratio = 0.1          # Top‑K 比例
        # ---------------------------------------------------------

    def initialize(self, image, info: dict):
        # forward the template once
        z_patch_arr, resize_factor, z_amask_arr = sample_target(
            image, info['init_bbox'], self.params.template_factor, output_sz=self.params.template_size
        )
        self.z_patch_arr = z_patch_arr   # 保存模板图像供关键帧使用

        template = self.preprocessor.process(z_patch_arr)
        with torch.no_grad():
            self.z_tensor = template

        self.box_mask_z = None
        # save states
        self.state = info['init_bbox']
        self.frame_id = 0
        if self.save_all_boxes:
            '''save all predicted boxes'''
            all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
            return {"all_boxes": all_boxes_save}

    # ------------------- 新增：主熵计算函数 -------------------
    def compute_principal_entropy(self, score_map, eps=1e-8):
        """
        score_map: Tensor, shape [B, 1, H, W] 或 [B, H, W]
                   假设输入已经是 Sigmoid 后的值 (0~1)
        """
        B = score_map.shape[0]
        flat_map = score_map.view(B, -1)          # [B, N]

        # 直接使用 Sigmoid 值作为概率强度（无需 softmax）
        probs = flat_map
        N = probs.shape[-1]
        K = max(1, int(N * self.top_k_ratio))

        top_probs, _ = torch.topk(probs, K, dim=-1)          # [B, K]
        top_probs = top_probs / (top_probs.sum(dim=-1, keepdim=True) + eps)  # 局部归一化

        entropy = -(top_probs * torch.log(top_probs + eps)).sum(dim=-1)  # [B]
        return entropy
    # -------------------------------------------------------

    # ------------------- 新增：保存得分图拼接图 -------------------
    def save_score_maps(self, score_rgb, score_tir, score_rgbt, frame_id):
        """
        将三个得分图拼接为一张 RGB 图像并保存。
        score_* 均为 Tensor [1, 1, H, W]，值范围 0~1。
        """
        def to_heatmap(tensor):
            img = tensor.squeeze().cpu().numpy()           # [H, W]
            img = (img * 255).astype(np.uint8)
            # 应用伪彩色映射
            heatmap = cv2.applyColorMap(img, cv2.COLORMAP_JET)
            return heatmap

        hm_rgb = to_heatmap(score_rgb)
        hm_tir = to_heatmap(score_tir)
        hm_rgbt = to_heatmap(score_rgbt)

        # 添加文字标签
        font = cv2.FONT_HERSHEY_SIMPLEX
        for hm, label in zip([hm_rgb, hm_tir, hm_rgbt], ['RGB', 'TIR', 'RGBT']):
            cv2.putText(hm, label, (10, 30), font, 0.8, (255, 255, 255), 2)

        # 水平拼接
        combined = np.hstack([hm_rgb, hm_tir, hm_rgbt])

        # 保存
        save_path = self.save_dir / f'frame_{frame_id:04d}_score_maps.jpg'
        cv2.imwrite(str(save_path), combined)
    # -------------------------------------------------------

    def track(self, image, info: dict = None):
        self.network.eval()
        H, W, _ = image.shape
        self.frame_id += 1
        x_patch_arr, resize_factor, x_amask_arr = sample_target(
            image, self.state, self.params.search_factor, output_sz=self.params.search_size
        )  # (x1, y1, w, h)
        search = self.preprocessor.process(x_patch_arr)

        with torch.no_grad():
            x_tensor = search
            out_dict = self.network.forward(template=self.z_tensor, search=x_tensor)

        # ---------- 原有后处理 ----------
        pred_score_map = out_dict['score_map']
        response = self.output_window * pred_score_map
        pred_boxes, best_score = self.network.box_head.cal_bbox(
            response, out_dict['size_map'], out_dict['offset_map'], return_score=True
        )
        max_score = best_score[0][0].item()

        pred_boxes = pred_boxes.view(-1, 4)
        pred_box = (pred_boxes.mean(dim=0) * self.params.search_size / resize_factor).tolist()
        self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)
        # ------------------------------

        # ---------- 新增：多模态得分图提取与PE计算 ----------
        score_rgb = out_dict['rgb']['score_map']      # [1,1,H,W]
        score_tir = out_dict['tir']['score_map']      # [1,1,H,W]
        score_rgbt = out_dict['score_map']            # [1,1,H,W]

        pe_rgb = self.compute_principal_entropy(score_rgb).item()
        pe_tir = self.compute_principal_entropy(score_tir).item()
        pe_rgbt = self.compute_principal_entropy(score_rgbt).item()

        # 关键帧判定条件：PE_rgb < PE_rgbt < PE_tir
        is_keyframe = (pe_rgb < pe_rgbt) and (pe_rgbt < pe_tir)
        # ------------------------------------------------

        # ---------- 保存得分图（每一帧） ----------
        self.save_score_maps(score_rgb, score_tir, score_rgbt, self.frame_id)

        # ---------- 关键帧额外保存模板和搜索区域 ----------
        if is_keyframe:
            # 保存模板区域
            if hasattr(self, 'z_patch_arr'):
                template_save_path = self.save_dir / f'frame_{self.frame_id:04d}_template.jpg'
                cv2.imwrite(str(template_save_path), cv2.cvtColor(self.z_patch_arr, cv2.COLOR_RGB2BGR))

            # 保存搜索区域
            search_save_path = self.save_dir / f'frame_{self.frame_id:04d}_search.jpg'
            cv2.imwrite(str(search_save_path), cv2.cvtColor(x_patch_arr, cv2.COLOR_RGB2BGR))

            print(f'[KeyFrame] Frame {self.frame_id}: PE_rgb={pe_rgb:.4f}, PE_rgbt={pe_rgbt:.4f}, PE_tir={pe_tir:.4f}')
        # ------------------------------------------------

        # 原有 debug 显示代码（可选）
        if self.debug == 1:
            x1, y1, w, h = self.state
            image_BGR = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2BGR)
            cv2.rectangle(image_BGR, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), color=(0, 0, 255), thickness=2)
            cv2.putText(image_BGR, 'max_score:' + str(round(max_score, 3)), (40, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.imshow('debug_vis', image_BGR)
            cv2.waitKey(1)

        if self.save_all_boxes:
            '''save all predictions'''
            all_boxes = self.map_box_back_batch(pred_boxes * self.params.search_size / resize_factor, resize_factor)
            all_boxes_save = all_boxes.view(-1).tolist()
            return {"target_bbox": self.state, "all_boxes": all_boxes_save, "best_score": max_score}
        else:
            return {"target_bbox": self.state, "best_score": max_score}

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


def get_tracker_class():
    return BATTrack