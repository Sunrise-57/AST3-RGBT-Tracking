# 反向跟踪版本
import math
from lib.utils.box_ops import giou_loss
import copy
from lib.models.bat import build_batrack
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
# 添加熵计算代码
import torch
import numpy as np
import torch.nn.functional as F
from lib.utils.heapmap_utils import generate_heatmap  # ← 新增，高斯图生成
from lib.utils.box_ops import giou_loss
class BATTrack(BaseTracker):
    def __init__(self, params, update_frames=8, update_lr=1e-5):
        super(BATTrack, self).__init__(params)
        network = build_batrack(params.cfg, training=False)
        miss, unexpect = network.load_state_dict(torch.load(self.params.checkpoint, map_location='cpu')['net'], strict=False)
        print("miss", miss)
        print("unexpect", unexpect)
        self.cfg = params.cfg
        self.network = network.cuda().eval()
        self.preprocessor = PreprocessorMM()
        self.state = None
        self.feat_sz = self.cfg.TEST.SEARCH_SIZE // self.cfg.MODEL.BACKBONE.STRIDE
        self.output_window = hann2d(torch.tensor([self.feat_sz, self.feat_sz]).long(), centered=True).cuda()

        if getattr(params, 'debug', None) is None:
            setattr(params, 'debug', 0)
        self.use_visdom = True
        self.debug = params.debug
        self.frame_id = 0
        self.save_all_boxes = params.save_all_boxes

        # --- Test-time training settings ---
        self.batch_size = update_frames
        self.lr = update_lr
        self.total_loss = torch.tensor(0., dtype=torch.float).cuda()
        # # 冻结所有参数
        # for param in self.network.parameters():
        #     param.requires_grad = False
        self.optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.lr, weight_decay=params.cfg.TRAIN.WEIGHT_DECAY)
        self.consistency_loss = nn.MSELoss()
        self.modality = 'rgbt'
        print(f'[TTT] test-time training initialized | update frames: {self.batch_size} | lr: {self.lr}')
        # === 新增：Keyframe Memory 设置 ===
        self.keyframe_interval = getattr(params.cfg.TEST, 'KEYFRAME_INTERVAL', 25)  # 默认 10 帧
        self.keyframe_score_th = getattr(params.cfg.TEST, 'KEYFRAME_SCORE_TH', 0.7)  # 置信度阈值
        self.keyframe = None    # 保存最近一次 Keyframe

    def initialize(self, image, info: dict):
        # 记录初始化信息
        self.init_H, self.init_W = image.shape[:2]
        self.init_bb = info['init_bbox']
        self.state = info['init_bbox']
        self.frame_id = 0

        # 模板
        z_patch_arr, resize_factor, z_amask_arr = sample_target(
            image, info['init_bbox'], self.params.template_factor, output_sz=self.params.template_size)
        self.z_patch_arr = z_patch_arr
        self.z_tensor = self.preprocessor.process(z_patch_arr)

        # Search Patch（用于回溯）
        x_patch_arr_init, x_resize_factor, x_amask_arr = sample_target(
            image, info['init_bbox'], self.params.search_factor, output_sz=self.params.search_size)
        self.search_init = self.preprocessor.process(x_patch_arr_init)
        # 记录初始化 search 的缩放因子、状态
        self.init_search_resize_factor = x_resize_factor
        self.init_state = copy.deepcopy(info['init_bbox'])
        with torch.no_grad():
            self.z_dict1 = self.z_tensor
            self.init_search = self.search_init
            # init
            out_dict = self.network.forward(
                template=self.z_dict1, search=self.init_search)
                # ------------------- 修改开始 -------------------
        # 1. 计算 Search Patch 尺寸和特征图尺寸
        search_size = self.params.search_size
        stride = self.cfg.MODEL.BACKBONE.STRIDE
        feat_sz = search_size // stride

        # 2. 计算 GT 在 Search Patch 上的宽高 (原图宽高 * 缩放因子)
        # info['init_bbox'] 是 [x, y, w, h]
        gt_w_patch = info['init_bbox'][2] * x_resize_factor
        gt_h_patch = info['init_bbox'][3] * x_resize_factor

        # 3. 构造特征图坐标系下的 GT [cx, cy, w, h]
        # 因为第一帧是以目标为中心裁剪的，所以 cx, cy 就是特征图的中心
        gt_cx_feat = (search_size / 2.0) / stride
        gt_cy_feat = (search_size / 2.0) / stride
        gt_w_feat = gt_w_patch / stride
        gt_h_feat = gt_h_patch / stride
        
        # 组合成列表或数组 [cx, cy, w, h]
        gt_bbox_feat = np.array([gt_cx_feat, gt_cy_feat, gt_w_feat, gt_h_feat], dtype=np.float32)
        gt_bbox_feat = gt_bbox_feat / feat_sz
        # print("GT BBox in feature map coords:", gt_bbox_feat)
        # print("pred", out_dict['pred_boxes'] )
        # GT BBox in feature map coords: [0.5        0.5        0.16141732 0.38582677]
        # pred tensor([[[0.4961, 0.4952, 0.1659, 0.3759]]], device='cuda:0')
        # 4. 生成热力图 (假设 generate_heatmap 接收 (bbox, shape))
        # 这里的 shape 应该是 (feat_sz, feat_sz)
        self.init_gs_map_gt = generate_heatmap(
            torch.from_numpy(gt_bbox_feat).unsqueeze(0).unsqueeze(0),  # (1, 1, 4)
            self.cfg.DATA.SEARCH.SIZE,
            self.cfg.MODEL.BACKBONE.STRIDE
        )


        self.init_gs_map = out_dict['score_map'].detach()
        self.init_gs_vec = F.normalize(self.init_gs_map.view(1, -1), dim=1)

        if self.save_all_boxes:
            all_boxes_save = info['init_bbox'] * self.params.MODEL.NUM_OBJECT_QUERIES
            return {"all_boxes": all_boxes_save}
        # === 新增：初始化 Keyframe ===
        self.keyframe = self._make_keyframe(
            template=self.z_tensor,
            search=self.search_init,
            resize_factor=x_resize_factor,
            state=copy.deepcopy(self.state),
            bbox=copy.deepcopy(info['init_bbox']),
            score=1.0,        # 初始化帧设为最高置信度
            frame_id=0
        )

    def track(self, image, info: dict = None):
        H, W, _ = image.shape
        self.frame_id += 1

        # --- 1. 当前帧预测 ---
        x_patch_arr, resize_factor, x_amask_arr = sample_target(
            image, self.state, self.params.search_factor, output_sz=self.params.search_size)
        search = self.preprocessor.process(x_patch_arr)

        self.network.eval()
        # 因为 TTT 需要梯度
        with torch.enable_grad():
            out_dict = self.network.forward(template=self.z_tensor, search=search)

        # 模态 outputs
        pred_score_map = out_dict['score_map']
        pred_boxes, best_score = self._predict_bboxes(pred_score_map, out_dict['size_map'], out_dict['offset_map'])
        max_score = best_score.item()

        pred_boxes_rgb, best_score_rgb = self._predict_bboxes(
            out_dict['rgb']['score_map'], out_dict['rgb']['size_map'], out_dict['rgb']['offset_map'])
        pred_boxes_tir, best_score_tir = self._predict_bboxes(
            out_dict['tir']['score_map'], out_dict['tir']['size_map'], out_dict['tir']['offset_map'])

        # 融合 bbox
        pred_box = (pred_boxes.mean(dim=0) * self.params.search_size / resize_factor).tolist()
        rgbt_bbox = clip_box(self.map_box_back(pred_box, resize_factor, state=self.state), H, W, margin=10)
        # self.state = clip_box(self.map_box_back(pred_box, resize_factor, state=self.state), H, W, margin=10)

        # RGB / TIR bbox
        rgb_box = (pred_boxes_rgb.mean(dim=0) * self.params.search_size / resize_factor).tolist()
        rgb_bbox = clip_box(self.map_box_back(rgb_box, resize_factor, state=self.state), H, W, margin=10)

        tir_box = (pred_boxes_tir.mean(dim=0) * self.params.search_size / resize_factor).tolist()
        tir_bbox = clip_box(self.map_box_back(tir_box, resize_factor, state=self.state), H, W, margin=10)

        # --- 2. 回溯 + 模态选择 ---
        # 从当前帧提取三个模板
        # templates = self._get_modal_templates(image, self.state, rgb_bbox, tir_bbox)
        templates = self._get_modal_templates(image, rgbt_bbox, rgb_bbox, tir_bbox)

        # === 新增：使用当前 Keyframe 回溯 ===
        key_search = self.keyframe["search"]
        key_state = self.keyframe["state"]
        key_resize = self.keyframe["resize_factor"]
        key_gt = self.keyframe["bbox"]

        with torch.no_grad():
            bk_output_rgbt = self.network.forward(template=templates['rgbt'], search=key_search)
            bk_output_rgb = self.network.forward(template=templates['rgb'], search=key_search)
            bk_output_tir = self.network.forward(template=templates['tir'], search=key_search)

        bk_rgbt_bbox = self._backtrack_bbox(bk_output_rgbt['pred_boxes'], key_state, key_resize)
        bk_rgb_bbox = self._backtrack_bbox(bk_output_rgb['pred_boxes'], key_state, key_resize)
        bk_tir_bbox = self._backtrack_bbox(bk_output_tir['pred_boxes'], key_state, key_resize)

        bk_rgbt_pred_xyxy = box_xywh_to_xyxy(torch.tensor(bk_rgbt_bbox).unsqueeze(0))
        bk_rgb_pred_xyxy = box_xywh_to_xyxy(torch.tensor(bk_rgb_bbox).unsqueeze(0))
        bk_tir_pred_xyxy = box_xywh_to_xyxy(torch.tensor(bk_tir_bbox).unsqueeze(0))
        gt_xyxy = box_xywh_to_xyxy(torch.tensor(key_gt).unsqueeze(0))



        _, iou_rgbt = giou_loss(bk_rgbt_pred_xyxy, gt_xyxy)
        _, iou_rgb = giou_loss(bk_rgb_pred_xyxy, gt_xyxy)
        _, iou_tir = giou_loss(bk_tir_pred_xyxy, gt_xyxy)

        # print(f'[TTT] Frame {self.frame_id} | IoU RGBT: {iou_rgbt.item():.4f} | IoU RGB: {iou_rgb.item():.4f} | IoU TIR: {iou_tir.item():.4f}')
        # similarities = {m: self._score_similarity(bk_maps[m]) for m in ['rgbt', 'rgb', 'tir']}
        # best_modality = max(similarities, key=similarities.get)
        # self.modality = best_modality
        # 模态选择
        if iou_rgbt >= iou_rgb and iou_rgbt >= iou_tir:
            self.modality = 'rgbt'
        elif iou_rgb > iou_tir:
            self.modality = 'rgb'
        else:
            self.modality = 'tir'

        # --- 3. 一致性损失 ---
        loss = self._consistency_loss(out_dict, self.modality)
        self.total_loss = self.total_loss + loss
        # print("frames:", self.frame_id, "| modality:", self.modality)

        # --- 4. 累积更新 ---
        self.network.train()
        if self.frame_id % self.batch_size == 0:
            self.optimizer.zero_grad()
            self.total_loss.backward()
            if self.cfg.TRAIN.GRAD_CLIP_NORM > 0:
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.cfg.TRAIN.GRAD_CLIP_NORM)
            self.optimizer.step()
            self.total_loss = torch.tensor(0., dtype=torch.float).cuda()
        self.state = rgbt_bbox  # always use RGBT bbox as current state

        # === 新增：Keyframe 更新策略 ===
        if (self.frame_id - self.keyframe["frame_id"] >= self.keyframe_interval) and \
           (max_score >= self.keyframe_score_th):
            self.keyframe = self._make_keyframe(
                template=self.z_tensor,
                search=search,
                resize_factor=resize_factor,
                state=copy.deepcopy(self.state),
                bbox=copy.deepcopy(self.state),
                score=max_score,
                frame_id=self.frame_id
            )

        if self.save_all_boxes:
            all_boxes = self.map_box_back_batch(pred_boxes * self.params.search_size / resize_factor, resize_factor)
            return {"target_bbox": self.state, "all_boxes": all_boxes.view(-1).tolist(), "best_score": max_score}
        else:
            return {"target_bbox": self.state, "best_score": max_score, "pred_argmax": self.modality}

    # ------------------------- 辅助函数 -------------------------
    def _score_similarity(self, score_map):
        cur_vec = F.normalize(score_map.view(1, -1), dim=1)
        # 余弦相似度：值越大越相似
        return torch.sum(cur_vec * self.init_gs_vec).item()
    
    def _predict_bboxes(self, score_map, size_map, offset_map):
        response = self.output_window * score_map
        pred_boxes, best_score = self.network.box_head.cal_bbox(response, size_map, offset_map, return_score=True)
        return pred_boxes.view(-1, 4), best_score[0][0]

    def _get_modal_templates(self, image, fused_bbox, rgb_bbox, tir_bbox):
        # RGBT 模板
        z_patch_rgbt, _, _ = sample_target(image, fused_bbox, self.params.template_factor, output_sz=self.params.template_size)
        template_rgbt = self.preprocessor.process(z_patch_rgbt)

        # RGB 模板
        z_patch_rgb, _, _ = sample_target(image, rgb_bbox, self.params.template_factor, output_sz=self.params.template_size)
        template_rgb = self.preprocessor.process(z_patch_rgb)

        # TIR 模板
        z_patch_tir, _, _ = sample_target(image, tir_bbox, self.params.template_factor, output_sz=self.params.template_size)
        template_tir = self.preprocessor.process(z_patch_tir)

        return {'rgbt': template_rgbt, 'rgb': template_rgb, 'tir': template_tir}

    def _backtrack_bbox(self, pred_boxes_tensor, state, resize_factor):
        pred_boxes = pred_boxes_tensor.view(-1, 4)
        pred_box = (pred_boxes.mean(dim=0) * self.params.search_size / resize_factor).tolist()
        bbox = self.map_box_back(pred_box, resize_factor, state=state)
        return clip_box(bbox, self.init_H, self.init_W, margin=10)

    def _consistency_loss(self, out_dict, modality):
        if modality == 'rgb':
            loss = self.consistency_loss(out_dict['score_map'], out_dict['rgb']['score_map'].detach()) + \
                   self.consistency_loss(out_dict['tir']['score_map'], out_dict['rgb']['score_map'].detach())
        elif modality == 'tir':
            loss = self.consistency_loss(out_dict['score_map'], out_dict['tir']['score_map'].detach()) + \
                   self.consistency_loss(out_dict['rgb']['score_map'], out_dict['tir']['score_map'].detach())
        else:  # rgbt
            loss = self.consistency_loss(out_dict['rgb']['score_map'], out_dict['score_map'].detach()) + \
                   self.consistency_loss(out_dict['tir']['score_map'], out_dict['score_map'].detach())
        return loss

    def map_box_back(self, pred_box: list, resize_factor: float, state=None):
        if state is None:
            state = self.state
        cx_prev = state[0] + 0.5 * state[2]
        cy_prev = state[1] + 0.5 * state[3]
        cx, cy, w, h = pred_box
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]

    def map_box_back_batch(self, pred_box: torch.Tensor, resize_factor: float, state=None):
        if state is None:
            state = torch.tensor(self.state, dtype=pred_box.dtype, device=pred_box.device)
        cx_prev = state[0] + 0.5 * state[2]
        cy_prev = state[1] + 0.5 * state[3]
        cx, cy, w, h = pred_box.unbind(-1)
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return torch.stack([cx_real - 0.5 * w, cy_real - 0.5 * h, w, h], dim=-1)

    def _make_keyframe(self, template, search, resize_factor, state, bbox, score, frame_id):
        return {
            "template": template.detach().clone(),          # (1,C,H,W)
            "search": search.detach().clone(),              # (1,C,H,W)
            "resize_factor": resize_factor,
            "state": copy.deepcopy(state),
            "bbox": copy.deepcopy(bbox),
            "score": float(score),
            "frame_id": frame_id
        }

def get_tracker_class():
    return BATTrack
