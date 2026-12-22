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
import lib.train.data.transforms as tfm
import lib.train.data.processing_utils as prutils
class BATTrack(BaseTracker):
    def __init__(self, params, update_frames=8, update_lr=1e-5, gate=0.5):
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
        self.gate = gate
        self.total_loss = torch.tensor(0., dtype=torch.float).cuda()
        # # 冻结所有参数
        # for param in self.network.parameters():
        #     param.requires_grad = False
        self.optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.lr, weight_decay=params.cfg.TRAIN.WEIGHT_DECAY)
        self.consistency_loss = nn.MSELoss()
        self.modality = 'rgbt'
        print(f'[TTT] test-time training initialized | update frames: {self.batch_size} | lr: {self.lr} | gate: {self.gate}')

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

        if self.save_all_boxes:
            all_boxes_save = info['init_bbox'] * self.params.MODEL.NUM_OBJECT_QUERIES
            return {"all_boxes": all_boxes_save}

        # # ################################################# NOTE: test-time training on the initial frame
        # total_data = []
        # # transform_joint = tfm.Transform(tfm.RandomHorizontalFlip(probability=0.5))
        # transform_joint = tfm.Transform(tfm.RandomHorizontalFlip(probability=0))
        # transform_search = tfm.Transform(#tfm.ToTensorAndJitter(0.0),
        #                                 tfm.ToTensor(),
        #                                 tfm.RandomHorizontalFlip_Norm(probability=0),
        #                                 tfm.Normalize(mean=self.params.cfg.DATA.MEAN, std=self.params.cfg.DATA.STD))
        # self.transform = {'search':  transform_search,
        #             'joint': transform_joint}
        # data={'search_images': None, 'search_anno': None}
        # data['search_images'] = [image]
        # data['search_anno'] = [torch.tensor(info['init_bbox']).float().cuda()]
        # data['search_images'], data['search_anno'] = self.transform['joint'](
        #     image=data['search_images'], bbox=data['search_anno'], new_roll=True)
        # # Add a uniform noise to the center pos. RGB and X modalities are aligned.
        # # jittered_anno = [self._get_jittered_box(a, 'search') for a in data['search_anno']]
        # jittered_anno = [a for a in data['search_anno']]
        # # 2021.1.9 Check whether data is valid. Avoid too small bounding boxes stack (Ns, 4)
        # w, h = torch.stack(jittered_anno, dim=0)[:, 2], torch.stack(jittered_anno, dim=0)[:, 3]
        # crop_sz = torch.ceil(torch.sqrt(w * h) * self.search_area_factor['search'])
        # if (crop_sz < 1).any():
        #     data['valid'] = False
        # else:
        #     data['valid'] = True
        #     # print("Too small box is found. Replace it with new data.")
        # # Crop image region centered at jittered_anno box
        # # Here, we normalize anno to 0-1
        # crops, boxes, _, _ = prutils.jittered_center_crop(data['search_images'], jittered_anno,
        #                                                 data['search_anno'], self.search_area_factor['search'],
        #                                                 self.output_sz['search'])
        # # Apply transforms
        # # data['search_images'], data['search_anno'] = self.transform['search'](image=crops, bbox=boxes, joint=False)
        # data['search_images'], data['search_anno'] = self.transform['search'](image=crops, bbox=boxes, joint=False)


        # # list([C,H,W]) -> (Ns,C,H,W)
        # search_imgs = torch.stack(data['search_images'], dim=0)
        # # -> (Ns,B=1,C,H,W)
        # search_imgs = search_imgs.unsqueeze(1)
        # data['search_images'] = search_imgs.to(self.z_tensor.device)
        # search_img = data['search_images'][0].view(-1, *data['search_images'].shape[2:])  # (B,C,H,W)
        # out_dict = self.network.forward(template=self.z_tensor, search=search_img)
        # # device 对齐
        # device = out_dict['score_map'].device
        # bbox = data['search_anno'][-1]
        # print(bbox)
        # exit()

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
        max_score_rgbt = best_score.item()

        pred_boxes_rgb, max_score_rgb = self._predict_bboxes(
            out_dict['rgb']['score_map'], out_dict['rgb']['size_map'], out_dict['rgb']['offset_map'])
        pred_boxes_tir, max_score_tir = self._predict_bboxes(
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
        # 模态选择
        if max_score_rgbt >= max_score_rgb and max_score_rgbt >= max_score_tir:
            self.modality = 'rgbt'
        elif max_score_rgb > max_score_tir and max_score_rgb > max_score_rgbt:
            self.modality = 'rgb'
        elif max_score_tir > max_score_rgb and max_score_tir > max_score_rgbt:
            self.modality = 'tir'
        else:
            print("error")
        self.modality = 'rgbt'
        # --- 2. 回溯 + 模态选择 ---
        # 从当前帧提取三个模板
        if self.gate >= 0:
            templates = self._get_modal_templates(image, rgbt_bbox, rgb_bbox, tir_bbox)
            with torch.no_grad():
                if self.modality == 'rgbt':
                    bk_output = self.network.forward(template=templates['rgbt'], search=self.search_init)
                elif self.modality == 'rgb':
                    bk_output = self.network.forward(template=templates['rgb'], search=self.search_init)
                elif self.modality == 'tir':
                    bk_output = self.network.forward(template=templates['tir'], search=self.search_init)
            # 使用初始化 search 的缩放与状态回到初始坐标系
            bk_bbox = self._backtrack_bbox(bk_output['pred_boxes'])

            bk_pred_xyxy = box_xywh_to_xyxy(torch.tensor(bk_bbox).unsqueeze(0))
            gt_xyxy = box_xywh_to_xyxy(torch.tensor(self.init_bb).unsqueeze(0))
            # pred_boxes_vec = box_cxcywh_to_xyxy(pred_boxes).view(-1, 4)
            # gt_boxes_vec = box_xywh_to_xyxy(gt_bbox)[:, None, :] \
            #     .repeat(1, 1, 1) \
            #     .view(-1, 4).clamp(0., 1.)
            _, iou_init = giou_loss(bk_pred_xyxy, gt_xyxy)
            # print(f'[TTT] Frame {self.frame_id} | IoU with GT (backtrack): {iou_init.item():.4f} | Modality: {self.modality}')
        else:
            iou_init = 0.0
        # --- 3. 一致性损失 ---
        if iou_init >= self.gate:
            loss = self._consistency_loss(out_dict, self.modality)
        else:
            loss = torch.tensor(0., dtype=torch.float).cuda()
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
        if self.save_all_boxes:
            all_boxes = self.map_box_back_batch(pred_boxes * self.params.search_size / resize_factor, resize_factor)
            return {"target_bbox": self.state, "all_boxes": all_boxes.view(-1).tolist(), "best_score": max_score}
        else:
            return {"target_bbox": self.state, "best_score": max_score_rgbt, "pred_argmax": self.modality}

    # ------------------------- 辅助函数 -------------------------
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

    def _backtrack_bbox(self, pred_boxes_tensor):
        pred_boxes = pred_boxes_tensor.view(-1, 4)
        # 注意这里使用初始化时的 search 缩放和状态
        pred_box = (pred_boxes.mean(dim=0) * self.params.search_size / self.init_search_resize_factor).tolist()
        bbox = self.map_box_back(pred_box, self.init_search_resize_factor, state=self.init_state)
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

def get_tracker_class():
    return BATTrack
