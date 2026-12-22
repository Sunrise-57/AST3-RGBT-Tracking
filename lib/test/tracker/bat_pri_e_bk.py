# 初始帧利用（可选）+基于maxscore的灵活教师 
import copy
import math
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
    def __init__(self, params, update_frames=1, update_lr=4e-6,gate=1.0, top_k_ratio=0.1):
        super(BATTrack, self).__init__(params)
        network = build_batrack(params.cfg, training=False)
        misskey, unexpectkey = network.load_state_dict(torch.load(self.params.checkpoint, map_location='cpu')['net'], strict=False)
        print("miss",misskey)
        print("unexpect",unexpectkey)
        self.cfg = params.cfg
        self.network = network.cuda()
        self.network.eval()
        self.preprocessor = PreprocessorMM()
        self.state = None
        self.state_rgbt = None
        self.state_rgb = None
        self.state_tir = None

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
        # NOTE: test-time training
        # training params
        self.batch_size = update_frames
        self.lr = update_lr
        self.top_k_ratio = top_k_ratio
        self.gate = gate 
        self.total_loss = torch.tensor(0., dtype=torch.float).cuda()
        # optimizer
        self.optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.lr, weight_decay=params.cfg.TRAIN.WEIGHT_DECAY)
        self.consistency_loss = nn.MSELoss()
        print(f'[TTT] test-time training initialized | update frames: {self.batch_size} | lr: {self.lr}, gate:{self.gate}, top_k_ratio: {self.top_k_ratio}')
        self.modality = 'rgbt'  # initial modality

    def initialize(self, image, info: dict):
        # forward the template once
        z_patch_arr, resize_factor, z_amask_arr = sample_target(
            image, info['init_bbox'], self.params.template_factor, output_sz=self.params.template_size)
        self.z_patch_arr = z_patch_arr
        template = self.preprocessor.process(z_patch_arr)
        x_patch_arr, resize_factor, x_amask_arr = sample_target(image,  info['init_bbox'], self.params.search_factor,
                                                                output_sz=self.params.search_size)  # (x1, y1, w, h)
        search = self.preprocessor.process(x_patch_arr)
        with torch.no_grad():
            self.z_tensor = template
            self.x_search_init = search
            out_dict = self.network.forward(
                template=self.z_tensor, search=self.x_search_init)
        self.init_gs_map = out_dict['score_map']
        self.box_mask_z = None
        # save states
        self.state = info['init_bbox']
        # print("Initialize with bbox:", self.state)
        # Initialize with bbox: [698.0, 377.0, 48.0, 87.0]
        self.frame_id = 0

        if self.save_all_boxes:
            '''save all predicted boxes'''
            all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
            return {"all_boxes": all_boxes_save}

    def track(self, image, info: dict):
        self.network.eval()
        H, W, _ = image.shape
        self.frame_id += 1
        x_patch_arr, resize_factor, x_amask_arr = sample_target(image, self.state, self.params.search_factor,
                                                                output_sz=self.params.search_size)  # (x1, y1, w, h)
        search = self.preprocessor.process(x_patch_arr)

        with torch.enable_grad():
            x_tensor = search
            # merge the template and the search
            # run the transformer
            out_dict = self.network.forward(
                template=self.z_tensor, search=x_tensor)
        # add hann windows
        pred_score_map = out_dict['score_map']
        response = self.output_window * pred_score_map
        pred_boxes, best_score = self.network.box_head.cal_bbox(response, out_dict['size_map'], out_dict['offset_map'], return_score=True)
        max_score = best_score[0][0].item()
        # rgb max score
        pred_score_map_rgb = out_dict['rgb']['score_map']
        response_rgb = self.output_window * pred_score_map_rgb
        pred_boxes_rgb, best_score_rgb = self.network.box_head.cal_bbox(response_rgb, out_dict['rgb']['size_map'], out_dict['rgb']['offset_map'], return_score=True)
        max_score_rgb = best_score_rgb[0][0].item()
        # tir max score
        pred_score_map_tir = out_dict['tir']['score_map']
        response_tir = self.output_window * pred_score_map_tir
        pred_boxes_tir, best_score_tir = self.network.box_head.cal_bbox(response_tir, out_dict['tir']['size_map'], out_dict['tir']['offset_map'], return_score=True)
        max_score_tir = best_score_tir[0][0].item()

        # 从patch映射回原图坐标系
        pred_boxes = pred_boxes.view(-1, 4)
        pred_box = (pred_boxes.mean(
            dim=0) * self.params.search_size / resize_factor).tolist()  # (cx, cy, w, h) [0,1]
        # get the final box result
        self.state_rgbt = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)
        
        pred_boxes_rgb = pred_boxes_rgb.view(-1, 4)
        pred_box_rgb = (pred_boxes_rgb.mean(
            dim=0) * self.params.search_size / resize_factor).tolist()  # (cx, cy, w, h) [0,1]
        # get the final box result
        self.state_rgb = clip_box(self.map_box_back(pred_box_rgb, resize_factor), H, W, margin=10)

        pred_boxes_tir = pred_boxes_tir.view(-1, 4)
        pred_box_tir = (pred_boxes_tir.mean(
            dim=0) * self.params.search_size / resize_factor).tolist()  # (cx, cy, w, h) [0,1]
        # get the final box result
        self.state_tir = clip_box(self.map_box_back(pred_box_tir, resize_factor), H, W, margin=10)

        # Get rgbt boxes
        # 计算三个模态的主熵
        spe_rgbt = self.compute_principal_entropy(pred_score_map)
        spe_rgb = self.compute_principal_entropy(pred_score_map_rgb)
        spe_tir = self.compute_principal_entropy(pred_score_map_tir)

        # 获取rgbt预测结果对应的模板坐标
        z_patch_arr_rgbt, _, _ = sample_target(
        image, self.state_rgbt, self.params.template_factor, output_sz=self.params.template_size)
        self.z_patch_arr_rgbt = z_patch_arr_rgbt
        template_rgbt = self.preprocessor.process(z_patch_arr_rgbt)
        # 获取rgb预测结果对应的模板坐标
        z_patch_arr_rgb, _, _ = sample_target(
        image, self.state_rgb, self.params.template_factor, output_sz=self.params.template_size)
        self.z_patch_arr_rgb = z_patch_arr_rgb
        template_rgb = self.preprocessor.process(z_patch_arr_rgb)
        # 获取tir预测结果对应的模板坐标
        z_patch_arr_tir, _, _ = sample_target(
        image, self.state_tir, self.params.template_factor, output_sz=self.params.template_size)
        self.z_patch_arr_tir = z_patch_arr_tir
        template_tir = self.preprocessor.process(z_patch_arr_tir)
        
        with torch.no_grad():
            self.z_tensor_rgbt = template_rgbt
            self.z_tensor_rgb = template_rgb
            self.z_tensor_tir = template_tir
            bk_rgbt_out_dict = self.network.forward(
                template=self.z_tensor_rgbt, search=self.x_search_init)
            bk_rgb_out_dict = self.network.forward(
                template=self.z_tensor_rgb, search=self.x_search_init)
            bk_tir_out_dict = self.network.forward(
                template=self.z_tensor_tir, search=self.x_search_init)
            pred_gs_map_rgbt = bk_rgbt_out_dict['score_map']
            pred_gs_map_rgb = bk_rgb_out_dict['score_map']
            pred_gs_map_tir = bk_tir_out_dict['score_map']
        loss_con_rgbt = self.consistency_loss(pred_gs_map_rgbt, self.init_gs_map)
        loss_con_rgb = self.consistency_loss(pred_gs_map_rgb, self.init_gs_map)
        loss_con_tir = self.consistency_loss(pred_gs_map_tir, self.init_gs_map)
        
        con_all = 500 * torch.stack([loss_con_rgbt, loss_con_rgb, loss_con_tir], dim=0)  # [B, 3]

        reli = torch.softmax(-con_all, dim=0)
        # 单独的最值标准
        # # print(f"权重: {reli}")
        # best_modality_idx = torch.argmax(reli, dim=-1)
        # # 堆叠后取最小值（主熵越小越可信）
        # # spe_all = torch.stack([spe_rgbt, spe_rgb, spe_tir], dim=1)  # [B, 3]
        # # best_modality_idx = torch.argmin(spe_all, dim=1)  # [B]
        # idx = best_modality_idx.item()
        # if idx == 0:
        #     self.modality = 'rgbt'
        # elif idx == 1:
        #     self.modality = 'rgb'
        # else:
        #     self.modality = 'tir'
        spe_all = 1000 * torch.stack([spe_rgbt, spe_rgb, spe_tir], dim=0)
        # print(spe_all.shape) #torch.Size([3, 1])
        # print(torch.softmax(-spe_all, dim=0))
        spe_reli = torch.softmax(-spe_all, dim=0).squeeze(-1)
        max_score_tensor = torch.stack([best_score[0][0], best_score_rgb[0][0], best_score_tir[0][0]])
        # print(max_score_tensor)
        cri_score = self.gate * spe_reli + (1-self.gate)*reli
        # print(torch.softmax(-spe_all, dim=0))
        # print(spe_reli)
        # print(cri_score)
        rgb_pred_boxes = out_dict['rgb']['pred_boxes']             # (B,N,4)
        rgb_pred_boxes_vec = box_cxcywh_to_xyxy(rgb_pred_boxes).view(-1, 4)
        tir_pred_boxes = out_dict['tir']['pred_boxes']             # (B,N,4)
        tir_pred_boxes_vec = box_cxcywh_to_xyxy(tir_pred_boxes).view(-1, 4)
        _, iou_diff = giou_loss(rgb_pred_boxes_vec, tir_pred_boxes_vec)
        # print("iou_diff",iou_diff)
        if iou_diff > 0.1:
            self.modality = 'rgbt'
        # elif cri_score[0] >= cri_score[1] and cri_score[0] >= cri_score[2]:
        #     self.modality='rgbt'
        # elif cri_score[1] >= cri_score[0] and cri_score[1] >= cri_score[2]:
        #     self.modality='rgb'
        # elif cri_score[2] >= cri_score[0] and cri_score[2] >= cri_score[1]:
        #     self.modality='tir'
        elif max_score_tensor[0] >= max_score_tensor[1] and max_score_tensor[0] >= max_score_tensor[2]:
            self.modality='rgbt'
        elif max_score_tensor[1] >= max_score_tensor[0] and max_score_tensor[1] >= max_score_tensor[2]:
            self.modality='rgb'
        elif max_score_tensor[2] >= max_score_tensor[0] and max_score_tensor[2] >= max_score_tensor[1]:
            self.modality='tir'
        else:
            print("error")

        self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)
        # print(f'Frame {self.frame_id} | IoU RGBT: {iou_rgbt.item():.4f} | IoU RGB: {iou_rgb.item():.4f} | IoU TIR: {iou_tir.item():.4f}')
        # exit()

            # self.modality = 2
        # print(f'Frame {self.frame_id} | Selected Modality: {self.modality}')
        # NOTE: 靠近RGB/TIR/RGBT版本
        if self.modality == 'rgb':
            location_loss_rgbt = self.consistency_loss(out_dict['score_map'], out_dict['rgb']['score_map'].detach())
            location_loss_tir = self.consistency_loss(out_dict['tir']['score_map'], out_dict['rgb']['score_map'].detach())
            loss = (location_loss_rgbt + location_loss_tir)
                    
            self.total_loss = self.total_loss + loss
            # print(f'[TTT] frame {self.frame_id} | loss: {loss.item():.4f}')
        elif self.modality == 'tir':
            location_loss_rgb = self.consistency_loss(out_dict['rgb']['score_map'], out_dict['tir']['score_map'].detach())
            location_loss_rgbt = self.consistency_loss(out_dict['score_map'], out_dict['tir']['score_map'].detach())
            loss = (location_loss_rgbt + location_loss_rgb)
                    
            self.total_loss = self.total_loss + loss
            # print(f'[TTT] frame {self.frame_id} | loss: {loss.item():.4f}')
        elif self.modality == 'rgbt':
            location_loss_rgb = self.consistency_loss(out_dict['rgb']['score_map'], out_dict['score_map'].detach())
            location_loss_tir = self.consistency_loss(out_dict['tir']['score_map'], out_dict['score_map'].detach())
            loss = (location_loss_rgb + location_loss_tir)
                    
            self.total_loss = self.total_loss + loss
        if self.frame_id % self.batch_size == 0:
            # print(f'[TTT] frame {self.frame_id} | total_loss: {self.total_loss.item():.4f}')
            # update network
            self.optimizer.zero_grad()
            self.total_loss.backward()
            if self.cfg.TRAIN.GRAD_CLIP_NORM > 0:
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.cfg.TRAIN.GRAD_CLIP_NORM)
            self.optimizer.step()
            # init
            self.total_loss = torch.tensor(0., dtype=torch.float).cuda()
        # for debug
        if self.debug == 1:
            x1, y1, w, h = self.state
            image_BGR = cv2.cvtColor(image[:,:,:3], cv2.COLOR_RGB2BGR)
            cv2.rectangle(image_BGR, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), color=(0, 0, 255), thickness=2)
            cv2.putText(image_BGR, 'max_score:' + str(round(max_score, 3)), (40, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1,
                            (0, 255, 255), 2)
            cv2.imshow('debug_vis', image_BGR)
            cv2.waitKey(1)


        if self.save_all_boxes:
            '''save all predictions'''
            all_boxes = self.map_box_back_batch(pred_boxes * self.params.search_size / resize_factor, resize_factor)
            all_boxes_save = all_boxes.view(-1).tolist()  # (4N, )
            return {"target_bbox": self.state,
                    "all_boxes": all_boxes_save,
                    "best_score": max_score}
        else:
            return {"target_bbox": self.state,
                    "best_score": max_score,
                    "pred_argmax": self.modality}

    def map_box_back(self, pred_box: list, resize_factor: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]

    def map_box_back_batch(self, pred_box: torch.Tensor, resize_factor: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box.unbind(-1) # (N,4) --> (N,)
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return torch.stack([cx_real - 0.5 * w, cy_real - 0.5 * h, w, h], dim=-1)

    def compute_principal_entropy(self, score_map, eps=1e-8):
        """
        score_map: Tensor, shape [B, 1, H, W] 或 [B, H, W]
        top_k_ratio: Top-K 像素占比 (0~1)，可调，建议 0.03~0.1
        """
        B = score_map.shape[0]
        flat_map = score_map.view(B, -1)        # [B, N]
        probs = F.softmax(flat_map, dim=-1)     # 归一化为概率分布
        N = probs.shape[-1]
        K = max(1, int(N * self.top_k_ratio))

        top_probs, _ = torch.topk(probs, K, dim=-1)            # [B, K]
        top_probs = top_probs / (top_probs.sum(dim=-1, keepdim=True) + eps)

        entropy = -(top_probs * torch.log(top_probs + eps)).sum(dim=-1)  # [B]
        return entropy  # 越小越尖锐 → 越可信

def get_tracker_class():
    return BATTrack


