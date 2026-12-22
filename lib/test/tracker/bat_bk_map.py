# 反向跟踪版本
import math
from lib.utils.box_ops import giou_loss
from lib.utils.focal_loss import FocalLoss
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
# NOTE backup
# # NOTE: TTA bs = 4 lr = 1e-5
# class BATTrack(BaseTracker):
#     def __init__(self, params, update_frames=8, update_lr=1e-5):
#         super(BATTrack, self).__init__(params)
#         network = build_batrack(params.cfg, training=False)
#         miss, unexpect = network.load_state_dict(torch.load(self.params.checkpoint, map_location='cpu')['net'], strict=False)
#         print("miss",miss)
#         print("unexpect",unexpect)
#         self.cfg = params.cfg
#         self.network = network.cuda()
#         self.network.eval()
#         self.preprocessor = PreprocessorMM()            
#         self.state = None
#         self.feat_sz = self.cfg.TEST.SEARCH_SIZE // self.cfg.MODEL.BACKBONE.STRIDE
#         # motion constrain
#         self.output_window = hann2d(torch.tensor([self.feat_sz, self.feat_sz]).long(), centered=True).cuda()

#         # for debug
#         if getattr(params, 'debug', None) is None:
#             setattr(params, 'debug', 0)
#         self.use_visdom = True #params.debug   
#         #self._init_visdom(None, 1)
#         self.debug = params.debug
#         self.frame_id = 0
#         # for save boxes from all queries
#         self.save_all_boxes = params.save_all_boxes

#         # NOTE: test-time training
#         self.batch_size = update_frames
#         self.lr = update_lr
#         self.total_loss = torch.tensor(0., dtype=torch.float).cuda()
#         # optimizer
#         self.optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.lr, weight_decay=params.cfg.TRAIN.WEIGHT_DECAY)
#         self.consistency_loss = nn.MSELoss()
#         self.modality = 'rgbt'  # initial modality
#         print(f'[TTT] test-time training initialized | update frames: {self.batch_size} | lr: {self.lr}')

#     def initialize(self, image, info: dict):
#         # forward the template once
#         z_patch_arr, resize_factor, z_amask_arr  = sample_target(image, info['init_bbox'], self.params.template_factor,
#                                                     output_sz=self.params.template_size)
#         self.z_patch_arr = z_patch_arr
#         template = self.preprocessor.process(z_patch_arr)
#         x_patch_arr_init, x_resize_factor, x_amask_arr = sample_target(image, info['init_bbox'], self.params.search_factor,
#                                                                 output_sz=self.params.search_size)  # (x1, y1, w, h)
#         self.search_init = self.preprocessor.process(x_patch_arr_init)
#         with torch.no_grad():
#             self.z_tensor = template

#         self.box_mask_z = None
#         # save states
#         self.init_bb = info['init_bbox']
#         self.state = info['init_bbox']
#         self.frame_id = 0
#         if self.save_all_boxes:
#             '''save all predicted boxes'''
#             all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
#             return {"all_boxes": all_boxes_save}


#     def track(self, image, info: dict = None):
#         self.network.eval()
#         H, W, _ = image.shape
#         self.frame_id += 1
#         x_patch_arr, resize_factor, x_amask_arr = sample_target(image, self.state, self.params.search_factor,
#                                                                 output_sz=self.params.search_size)  # (x1, y1, w, h)
#         search = self.preprocessor.process(x_patch_arr)

#         # with torch.no_grad():
#         #     out_dict = self.network.forward(
#         #         template=self.z_tensor, search=search)
#         self.network.train()
#         out_dict = self.network.forward(
#             template=self.z_tensor, search=search)
#         # add hann windows
#         pred_score_map = out_dict['score_map']
#         response = self.output_window * pred_score_map
#         pred_boxes, best_score = self.network.box_head.cal_bbox(response, out_dict['size_map'], out_dict['offset_map'], return_score=True)
#         max_score = best_score[0][0].item()
#         # rgb
#         pred_score_map_rgb = out_dict['rgb']['score_map']
#         response_rgb = self.output_window * pred_score_map_rgb
#         pred_boxes_rgb, best_score_rgb = self.network.box_head.cal_bbox(response_rgb, out_dict['rgb']['size_map'], out_dict['rgb']['offset_map'], return_score=True)
#         max_score_rgb = best_score_rgb[0][0].item()
#         # tir
#         pred_score_map_tir = out_dict['tir']['score_map']
#         response_tir = self.output_window * pred_score_map_tir
#         pred_boxes_tir, best_score_tir = self.network.box_head.cal_bbox(response_tir, out_dict['tir']['size_map'], out_dict['tir']['offset_map'], return_score=True)
#         max_score_tir = best_score_tir[0][0].item()
#         # print("view 前", pred_boxes)
#         pred_boxes = pred_boxes.view(-1, 4)
#         pred_box = (pred_boxes.mean(
#             dim=0) * self.params.search_size / resize_factor).tolist()  # (cx, cy, w, h) [0,1]
        
#         # get the final box result
#         self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)
#         # 为 RGB 和 TIR 模态也计算回原图的 bbox, 即获取单模态分支的预测结果
#         pred_boxes_rgb = pred_boxes_rgb.view(-1, 4)
#         rgb_box = (pred_boxes_rgb.mean(dim=0) * self.params.search_size / resize_factor).tolist()
#         rgb_bbox = clip_box(self.map_box_back(rgb_box, resize_factor), H, W, margin=10)

#         pred_boxes_tir = pred_boxes_tir.view(-1, 4)
#         tir_box = (pred_boxes_tir.mean(dim=0) * self.params.search_size / resize_factor).tolist()
#         tir_bbox = clip_box(self.map_box_back(tir_box, resize_factor), H, W, margin=10)

#         # # NOTE: test-time training
#         # get back tracking template
#         z_patch_rgbt, resize_factor, z_amask_arr  = sample_target(image, self.state, self.params.template_factor,
#                                                     output_sz=self.params.template_size)
#         self.z_patch_arr_rgbt = z_patch_rgbt
#         template_rgbt = self.preprocessor.process(z_patch_rgbt)

#         z_patch_rgb, _, _  = sample_target(image, rgb_bbox, self.params.template_factor,
#                                                     output_sz=self.params.template_size)
#         self.z_patch_arr_rgb = z_patch_rgb
#         template_rgb = self.preprocessor.process(z_patch_rgb)

#         z_patch_tir, _, _  = sample_target(image, tir_bbox, self.params.template_factor,
#                                                     output_sz=self.params.template_size)
#         template_tir = self.preprocessor.process(z_patch_tir)
#         with torch.no_grad():
#             self.z_tensor_rgbt = template_rgbt
#             self.z_tensor_rgb = template_rgb
#             self.z_tensor_tir = template_tir
#             bk_output_dict_rgbt = self.network.forward(
#                 template=self.z_tensor_rgbt, search=self.search_init)
#             bk_output_dict_rgb = self.network.forward(
#                 template=self.z_tensor_rgb, search=self.search_init)
#             bk_output_dict_tir = self.network.forward(
#                 template=self.z_tensor_tir, search=self.search_init)
#         bk_pred_boxes_rgbt = bk_output_dict_rgbt['pred_boxes']
#         bk_pred_boxes_rgb = bk_output_dict_rgb['pred_boxes']
#         bk_pred_boxes_tir = bk_output_dict_tir['pred_boxes']

#         bk_pred_boxes_rgbt = bk_pred_boxes_rgbt.view(-1, 4)
#         bk_rgbt_box = (bk_pred_boxes_rgbt.mean(dim=0) * self.params.search_size / resize_factor).tolist()
#         bk_rgbt_bbox = clip_box(self.map_box_back(bk_rgbt_box, resize_factor), H, W, margin=10)

#         bk_pred_boxes_rgb = bk_pred_boxes_rgb.view(-1, 4)
#         bk_rgb_box = (bk_pred_boxes_rgb.mean(dim=0) * self.params.search_size / resize_factor).tolist()
#         bk_rgb_bbox = clip_box(self.map_box_back(bk_rgb_box, resize_factor), H, W, margin=10)

#         bk_pred_boxes_tir = bk_pred_boxes_tir.view(-1, 4)
#         bk_tir_box = (bk_pred_boxes_tir.mean(dim=0) * self.params.search_size / resize_factor).tolist()
#         bk_tir_bbox = clip_box(self.map_box_back(bk_tir_box, resize_factor), H, W, margin=10)

#         bk_rgbt_pred_xyxy = box_xywh_to_xyxy(torch.tensor(bk_rgbt_bbox, dtype=torch.float32).unsqueeze(0))
#         bk_rgb_pred_xyxy = box_xywh_to_xyxy(torch.tensor(bk_rgb_bbox, dtype=torch.float32).unsqueeze(0))
#         bk_tir_pred_xyxy = box_xywh_to_xyxy(torch.tensor(bk_tir_bbox, dtype=torch.float32).unsqueeze(0))

#         gt_xyxy = box_xywh_to_xyxy(torch.tensor(self.init_bb, dtype=torch.float32).unsqueeze(0))

#         giou_rgbt, iou_rgbt = giou_loss(bk_rgbt_pred_xyxy, gt_xyxy)
#         giou_rgb, iou_rgb = giou_loss(bk_rgb_pred_xyxy, gt_xyxy)
#         giou_tir, iou_tir = giou_loss(bk_tir_pred_xyxy, gt_xyxy)
#         print(f'[TTT] Frame {self.frame_id} | IoU RGBT: {iou_rgbt.item():.4f} | IoU RGB: {iou_rgb.item():.4f} | IoU TIR: {iou_tir.item():.4f}')
#         # 每帧选一次模态
#         if iou_rgbt >= iou_rgb and iou_rgbt >= iou_tir:
#             self.modality = 'rgbt'
#         elif iou_rgb > iou_tir and iou_rgb > iou_rgbt:
#             self.modality = 'rgb'
#         elif iou_tir > iou_rgb and iou_tir > iou_rgbt:
#             self.modality = 'tir'
#         # NOTE: 靠近RGB/TIR/RGBT版本
#         if self.modality == 'rgb':
#             location_loss_rgbt = self.consistency_loss(out_dict['score_map'], out_dict['rgb']['score_map'].detach())
#             location_loss_tir = self.consistency_loss(out_dict['tir']['score_map'], out_dict['rgb']['score_map'].detach())
#             loss = (location_loss_rgbt + location_loss_tir)
                    
#             self.total_loss = self.total_loss + loss
#             # print(f'[TTT] frame {self.frame_id} | loss: {loss.item():.4f}')
#         elif self.modality == 'tir':
#             location_loss_rgb = self.consistency_loss(out_dict['rgb']['score_map'], out_dict['tir']['score_map'].detach())
#             location_loss_rgbt = self.consistency_loss(out_dict['score_map'], out_dict['tir']['score_map'].detach())
#             loss = (location_loss_rgbt + location_loss_rgb)
                    
#             self.total_loss = self.total_loss + loss
#             # print(f'[TTT] frame {self.frame_id} | loss: {loss.item():.4f}')
#         elif self.modality == 'rgbt':
#             location_loss_rgb = self.consistency_loss(out_dict['rgb']['score_map'], out_dict['score_map'].detach())
#             location_loss_tir = self.consistency_loss(out_dict['tir']['score_map'], out_dict['score_map'].detach())
#             loss = (location_loss_rgb + location_loss_tir)
                    
#             self.total_loss = self.total_loss + loss
#             # print(f'[TTT] frame {self.frame_id} | loss: {loss.item():.4f}')   
#         print("frames:", self.frame_id, " | modality:", self.modality)
#         # 反向传播更新模型参数
#         if self.frame_id % self.batch_size == 0:
#             # print(f'[TTT] frame {self.frame_id} | total_loss: {self.total_loss.item():.4f}')
#             # update network
#             self.optimizer.zero_grad()
#             self.total_loss.backward()
#             if self.cfg.TRAIN.GRAD_CLIP_NORM > 0:
#                 torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.cfg.TRAIN.GRAD_CLIP_NORM)
#             self.optimizer.step()
#             # init
#             self.total_loss = torch.tensor(0., dtype=torch.float).cuda()

#         # 更新上一帧 bbox
#         self.prev_bbox = self.state[:]

#         # for debug
#         if self.debug == 1:
#             x1, y1, w, h = self.state
#             image_BGR = cv2.cvtColor(image[:,:,:3], cv2.COLOR_RGB2BGR)
#             cv2.rectangle(image_BGR, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), color=(0, 0, 255), thickness=2)
#             cv2.putText(image_BGR, 'max_score:' + str(round(max_score, 3)), (40, 40),
#                             cv2.FONT_HERSHEY_SIMPLEX, 1,
#                             (0, 255, 255), 2)
#             cv2.imshow('debug_vis', image_BGR)
#             cv2.waitKey(1)



#         if self.save_all_boxes:
#             '''save all predictions'''
#             all_boxes = self.map_box_back_batch(pred_boxes * self.params.search_size / resize_factor, resize_factor)
#             all_boxes_save = all_boxes.view(-1).tolist()  # (4N, )
#             return {"target_bbox": self.state,
#                     "all_boxes": all_boxes_save,
#                     "best_score": max_score}
#         else:
#             return {"target_bbox": self.state,
#                     "best_score": max_score}



#     def map_box_back(self, pred_box: list, resize_factor: float):
#         cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
#         cx, cy, w, h = pred_box
#         half_side = 0.5 * self.params.search_size / resize_factor
#         cx_real = cx + (cx_prev - half_side)
#         cy_real = cy + (cy_prev - half_side)
#         return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]

#     def map_box_back_batch(self, pred_box: torch.Tensor, resize_factor: float):
#         cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
#         cx, cy, w, h = pred_box.unbind(-1) # (N,4) --> (N,)
#         half_side = 0.5 * self.params.search_size / resize_factor
#         cx_real = cx + (cx_prev - half_side)
#         cy_real = cy + (cy_prev - half_side)
#         return torch.stack([cx_real - 0.5 * w, cy_real - 0.5 * h, w, h], dim=-1)
    
class BATTrack(BaseTracker):
    def __init__(self, params, update_frames=8, update_lr=1e-5):
        super(BATTrack, self).__init__(params)
        network = build_batrack(params.cfg, training=False)
        miss, unexpect = network.load_state_dict(torch.load(self.params.checkpoint, map_location='cpu')['net'], strict=False)
        print("miss", miss)
        print("unexpect", unexpect)
        self.cfg = params.cfg
        self.map_loss = FocalLoss()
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
        # ------------------- 真值热力图 -------------------
        # # 1. 计算 Search Patch 尺寸和特征图尺寸
        # search_size = self.params.search_size
        # stride = self.cfg.MODEL.BACKBONE.STRIDE
        # feat_sz = search_size // stride

        # # 2. 计算 GT 在 Search Patch 上的宽高 (原图宽高 * 缩放因子)
        # # info['init_bbox'] 是 [x, y, w, h]
        # gt_w_patch = info['init_bbox'][2] * x_resize_factor
        # gt_h_patch = info['init_bbox'][3] * x_resize_factor

        # # 3. 构造特征图坐标系下的 GT [cx, cy, w, h]
        # # 因为第一帧是以目标为中心裁剪的，所以 cx, cy 就是特征图的中心
        # gt_cx_feat = (search_size / 2.0) / stride
        # gt_cy_feat = (search_size / 2.0) / stride
        # gt_w_feat = gt_w_patch / stride
        # gt_h_feat = gt_h_patch / stride
        
        # # 组合成列表或数组 [cx, cy, w, h]
        # gt_bbox_feat = np.array([gt_cx_feat, gt_cy_feat, gt_w_feat, gt_h_feat], dtype=np.float32)
        # gt_bbox_feat = gt_bbox_feat / feat_sz
        # # print("GT BBox in feature map coords:", gt_bbox_feat)
        # # print("pred", out_dict['pred_boxes'] )
        # # GT BBox in feature map coords: [0.5        0.5        0.16141732 0.38582677]
        # # pred tensor([[[0.4961, 0.4952, 0.1659, 0.3759]]], device='cuda:0')
        # # 4. 生成热力图 (假设 generate_heatmap 接收 (bbox, shape))
        # # 这里的 shape 应该是 (feat_sz, feat_sz)
        # self.init_gs_map_gt = generate_heatmap(
        #     torch.from_numpy(gt_bbox_feat).unsqueeze(0).unsqueeze(0),  # (1, 1, 4)
        #     self.cfg.DATA.SEARCH.SIZE,
        #     self.cfg.MODEL.BACKBONE.STRIDE
        # )[-1].unsqueeze(1).view(1, -1).cuda()  # (1, H*W)
        # ------------------- 真值热力图 -------------------
        self.init_gs_map = out_dict['score_map'].detach()
        self.init_gs_vec = self.init_gs_map.view(1, -1)
        # self.init_gs_vec = F.normalize(self.init_gs_map.view(1, -1), dim=1)

        if self.save_all_boxes:
            all_boxes_save = info['init_bbox'] * self.params.MODEL.NUM_OBJECT_QUERIES
            return {"all_boxes": all_boxes_save}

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
        with torch.no_grad():
            bk_output_rgbt = self.network.forward(template=templates['rgbt'], search=self.search_init)
            bk_output_rgb = self.network.forward(template=templates['rgb'], search=self.search_init)
            bk_output_tir = self.network.forward(template=templates['tir'], search=self.search_init)
        bk_maps = {
            "rgbt": bk_output_rgbt['score_map'].detach(),
            "rgb": bk_output_rgb['score_map'].detach(),
            "tir": bk_output_tir['score_map'].detach(),
        }
        # 使用初始化 search 的缩放与状态回到初始坐标系
        bk_rgbt_bbox = self._backtrack_bbox(bk_output_rgbt['pred_boxes'])
        bk_rgb_bbox = self._backtrack_bbox(bk_output_rgb['pred_boxes'])
        bk_tir_bbox = self._backtrack_bbox(bk_output_tir['pred_boxes'])

        bk_rgbt_pred_xyxy = box_xywh_to_xyxy(torch.tensor(bk_rgbt_bbox).unsqueeze(0))
        bk_rgb_pred_xyxy = box_xywh_to_xyxy(torch.tensor(bk_rgb_bbox).unsqueeze(0))
        bk_tir_pred_xyxy = box_xywh_to_xyxy(torch.tensor(bk_tir_bbox).unsqueeze(0))
        gt_xyxy = box_xywh_to_xyxy(torch.tensor(self.init_bb).unsqueeze(0))

        _, iou_rgbt = giou_loss(bk_rgbt_pred_xyxy, gt_xyxy)
        _, iou_rgb = giou_loss(bk_rgb_pred_xyxy, gt_xyxy)
        _, iou_tir = giou_loss(bk_tir_pred_xyxy, gt_xyxy)

        print(f'[TTT] Frame {self.frame_id} | IoU RGBT: {iou_rgbt.item():.4f} | IoU RGB: {iou_rgb.item():.4f} | IoU TIR: {iou_tir.item():.4f}')
        similarities = {m: self._score_similarity(bk_maps[m]) for m in ['rgbt', 'rgb', 'tir']}
        # print(f'[TTT] Frame {self.frame_id} | Similarities RGBT: {similarities["rgbt"]:.4f} | RGB: {similarities["rgb"]:.4f} | TIR: {similarities["tir"]:.4f}')
        best_modality = max(similarities, key=similarities.get)
        self.modality = best_modality
        # # 模态选择
        # if iou_rgbt >= iou_rgb and iou_rgbt >= iou_tir:
        #     self.modality = 'rgbt'
        # elif iou_rgb > iou_tir and iou_rgb > iou_rgbt:
        #     self.modality = 'rgb'
        # elif iou_tir > iou_rgb and iou_tir > iou_rgbt:
        #     self.modality = 'tir'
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
        if self.save_all_boxes:
            all_boxes = self.map_box_back_batch(pred_boxes * self.params.search_size / resize_factor, resize_factor)
            return {"target_bbox": self.state, "all_boxes": all_boxes.view(-1).tolist(), "best_score": max_score}
        else:
            return {"target_bbox": self.state, "best_score": max_score, "pred_argmax": self.modality}

    # ------------------------- 辅助函数 -------------------------
    def _score_similarity(self, score_map):
        cur_vec = score_map.view(1, -1)
        # cur_vec = F.normalize(score_map.view(1, -1), dim=1)
        # 余弦相似度：值越大越相似
        return torch.sum(cur_vec * self.init_gs_vec).item()
        # return self.map_loss(cur_vec, self.init_gs_vec.float()).item()
        # return torch.exp(-F.mse_loss(cur_vec, self.init_gs_vec.float())).item()
        # return torch.sum(cur_vec * self.init_gs_map_gt).item()
        # return -self.map_loss(cur_vec, self.init_gs_map_gt.float()).item()
        # return torch.exp(-F.mse_loss(cur_vec, self.init_gs_map_gt.float())).item()
    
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
