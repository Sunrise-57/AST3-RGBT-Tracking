# 根据t_pred进行教师预测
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
# 添加熵计算代码
import torch
import numpy as np
import torch.nn.functional as F
from lib.utils.heapmap_utils import generate_heatmap  # ← 新增，高斯图生成


from lib.utils.ce_utils import generate_mask_cond
from lib.utils.box_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy
import torch.nn as nn
import lib.train.data.processing_utils as prutils
import numpy as np
import cv2 as cv
import torch
import torch.nn.functional as F
import torchvision.utils as vutils
import lib.train.data.transforms as tfm
from torchvision.ops import generalized_box_iou
from ...utils.heapmap_utils import generate_heatmap
import random, torch, numpy as np
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
class BATTrack(BaseTracker):
    def __init__(self, params, update_frames=1, update_lr=4e-6, update_lr_init=1e-5, threshold=0):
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

        self.feat_sz = self.cfg.TEST.SEARCH_SIZE // self.cfg.MODEL.BACKBONE.STRIDE
        # motion constrain
        self.output_window = hann2d(torch.tensor([self.feat_sz, self.feat_sz]).long(), centered=True).cuda()

        # for debug
        if getattr(params, 'debug', None) is None:
            setattr(params, 'debug', 0)
        self.use_visdom = True #params.debug   
        #self._init_visdom(None, 1)
        self.debug = params.debug
        self.frame_id = 0
        # for save boxes from all queries
        self.save_all_boxes = params.save_all_boxes
        # NOTE: test-time training
        # training params
        self.batch_size = params.cfg.TEST.UPDATE_FRAMES if update_frames is None else update_frames
        self.lr = params.cfg.TEST.UPDATE_LR if update_lr is None else update_lr
        self.total_loss = torch.tensor(0., dtype=torch.float).cuda()
        # optimizer
        # for name, param in self.network.named_parameters():
        #     if 'modality_pred' in name or 'modality_pred' in name:
        #         param.requires_grad = False
        #         frozen_count += 1
        # print(f'[TTT] frozen {frozen_count} parameters for modality prediction')
        self.optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.lr, weight_decay=params.cfg.TRAIN.WEIGHT_DECAY)
        self.consistency_loss = nn.MSELoss()
        self.threshold = threshold
        print(f'[TTT] test-time training initialized | update frames: {self.batch_size} | lr: {self.lr} | threshold: {self.threshold}')
        self.modality = 'rgbt'  # initial modality


    def initialize(self, image, info: dict):
        # forward the template once
        # print("self.params.template_size:", self.params.template_size)
        # print("self.params.template_factor:", self.params.template_factor)
        z_patch_arr, resize_factor, z_amask_arr  = sample_target(image, info['init_bbox'], self.params.template_factor,
                                                    output_sz=self.params.template_size)
        self.z_patch_arr = z_patch_arr
        
        # print("self.z_patch_arr shape:", self.z_patch_arr.shape) # (128, 128, 6)
        
        template = self.preprocessor.process(z_patch_arr)
        with torch.no_grad():
            self.z_tensor = template

        self.box_mask_z = None
        #if self.cfg.MODEL.BACKBONE.CE_LOC:
        #    template_bbox = self.transform_bbox_to_crop(info['init_bbox'], resize_factor,
        #                                                template.device).squeeze(1)
        #    self.box_mask_z = generate_mask_cond(self.cfg, 1, template.device, template_bbox)

        # save states
        self.state = info['init_bbox']
        # print("Initialize with bbox:", self.state)
        # Initialize with bbox: [698.0, 377.0, 48.0, 87.0]
        self.frame_id = 0
        if self.save_all_boxes:
            '''save all predicted boxes'''
            all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
            return {"all_boxes": all_boxes_save}


    def track(self, image, info: dict = None):
        self.network.eval()
        H, W, _ = image.shape
        self.frame_id += 1
        x_patch_arr, resize_factor, x_amask_arr = sample_target(image, self.state, self.params.search_factor,
                                                                output_sz=self.params.search_size)  # (x1, y1, w, h)
        search = self.preprocessor.process(x_patch_arr)

        with torch.no_grad():
        # with torch.enable_grad():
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

        # ---------------------------------------
        pred_modality = out_dict['t_pred']
        # 获取预测类别（argmax）
        pred_modality = torch.softmax(pred_modality, dim=1)
        pred_argmax = torch.argmax(pred_modality, dim=1).item()
        if pred_argmax == 0:
            self.modality = 'rgbt'
            current_score = max_score
        elif pred_argmax == 1:
            self.modality = 'rgb'
            current_score = max_score_rgb
        elif pred_argmax == 2:
            self.modality = 'tir'
            current_score = max_score_tir
        else:
            print("pred_argmax error!")
        # ---------------------------------------

        # print("view 前", pred_boxes)
        pred_boxes = pred_boxes.view(-1, 4)
        pred_box = (pred_boxes.mean(
            dim=0) * self.params.search_size / resize_factor).tolist()  # (cx, cy, w, h) [0,1]
        # get the final box result
        self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)
        # print(f'[TTT] frame {self.frame_id} | modality: {self.modality} | max_score: {max_score:.4f} | max_score_rgb: {max_score_rgb:.4f} | max_score_tir: {max_score_tir:.4f}')
        # if current_score >= self.threshold:
        self.network.train()
        out_dict = self.network.forward(
                template=self.z_tensor, search=x_tensor)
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
            # # 更新前保存参数值
            # param_before = {}
            # for name, param in self.network.named_parameters():
            #     if 'patch_embed' in name:   # 根据实际名称调整
            #         param_before[name] = param.clone().detach().cpu()
            self.optimizer.zero_grad()
            self.total_loss.backward()
            if self.cfg.TRAIN.GRAD_CLIP_NORM > 0:
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.cfg.TRAIN.GRAD_CLIP_NORM)
            self.optimizer.step()
            # # 更新后比较
            # for name, param in self.network.named_parameters():
            #     if name in param_before:
            #         diff = (param - param_before[name].to(param.device)).abs().max().item()
            #         print(f"Parameter {name} max change: {diff:.2e}")
            #         # 如果 diff 为 0，则参数未更新
            # exit()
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

def get_tracker_class():
    return BATTrack

