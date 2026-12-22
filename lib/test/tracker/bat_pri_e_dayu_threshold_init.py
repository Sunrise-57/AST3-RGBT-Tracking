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
import random
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

class BATTrack(BaseTracker):
    def __init__(self, params, update_frames=1, update_lr=4e-6, top_k_ratio=0.1, thres=0.1, update_lr_init=1e-5):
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
        self.thres = thres
        self.total_loss = torch.tensor(0., dtype=torch.float).cuda()
        # optimizer
        self.optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.lr, weight_decay=params.cfg.TRAIN.WEIGHT_DECAY)
        self.consistency_loss = nn.MSELoss()

        # 初始帧的微调配置
        self.lr_init = update_lr_init
        self.optimizer_init = torch.optim.AdamW(self.network.parameters(), lr=self.lr_init, weight_decay=params.cfg.TRAIN.WEIGHT_DECAY)
        self.total_init_loss = torch.tensor(0., dtype=torch.float).cuda()
        self.search_area_factor = {'search': params.cfg.DATA.SEARCH.FACTOR}
        self.output_sz = {'search': params.cfg.DATA.SEARCH.SIZE}
        self.init_TTA_frames = 1                                                                
        self.center_jitter_factor = {'search': params.cfg.DATA.SEARCH.CENTER_JITTER}
        self.scale_jitter_factor = {'search': params.cfg.DATA.SEARCH.SCALE_JITTER}
        print(f'[TTT] test-time training initialized | update frames: {self.batch_size} | lr: {self.lr}, top_k_ratio: {self.top_k_ratio}, thres: {self.thres}, init_TTA_lr: {self.lr_init}, init_TTA_frames: {self.init_TTA_frames}')
        self.modality = 'rgbt'  # initial modality

    def initialize(self, image, info: dict):
        # self.network.train()
        # forward the template once
        z_patch_arr, resize_factor, z_amask_arr  = sample_target(image, info['init_bbox'], self.params.template_factor,
                                                    output_sz=self.params.template_size)
        self.z_patch_arr = z_patch_arr
        template = self.preprocessor.process(z_patch_arr)
        x_patch_arr, _, x_amask_arr  = sample_target(image, info['init_bbox'], self.params.search_factor,
                                                    output_sz=self.params.search_size)
        self.x_patch_arr = x_patch_arr
        search = self.preprocessor.process(x_patch_arr)
        with torch.no_grad():
            self.z_tensor = template
            self.x_init = search
        # ################################################# NOTE: test-time training on the initial frame
        total_data = []
        # transform_joint = tfm.Transform(tfm.RandomHorizontalFlip(probability=0.5))
        transform_joint = tfm.Transform(tfm.RandomHorizontalFlip(probability=0))
        transform_search = tfm.Transform(#tfm.ToTensorAndJitter(0.0),
                                        tfm.ToTensor(),
                                        tfm.RandomHorizontalFlip_Norm(probability=0),
                                        tfm.Normalize(mean=self.params.cfg.DATA.MEAN, std=self.params.cfg.DATA.STD))
        self.transform = {'search':  transform_search,
                    'joint': transform_joint}
        # print("image shape:", image.shape) # image shape: (576, 960, 6)
        # print("info['init_bbox']:", info['init_bbox']) # info['init_bbox']: [698.0, 377.0, 48.0, 87.0]
        while len(total_data) < self.init_TTA_frames:
            data={'search_images': None, 'search_anno': None}
            data['search_images'] = [image]
            data['search_anno'] = [torch.tensor(info['init_bbox']).float().cuda()]
            data['search_images'], data['search_anno'] = self.transform['joint'](
                image=data['search_images'], bbox=data['search_anno'], new_roll=True)
            # Add a uniform noise to the center pos. RGB and X modalities are aligned.
            # jittered_anno = [self._get_jittered_box(a, 'search') for a in data['search_anno']]
            jittered_anno = [a for a in data['search_anno']]
            # 2021.1.9 Check whether data is valid. Avoid too small bounding boxes stack (Ns, 4)
            w, h = torch.stack(jittered_anno, dim=0)[:, 2], torch.stack(jittered_anno, dim=0)[:, 3]
            crop_sz = torch.ceil(torch.sqrt(w * h) * self.search_area_factor['search'])
            if (crop_sz < 1).any():
                data['valid'] = False
                continue
            else:
                data['valid'] = True
                # print("Too small box is found. Replace it with new data.")
            # Crop image region centered at jittered_anno box
            # Here, we normalize anno to 0-1
            crops, boxes, _, _ = prutils.jittered_center_crop(data['search_images'], jittered_anno,
                                                            data['search_anno'], self.search_area_factor['search'],
                                                            self.output_sz['search'])
            # Apply transforms
            # data['search_images'], data['search_anno'] = self.transform['search'](image=crops, bbox=boxes, joint=False)
            data['search_images'], data['search_anno'] = self.transform['search'](image=crops, bbox=boxes, joint=False)
            # list([C,H,W]) -> (Ns,C,H,W)
            search_imgs = torch.stack(data['search_images'], dim=0)
            # -> (Ns,B=1,C,H,W)
            search_imgs = search_imgs.unsqueeze(1)
            data['search_images'] = search_imgs.to(self.z_tensor.device)
            search_img = data['search_images'][0].view(-1, *data['search_images'].shape[2:])  # (B,C,H,W)
            # forward
            with torch.enable_grad():
                out_dict = self.network.forward(template=self.z_tensor, search=search_img)

            # device 对齐
            device = out_dict['score_map'].device
            bbox = data['search_anno'][-1]
            if not isinstance(bbox, torch.Tensor):
                bbox = torch.tensor(bbox, dtype=torch.float32)
            bbox = bbox.float().to(device)
            if bbox.dim() == 1:
                bbox = bbox.unsqueeze(0)  # (1,4)

            gt_gaussian_maps = generate_heatmap([bbox], self.cfg.DATA.SEARCH.SIZE, self.cfg.MODEL.BACKBONE.STRIDE)
            gt_gaussian_maps = gt_gaussian_maps[-1].unsqueeze(1).float().to(device)  # (B,1,H,W)
            # 与真值监督
            scroe_loss = self.consistency_loss(out_dict['score_map'], gt_gaussian_maps)
            # 模态自监督
            init_location_loss_rgb = self.consistency_loss(out_dict['rgb']['score_map'], out_dict['score_map'].detach())
            init_location_loss_tir = self.consistency_loss(out_dict['tir']['score_map'], out_dict['score_map'].detach())
            self.total_init_loss = self.total_init_loss + scroe_loss + init_location_loss_rgb + init_location_loss_tir
            # print(f'[TTT] init frame {len(total_data)} | loss: {scroe_loss.item():.4f} | self loss rgb: {init_location_loss_rgb.item():.4f} | self loss tir: {init_location_loss_tir.item():.4f}')
            # if (len(total_data)+ 1) % (self.batch_size) == 0:
            if 1:
                self.optimizer_init.zero_grad()
                self.total_init_loss.backward()
                if self.cfg.TRAIN.GRAD_CLIP_NORM > 0:
                    torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.cfg.TRAIN.GRAD_CLIP_NORM)
                self.optimizer_init.step()
                # init
                self.total_init_loss = torch.tensor(0., dtype=torch.float).cuda()
            total_data.append(data)
        self.network.eval()
        self.box_mask_z = None
        # save states
        self.state = info['init_bbox']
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

        

        # 堆叠后取最小值（主熵越小越可信）
        spe_all = torch.stack([spe_rgbt, spe_rgb, spe_tir], dim=1)  # [B, 3]
        best_modality_idx = torch.argmin(spe_all, dim=1)  # [B]
        idx = best_modality_idx.item()

        if idx == 0:
            self.modality = 'rgbt'
            self.score = max_score
        elif idx == 1:
            self.modality = 'rgb'
            self.score = max_score_rgb
        else:
            self.modality = 'tir'
            self.score = max_score_tir



        self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)
        # print(f'Frame {self.frame_id} | IoU RGBT: {iou_rgbt.item():.4f} | IoU RGB: {iou_rgb.item():.4f} | IoU TIR: {iou_tir.item():.4f}')
        # exit()

            # self.modality = 2
        # print(f'Frame {self.frame_id} | Selected Modality: {self.modality}')
        if self.score >= self.thres:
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

        if self.frame_id % self.batch_size == 0 and self.total_loss > 0:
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


