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
    def __init__(self, params, update_frames=1, update_lr=4e-6, top_k_ratio=0.1, update_lr_init=4e-6,
                 template_update_score_thr=0.65, template_update_interval=20, template_vis_dir=None,
                 template_mode='pred_dynamic', use_ttt=True, use_init_warmup=True,
                 save_motivation_assets=False):
        super(BATTrack, self).__init__(params)
        # network = build_batrack(params.cfg, training=False)
        network = build_batrack_two_b(params.cfg, training=False)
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
        self.lr_init = update_lr_init
        self.top_k_ratio = top_k_ratio
        self.template_update_score_thr = template_update_score_thr
        self.template_update_interval = max(1, int(template_update_interval))
        self.template_vis_dir = template_vis_dir
        self.template_mode = str(template_mode)
        if self.template_mode not in {'init_only', 'pred_dynamic'}:
            raise ValueError(f'Unsupported template_mode: {self.template_mode}')
        self.use_ttt = bool(use_ttt)
        self.use_init_warmup = bool(use_init_warmup)
        self.save_motivation_assets = bool(save_motivation_assets)

        # Score-gated RGBT-prediction dynamic template update, with NO template-update routing.
        # 1) RGBT max score gates whether the current final RGBT prediction can be used for cropping.
        # 2) The accepted candidate is stored in a single queue.
        # 3) Every template_update_interval frames, the latest accepted candidate replaces the whole dy_t.
        #    No PE-based RGB/TIR/RGBT route is used for dynamic template update.
        self.dynamic_template_queue = []
        self.template_vis_meta = {
            'rgbt': {'first_saved': False, 'first_frame': None, 'last_frame': None,
                     'first_score': None, 'last_score': None,
                     'first_bbox': None, 'last_bbox': None,
                     'template_update_policy': 'rgbt_prediction_all_channels'},
        }
        if self.template_vis_dir is not None:
            os.makedirs(self.template_vis_dir, exist_ok=True)
        self.total_loss = torch.tensor(0., dtype=torch.float).cuda()
        # optimizer
        # ======== 修改点 1：参数分组与多优化器 ========
        self.branch_params = {'rgbt': [], 'rgb': [], 'tir': []}
        
        for name, param in self.network.named_parameters():
            if 'backbone_rgb' in name or 'box_head_rgb' in name:
                self.branch_params['rgb'].append(param)
            elif 'backbone_tir' in name or 'box_head_tir' in name:
                self.branch_params['tir'].append(param)
            else:
                # 剩下的如 tbsi_fuse_search, box_head 归为 rgbt 融合分支
                self.branch_params['rgbt'].append(param)

        self.optimizers = {
            'rgbt': torch.optim.AdamW(self.branch_params['rgbt'], lr=self.lr, weight_decay=params.cfg.TRAIN.WEIGHT_DECAY),
            'rgb':  torch.optim.AdamW(self.branch_params['rgb'], lr=self.lr, weight_decay=params.cfg.TRAIN.WEIGHT_DECAY),
            'tir':  torch.optim.AdamW(self.branch_params['tir'], lr=self.lr, weight_decay=params.cfg.TRAIN.WEIGHT_DECAY),
        }
        self.optimizer_init = torch.optim.AdamW(self.network.parameters(), lr=self.lr_init, weight_decay=params.cfg.TRAIN.WEIGHT_DECAY)
        self.consistency_loss = nn.MSELoss()
        print(f'[Motivation/TTT] use_ttt={self.use_ttt} | use_init_warmup={self.use_init_warmup} '
              f'| template_mode={self.template_mode} | update frames: {self.batch_size} '
              f'| lr: {self.lr}, top_k_ratio: {self.top_k_ratio} | initial lr: {self.lr_init} '
              f'| template score threshold: {self.template_update_score_thr} '
              f'| template update interval: {self.template_update_interval}')
        self.modality = 'rgbt'  # initial modality

    def initialize(self, image, info: dict):
        # forward the template once
        z_patch_arr, resize_factor, z_amask_arr = sample_target(
            image, info['init_bbox'], self.params.template_factor, output_sz=self.params.template_size)
        self.z_patch_arr = z_patch_arr
        template = self.preprocessor.process(z_patch_arr)

        x_patch_arr, resize_factor, x_amask_arr = sample_target(image, info['init_bbox'], self.params.search_factor,
                                                                output_sz=self.params.search_size)  # (x1, y1, w, h)
        search = self.preprocessor.process(x_patch_arr)
        self.state = info['init_bbox']
        H, W, _ = image.shape

        # Motivation experiment: disable first-frame supervised warm-up.
        # Keep only the initial template. The model parameters are untouched.
        if not self.use_init_warmup:
            with torch.no_grad():
                self.z_init_tensor = template.detach().clone()
                self.z_dynamic_tensor = template.detach().clone()
                self.z_tensor = {
                    'init_t': self.z_init_tensor,
                    'dy_t': self.z_dynamic_tensor
                }
            self.state_rgbt = list(self.state)
            self.state_rgb = list(self.state)
            self.state_tir = list(self.state)
            self.total_loss = torch.tensor(0., dtype=torch.float).cuda()
            self.box_mask_z = None
            self.frame_id = 0
            self.dynamic_template_queue = []
            if self.save_all_boxes:
                all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
                return {"all_boxes": all_boxes_save}
            return

        with torch.no_grad():
            self.z_tensor = template
        with torch.enable_grad():
            out_dict = self.network.forward(template=self.z_tensor, search=search)

        # ------------------- RGBT -------------------
        pred_score_map = out_dict['score_map']
        response = self.output_window * pred_score_map
        # pred_boxes 带有梯度信息 (Batch, 4) 归一化坐标(cx,cy,w,h)
        pred_boxes, best_score = self.network.box_head.cal_bbox(response, out_dict['size_map'], out_dict['offset_map'], return_score=True)

        # ------------------- RGB -------------------
        pred_score_map_rgb = out_dict['rgb']['score_map']
        response_rgb = self.output_window * pred_score_map_rgb
        pred_boxes_rgb, best_score_rgb = self.network.box_head.cal_bbox(response_rgb, out_dict['rgb']['size_map'], out_dict['rgb']['offset_map'], return_score=True)
        
        # ------------------- TIR -------------------
        pred_score_map_tir = out_dict['tir']['score_map']
        response_tir = self.output_window * pred_score_map_tir
        pred_boxes_tir, best_score_tir = self.network.box_head.cal_bbox(response_tir, out_dict['tir']['size_map'], out_dict['tir']['offset_map'], return_score=True)
        
        # =========================================================================
        # [CRITICAL FIX]: 计算 Loss 时保持梯度链
        # 初始化时，Crop 是以 Target 为中心的。
        # 因此，GT 在 Crop 坐标系下的中心是 (0.5, 0.5)。
        # 宽度和高度需要根据 resize_factor 归一化到 [0, 1]。
        # =========================================================================
        
        # 1. 构造归一化的 GT Tensor (cx, cy, w, h)
        gt_w = info['init_bbox'][2] * resize_factor / self.params.search_size
        gt_h = info['init_bbox'][3] * resize_factor / self.params.search_size
        gt_cx = 0.5
        gt_cy = 0.5
        
        # GT Box tensor: [0.5, 0.5, w, h] -> 转为 xyxy 用于 giou_loss
        gt_box_cxcywh = torch.tensor([gt_cx, gt_cy, gt_w, gt_h], dtype=torch.float32).cuda().view(1, 4)
        gt_box_xyxy = box_cxcywh_to_xyxy(gt_box_cxcywh) # (1, 4)

        # 2. 获取网络预测的 Tensor (保持梯度)
        # pred_boxes 已经是 normalized (cx, cy, w, h)，这里取平均（如果有多个queries）或直接view
        pred_boxes_vec = pred_boxes.view(-1, 4).mean(0, keepdim=True)
        pred_boxes_rgb_vec = pred_boxes_rgb.view(-1, 4).mean(0, keepdim=True)
        pred_boxes_tir_vec = pred_boxes_tir.view(-1, 4).mean(0, keepdim=True)

        # 3. 计算 Loss (使用 Tensor 计算，而不是 list)
        giou_rgbt, iou_rgbt = giou_loss(box_cxcywh_to_xyxy(pred_boxes_vec), gt_box_xyxy)
        giou_rgb, iou_rgb = giou_loss(box_cxcywh_to_xyxy(pred_boxes_rgb_vec), gt_box_xyxy)
        giou_tir, iou_tir = giou_loss(box_cxcywh_to_xyxy(pred_boxes_tir_vec), gt_box_xyxy)

        # 映射回原图坐标系用于保存状态 (这些操作不需要梯度)
        with torch.no_grad():
            # RGBT
            pred_box = (pred_boxes_vec.squeeze(0) * self.params.search_size / resize_factor).tolist()
            self.state_rgbt = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)
            
            # RGB
            pred_box_rgb = (pred_boxes_rgb_vec.squeeze(0) * self.params.search_size / resize_factor).tolist()
            self.state_rgb = clip_box(self.map_box_back(pred_box_rgb, resize_factor), H, W, margin=10)

            # TIR
            pred_box_tir = (pred_boxes_tir_vec.squeeze(0) * self.params.search_size / resize_factor).tolist()
            self.state_tir = clip_box(self.map_box_back(pred_box_tir, resize_factor), H, W, margin=10)
            
        print(f'Frame {self.frame_id} \
         IoU RGBT: {iou_rgbt.item():.4f} \
         IoU RGB: {iou_rgb.item():.4f} \
         IoU TIR: {iou_tir.item():.4f}')

        # 这里的 giou_* 变量现在带有 grad_fn，可以反向传播
        self.total_loss = giou_rgbt + giou_rgb + giou_tir

        self.optimizer_init.zero_grad()
        self.total_loss.backward()
        if self.cfg.TRAIN.GRAD_CLIP_NORM > 0:
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.cfg.TRAIN.GRAD_CLIP_NORM)
        self.optimizer_init.step()
        # ---------- 清理显存 ----------
        # 1. 删除局部张量
        del out_dict, pred_boxes, pred_boxes_rgb, pred_boxes_tir
        del pred_boxes_vec, pred_boxes_rgb_vec, pred_boxes_tir_vec
        del gt_box_cxcywh, gt_box_xyxy
        del giou_rgbt, giou_rgb, giou_tir

        # 2. 清空第一个优化器的梯度并删除
        self.optimizer_init.zero_grad(set_to_none=True)
        del self.optimizer_init
        self.optimizer_init = None

        # 3. 初始化静态模板与动态模板。初始化阶段先使用单模板完成一次有监督微调，
        #    后续 track 阶段使用 {'init_t', 'dy_t'} 双模板前向。
        with torch.no_grad():
            self.z_init_tensor = template.detach().clone()
            self.z_dynamic_tensor = template.detach().clone()
            self.z_tensor = {
                'init_t': self.z_init_tensor,
                'dy_t': self.z_dynamic_tensor
            }

        # 4. 重置损失
        self.total_loss = torch.tensor(0., dtype=torch.float).cuda()

        # 5. 清理 CUDA 缓存
        torch.cuda.empty_cache()
        # init
        self.total_loss = torch.tensor(0., dtype=torch.float).cuda()
        self.box_mask_z = None
        self.frame_id = 0
        self.dynamic_template_queue = []
        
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

        x_tensor = search
        # Motivation experiment: no TTT means no gradient-enabled forward.
        # This isolates template update from parameter update.
        if self.use_ttt:
            with torch.enable_grad():
                out_dict = self.network.forward(template=self.z_tensor, search=x_tensor)
        else:
            with torch.no_grad():
                out_dict = self.network.forward(template=self.z_tensor, search=x_tensor)
        # add hann windows
        pred_score_map = out_dict['score_map']
        response = self.output_window * pred_score_map
        pred_boxes, best_score = self.network.box_head.cal_bbox(response, out_dict['size_map'], out_dict['offset_map'], return_score=True)
        max_score = best_score[0][0].item()
        max_score_rgbt_template = float(response.detach().max().item())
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

        # Final tracking output is always the fused RGBT prediction.
        self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)

        # ========== TTT anchor selection only ==========
        # PE is kept only for optional TTT anchor selection when use_ttt=True.
        # It is NOT used to route dynamic template updates.
        if self.use_ttt:
            spe_rgbt = self.compute_principal_entropy(pred_score_map)
            spe_rgb = self.compute_principal_entropy(pred_score_map_rgb)
            spe_tir = self.compute_principal_entropy(pred_score_map_tir)
            spe_all = torch.stack([spe_rgbt, spe_rgb, spe_tir], dim=1)  # [B, 3]
            best_modality_idx = torch.argmin(spe_all, dim=1)  # [B]
            idx = best_modality_idx.item()
            if idx == 0:
                self.modality = 'rgbt'
            elif idx == 1:
                self.modality = 'rgb'
            else:
                self.modality = 'tir'
        else:
            self.modality = 'rgbt'

        # ========== 动态模板候选判别信息 ==========
        # Only RGBT max score gates whether the final RGBT prediction is accepted for cropping.
        # There is no template-update route. Accepted candidates update the whole dy_t.
        rgbt_score_gate = max_score_rgbt_template >= self.template_update_score_thr
        # ========== TTT Loss 计算与周期性参数更新 ==========
        # For the motivation figure, set use_ttt=False. Then no backward/step is executed.
        if self.use_ttt:
            if self.modality == 'rgb':
                location_loss_rgbt = self.consistency_loss(out_dict['score_map'], out_dict['rgb']['score_map'].detach())
                location_loss_tir = self.consistency_loss(out_dict['tir']['score_map'], out_dict['rgb']['score_map'].detach())
                loss = location_loss_rgbt + location_loss_tir
            elif self.modality == 'tir':
                location_loss_rgb = self.consistency_loss(out_dict['rgb']['score_map'], out_dict['tir']['score_map'].detach())
                location_loss_rgbt = self.consistency_loss(out_dict['score_map'], out_dict['tir']['score_map'].detach())
                loss = location_loss_rgbt + location_loss_rgb
            else:  # self.modality == 'rgbt'
                location_loss_rgb = self.consistency_loss(out_dict['rgb']['score_map'], out_dict['score_map'].detach())
                location_loss_tir = self.consistency_loss(out_dict['tir']['score_map'], out_dict['score_map'].detach())
                loss = location_loss_rgb + location_loss_tir

            loss.backward()

            if self.frame_id % self.batch_size == 0:
                if self.cfg.TRAIN.GRAD_CLIP_NORM > 0:
                    torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.cfg.TRAIN.GRAD_CLIP_NORM)
                for branch in ['rgbt', 'rgb', 'tir']:
                    self.optimizers[branch].step()
                for branch in ['rgbt', 'rgb', 'tir']:
                    self.optimizers[branch].zero_grad()

        # ========== 动态模板候选入队与周期更新 ==========
        # 必须放在 backward 之后，避免在当前计算图反传前原地改写模板张量。
        # 当前帧若通过门控，先入队；如果正好命中更新间隔，则本帧候选也可被选为最新模板。
        self.enqueue_dynamic_template_candidate(
            image=image,
            score_gate=rgbt_score_gate,
            max_score_rgbt=max_score_rgbt_template,
            info=info,
        )

        template_update_hit = (self.frame_id % self.template_update_interval == 0)
        if template_update_hit:
            self.update_dynamic_template_from_queue()


        # # NOTE: 靠近RGB/TIR/RGBT版本
        # if self.modality == 'rgb':
        #     location_loss_rgbt = self.consistency_loss(out_dict['score_map'], out_dict['rgb']['score_map'].detach())
        #     location_loss_tir = self.consistency_loss(out_dict['tir']['score_map'], out_dict['rgb']['score_map'].detach())
        #     loss = (location_loss_rgbt + location_loss_tir)
                    
        #     self.total_loss = self.total_loss + loss
        #     # print(f'[TTT] frame {self.frame_id} | loss: {loss.item():.4f}')
        # elif self.modality == 'tir':
        #     location_loss_rgb = self.consistency_loss(out_dict['rgb']['score_map'], out_dict['tir']['score_map'].detach())
        #     location_loss_rgbt = self.consistency_loss(out_dict['score_map'], out_dict['tir']['score_map'].detach())
        #     loss = (location_loss_rgbt + location_loss_rgb)
                    
        #     self.total_loss = self.total_loss + loss
        #     # print(f'[TTT] frame {self.frame_id} | loss: {loss.item():.4f}')
        # elif self.modality == 'rgbt':
        #     location_loss_rgb = self.consistency_loss(out_dict['rgb']['score_map'], out_dict['score_map'].detach())
        #     location_loss_tir = self.consistency_loss(out_dict['tir']['score_map'], out_dict['score_map'].detach())
        #     loss = (location_loss_rgb + location_loss_tir)
                    
        #     self.total_loss = self.total_loss + loss
        # # if self.frame_id % self.batch_size == 0:
        # #     # print(f'[TTT] frame {self.frame_id} | total_loss: {self.total_loss.item():.4f}')
        # #     # update network
        # #     self.optimizer.zero_grad()
        # #     self.total_loss.backward()
        # #     if self.cfg.TRAIN.GRAD_CLIP_NORM > 0:
        # #         torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.cfg.TRAIN.GRAD_CLIP_NORM)
        # #     self.optimizer.step()

        # #     # # ---------- 新增：参数更新检验 ----------
        # #     # print(f"[TTT Check] Frame {self.frame_id} parameter update summary:")
        # #     # for name, param in self.network.named_parameters():
        # #     #     if 'conv4_size' in name:
        # #     #         delta_norm = (param.detach() - self.init_param_snapshot[name]).norm().item()
        # #     #         print(f"  {name}: Δ = {delta_norm:.6f}")
        # #     # # -------------------------------------

        # #     # init
        # #     self.total_loss = torch.tensor(0., dtype=torch.float).cuda()
        # # # for debug
        # # 前面的 track 逻辑和 Loss 计算保持不变...
        
        # if self.frame_id % self.batch_size == 0:
        #     # ======== 修改点 2：动态选择非锚点分支进行更新 ========
            
        #     # 1. 所有的优化器清空梯度
        #     for opt in self.optimizers.values():
        #         opt.zero_grad()
                
        #     # 2. 反向传播
        #     self.total_loss.backward()
            
        #     # 3. 梯度裁剪
        #     if self.cfg.TRAIN.GRAD_CLIP_NORM > 0:
        #         torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.cfg.TRAIN.GRAD_CLIP_NORM)
                
        #     # 4. 只对非锚点分支执行参数更新
        #     all_branches = {'rgbt', 'rgb', 'tir'}
        #     update_branches = all_branches - {self.modality}  # 剔除当前的锚点
            
        #     for branch in update_branches:
        #         self.optimizers[branch].step()
                
        #     # (由于锚点的优化器没有调用 step，其参数被完美固定)
        #     # ====================================================

        #     # init
        #     self.total_loss = torch.tensor(0., dtype=torch.float).cuda()
            
        # 后面可视化的代码保持不变...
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

    def enqueue_dynamic_template_candidate(self, image, score_gate: bool,
                                           max_score_rgbt=None, info=None):
        """
        Score-gated RGBT-prediction dynamic-template candidate collection.

        This function deliberately removes template-update routing:
            - no PE-based RGB/TIR/RGBT route;
            - no modality-specific template queue;
            - no separate RGB/TIR template source.

        If the RGBT score gate is passed, the current final RGBT prediction
        self.state_rgbt is used to crop one RGBT candidate patch. The accepted
        candidate is appended to a single queue. At the update interval, the
        latest candidate replaces the entire dynamic template dy_t.
        """
        if getattr(self, 'template_mode', 'pred_dynamic') == 'init_only':
            return
        if not score_gate:
            return
        if not hasattr(self, 'z_dynamic_tensor'):
            return

        crop_box = self.state_rgbt if self.state_rgbt is not None else self.state
        if crop_box is None:
            return

        with torch.no_grad():
            z_patch, _, _ = sample_target(
                image,
                crop_box,
                self.params.template_factor,
                output_sz=self.params.template_size
            )

        info = {} if info is None else info
        candidate = {
            'patch': z_patch,
            'frame_id': int(info.get('frame_id', self.frame_id)),
            'tracker_frame_id': int(self.frame_id),
            'bbox': [float(x) for x in crop_box],
            'gt_bbox': None if info.get('gt_bbox', None) is None else [float(x) for x in info.get('gt_bbox')],
            'rgb_path': info.get('rgb_path', None),
            'tir_path': info.get('tir_path', None),
            'seq_name': info.get('seq_name', None),
            'template_update_policy': 'rgbt_prediction_all_channels',
            'max_score_rgbt': None if max_score_rgbt is None else float(max_score_rgbt),
        }
        self.dynamic_template_queue.append(candidate)

    def update_dynamic_template_from_queue(self):
        """
        Every template_update_interval frames:
            - take the latest accepted candidate from the single queue;
            - convert it to an RGBT template tensor;
            - replace the entire dy_t with this tensor.

        This is the clean Pred-Dynamic setting:
            dy_t = prediction-cropped RGBT dynamic template.
        No template-update route is involved.
        """
        if getattr(self, 'template_mode', 'pred_dynamic') == 'init_only':
            self.dynamic_template_queue = []
            if hasattr(self, 'z_init_tensor'):
                with torch.no_grad():
                    self.z_dynamic_tensor = self.z_init_tensor.detach().clone()
                    self.z_tensor = {'init_t': self.z_init_tensor, 'dy_t': self.z_dynamic_tensor}
            return
        if not hasattr(self, 'z_dynamic_tensor'):
            self.dynamic_template_queue = []
            return
        if len(self.dynamic_template_queue) == 0:
            return

        with torch.no_grad():
            item = self.dynamic_template_queue[-1]
            z_dynamic_tensor = self.preprocessor.process(item['patch']).detach()
            self.z_dynamic_tensor = z_dynamic_tensor.detach().clone()
            self.z_tensor = {
                'init_t': self.z_init_tensor,
                'dy_t': self.z_dynamic_tensor
            }
            self._save_dynamic_template_crop(
                item['patch'],
                modality='rgbt',
                frame_id=item['frame_id'],
                bbox=item.get('bbox'),
                score_value=item.get('max_score_rgbt'),
                source_info=item
            )

        self.dynamic_template_queue = []

    def _template_patch_to_uint8(self, patch, modality: str):
        """将 sample_target 得到的 RGBT patch 转成可保存图像。"""
        if patch is None:
            return None
        arr = patch
        if torch.is_tensor(arr):
            arr = arr.detach().cpu().numpy()
        arr = np.asarray(arr)

        if arr.ndim == 2:
            vis = arr
        elif arr.ndim == 3:
            if modality == 'rgb':
                vis = arr[:, :, :3]
            elif modality == 'tir':
                if arr.shape[2] >= 6:
                    vis = arr[:, :, 3:6]
                elif arr.shape[2] >= 3:
                    vis = arr[:, :, :3]
                else:
                    vis = arr[:, :, 0]
            else:
                vis = arr[:, :, :3]
        else:
            return None

        vis = np.asarray(vis)
        if vis.dtype != np.uint8:
            vmin, vmax = float(np.nanmin(vis)), float(np.nanmax(vis))
            if vmax <= 1.0 and vmin >= 0.0:
                vis = vis * 255.0
            vis = np.clip(vis, 0, 255).astype(np.uint8)

        if vis.ndim == 3 and vis.shape[2] == 3:
            vis = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
        return vis

    def _save_dynamic_template_crop(self, patch, modality: str, frame_id: int, bbox=None, score_value=None, source_info=None):
        """
        保存第一次和最后一次实际用于 dy_t 的 prediction-cropped RGBT 动态模板。
        last 文件每次动态模板更新时覆盖，因此序列结束后只保留最终一次裁剪。
        """
        if self.template_vis_dir is None:
            return
        os.makedirs(self.template_vis_dir, exist_ok=True)

        vis = self._template_patch_to_uint8(patch, modality)
        if vis is None:
            return

        meta = self.template_vis_meta[modality]
        last_path = os.path.join(self.template_vis_dir, f'last_{modality}_template.jpg')
        cv2.imwrite(last_path, vis)

        bbox_list = None
        if bbox is not None:
            bbox_list = [float(x) for x in bbox]
        score_float = None if score_value is None else float(score_value)

        if not meta['first_saved']:
            first_path = os.path.join(self.template_vis_dir, f'first_{modality}_template.jpg')
            cv2.imwrite(first_path, vis)
            meta['first_saved'] = True
            meta['first_frame'] = int(frame_id)
            meta['first_score'] = score_float
            meta['first_bbox'] = bbox_list

        meta['last_frame'] = int(frame_id)
        meta['last_score'] = score_float
        meta['last_bbox'] = bbox_list
        self._write_template_vis_meta()
        self._append_template_event(
            modality=modality,
            frame_id=frame_id,
            patch_path=last_path,
            bbox=bbox_list,
            gt_bbox=None if source_info is None else source_info.get('gt_bbox'),
            score_value=score_float,
            source_info=source_info,
        )

    def _write_template_vis_meta(self):
        if self.template_vis_dir is None:
            return
        meta_path = os.path.join(self.template_vis_dir, 'first_last_template_info.json')
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(self.template_vis_meta, f, indent=2, ensure_ascii=False)


    @staticmethod
    def _iou_xywh(box_a, box_b, eps=1e-6):
        if box_a is None or box_b is None:
            return None
        ax, ay, aw, ah = [float(x) for x in box_a]
        bx, by, bw, bh = [float(x) for x in box_b]
        ax2, ay2 = ax + aw, ay + ah
        bx2, by2 = bx + bw, by + bh
        ix1, iy1 = max(ax, bx), max(ay, by)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = max(0.0, aw) * max(0.0, ah) + max(0.0, bw) * max(0.0, bh) - inter
        return float(inter / (union + eps))

    @staticmethod
    def _draw_xywh(img, box, color, label=None, thickness=2):
        if img is None or box is None:
            return img
        x, y, w, h = [int(round(float(v))) for v in box]
        cv2.rectangle(img, (x, y), (x + w, y + h), color, thickness)
        if label is not None:
            cv2.putText(img, label, (x, max(15, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        return img

    def _append_template_event(self, modality, frame_id, patch_path, bbox=None, gt_bbox=None,
                               score_value=None, source_info=None):
        if self.template_vis_dir is None:
            return
        source_info = {} if source_info is None else source_info
        event_dir = os.path.join(self.template_vis_dir, 'events')
        os.makedirs(event_dir, exist_ok=True)

        # Save a numbered copy of the actual dynamic template crop used at update time.
        event_id = f'f{int(frame_id):06d}_{modality}'
        event_patch_path = os.path.join(event_dir, f'{event_id}_template.jpg')
        if patch_path is not None and os.path.exists(patch_path):
            img_patch = cv2.imread(patch_path)
            if img_patch is not None:
                cv2.imwrite(event_patch_path, img_patch)
        else:
            event_patch_path = patch_path

        update_overlay_path = None
        if self.save_motivation_assets:
            rgb_path = source_info.get('rgb_path')
            if rgb_path is not None and os.path.exists(rgb_path):
                img = cv2.imread(rgb_path)
                if img is not None:
                    self._draw_xywh(img, gt_bbox, (0, 255, 0), 'GT')
                    self._draw_xywh(img, bbox, (0, 0, 255), 'Pred crop')
                    iou_text = self._iou_xywh(bbox, gt_bbox)
                    if iou_text is not None:
                        cv2.putText(img, f'IoU={iou_text:.3f}', (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                    update_overlay_path = os.path.join(event_dir, f'{event_id}_update_frame.jpg')
                    cv2.imwrite(update_overlay_path, img)

        event = {
            'event': 'actual_dynamic_template_update',
            'modality': modality,
            'frame_id': int(frame_id),
            'tracker_frame_id': source_info.get('tracker_frame_id'),
            'seq_name': source_info.get('seq_name'),
            'template_update_policy': source_info.get('template_update_policy', 'rgbt_prediction_all_channels'),
            'bbox': bbox,
            'gt_bbox': gt_bbox,
            'iou_crop_gt': self._iou_xywh(bbox, gt_bbox),
            'max_score_rgbt': score_value,
            'rgb_path': source_info.get('rgb_path'),
            'tir_path': source_info.get('tir_path'),
            'template_path': event_patch_path,
            'update_overlay_path': update_overlay_path,
        }
        jsonl_path = os.path.join(self.template_vis_dir, 'template_events.jsonl')
        with open(jsonl_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(event, ensure_ascii=False) + '\n')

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
                   假设输入已经是 Sigmoid 后的值 (0~1)
        """
        B = score_map.shape[0]
        flat_map = score_map.view(B, -1)        # [B, N]
        
        # -------------------------------------------------------------------------
        # [修正 1]: 删除 F.softmax
        # 因为输入已经是 Sigmoid 值，直接将其作为概率强度
        # -------------------------------------------------------------------------
        # probs = F.softmax(flat_map, dim=-1)  <-- 删除这行
        
        # 直接使用 flat_map 作为概率基础
        probs = flat_map 

        N = probs.shape[-1]
        K = max(1, int(N * self.top_k_ratio))

        # [修正 2]: 直接在 Sigmoid map 上取 Top-K
        top_probs, _ = torch.topk(probs, K, dim=-1)            # [B, K]
        
        # [修正 3]: 局部归一化 (L1 Norm)
        # 将选出的 Top-K 值的和变为 1，构成一个合法的离散概率分布
        top_probs = top_probs / (top_probs.sum(dim=-1, keepdim=True) + eps)

        # 计算熵
        entropy = -(top_probs * torch.log(top_probs + eps)).sum(dim=-1)  # [B]
        
        return entropy
    
def get_tracker_class():
    return BATTrack

