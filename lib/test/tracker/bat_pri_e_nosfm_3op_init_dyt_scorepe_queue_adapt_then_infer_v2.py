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
    def __init__(self, params, update_frames=1, update_lr=4e-6, top_k_ratio=0.1, update_lr_init=4e-6, template_update_score_thr=0.65, template_update_interval=20, template_vis_dir=None):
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
        self.batch_size = max(1, int(update_frames))
        self.lr = update_lr
        self.lr_init = update_lr_init
        self.top_k_ratio = top_k_ratio
        self.template_update_score_thr = template_update_score_thr
        self.template_update_interval = max(1, int(template_update_interval))
        self.template_vis_dir = template_vis_dir

        # Score-Gated PE-Routed Template Queue Update
        # 1) RGBT max score gates whether the current RGBT box can be used for cropping.
        # 2) The minimum PE among RGBT/RGB/TIR only routes the candidate to RGB, TIR, or both queues.
        # 3) Every template_update_interval frames, each modality takes the latest candidate from its own queue.
        self.rgb_template_queue = []
        self.tir_template_queue = []
        self.template_vis_meta = {
            'rgb': {'first_saved': False, 'first_frame': None, 'last_frame': None, 'first_pe': None, 'last_pe': None, 'first_score': None, 'last_score': None, 'first_route': None, 'last_route': None, 'first_bbox': None, 'last_bbox': None},
            'tir': {'first_saved': False, 'first_frame': None, 'last_frame': None, 'first_pe': None, 'last_pe': None, 'first_score': None, 'last_score': None, 'first_route': None, 'last_route': None, 'first_bbox': None, 'last_bbox': None},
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
        print(f'[TTT] test-time training initialized | update frames: {self.batch_size} | lr: {self.lr}, top_k_ratio: {self.top_k_ratio}'
              f' | initial lr: {self.lr_init} | template score threshold: {self.template_update_score_thr}'
              f' | template update interval: {self.template_update_interval}')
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
        self.rgb_template_queue = []
        self.tir_template_queue = []
        
        if self.save_all_boxes:
            '''save all predicted boxes'''
            all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
            return {"all_boxes": all_boxes_save}

    def track(self, image, info: dict):
        """
        周期性 Adapt-Then-Infer：

        - 每个测试帧都执行第一次前向，计算 PE 教师和一致性损失，并立即 backward；
        - 梯度连续累积 self.batch_size（即 UPDATE_FRAMES）帧；
        - 当 frame_id % self.batch_size == 0 时执行 optimizer.step()；
        - 只有参数真正更新的命中帧，才对同一搜索区域执行第二次前向；
        - 命中帧输出更新后模型的第二次前向结果；
        - 非命中帧输出第一次前向结果；
        - 动态模板候选始终来自该帧最终正式输出。

        因此 UPDATE_FRAMES 可以为 1、2、3、7 等任意正整数。
        """
        self.network.eval()
        H, W, _ = image.shape
        self.frame_id += 1

        # 当前帧开始前的状态。第一次与可能发生的第二次前向必须共享同一搜索区域。
        previous_state = list(self.state)
        x_patch_arr, resize_factor, x_amask_arr = sample_target(
            image,
            previous_state,
            self.params.search_factor,
            output_sz=self.params.search_size
        )
        search = self.preprocessor.process(x_patch_arr)

        # ================================================================
        # Pass 1：每帧执行，用于生成 TTT 自监督损失
        # ================================================================
        with torch.enable_grad():
            adapt_out_dict = self.network.forward(
                template=self.z_tensor,
                search=search
            )

            # PE 只负责选择教师分支，不参与反向传播。
            with torch.no_grad():
                adapt_spe_rgbt = self.compute_principal_entropy(
                    adapt_out_dict['score_map']
                )
                adapt_spe_rgb = self.compute_principal_entropy(
                    adapt_out_dict['rgb']['score_map']
                )
                adapt_spe_tir = self.compute_principal_entropy(
                    adapt_out_dict['tir']['score_map']
                )
                adapt_spe_all = torch.stack(
                    [adapt_spe_rgbt, adapt_spe_rgb, adapt_spe_tir],
                    dim=1
                )
                adapt_idx = int(torch.argmin(adapt_spe_all, dim=1).item())
                adapt_modality = ('rgbt', 'rgb', 'tir')[adapt_idx]

            if adapt_modality == 'rgb':
                location_loss_rgbt = self.consistency_loss(
                    adapt_out_dict['score_map'],
                    adapt_out_dict['rgb']['score_map'].detach()
                )
                location_loss_tir = self.consistency_loss(
                    adapt_out_dict['tir']['score_map'],
                    adapt_out_dict['rgb']['score_map'].detach()
                )
                loss = location_loss_rgbt + location_loss_tir

            elif adapt_modality == 'tir':
                location_loss_rgb = self.consistency_loss(
                    adapt_out_dict['rgb']['score_map'],
                    adapt_out_dict['tir']['score_map'].detach()
                )
                location_loss_rgbt = self.consistency_loss(
                    adapt_out_dict['score_map'],
                    adapt_out_dict['tir']['score_map'].detach()
                )
                loss = location_loss_rgb + location_loss_rgbt

            else:  # adapt_modality == 'rgbt'
                location_loss_rgb = self.consistency_loss(
                    adapt_out_dict['rgb']['score_map'],
                    adapt_out_dict['score_map'].detach()
                )
                location_loss_tir = self.consistency_loss(
                    adapt_out_dict['tir']['score_map'],
                    adapt_out_dict['score_map'].detach()
                )
                loss = location_loss_rgb + location_loss_tir

            # 保持原代码逻辑：不除以 UPDATE_FRAMES，逐帧累积梯度。
            scaled_loss = loss
            scaled_loss.backward()

        adapt_loss_value = float(loss.detach().item())
        del loss, scaled_loss

        # ================================================================
        # 每 UPDATE_FRAMES 帧更新一次参数
        # ================================================================
        parameter_update_hit = (self.frame_id % self.batch_size == 0)

        if parameter_update_hit:
            if self.cfg.TRAIN.GRAD_CLIP_NORM > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.network.parameters(),
                    self.cfg.TRAIN.GRAD_CLIP_NORM
                )

            for branch in ('rgbt', 'rgb', 'tir'):
                self.optimizers[branch].step()

            # 当前 N 帧的梯度已经使用，清零后开始下一周期。
            for branch in ('rgbt', 'rgb', 'tir'):
                self.optimizers[branch].zero_grad(set_to_none=True)

        # ================================================================
        # Pass 2：仅在参数更新命中帧执行
        # ================================================================
        if parameter_update_hit:
            # 第一次前向属于更新前模型，不能作为命中帧的正式输出。
            del adapt_out_dict
            with torch.no_grad():
                final_out_dict = self.network.forward(
                    template=self.z_tensor,
                    search=search
                )
        else:
            # 参数没有变化，第一次前向就是该帧正式输出，无需重复计算。
            final_out_dict = adapt_out_dict

        # ================================================================
        # 解码该帧正式输出
        # ================================================================
        with torch.no_grad():
            # ---------------- RGBT ----------------
            pred_score_map = final_out_dict['score_map']
            response = self.output_window * pred_score_map
            pred_boxes, best_score = self.network.box_head.cal_bbox(
                response,
                final_out_dict['size_map'],
                final_out_dict['offset_map'],
                return_score=True
            )
            max_score = float(best_score[0][0].item())
            max_score_rgbt_template = float(response.max().item())

            # ---------------- RGB ----------------
            pred_score_map_rgb = final_out_dict['rgb']['score_map']
            response_rgb = self.output_window * pred_score_map_rgb
            pred_boxes_rgb, best_score_rgb = self.network.box_head.cal_bbox(
                response_rgb,
                final_out_dict['rgb']['size_map'],
                final_out_dict['rgb']['offset_map'],
                return_score=True
            )

            # ---------------- TIR ----------------
            pred_score_map_tir = final_out_dict['tir']['score_map']
            response_tir = self.output_window * pred_score_map_tir
            pred_boxes_tir, best_score_tir = self.network.box_head.cal_bbox(
                response_tir,
                final_out_dict['tir']['size_map'],
                final_out_dict['tir']['offset_map'],
                return_score=True
            )

            # 三个分支都必须基于 previous_state 映射，不能在中途改写 self.state。
            cx_prev = previous_state[0] + 0.5 * previous_state[2]
            cy_prev = previous_state[1] + 0.5 * previous_state[3]
            half_side = 0.5 * self.params.search_size / resize_factor

            def map_from_previous(pred_box_list):
                cx, cy, bw, bh = pred_box_list
                cx_real = cx + (cx_prev - half_side)
                cy_real = cy + (cy_prev - half_side)
                return [
                    cx_real - 0.5 * bw,
                    cy_real - 0.5 * bh,
                    bw,
                    bh
                ]

            pred_boxes = pred_boxes.view(-1, 4)
            pred_box = (
                pred_boxes.mean(dim=0)
                * self.params.search_size
                / resize_factor
            ).tolist()
            final_state_rgbt = clip_box(
                map_from_previous(pred_box), H, W, margin=10
            )

            pred_boxes_rgb = pred_boxes_rgb.view(-1, 4)
            pred_box_rgb = (
                pred_boxes_rgb.mean(dim=0)
                * self.params.search_size
                / resize_factor
            ).tolist()
            final_state_rgb = clip_box(
                map_from_previous(pred_box_rgb), H, W, margin=10
            )

            pred_boxes_tir = pred_boxes_tir.view(-1, 4)
            pred_box_tir = (
                pred_boxes_tir.mean(dim=0)
                * self.params.search_size
                / resize_factor
            ).tolist()
            final_state_tir = clip_box(
                map_from_previous(pred_box_tir), H, W, margin=10
            )

            # 最终模态标签和模板路由来自正式输出。
            final_spe_rgbt = self.compute_principal_entropy(pred_score_map)
            final_spe_rgb = self.compute_principal_entropy(pred_score_map_rgb)
            final_spe_tir = self.compute_principal_entropy(pred_score_map_tir)
            final_spe_all = torch.stack(
                [final_spe_rgbt, final_spe_rgb, final_spe_tir],
                dim=1
            )
            final_idx = int(torch.argmin(final_spe_all, dim=1).item())
            final_modality = ('rgbt', 'rgb', 'tir')[final_idx]

            final_spe_rgbt_value = float(final_spe_rgbt.item())
            final_spe_rgb_value = float(final_spe_rgb.item())
            final_spe_tir_value = float(final_spe_tir.item())

            # save_all_boxes 同样必须使用 previous_state 做坐标映射。
            all_boxes_save = None
            if self.save_all_boxes:
                pred_boxes_abs = (
                    pred_boxes
                    * self.params.search_size
                    / resize_factor
                )
                cx, cy, bw, bh = pred_boxes_abs.unbind(-1)
                cx_real = cx + (cx_prev - half_side)
                cy_real = cy + (cy_prev - half_side)
                all_boxes = torch.stack(
                    [
                        cx_real - 0.5 * bw,
                        cy_real - 0.5 * bh,
                        bw,
                        bh
                    ],
                    dim=-1
                )
                all_boxes_save = all_boxes.view(-1).tolist()

        # 所有坐标映射完成后，才写入当前帧状态。
        self.state_rgbt = final_state_rgbt
        self.state_rgb = final_state_rgb
        self.state_tir = final_state_tir
        self.state = list(final_state_rgbt)
        self.modality = final_modality

        # ================================================================
        # 动态模板候选只使用该帧正式输出
        # ================================================================
        rgbt_score_gate = (
            max_score_rgbt_template >= self.template_update_score_thr
        )

        self.enqueue_dynamic_template_candidate(
            image=image,
            score_gate=rgbt_score_gate,
            route=final_modality,
            spe_rgbt=final_spe_rgbt_value,
            spe_rgb=final_spe_rgb_value,
            spe_tir=final_spe_tir_value,
            max_score_rgbt=max_score_rgbt_template,
        )

        template_update_hit = (
            self.frame_id % self.template_update_interval == 0
        )
        if template_update_hit:
            self.update_dynamic_template_from_queues()

        if self.debug == 1:
            x1, y1, bw, bh = self.state
            image_bgr = cv2.cvtColor(
                image[:, :, :3], cv2.COLOR_RGB2BGR
            )
            cv2.rectangle(
                image_bgr,
                (int(x1), int(y1)),
                (int(x1 + bw), int(y1 + bh)),
                color=(0, 0, 255),
                thickness=2
            )
            cv2.putText(
                image_bgr,
                f'max_score:{max_score:.3f}',
                (40, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2
            )
            cv2.putText(
                image_bgr,
                f'adapt:{adapt_modality} final:{final_modality} '
                f'update:{int(parameter_update_hit)}',
                (40, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )
            cv2.imshow('debug_vis', image_bgr)
            cv2.waitKey(1)

        if self.save_all_boxes:
            result = {
                'target_bbox': self.state,
                'all_boxes': all_boxes_save,
                'best_score': max_score,
                'pred_argmax': final_modality,
                'adapt_argmax': adapt_modality,
                'adapt_loss': adapt_loss_value,
                'parameter_updated': parameter_update_hit,
            }
        else:
            result = {
                'target_bbox': self.state,
                'best_score': max_score,
                'pred_argmax': final_modality,
                'adapt_argmax': adapt_modality,
                'adapt_loss': adapt_loss_value,
                'parameter_updated': parameter_update_hit,
            }

        del final_out_dict
        return result

    def enqueue_dynamic_template_candidate(self, image, score_gate: bool, route: str,
                                           spe_rgbt=None, spe_rgb=None, spe_tir=None, max_score_rgbt=None):
        """
        Score-Gated PE-Routed Template Queue Update 的候选入队阶段。

        第一层：只有 RGBT max score 通过阈值时，才允许使用 RGBT 最终框裁剪候选模板。
        第二层：PE 不作为阈值，只根据 PE 最小分支路由候选：
            - route == 'rgb' : 只加入 RGB 队列；
            - route == 'tir' : 只加入 TIR 队列；
            - route == 'rgbt': 同时加入 RGB 和 TIR 队列。

        注意：无论送入哪个队列，裁剪框都使用 RGBT 最终输出 self.state_rgbt。
        这样可以保持动态模板裁剪位置与最终跟踪结果一致。
        """
        if not score_gate:
            return
        if not hasattr(self, 'z_dynamic_tensor'):
            return
        if route not in {'rgbt', 'rgb', 'tir'}:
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

        candidate = {
            'patch': z_patch,
            'frame_id': int(self.frame_id),
            'bbox': [float(x) for x in crop_box],
            'route': route,
            'spe_rgbt': None if spe_rgbt is None else float(spe_rgbt),
            'spe_rgb': None if spe_rgb is None else float(spe_rgb),
            'spe_tir': None if spe_tir is None else float(spe_tir),
            'max_score_rgbt': None if max_score_rgbt is None else float(max_score_rgbt),
        }

        if route == 'rgb':
            self.rgb_template_queue.append(candidate)
        elif route == 'tir':
            self.tir_template_queue.append(candidate)
        else:  # route == 'rgbt'
            self.rgb_template_queue.append(candidate.copy())
            self.tir_template_queue.append(candidate.copy())

    def update_dynamic_template_from_queues(self):
        """
        每隔 template_update_interval 帧执行一次：
            - RGB 动态模板从 RGB 队列取最新候选；
            - TIR 动态模板从 TIR 队列取最新候选；
            - 两个候选可以来自不同帧；
            - 取完后清空两个队列。
        """
        if not hasattr(self, 'z_dynamic_tensor'):
            self.rgb_template_queue = []
            self.tir_template_queue = []
            return

        with torch.no_grad():
            if len(self.rgb_template_queue) > 0:
                rgb_item = self.rgb_template_queue[-1]
                z_rgb_tensor = self.preprocessor.process(rgb_item['patch']).detach()
                self.z_dynamic_tensor[:, :3, :, :].copy_(z_rgb_tensor[:, :3, :, :])
                self._save_dynamic_template_crop(
                    rgb_item['patch'],
                    modality='rgb',
                    frame_id=rgb_item['frame_id'],
                    pe_value=rgb_item.get('spe_rgb'),
                    bbox=rgb_item.get('bbox'),
                    route=rgb_item.get('route'),
                    score_value=rgb_item.get('max_score_rgbt')
                )

            if len(self.tir_template_queue) > 0:
                tir_item = self.tir_template_queue[-1]
                z_tir_tensor = self.preprocessor.process(tir_item['patch']).detach()
                self.z_dynamic_tensor[:, 3:, :, :].copy_(z_tir_tensor[:, 3:, :, :])
                self._save_dynamic_template_crop(
                    tir_item['patch'],
                    modality='tir',
                    frame_id=tir_item['frame_id'],
                    pe_value=tir_item.get('spe_tir'),
                    bbox=tir_item.get('bbox'),
                    route=tir_item.get('route'),
                    score_value=tir_item.get('max_score_rgbt')
                )

            self.z_dynamic_tensor = self.z_dynamic_tensor.detach().clone()
            self.z_tensor = {
                'init_t': self.z_init_tensor,
                'dy_t': self.z_dynamic_tensor
            }

        self.rgb_template_queue = []
        self.tir_template_queue = []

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

    def _save_dynamic_template_crop(self, patch, modality: str, frame_id: int, pe_value=None, bbox=None, route=None, score_value=None):
        """
        只保存第一次动态模板裁剪和最后一次动态模板裁剪。
        last 文件每次同模态模板更新时覆盖，因此序列结束后只保留最终一次裁剪。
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
        pe_float = None if pe_value is None else float(pe_value)
        score_float = None if score_value is None else float(score_value)
        route_str = None if route is None else str(route)

        if not meta['first_saved']:
            first_path = os.path.join(self.template_vis_dir, f'first_{modality}_template.jpg')
            cv2.imwrite(first_path, vis)
            meta['first_saved'] = True
            meta['first_frame'] = int(frame_id)
            meta['first_pe'] = pe_float
            meta['first_score'] = score_float
            meta['first_route'] = route_str
            meta['first_bbox'] = bbox_list

        meta['last_frame'] = int(frame_id)
        meta['last_pe'] = pe_float
        meta['last_score'] = score_float
        meta['last_route'] = route_str
        meta['last_bbox'] = bbox_list
        self._write_template_vis_meta()

    def _write_template_vis_meta(self):
        if self.template_vis_dir is None:
            return
        meta_path = os.path.join(self.template_vis_dir, 'first_last_template_info.json')
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(self.template_vis_meta, f, indent=2, ensure_ascii=False)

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

