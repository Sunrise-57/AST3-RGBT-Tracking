# import copy
# import math
# from lib.models.bat import build_batrack, build_batrack_two_b
# from lib.test.tracker.basetracker import BaseTracker
# import torch
# from lib.test.tracker.vis_utils import gen_visualization
# from lib.test.utils.hann import hann2d
# from lib.train.data.processing_utils import sample_target, transform_image_to_crop, jittered_center_crop
# import cv2
# import os
# import json
# from lib.test.tracker.data_utils import PreprocessorMM
# from lib.utils.box_ops import clip_box
# from lib.utils.ce_utils import generate_mask_cond
# from lib.utils.box_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy
# import torch.nn as nn
# import numpy as np
# import torch.nn.functional as F
# from lib.utils.heapmap_utils import generate_heatmap
# import lib.train.data.processing_utils as prutils
# import cv2 as cv
# import torchvision.utils as vutils
# import lib.train.data.transforms as tfm
# from torchvision.ops import generalized_box_iou
# from lib.utils.box_ops import giou_loss


# class BATTrack(BaseTracker):
#     def __init__(self, params, update_frames=1, update_lr=4e-6, top_k_ratio=0.1, vis_save_dir='./paper_visualizations'):
#         super(BATTrack, self).__init__(params)
#         network = build_batrack_two_b(params.cfg, training=False)
#         misskey, unexpectkey = network.load_state_dict(torch.load(self.params.checkpoint, map_location='cpu')['net'], strict=False)
#         print("miss",misskey)
#         print("unexpect",unexpectkey)
       
#         self.cfg = params.cfg
#         self.network = network.cuda()
#         self.network.eval()
#         self.preprocessor = PreprocessorMM()
#         self.state = None
#         self.state_rgbt = None
#         self.state_rgb = None
#         self.state_tir = None

#         self.feat_sz = self.cfg.TEST.SEARCH_SIZE // self.cfg.MODEL.BACKBONE.STRIDE
#         self.output_window = hann2d(torch.tensor([self.feat_sz, self.feat_sz]).long(), centered=True).cuda()

#         if getattr(params, 'debug', None) is None:
#             setattr(params, 'debug', 0)
#         self.debug = params.debug
#         self.frame_id = 0
#         self.save_all_boxes = params.save_all_boxes
        
#         self.batch_size = update_frames
#         self.lr = update_lr
#         self.top_k_ratio = top_k_ratio
#         self.total_loss = torch.tensor(0., dtype=torch.float).cuda()
#         # optimizer
#         # ======== 修改点 1：参数分组与多优化器 ========
#         self.branch_params = {'rgbt': [], 'rgb': [], 'tir': []}
        
#         for name, param in self.network.named_parameters():
#             if 'backbone_rgb' in name or 'box_head_rgb' in name:
#                 self.branch_params['rgb'].append(param)
#             elif 'backbone_tir' in name or 'box_head_tir' in name:
#                 self.branch_params['tir'].append(param)
#             else:
#                 # 剩下的如 tbsi_fuse_search, box_head 归为 rgbt 融合分支
#                 self.branch_params['rgbt'].append(param)

#         self.optimizers = {
#             'rgbt': torch.optim.AdamW(self.branch_params['rgbt'], lr=self.lr, weight_decay=params.cfg.TRAIN.WEIGHT_DECAY),
#             'rgb':  torch.optim.AdamW(self.branch_params['rgb'], lr=self.lr, weight_decay=params.cfg.TRAIN.WEIGHT_DECAY),
#             'tir':  torch.optim.AdamW(self.branch_params['tir'], lr=self.lr, weight_decay=params.cfg.TRAIN.WEIGHT_DECAY),
#         }
#         self.consistency_loss = nn.MSELoss()
#         print(f'[TTT] test-time training initialized | update frames: {self.batch_size} | lr: {self.lr}')
#         self.modality = 'rgbt' 

#         # ==================== 可视化参数配置 ====================
#         self.save_paper_vis = True  # 是否开启论文级可视化保存
#         self.vis_save_dir = vis_save_dir
#         self.seq_name = 'unknown'
#         self.vis_interval = 50      # 每隔多少帧保存一张（避免存太多图，可根据需要改为1存所有帧）
#         # ========================================================

#     def initialize(self, image, info: dict):
#         z_patch_arr, resize_factor, z_amask_arr = sample_target(
#             image, info['init_bbox'], self.params.template_factor, output_sz=self.params.template_size)
#         self.z_patch_arr = z_patch_arr
        
#         template = self.preprocessor.process(z_patch_arr)
#         with torch.no_grad():
#             self.z_tensor = template

#         self.box_mask_z = None
#         self.state = info['init_bbox']
#         self.frame_id = 0
        
#         # 记录序列名，并初始化场景记录器 (保证一个视频里每种场景只抓拍一次)
#         self.seq_name = info.get('seq_name', 'unknown')
#         self.scenario_saved = {1: False, 2: False, 3: False} 

#         if self.save_all_boxes:
#             all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
#             return {"all_boxes": all_boxes_save}

#     def track(self, image, info: dict):
#         self.network.eval()
#         H, W, _ = image.shape
#         self.frame_id += 1
        
#         # ====== 获取真值与前一帧状态 ======
#         gt = info.get('gt_bbox', None) if info else None
#         prev_state = copy.deepcopy(self.state)

#         x_patch_arr, resize_factor, x_amask_arr = sample_target(image, self.state, self.params.search_factor, output_sz=self.params.search_size)
#         search = self.preprocessor.process(x_patch_arr)

#         with torch.enable_grad():
#             x_tensor = search
#             out_dict = self.network.forward(template=self.z_tensor, search=x_tensor)
            
#         # RGBT 
#         pred_score_map = out_dict['score_map']
#         response = self.output_window * pred_score_map
#         pred_boxes, best_score = self.network.box_head.cal_bbox(response, out_dict['size_map'], out_dict['offset_map'], return_score=True)
#         max_score = best_score[0][0].item()
        
#         # RGB 
#         pred_score_map_rgb = out_dict['rgb']['score_map']
#         response_rgb = self.output_window * pred_score_map_rgb
#         pred_boxes_rgb, best_score_rgb = self.network.box_head.cal_bbox(response_rgb, out_dict['rgb']['size_map'], out_dict['rgb']['offset_map'], return_score=True)
        
#         # TIR 
#         pred_score_map_tir = out_dict['tir']['score_map']
#         response_tir = self.output_window * pred_score_map_tir
#         pred_boxes_tir, best_score_tir = self.network.box_head.cal_bbox(response_tir, out_dict['tir']['size_map'], out_dict['tir']['offset_map'], return_score=True)

#         # 映射回原图坐标系
#         pred_box_norm = pred_boxes.mean(dim=0)
#         pred_box_norm_rgb = pred_boxes_rgb.mean(dim=0)
#         pred_box_norm_tir = pred_boxes_tir.mean(dim=0)

#         pred_box = (pred_box_norm * self.params.search_size / resize_factor).tolist()
#         pred_box_rgb = (pred_box_norm_rgb * self.params.search_size / resize_factor).tolist()
#         pred_box_tir = (pred_box_norm_tir * self.params.search_size / resize_factor).tolist()

#         self.state_rgbt = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)
#         self.state_rgb = clip_box(self.map_box_back(pred_box_rgb, resize_factor), H, W, margin=10)
#         self.state_tir = clip_box(self.map_box_back(pred_box_tir, resize_factor), H, W, margin=10)
        
#         # 计算主熵 (PE)
#         spe_rgbt = self.compute_principal_entropy(pred_score_map)
#         spe_rgb = self.compute_principal_entropy(pred_score_map_rgb)
#         spe_tir = self.compute_principal_entropy(pred_score_map_tir)

#         spe_all = torch.stack([spe_rgbt, spe_rgb, spe_tir], dim=1)
#         idx = torch.argmin(spe_all, dim=1).item()
        
#         self.modality = 'rgbt' if idx == 0 else ('rgb' if idx == 1 else 'tir')
#         self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)

#         # ==================== 可视化判定与保存逻辑 (每一帧都存 + 显著帧单存) ====================
#         if self.save_paper_vis and gt is not None:
#             # 1. 计算当前帧各模态的 IoU
#             gt_tensor = torch.tensor(gt, dtype=torch.float32, device=self.z_tensor.device).unsqueeze(0)
#             gt_xyxy = box_xywh_to_xyxy(gt_tensor)
            
#             _, iou_rgbt = giou_loss(box_xywh_to_xyxy(torch.tensor(self.state_rgbt, device=self.z_tensor.device).unsqueeze(0)), gt_xyxy)
#             _, iou_rgb  = giou_loss(box_xywh_to_xyxy(torch.tensor(self.state_rgb,  device=self.z_tensor.device).unsqueeze(0)), gt_xyxy)
#             _, iou_tir  = giou_loss(box_xywh_to_xyxy(torch.tensor(self.state_tir,  device=self.z_tensor.device).unsqueeze(0)), gt_xyxy)

#             i_rgbt, i_rgb, i_tir = iou_rgbt.item(), iou_rgb.item(), iou_tir.item()
#             pe_rgbt_v, pe_rgb_v, pe_tir_v = spe_rgbt.item(), spe_rgb.item(), spe_tir.item()

#             # ==================== 新的显著性判定：IoU 最大 & PE 最小 双冠军 ====================
#             rgbt_iou_best = (i_rgbt > i_rgb) and (i_rgbt > i_tir)
#             rgb_iou_best  = (i_rgb  > i_rgbt) and (i_rgb  > i_tir)
#             tir_iou_best  = (i_tir  > i_rgbt) and (i_tir  > i_rgb)

#             rgbt_pe_best  = (pe_rgbt_v < pe_rgb_v) and (pe_rgbt_v < pe_tir_v)
#             rgb_pe_best   = (pe_rgb_v  < pe_rgbt_v) and (pe_rgb_v  < pe_tir_v)
#             tir_pe_best   = (pe_tir_v  < pe_rgbt_v) and (pe_tir_v  < pe_rgb_v)

#             # 显著性阈值
#             MIN_IOU_BEST = 0.5
#             RGBT_IOU_MARGIN = 0.3   # RGBT 相比两个单模态至少领先 0.3 IoU

#             # RGBT 的特别显著性要求
#             rgbt_gap_ok = ((i_rgbt - i_rgb) >= RGBT_IOU_MARGIN) and ((i_rgbt - i_tir) >= RGBT_IOU_MARGIN)

#             scenario_id = 0  # 默认普通帧

#             # -------- 场景 1：RGBT 特别显著最优 (融合强胜出) --------
#             if (not self.scenario_saved[1]
#                     and rgbt_iou_best
#                     and rgbt_pe_best
#                     and i_rgbt >= MIN_IOU_BEST
#                     and rgbt_gap_ok):
#                 scenario_id = 1

#             # -------- 场景 2：RGB 显著最优 (TIR 退化，RGB 救场) --------
#             elif (not self.scenario_saved[2]
#                     and rgb_iou_best
#                     and rgb_pe_best
#                     and i_rgb >= MIN_IOU_BEST
#                     and i_tir < 0.3):
#                 scenario_id = 2

#             # -------- 场景 3：TIR 显著最优 (RGB 退化，TIR 救场) --------
#             elif (not self.scenario_saved[3]
#                     and tir_iou_best
#                     and tir_pe_best
#                     and i_tir >= MIN_IOU_BEST
#                     and i_rgb < 0.3):
#                 scenario_id = 3
#             # ===================================================================================
#             # 构建网络预测框归一化字典，供画图使用
#             pred_dict_norm = {
#                 'rgbt': pred_box_norm.tolist(),
#                 'rgb':  pred_box_norm_rgb.tolist(),
#                 'tir':  pred_box_norm_tir.tolist()
#             }

#             # 无论是不是显著帧，都执行保存（函数内部会通过 scenario_id 分发到不同文件夹）
#             self._save_separate_visualizations(
#                 scenario_id, x_patch_arr, resize_factor, prev_state, gt, pred_dict_norm,
#                 pred_score_map, pred_score_map_rgb, pred_score_map_tir,
#                 pe_rgbt_v, pe_rgb_v, pe_tir_v, i_rgbt, i_rgb, i_tir
#             )
            
#             # 如果触发了显著场景，打上标记，防止后续帧重复触发该场景
#             if scenario_id > 0:
#                 self.scenario_saved[scenario_id] = True
#         # =========================================================================================
#         # [保持原有 TTT 参数更新代码不变]
#         if self.modality == 'rgb':
#             loss = self.consistency_loss(out_dict['score_map'], out_dict['rgb']['score_map'].detach()) + \
#                    self.consistency_loss(out_dict['tir']['score_map'], out_dict['rgb']['score_map'].detach())
#             self.total_loss = self.total_loss + loss
#         elif self.modality == 'tir':
#             loss = self.consistency_loss(out_dict['rgb']['score_map'], out_dict['tir']['score_map'].detach()) + \
#                    self.consistency_loss(out_dict['score_map'], out_dict['tir']['score_map'].detach())
#             self.total_loss = self.total_loss + loss
#         elif self.modality == 'rgbt':
#             loss = self.consistency_loss(out_dict['rgb']['score_map'], out_dict['score_map'].detach()) + \
#                    self.consistency_loss(out_dict['tir']['score_map'], out_dict['score_map'].detach())
#             self.total_loss = self.total_loss + loss
#         self.total_loss.backward()
#         # ========== 周期性参数更新 (解决动态锚点逻辑冲突) ==========
#         if self.frame_id % self.batch_size == 0:
            
#             # 1. 对所有参数统一做梯度裁剪 (防止训练崩塌)
#             if self.cfg.TRAIN.GRAD_CLIP_NORM > 0:
#                 torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.cfg.TRAIN.GRAD_CLIP_NORM)
                
#             # 2. 统一执行 step。
#             # 【重要】不需要剔除当前的 modality！
#             # 因为被当做目标的预测图已经调用了 .detach()，锚点分支在本帧的梯度一定为 0，
#             # 所有的梯度路由已经由 PyTorch 的动态计算图完美处理。
#             for branch in ['rgbt', 'rgb', 'tir']:
#                 self.optimizers[branch].step()
                
#             # 3. 梯度清零，迎接下一个 N 帧的累加
#             for branch in ['rgbt', 'rgb', 'tir']:
#                 self.optimizers[branch].zero_grad()

#         if self.save_all_boxes:
#             all_boxes = self.map_box_back_batch(pred_boxes * self.params.search_size / resize_factor, resize_factor)
#             return {"target_bbox": self.state, "all_boxes": all_boxes.view(-1).tolist(), "best_score": max_score}
#         else:
#             return {"target_bbox": self.state, "best_score": max_score, "pred_argmax": self.modality}

#     # ==================== 独立子图生成与保存模块 ====================
#     def _save_separate_visualizations(self, sc_id, x_patch_arr, resize_factor, prev_state, gt_original, pred_dict,
#                                       sm_rgbt, sm_rgb, sm_tir, pe_rgbt, pe_rgb, pe_tir, i_rgbt, i_rgb, i_tir):
#         cell_size = self.params.search_size # 通常为 256
        
#         # 1. 拆分原图 Patch
#         if x_patch_arr.shape[2] == 6:
#             rgb_patch = x_patch_arr[:, :, :3].astype(np.uint8)
#             tir_patch = x_patch_arr[:, :, 3:].astype(np.uint8)
#         else:
#             rgb_patch, tir_patch = x_patch_arr[:, :, :3].astype(np.uint8), x_patch_arr[:, :, :3].astype(np.uint8)

#         rgb_img = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2BGR)
#         tir_img = cv2.cvtColor(tir_patch, cv2.COLOR_GRAY2BGR) if tir_patch.ndim == 2 else cv2.cvtColor(tir_patch, cv2.COLOR_RGB2BGR)
#         rgbt_img = cv2.addWeighted(rgb_img, 0.5, tir_img, 0.5, 0)

#         # 2. 将全局 GT 坐标映射到 256x256 的 Patch 坐标系
#         prev_cx, prev_cy = prev_state[0] + prev_state[2]/2, prev_state[1] + prev_state[3]/2
#         gt_cx, gt_cy = gt_original[0] + gt_original[2]/2, gt_original[1] + gt_original[3]/2
        
#         gt_patch_cx = cell_size / 2 + (gt_cx - prev_cx) * resize_factor
#         gt_patch_cy = cell_size / 2 + (gt_cy - prev_cy) * resize_factor
#         gt_patch_w = gt_original[2] * resize_factor
#         gt_patch_h = gt_original[3] * resize_factor
#         gt_box_patch = [int(gt_patch_cx - gt_patch_w/2), int(gt_patch_cy - gt_patch_h/2), int(gt_patch_w), int(gt_patch_h)]

#         # 3. 绘制红绿双框的函数
#         def draw_boxes(img, norm_box):
#             res = img.copy()
#             # Pred 框 (红色)
#             cx, cy, w, h = norm_box
#             px, py = int((cx - w/2) * cell_size), int((cy - h/2) * cell_size)
#             pw, ph = int(w * cell_size), int(h * cell_size)
#             cv2.rectangle(res, (px, py), (px + pw, py + ph), (0, 0, 255), 2)
            
#             # GT 框 (绿色)
#             gx, gy, gw, gh = gt_box_patch
#             cv2.rectangle(res, (gx, gy), (gx + gw, gy + gh), (0, 255, 0), 2)
#             return res

#         img_rgb_box = draw_boxes(rgb_img, pred_dict['rgb'])
#         img_tir_box = draw_boxes(tir_img, pred_dict['tir'])
#         img_rgbt_box = draw_boxes(rgbt_img, pred_dict['rgbt'])

#         # 4. 生成热力图
#         hm_rgb = self._get_heatmap(sm_rgb, cell_size)
#         hm_tir = self._get_heatmap(sm_tir, cell_size)
#         hm_rgbt = self._get_heatmap(sm_rgbt, cell_size)
#         # 新增：Top-K 筛选后的热力图
#         hm_topk_rgb  = self._get_topk_heatmap(sm_rgb,  cell_size, self.top_k_ratio)
#         hm_topk_tir  = self._get_topk_heatmap(sm_tir,  cell_size, self.top_k_ratio)
#         hm_topk_rgbt = self._get_topk_heatmap(sm_rgbt, cell_size, self.top_k_ratio)
#         # 5. 生成融合图
#         over_rgb = cv2.addWeighted(img_rgb_box, 0.4, hm_rgb, 0.6, 0)
#         over_tir = cv2.addWeighted(img_tir_box, 0.4, hm_tir, 0.6, 0)
#         over_rgbt = cv2.addWeighted(img_rgbt_box, 0.4, hm_rgbt, 0.6, 0)

#         # 6. 处理保存路径：每一帧存 All_Frames，显著帧存 Scenario 文件夹
#         folders_to_save = [os.path.join(self.vis_save_dir, self.seq_name, 'All_Frames', f'Frame{self.frame_id:04d}')]
#         if sc_id > 0:
#             folders_to_save.append(os.path.join(self.vis_save_dir, self.seq_name, f'Scenario{sc_id}_Frame{self.frame_id:04d}'))

#         sc_names = {0: "Normal Frame", 1: "RGBT Fusion Best", 2: "TIR Degraded (RGB Reliable)", 3: "RGB Degraded (TIR Reliable)"}

#         for save_folder in folders_to_save:
#             os.makedirs(save_folder, exist_ok=True)
            
#             cv2.imwrite(os.path.join(save_folder, '01_search_rgb.jpg'), img_rgb_box)
#             cv2.imwrite(os.path.join(save_folder, '02_search_tir.jpg'), img_tir_box)
#             cv2.imwrite(os.path.join(save_folder, '03_search_rgbt.jpg'), img_rgbt_box)
#             cv2.imwrite(os.path.join(save_folder, '04_heatmap_rgb.jpg'), hm_rgb)
#             cv2.imwrite(os.path.join(save_folder, '05_heatmap_tir.jpg'), hm_tir)
#             cv2.imwrite(os.path.join(save_folder, '06_heatmap_rgbt.jpg'), hm_rgbt)
#             cv2.imwrite(os.path.join(save_folder, '07_overlay_rgb.jpg'), over_rgb)
#             cv2.imwrite(os.path.join(save_folder, '08_overlay_tir.jpg'), over_tir)
#             cv2.imwrite(os.path.join(save_folder, '09_overlay_rgbt.jpg'), over_rgbt)
#             cv2.imwrite(os.path.join(save_folder, '11_heatmap_topk_rgb.jpg'),  hm_topk_rgb)
#             cv2.imwrite(os.path.join(save_folder, '12_heatmap_topk_tir.jpg'),  hm_topk_tir)
#             cv2.imwrite(os.path.join(save_folder, '13_heatmap_topk_rgbt.jpg'), hm_topk_rgbt)
#             # 写入指标文件
#             with open(os.path.join(save_folder, '10_meta_info.txt'), 'w') as f:
#                 f.write(f"=== Frame Information ===\n")
#                 f.write(f"Sequence Name : {self.seq_name}\n")
#                 f.write(f"Frame ID      : {self.frame_id}\n")
#                 f.write(f"Scenario Type : Scenario {sc_id} ({sc_names[sc_id]})\n\n")
                
#                 f.write(f"=== Quantitative Metrics ===\n")
#                 f.write(f"[Peak Entropy (PE) - Lower is more confident]\n")
#                 f.write(f"PE_RGB  = {pe_rgb:.4f}\n")
#                 f.write(f"PE_TIR  = {pe_tir:.4f}\n")
#                 f.write(f"PE_RGBT = {pe_rgbt:.4f}\n\n")
                
#                 f.write(f"[Intersection over Union (IoU) - Higher is more accurate]\n")
#                 f.write(f"IoU_RGB  = {i_rgb:.4f}\n")
#                 f.write(f"IoU_TIR  = {i_tir:.4f}\n")
#                 f.write(f"IoU_RGBT = {i_rgbt:.4f}\n\n")
                
#                 f.write(f"=== Vis Legend ===\n")
#                 f.write(f"Green Box : Ground Truth\n")
#                 f.write(f"Red Box   : Network Prediction\n")
#                 f.write(f"[Top-K Heatmap] top_k_ratio = {self.top_k_ratio}\n")
#                 f.write(f"11_heatmap_topk_rgb.jpg : RGB score map after Top-K filtering\n")
#                 f.write(f"12_heatmap_topk_tir.jpg : TIR score map after Top-K filtering\n")
#                 f.write(f"13_heatmap_topk_rgbt.jpg: RGBT score map after Top-K filtering\n")

#     def _get_heatmap(self, score_map, target_size):
#         with torch.no_grad():
#             sm = score_map.squeeze().cpu().numpy()
#         sm_min, sm_max = sm.min(), sm.max()
#         if sm_max - sm_min > 1e-8:
#             sm_norm = ((sm - sm_min) / (sm_max - sm_min) * 255).astype(np.uint8)
#         else:
#             sm_norm = np.zeros_like(sm, dtype=np.uint8)
#         sm_resized = cv2.resize(sm_norm, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
#         return cv2.applyColorMap(sm_resized, cv2.COLORMAP_JET)

#     def _get_topk_heatmap(self, score_map, target_size, top_k_ratio=0.1):
#         """
#         仅保留 score_map 中 top-K 最大值的区域，其余置零，再生成热力图。
#         这样可以直观展示“主熵”所关注的显著区域。
#         """
#         with torch.no_grad():
#             sm = score_map.squeeze().cpu().numpy()
#         flat = sm.flatten()
#         K = max(1, int(flat.size * top_k_ratio))
#         if K < flat.size:
#             # 找到阈值：第 K 大的值
#             threshold = np.partition(flat, -K)[-K]
#             sm_topk = np.where(sm >= threshold, sm, 0.0)
#         else:
#             sm_topk = sm  # K == 全部元素，不筛选

#         # 归一化到 [0, 255]
#         sm_min, sm_max = sm_topk.min(), sm_topk.max()
#         if sm_max - sm_min > 1e-8:
#             sm_norm = ((sm_topk - sm_min) / (sm_max - sm_min) * 255).astype(np.uint8)
#         else:
#             sm_norm = np.zeros_like(sm_topk, dtype=np.uint8)
        
#         sm_resized = cv2.resize(sm_norm, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
#         return cv2.applyColorMap(sm_resized, cv2.COLORMAP_JET)

#     # 保持原有方法不变
#     def map_box_back(self, pred_box: list, resize_factor: float):
#         cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
#         cx, cy, w, h = pred_box
#         half_side = 0.5 * self.params.search_size / resize_factor
#         cx_real = cx + (cx_prev - half_side)
#         cy_real = cy + (cy_prev - half_side)
#         return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]

#     def map_box_back_batch(self, pred_box: torch.Tensor, resize_factor: float):
#         cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
#         cx, cy, w, h = pred_box.unbind(-1)
#         half_side = 0.5 * self.params.search_size / resize_factor
#         cx_real = cx + (cx_prev - half_side)
#         cy_real = cy + (cy_prev - half_side)
#         return torch.stack([cx_real - 0.5 * w, cy_real - 0.5 * h, w, h], dim=-1)

#     def compute_principal_entropy(self, score_map, eps=1e-8):
#         B = score_map.shape[0]
#         probs = score_map.view(B, -1)
#         N = probs.shape[-1]
#         K = max(1, int(N * self.top_k_ratio))
#         top_probs, _ = torch.topk(probs, K, dim=-1)
#         top_probs = top_probs / (top_probs.sum(dim=-1, keepdim=True) + eps)
#         entropy = -(top_probs * torch.log(top_probs + eps)).sum(dim=-1)
#         return entropy
    
# def get_tracker_class():
#     return BATTrack

import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import os
import json
import torchvision.utils as vutils
from torchvision.ops import generalized_box_iou

from lib.models.bat import build_batrack, build_batrack_two_b
from lib.test.tracker.basetracker import BaseTracker
from lib.test.tracker.vis_utils import gen_visualization
from lib.test.utils.hann import hann2d
from lib.train.data.processing_utils import sample_target, transform_image_to_crop, jittered_center_crop
from lib.test.tracker.data_utils import PreprocessorMM
from lib.utils.box_ops import clip_box, box_cxcywh_to_xyxy, box_xywh_to_xyxy, giou_loss
from lib.utils.ce_utils import generate_mask_cond
from lib.utils.heapmap_utils import generate_heatmap
import lib.train.data.processing_utils as prutils
import lib.train.data.transforms as tfm


class BATTrack(BaseTracker):
    def __init__(self, params, update_frames=1, update_lr=4e-6, top_k_ratio=0.1, vis_save_dir='./paper_visualizations'):
        super(BATTrack, self).__init__(params)
        
        # ================== 模型加载 ==================
        network = build_batrack_two_b(params.cfg, training=False)
        misskey, unexpectkey = network.load_state_dict(
            torch.load(self.params.checkpoint, map_location='cpu')['net'], strict=False
        )
        print("Missing keys:", misskey)
        print("Unexpected keys:", unexpectkey)

        self.cfg = params.cfg
        self.network = network.cuda()
        self.network.eval()
        self.preprocessor = PreprocessorMM()
        self.state = None
        self.state_rgbt = None
        self.state_rgb = None
        self.state_tir = None

        # 汉宁窗
        self.feat_sz = self.cfg.TEST.SEARCH_SIZE // self.cfg.MODEL.BACKBONE.STRIDE
        self.output_window = hann2d(torch.tensor([self.feat_sz, self.feat_sz]).long(), centered=True).cuda()

        # 调试
        if getattr(params, 'debug', None) is None:
            setattr(params, 'debug', 0)
        self.debug = params.debug
        self.frame_id = 0
        self.save_all_boxes = params.save_all_boxes

        # ================== TTT 参数 (新版: 逐帧反向 + 分组优化器) ==================
        self.batch_size = update_frames
        self.lr = update_lr
        self.top_k_ratio = top_k_ratio
        self.consistency_loss = nn.MSELoss()

        # 参数分组
        self.branch_params = {'rgbt': [], 'rgb': [], 'tir': []}
        for name, param in self.network.named_parameters():
            if 'backbone_rgb' in name or 'box_head_rgb' in name:
                self.branch_params['rgb'].append(param)
            elif 'backbone_tir' in name or 'box_head_tir' in name:
                self.branch_params['tir'].append(param)
            else:
                self.branch_params['rgbt'].append(param)

        self.optimizers = {
            'rgbt': torch.optim.AdamW(self.branch_params['rgbt'], lr=self.lr, weight_decay=params.cfg.TRAIN.WEIGHT_DECAY),
            'rgb' : torch.optim.AdamW(self.branch_params['rgb'],  lr=self.lr, weight_decay=params.cfg.TRAIN.WEIGHT_DECAY),
            'tir' : torch.optim.AdamW(self.branch_params['tir'],  lr=self.lr, weight_decay=params.cfg.TRAIN.WEIGHT_DECAY),
        }
        self.modality = 'rgbt'
        print(f'[TTT] test-time training initialized | update frames: {self.batch_size} | lr: {self.lr} | top_k_ratio: {self.top_k_ratio}')

        # ================== 可视化相关 ==================
        self.save_paper_vis = True
        self.vis_save_dir = vis_save_dir
        self.seq_name = 'unknown'
        self.vis_interval = 50                  # 保留但未使用，可按需加入条件
        self.scenario_saved = {1: False, 2: False, 3: False}

    def initialize(self, image, info: dict):
        z_patch_arr, resize_factor, z_amask_arr = sample_target(
            image, info['init_bbox'], self.params.template_factor, output_sz=self.params.template_size)
        self.z_patch_arr = z_patch_arr
        
        template = self.preprocessor.process(z_patch_arr)
        with torch.no_grad():
            self.z_tensor = template

        self.box_mask_z = None
        self.state = info['init_bbox']
        self.frame_id = 0
        
        self.seq_name = info.get('seq_name', 'unknown')
        self.scenario_saved = {1: False, 2: False, 3: False}

        if self.save_all_boxes:
            all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
            return {"all_boxes": all_boxes_save}

    def track(self, image, info: dict):
        self.network.eval()
        H, W, _ = image.shape
        self.frame_id += 1
        
        # ================== 预处理 ==================
        gt = info.get('gt_bbox', None) if info else None
        prev_state = copy.deepcopy(self.state)

        x_patch_arr, resize_factor, x_amask_arr = sample_target(
            image, self.state, self.params.search_factor, output_sz=self.params.search_size)
        search = self.preprocessor.process(x_patch_arr)

        with torch.enable_grad():
            x_tensor = search
            out_dict = self.network.forward(template=self.z_tensor, search=x_tensor)
            
        # ================== 各分支框解码 ==================
        # RGBT
        pred_score_map = out_dict['score_map']
        response = self.output_window * pred_score_map
        pred_boxes, best_score = self.network.box_head.cal_bbox(
            response, out_dict['size_map'], out_dict['offset_map'], return_score=True)
        max_score = best_score[0][0].item()

        # RGB
        pred_score_map_rgb = out_dict['rgb']['score_map']
        response_rgb = self.output_window * pred_score_map_rgb
        pred_boxes_rgb, best_score_rgb = self.network.box_head.cal_bbox(
            response_rgb, out_dict['rgb']['size_map'], out_dict['rgb']['offset_map'], return_score=True)

        # TIR
        pred_score_map_tir = out_dict['tir']['score_map']
        response_tir = self.output_window * pred_score_map_tir
        pred_boxes_tir, best_score_tir = self.network.box_head.cal_bbox(
            response_tir, out_dict['tir']['size_map'], out_dict['tir']['offset_map'], return_score=True)

        # 映射回原图
        pred_boxes = pred_boxes.view(-1, 4)
        pred_box_norm = pred_boxes.mean(dim=0)
        pred_box = (pred_box_norm * self.params.search_size / resize_factor).tolist()
        self.state_rgbt = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)

        pred_boxes_rgb = pred_boxes_rgb.view(-1, 4)
        pred_box_norm_rgb = pred_boxes_rgb.mean(dim=0)
        pred_box_rgb = (pred_box_norm_rgb * self.params.search_size / resize_factor).tolist()
        self.state_rgb = clip_box(self.map_box_back(pred_box_rgb, resize_factor), H, W, margin=10)

        pred_boxes_tir = pred_boxes_tir.view(-1, 4)
        pred_box_norm_tir = pred_boxes_tir.mean(dim=0)
        pred_box_tir = (pred_box_norm_tir * self.params.search_size / resize_factor).tolist()
        self.state_tir = clip_box(self.map_box_back(pred_box_tir, resize_factor), H, W, margin=10)

        # ================== 模态选择 (新版主熵) ==================
        spe_rgbt = self.compute_principal_entropy(pred_score_map)
        spe_rgb = self.compute_principal_entropy(pred_score_map_rgb)
        spe_tir = self.compute_principal_entropy(pred_score_map_tir)

        spe_all = torch.stack([spe_rgbt, spe_rgb, spe_tir], dim=1)
        idx = torch.argmin(spe_all, dim=1).item()

        if idx == 0:
            self.modality = 'rgbt'
        elif idx == 1:
            self.modality = 'rgb'
        else:
            self.modality = 'tir'

        # 最终输出仍取融合分支的框（与原逻辑保持一致）
        self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)

        # ================== TTT 损失与更新 (新版：逐帧backward+统一step) ==================
        if self.modality == 'rgb':
            location_loss_rgbt = self.consistency_loss(out_dict['score_map'], out_dict['rgb']['score_map'].detach())
            location_loss_tir = self.consistency_loss(out_dict['tir']['score_map'], out_dict['rgb']['score_map'].detach())
            loss = location_loss_rgbt + location_loss_tir
        elif self.modality == 'tir':
            location_loss_rgb = self.consistency_loss(out_dict['rgb']['score_map'], out_dict['tir']['score_map'].detach())
            location_loss_rgbt = self.consistency_loss(out_dict['score_map'], out_dict['tir']['score_map'].detach())
            loss = location_loss_rgbt + location_loss_rgb
        elif self.modality == 'rgbt':
            location_loss_rgb = self.consistency_loss(out_dict['rgb']['score_map'], out_dict['score_map'].detach())
            location_loss_tir = self.consistency_loss(out_dict['tir']['score_map'], out_dict['score_map'].detach())
            loss = location_loss_rgb + location_loss_tir

        # 逐帧反向 (梯度累加)
        scaled_loss = loss
        scaled_loss.backward()

        if self.frame_id % self.batch_size == 0:
            # 梯度裁剪
            if self.cfg.TRAIN.GRAD_CLIP_NORM > 0:
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.cfg.TRAIN.GRAD_CLIP_NORM)
            
            # 所有分支统一 step
            for branch in ['rgbt', 'rgb', 'tir']:
                self.optimizers[branch].step()
            # 清零梯度
            for branch in ['rgbt', 'rgb', 'tir']:
                self.optimizers[branch].zero_grad()

        # ================== 可视化部分 (老版完整功能 + Top-K热力图) ==================
        if self.save_paper_vis and gt is not None:
            # 计算各模态 IoU
            gt_tensor = torch.tensor(gt, dtype=torch.float32, device=self.z_tensor.device).unsqueeze(0)
            gt_xyxy = box_xywh_to_xyxy(gt_tensor)
            
            _, iou_rgbt = giou_loss(box_xywh_to_xyxy(torch.tensor(self.state_rgbt, device=self.z_tensor.device).unsqueeze(0)), gt_xyxy)
            _, iou_rgb  = giou_loss(box_xywh_to_xyxy(torch.tensor(self.state_rgb,  device=self.z_tensor.device).unsqueeze(0)), gt_xyxy)
            _, iou_tir  = giou_loss(box_xywh_to_xyxy(torch.tensor(self.state_tir,  device=self.z_tensor.device).unsqueeze(0)), gt_xyxy)

            i_rgbt, i_rgb, i_tir = iou_rgbt.item(), iou_rgb.item(), iou_tir.item()
            pe_rgbt_v, pe_rgb_v, pe_tir_v = spe_rgbt.item(), spe_rgb.item(), spe_tir.item()

            # 显著帧判定 (沿用之前的逻辑)
            rgbt_iou_best = (i_rgbt > i_rgb) and (i_rgbt > i_tir)
            rgb_iou_best  = (i_rgb  > i_rgbt) and (i_rgb  > i_tir)
            tir_iou_best  = (i_tir  > i_rgbt) and (i_tir  > i_rgb)

            rgbt_pe_best   = (pe_rgbt_v < pe_rgb_v) and (pe_rgbt_v < pe_tir_v)
            rgb_pe_best    = (pe_rgb_v  < pe_rgbt_v) and (pe_rgb_v  < pe_tir_v)
            tir_pe_best    = (pe_tir_v  < pe_rgbt_v) and (pe_tir_v  < pe_rgb_v)

            MIN_IOU_BEST = 0.5
            RGBT_IOU_MARGIN = 0.3
            rgbt_gap_ok = ((i_rgbt - i_rgb) >= RGBT_IOU_MARGIN) and ((i_rgbt - i_tir) >= RGBT_IOU_MARGIN)

            scenario_id = 0
            if (not self.scenario_saved[1]
                    and rgbt_iou_best
                    and rgbt_pe_best
                    and i_rgbt >= MIN_IOU_BEST
                    and rgbt_gap_ok):
                scenario_id = 1
            elif (not self.scenario_saved[2]
                    and rgb_iou_best
                    and rgb_pe_best
                    and i_rgb >= MIN_IOU_BEST
                    and i_tir < 0.3):
                scenario_id = 2
            elif (not self.scenario_saved[3]
                    and tir_iou_best
                    and tir_pe_best
                    and i_tir >= MIN_IOU_BEST
                    and i_rgb < 0.3):
                scenario_id = 3

            # 构建归一化框字典
            pred_dict_norm = {
                'rgbt': pred_box_norm.tolist(),
                'rgb':  pred_box_norm_rgb.tolist(),
                'tir':  pred_box_norm_tir.tolist()
            }

            # 调用可视化保存 (已包含Top-K热力图)
            self._save_separate_visualizations(
                scenario_id, x_patch_arr, resize_factor, prev_state, gt, pred_dict_norm,
                pred_score_map, pred_score_map_rgb, pred_score_map_tir,
                pe_rgbt_v, pe_rgb_v, pe_tir_v, i_rgbt, i_rgb, i_tir
            )
            
            if scenario_id > 0:
                self.scenario_saved[scenario_id] = True

        # ================== 调试显示 ==================
        if self.debug == 1:
            x1, y1, w, h = self.state
            image_BGR = cv2.cvtColor(image[:,:,:3], cv2.COLOR_RGB2BGR)
            cv2.rectangle(image_BGR, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), color=(0, 0, 255), thickness=2)
            cv2.putText(image_BGR, 'max_score:' + str(round(max_score, 3)), (40, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1,
                            (0, 255, 255), 2)
            cv2.imshow('debug_vis', image_BGR)
            cv2.waitKey(1)

        # ================== 返回值 ==================
        if self.save_all_boxes:
            all_boxes = self.map_box_back_batch(pred_boxes * self.params.search_size / resize_factor, resize_factor)
            all_boxes_save = all_boxes.view(-1).tolist()
            return {"target_bbox": self.state,
                    "all_boxes": all_boxes_save,
                    "best_score": max_score}
        else:
            return {"target_bbox": self.state,
                    "best_score": max_score,
                    "pred_argmax": self.modality}

    # ================== 辅助函数 ==================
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

    def compute_principal_entropy(self, score_map, eps=1e-8):
        """
        score_map: [B, 1, H, W] 或 [B, H, W], 已 Sigmoid 的值 (0~1)
        新版：直接在 sigmoid 值上取 top-K，局部归一化后计算熵
        """
        B = score_map.shape[0]
        flat_map = score_map.view(B, -1)
        probs = flat_map
        N = probs.shape[-1]
        K = max(1, int(N * self.top_k_ratio))
        top_probs, _ = torch.topk(probs, K, dim=-1)
        top_probs = top_probs / (top_probs.sum(dim=-1, keepdim=True) + eps)
        entropy = -(top_probs * torch.log(top_probs + eps)).sum(dim=-1)
        return entropy

    # ================== 可视化私有方法 ==================
    def _save_separate_visualizations(self, sc_id, x_patch_arr, resize_factor, prev_state, gt_original, pred_dict,
                                      sm_rgbt, sm_rgb, sm_tir, pe_rgbt, pe_rgb, pe_tir, i_rgbt, i_rgb, i_tir):
        cell_size = self.params.search_size
        
        # 拆分原图 patch
        if x_patch_arr.shape[2] == 6:
            rgb_patch = x_patch_arr[:, :, :3].astype(np.uint8)
            tir_patch = x_patch_arr[:, :, 3:].astype(np.uint8)
        else:
            rgb_patch, tir_patch = x_patch_arr[:, :, :3].astype(np.uint8), x_patch_arr[:, :, :3].astype(np.uint8)

        rgb_img = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2BGR)
        tir_img = cv2.cvtColor(tir_patch, cv2.COLOR_GRAY2BGR) if tir_patch.ndim == 2 else cv2.cvtColor(tir_patch, cv2.COLOR_RGB2BGR)
        rgbt_img = cv2.addWeighted(rgb_img, 0.5, tir_img, 0.5, 0)

        # GT 坐标映射到 patch 坐标系
        prev_cx, prev_cy = prev_state[0] + prev_state[2]/2, prev_state[1] + prev_state[3]/2
        gt_cx, gt_cy = gt_original[0] + gt_original[2]/2, gt_original[1] + gt_original[3]/2
        
        gt_patch_cx = cell_size / 2 + (gt_cx - prev_cx) * resize_factor
        gt_patch_cy = cell_size / 2 + (gt_cy - prev_cy) * resize_factor
        gt_patch_w = gt_original[2] * resize_factor
        gt_patch_h = gt_original[3] * resize_factor
        gt_box_patch = [int(gt_patch_cx - gt_patch_w/2), int(gt_patch_cy - gt_patch_h/2), int(gt_patch_w), int(gt_patch_h)]

        def draw_boxes(img, norm_box):
            res = img.copy()
            cx, cy, w, h = norm_box
            px, py = int((cx - w/2) * cell_size), int((cy - h/2) * cell_size)
            pw, ph = int(w * cell_size), int(h * cell_size)
            cv2.rectangle(res, (px, py), (px + pw, py + ph), (0, 0, 255), 2)
            gx, gy, gw, gh = gt_box_patch
            cv2.rectangle(res, (gx, gy), (gx + gw, gy + gh), (0, 255, 0), 2)
            return res
        def draw_all_boxes(img, norm_boxes_dict, gt_box_patch, cell_size):
            """在一张图上绘制 GT(绿)、RGB(108,142,191)、RGBT(150,115,166)、TIR(215,155,0) 四个框"""
            res = img.copy()
            # 真值框 - 绿色
            gx, gy, gw, gh = gt_box_patch
            cv2.rectangle(res, (gx, gy), (gx + gw, gy + gh), (0, 255, 0), 2)

            # RGB 预测框 - 颜色 (108, 142, 191) → BGR (191, 142, 108)
            cx, cy, w, h = norm_boxes_dict['rgb']
            px, py = int((cx - w / 2) * cell_size), int((cy - h / 2) * cell_size)
            pw, ph = int(w * cell_size), int(h * cell_size)
            cv2.rectangle(res, (px, py), (px + pw, py + ph), (191, 142, 108), 2)

            # RGBT 预测框 - 颜色 (150, 115, 166) → BGR (166, 115, 150)
            cx, cy, w, h = norm_boxes_dict['rgbt']
            px, py = int((cx - w / 2) * cell_size), int((cy - h / 2) * cell_size)
            pw, ph = int(w * cell_size), int(h * cell_size)
            cv2.rectangle(res, (px, py), (px + pw, py + ph), (166, 115, 150), 2)

            # TIR 预测框 - 颜色 (215, 155, 0) → BGR (0, 155, 215)
            cx, cy, w, h = norm_boxes_dict['tir']
            px, py = int((cx - w / 2) * cell_size), int((cy - h / 2) * cell_size)
            pw, ph = int(w * cell_size), int(h * cell_size)
            cv2.rectangle(res, (px, py), (px + pw, py + ph), (0, 155, 215), 2)

            return res
        def draw_pred_boxes_only(img, norm_boxes_dict, cell_size):
            """仅绘制三个分支的预测框，不绘真值框"""
            res = img.copy()
            # RGB 预测框 - 颜色 (108, 142, 191) → BGR (191, 142, 108)
            cx, cy, w, h = norm_boxes_dict['rgb']
            px, py = int((cx - w / 2) * cell_size), int((cy - h / 2) * cell_size)
            pw, ph = int(w * cell_size), int(h * cell_size)
            cv2.rectangle(res, (px, py), (px + pw, py + ph), (191, 142, 108), 2)

            # RGBT 预测框 - 颜色 (150, 115, 166) → BGR (166, 115, 150)
            cx, cy, w, h = norm_boxes_dict['rgbt']
            px, py = int((cx - w / 2) * cell_size), int((cy - h / 2) * cell_size)
            pw, ph = int(w * cell_size), int(h * cell_size)
            cv2.rectangle(res, (px, py), (px + pw, py + ph), (166, 115, 150), 2)

            # TIR 预测框 - 颜色 (215, 155, 0) → BGR (0, 155, 215)
            cx, cy, w, h = norm_boxes_dict['tir']
            px, py = int((cx - w / 2) * cell_size), int((cy - h / 2) * cell_size)
            pw, ph = int(w * cell_size), int(h * cell_size)
            cv2.rectangle(res, (px, py), (px + pw, py + ph), (0, 155, 215), 2)
            return res

        img_rgb_box = draw_boxes(rgb_img, pred_dict['rgb'])
        img_tir_box = draw_boxes(tir_img, pred_dict['tir'])
        img_rgbt_box = draw_boxes(rgbt_img, pred_dict['rgbt'])

        # 普通热力图
        hm_rgb = self._get_heatmap(sm_rgb, cell_size)
        hm_tir = self._get_heatmap(sm_tir, cell_size)
        hm_rgbt = self._get_heatmap(sm_rgbt, cell_size)

        # Top-K 热力图 (新增)
        hm_topk_rgb  = self._get_topk_heatmap(sm_rgb,  cell_size, self.top_k_ratio)
        hm_topk_tir  = self._get_topk_heatmap(sm_tir,  cell_size, self.top_k_ratio)
        hm_topk_rgbt = self._get_topk_heatmap(sm_rgbt, cell_size, self.top_k_ratio)

        # 融合图
        over_rgb = cv2.addWeighted(img_rgb_box, 0.4, hm_rgb, 0.6, 0)
        over_tir = cv2.addWeighted(img_tir_box, 0.4, hm_tir, 0.6, 0)
        over_rgbt = cv2.addWeighted(img_rgbt_box, 0.4, hm_rgbt, 0.6, 0)
        # 生成带全部四个框的搜索区域图
        img_rgb_all = draw_all_boxes(rgb_img, pred_dict, gt_box_patch, cell_size)
        img_tir_all = draw_all_boxes(tir_img, pred_dict, gt_box_patch, cell_size)
        # 仅预测框版本
        img_rgb_preds = draw_pred_boxes_only(rgb_img, pred_dict, cell_size)
        img_tir_preds = draw_pred_boxes_only(tir_img, pred_dict, cell_size)
        # 保存路径
        folders_to_save = [os.path.join(self.vis_save_dir, self.seq_name, 'All_Frames', f'Frame{self.frame_id:04d}')]
        if sc_id > 0:
            folders_to_save.append(os.path.join(self.vis_save_dir, self.seq_name, f'Scenario{sc_id}_Frame{self.frame_id:04d}'))

        sc_names = {0: "Normal Frame", 1: "RGBT Fusion Best", 2: "TIR Degraded (RGB Reliable)", 3: "RGB Degraded (TIR Reliable)"}

        for save_folder in folders_to_save:
            os.makedirs(save_folder, exist_ok=True)
            cv2.imwrite(os.path.join(save_folder, '01_search_rgb.jpg'), img_rgb_box)
            cv2.imwrite(os.path.join(save_folder, '02_search_tir.jpg'), img_tir_box)
            cv2.imwrite(os.path.join(save_folder, '03_search_rgbt.jpg'), img_rgbt_box)
            cv2.imwrite(os.path.join(save_folder, '04_heatmap_rgb.jpg'), hm_rgb)
            cv2.imwrite(os.path.join(save_folder, '05_heatmap_tir.jpg'), hm_tir)
            cv2.imwrite(os.path.join(save_folder, '06_heatmap_rgbt.jpg'), hm_rgbt)
            cv2.imwrite(os.path.join(save_folder, '07_overlay_rgb.jpg'), over_rgb)
            cv2.imwrite(os.path.join(save_folder, '08_overlay_tir.jpg'), over_tir)
            cv2.imwrite(os.path.join(save_folder, '09_overlay_rgbt.jpg'), over_rgbt)
            cv2.imwrite(os.path.join(save_folder, '11_heatmap_topk_rgb.jpg'),  hm_topk_rgb)
            cv2.imwrite(os.path.join(save_folder, '12_heatmap_topk_tir.jpg'),  hm_topk_tir)
            cv2.imwrite(os.path.join(save_folder, '13_heatmap_topk_rgbt.jpg'), hm_topk_rgbt)
            cv2.imwrite(os.path.join(save_folder, '14_search_rgb_all_boxes.jpg'), img_rgb_all)
            cv2.imwrite(os.path.join(save_folder, '15_search_tir_all_boxes.jpg'), img_tir_all)
            cv2.imwrite(os.path.join(save_folder, '16_search_rgb_pred_boxes.jpg'), img_rgb_preds)
            cv2.imwrite(os.path.join(save_folder, '17_search_tir_pred_boxes.jpg'), img_tir_preds)
            with open(os.path.join(save_folder, '10_meta_info.txt'), 'w') as f:
                f.write(f"=== Frame Information ===\n")
                f.write(f"Sequence Name : {self.seq_name}\n")
                f.write(f"Frame ID      : {self.frame_id}\n")
                f.write(f"Scenario Type : Scenario {sc_id} ({sc_names[sc_id]})\n\n")
                f.write(f"=== Quantitative Metrics ===\n")
                f.write(f"[Peak Entropy (PE) - Lower is more confident]\n")
                f.write(f"PE_RGB  = {pe_rgb:.4f}\n")
                f.write(f"PE_TIR  = {pe_tir:.4f}\n")
                f.write(f"PE_RGBT = {pe_rgbt:.4f}\n\n")
                f.write(f"[Intersection over Union (IoU) - Higher is more accurate]\n")
                f.write(f"IoU_RGB  = {i_rgb:.4f}\n")
                f.write(f"IoU_TIR  = {i_tir:.4f}\n")
                f.write(f"IoU_RGBT = {i_rgbt:.4f}\n\n")
                f.write(f"=== Vis Legend ===\n")
                f.write(f"Green Box : Ground Truth\n")
                f.write(f"Red Box   : Network Prediction\n")
                f.write(f"[Top-K Heatmap] top_k_ratio = {self.top_k_ratio}\n")
                f.write(f"11_heatmap_topk_rgb.jpg : RGB top-K filtered score map\n")
                f.write(f"12_heatmap_topk_tir.jpg : TIR top-K filtered score map\n")
                f.write(f"13_heatmap_topk_rgbt.jpg: RGBT top-K filtered score map\n")

    def _get_heatmap(self, score_map, target_size):
        with torch.no_grad():
            sm = score_map.squeeze().cpu().numpy()
        sm_min, sm_max = sm.min(), sm.max()
        if sm_max - sm_min > 1e-8:
            sm_norm = ((sm - sm_min) / (sm_max - sm_min) * 255).astype(np.uint8)
        else:
            sm_norm = np.zeros_like(sm, dtype=np.uint8)
        sm_resized = cv2.resize(sm_norm, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
        return cv2.applyColorMap(sm_resized, cv2.COLORMAP_JET)

    def _get_topk_heatmap(self, score_map, target_size, top_k_ratio=0.1):
        with torch.no_grad():
            sm = score_map.squeeze().cpu().numpy()
        flat = sm.flatten()
        K = max(1, int(flat.size * top_k_ratio))
        if K < flat.size:
            threshold = np.partition(flat, -K)[-K]
            sm_topk = np.where(sm >= threshold, sm, 0.0)
        else:
            sm_topk = sm
        sm_min, sm_max = sm_topk.min(), sm_topk.max()
        if sm_max - sm_min > 1e-8:
            sm_norm = ((sm_topk - sm_min) / (sm_max - sm_min) * 255).astype(np.uint8)
        else:
            sm_norm = np.zeros_like(sm_topk, dtype=np.uint8)
        sm_resized = cv2.resize(sm_norm, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
        return cv2.applyColorMap(sm_resized, cv2.COLORMAP_JET)


def get_tracker_class():
    return BATTrack