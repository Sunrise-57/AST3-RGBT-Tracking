# # 只有初始帧真值优化下的跟踪
# import copy
# import math
# from lib.models.bat import build_batrack
# from lib.test.tracker.basetracker import BaseTracker
# import torch
# from lib.test.tracker.vis_utils import gen_visualization
# from lib.test.utils.hann import hann2d
# from lib.train.data.processing_utils import sample_target, transform_image_to_crop, jittered_center_crop
# # for debug
# import cv2
# import os
# import json
# from lib.test.tracker.data_utils import PreprocessorMM
# from lib.utils.box_ops import clip_box
# from lib.utils.ce_utils import generate_mask_cond
# from lib.utils.box_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy
# import torch.nn as nn

# import torch
# import numpy as np
# import torch.nn.functional as F
# from lib.utils.heapmap_utils import generate_heatmap  # ← 新增，高斯图生成

# import lib.train.data.processing_utils as prutils
# import cv2 as cv
# import torchvision.utils as vutils
# import lib.train.data.transforms as tfm
# from torchvision.ops import generalized_box_iou
# class BATTrack(BaseTracker):
#     def __init__(self, params, update_frames=4, update_lr=1e-6, update_lr_init=1e-5, score=0):
#         super(BATTrack, self).__init__(params)
#         network = build_batrack(params.cfg, training=False)
#         misskey, unexpectkey = network.load_state_dict(torch.load(self.params.checkpoint, map_location='cpu')['net'], strict=False)
#         print("miss",misskey)
#         print("unexpect",unexpectkey)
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
#         # training params
#         self.batch_size = params.cfg.TEST.UPDATE_FRAMES if update_frames is None else update_frames
#         self.lr = params.cfg.TEST.UPDATE_LR if update_lr is None else update_lr
#         self.lr_init = update_lr_init
#         self.total_loss = torch.tensor(0., dtype=torch.float).cuda()
#         # optimizer
#         # self.optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.lr, weight_decay=params.cfg.TRAIN.WEIGHT_DECAY)
#         self.consistency_loss = nn.MSELoss()
#         # 初始帧的微调配置
#         self.optimizer_init = torch.optim.AdamW(self.network.parameters(), lr=self.lr_init, weight_decay=params.cfg.TRAIN.WEIGHT_DECAY)
#         self.total_init_loss = torch.tensor(0., dtype=torch.float).cuda()
#         self.search_area_factor = {'search': params.cfg.DATA.SEARCH.FACTOR}
#         self.output_sz = {'search': params.cfg.DATA.SEARCH.SIZE}
#         self.init_TTA_frames = 1                                                                
#         self.center_jitter_factor = {'search': params.cfg.DATA.SEARCH.CENTER_JITTER}
#         self.scale_jitter_factor = {'search': params.cfg.DATA.SEARCH.SCALE_JITTER}
#         print(f'[TTT] test-time training initialized | update frames: {self.batch_size} | lr: {self.lr} | init lr: {self.lr_init}')
#         # 可视化代码
#         self.vis = getattr(params, "vis", False)
#         self.init_vis_num = getattr(params, "init_vis_num", 3)
#         self.init_vis_dir = getattr(params, "init_vis_dir", "./debug_init_vis")
#         os.makedirs(self.init_vis_dir, exist_ok=True)

#     def initialize(self, image, info: dict):
#         # self.network.train()
#         # forward the template once
#         z_patch_arr, resize_factor, z_amask_arr  = sample_target(image, info['init_bbox'], self.params.template_factor,
#                                                     output_sz=self.params.template_size)
#         self.z_patch_arr = z_patch_arr
#         template = self.preprocessor.process(z_patch_arr)
#         x_patch_arr, _, x_amask_arr  = sample_target(image, info['init_bbox'], self.params.search_factor,
#                                                     output_sz=self.params.search_size)
#         self.x_patch_arr = x_patch_arr
#         search = self.preprocessor.process(x_patch_arr)
#         with torch.no_grad():
#             self.z_tensor = template
#             self.x_init = search
#         # ################################################# NOTE: test-time training on the initial frame
#         total_data = []
#         # transform_joint = tfm.Transform(tfm.RandomHorizontalFlip(probability=0.5))
#         transform_joint = tfm.Transform(tfm.RandomHorizontalFlip(probability=0))
#         transform_search = tfm.Transform(#tfm.ToTensorAndJitter(0.0),
#                                         tfm.ToTensor(),
#                                         tfm.RandomHorizontalFlip_Norm(probability=0),
#                                         tfm.Normalize(mean=self.params.cfg.DATA.MEAN, std=self.params.cfg.DATA.STD))
#         self.transform = {'search':  transform_search,
#                     'joint': transform_joint}
#         # print("image shape:", image.shape) # image shape: (576, 960, 6)
#         # print("info['init_bbox']:", info['init_bbox']) # info['init_bbox']: [698.0, 377.0, 48.0, 87.0]
#         while len(total_data) < self.init_TTA_frames:
#             data={'search_images': None, 'search_anno': None}
#             data['search_images'] = [image]
#             data['search_anno'] = [torch.tensor(info['init_bbox']).float().cuda()]
#             data['search_images'], data['search_anno'] = self.transform['joint'](
#                 image=data['search_images'], bbox=data['search_anno'], new_roll=True)
#             # Add a uniform noise to the center pos. RGB and X modalities are aligned.
#             # jittered_anno = [self._get_jittered_box(a, 'search') for a in data['search_anno']]
#             jittered_anno = [a for a in data['search_anno']]
#             # 2021.1.9 Check whether data is valid. Avoid too small bounding boxes stack (Ns, 4)
#             w, h = torch.stack(jittered_anno, dim=0)[:, 2], torch.stack(jittered_anno, dim=0)[:, 3]
#             crop_sz = torch.ceil(torch.sqrt(w * h) * self.search_area_factor['search'])
#             if (crop_sz < 1).any():
#                 data['valid'] = False
#                 continue
#             else:
#                 data['valid'] = True
#                 # print("Too small box is found. Replace it with new data.")
#             # Crop image region centered at jittered_anno box
#             # Here, we normalize anno to 0-1
#             crops, boxes, _, _ = prutils.jittered_center_crop(data['search_images'], jittered_anno,
#                                                             data['search_anno'], self.search_area_factor['search'],
#                                                             self.output_sz['search'])

#             # ===== 可视化 init 前三次生成的样本 =====
#             vis_id = len(total_data)  # append 之前
#             if vis_id < self.init_vis_num and self.vis:
#                 self._save_init_vis_like_actor(
#                     full_img_np=data['search_images'][0],      # 注意：transform 后的图
#                     init_bbox_abs=data['search_anno'][0],      # transform 后的 init bbox
#                     jitter_bbox_abs=jittered_anno[0],
#                     crop_np=crops[0],
#                     crop_bbox_norm=boxes[0],
#                     vid=vis_id
#                 )

#             # Apply transforms
#             # data['search_images'], data['search_anno'] = self.transform['search'](image=crops, bbox=boxes, joint=False)
#             data['search_images'], data['search_anno'] = self.transform['search'](image=crops, bbox=boxes, joint=False)
#             # ===== 可视化 init 前三次生成的样本 =====
#             vis_id = len(total_data)
#             if vis_id < self.init_vis_num and self.vis:
#                 save_tensor_image_with_box(
#                     img_t=data['search_images'][0],
#                     bbox=data['search_anno'][0],                 # 通常是 crop 内 0~1 归一化 xywh
#                     mean=self.params.cfg.DATA.MEAN,
#                     std=self.params.cfg.DATA.STD,
#                     save_path=os.path.join(self.init_vis_dir, f"after_search_{vis_id:02d}_box.jpg"),
#                     bbox_is_norm=True,
#                     fmt="xywh",
#                     color=(0, 0, 255),  # 红框（BGR）
#                     thickness=2
#                 )

#             # list([C,H,W]) -> (Ns,C,H,W)
#             search_imgs = torch.stack(data['search_images'], dim=0)
#             # -> (Ns,B=1,C,H,W)
#             search_imgs = search_imgs.unsqueeze(1)
#             data['search_images'] = search_imgs.to(self.z_tensor.device)
#             search_img = data['search_images'][0].view(-1, *data['search_images'].shape[2:])  # (B,C,H,W)
#             # forward
#             self.network.train()

#             def fix_bn(m):
#                 if isinstance(m, nn.BatchNorm2d):
#                     m.eval()

#             # self.network.apply(fix_bn)
#             # self.network.box_head.apply(fix_bn)
#             # self.network.box_head_rgb_TTT.apply(fix_bn)
#             # self.network.box_head_tir_TTT.apply(fix_bn)
#             out_dict = self.network.forward(template=self.z_tensor, search=search_img)

#             # device 对齐
#             device = out_dict['score_map'].device
#             bbox = data['search_anno'][-1]
#             if not isinstance(bbox, torch.Tensor):
#                 bbox = torch.tensor(bbox, dtype=torch.float32)
#             bbox = bbox.float().to(device)
#             if bbox.dim() == 1:
#                 bbox = bbox.unsqueeze(0)  # (1,4)

#             gt_gaussian_maps = generate_heatmap([bbox], self.cfg.DATA.SEARCH.SIZE, self.cfg.MODEL.BACKBONE.STRIDE)
#             gt_gaussian_maps = gt_gaussian_maps[-1].unsqueeze(1).float().to(device)  # (B,1,H,W)
#             # 与真值监督
#             scroe_loss = self.consistency_loss(out_dict['score_map'], gt_gaussian_maps)
#             # 模态自监督
#             init_location_loss_rgb = self.consistency_loss(out_dict['rgb']['score_map'], out_dict['score_map'].detach())
#             init_location_loss_tir = self.consistency_loss(out_dict['tir']['score_map'], out_dict['score_map'].detach())
#             self.total_init_loss = self.total_init_loss + scroe_loss + init_location_loss_rgb + init_location_loss_tir
#             # print(f'[TTT] init frame {len(total_data)} | loss: {scroe_loss.item():.4f} | self loss rgb: {init_location_loss_rgb.item():.4f} | self loss tir: {init_location_loss_tir.item():.4f}')
#             # if (len(total_data)+ 1) % (self.batch_size) == 0:
#             if 1:
#                 # print(f'[TTT] init frame {len(total_data)+ 1} | total_init_loss: {self.total_init_loss.item():.4f}')
#                 # update network
#                 self.optimizer_init.zero_grad()
#                 self.total_init_loss.backward()
#                 if self.cfg.TRAIN.GRAD_CLIP_NORM > 0:
#                     torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.cfg.TRAIN.GRAD_CLIP_NORM)
#                 self.optimizer_init.step()
#                 # init
#                 self.total_init_loss = torch.tensor(0., dtype=torch.float).cuda()
#             total_data.append(data)
#         self.network.eval()
#         self.box_mask_z = None
#         # save states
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

#         with torch.no_grad():
#             x_tensor = search
#             # merge the template and the search
#             # run the transformer
#             out_dict = self.network.forward(
#                 template=self.z_tensor, search=x_tensor)
#         # add hann windows
#         pred_score_map = out_dict['score_map']
#         response = self.output_window * pred_score_map
#         pred_boxes, best_score = self.network.box_head.cal_bbox(response, out_dict['size_map'], out_dict['offset_map'], return_score=True)
#         max_score = best_score[0][0].item()

#         # print("view 前", pred_boxes)
#         pred_boxes = pred_boxes.view(-1, 4)
#         pred_box = (pred_boxes.mean(
#             dim=0) * self.params.search_size / resize_factor).tolist()  # (cx, cy, w, h) [0,1]
#         # get the final box result
#         self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)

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

#     def _get_jittered_box(self, box, mode):
#         """ Jitter the input box
#         args:
#             box - input bounding box
#             mode - string 'template' or 'search' indicating template or search data

#         returns:
#             torch.Tensor - jittered box
#         """

#         jittered_size = box[2:4] * torch.exp(torch.randn(2) * self.scale_jitter_factor[mode])
#         max_offset = (jittered_size.prod().sqrt() * torch.tensor(self.center_jitter_factor[mode]).float())
#         jittered_center = box[0:2] + 0.5 * box[2:4] + max_offset * (torch.rand(2) - 0.5)

#         return torch.cat((jittered_center - 0.5 * jittered_size, jittered_size), dim=0)

#     def _bbox_mask_patch(self, bbox_xywh_norm, H, W, patch_size=16, device="cpu"):
#         """
#         bbox_xywh_norm: (x,y,w,h) 归一化到 0~1（相对当前图像大小）
#         返回: [grid, grid] bool mask，grid = H//patch_size
#         """
#         if isinstance(bbox_xywh_norm, torch.Tensor):
#             b = bbox_xywh_norm.detach().float().to(device)
#         else:
#             b = torch.tensor(bbox_xywh_norm, dtype=torch.float32, device=device)

#         x, y, w, h = b[0], b[1], b[2], b[3]
#         x1 = x * W
#         y1 = y * H
#         x2 = (x + w) * W
#         y2 = (y + h) * H

#         grid = H // patch_size
#         px1 = torch.clamp((x1 // patch_size).long(), 0, grid - 1)
#         py1 = torch.clamp((y1 // patch_size).long(), 0, grid - 1)
#         px2 = torch.clamp((x2 // patch_size).long(), 0, grid - 1)
#         py2 = torch.clamp((y2 // patch_size).long(), 0, grid - 1)

#         mask = torch.zeros((grid, grid), dtype=torch.bool, device=device)
#         mask[py1:py2 + 1, px1:px2 + 1] = True
#         return mask


#     def _save_init_vis_like_actor(self, full_img_np, init_bbox_abs, jitter_bbox_abs,
#                                 crop_np, crop_bbox_norm, vid):
#         """
#         full_img_np: 原始 image (H,W,6 or 3) numpy, RGB
#         init_bbox_abs/jitter_bbox_abs: (x,y,w,h) 像素坐标
#         crop_np: jittered_center_crop 输出的 crop (H,W,6 or 3) numpy, RGB
#         crop_bbox_norm: boxes[0]（通常是 crop 内 0~1 归一化 xywh）
#         """
#         # ===== 1) 原图：画 init(红) + jitter(黄) =====
#         full_rgb = full_img_np[:, :, :3].copy()
#         full_bgr = cv.cvtColor(full_rgb, cv.COLOR_RGB2BGR)

#         def _draw_abs_xywh(img_bgr, box, color):
#             if isinstance(box, torch.Tensor):
#                 box = box.detach().cpu().numpy()
#             x, y, w, h = [float(v) for v in box[:4]]
#             x1, y1 = int(round(x)), int(round(y))
#             x2, y2 = int(round(x + w)), int(round(y + h))
#             Hh, Ww = img_bgr.shape[:2]
#             x1 = max(0, min(Ww - 1, x1)); x2 = max(0, min(Ww - 1, x2))
#             y1 = max(0, min(Hh - 1, y1)); y2 = max(0, min(Hh - 1, y2))
#             cv.rectangle(img_bgr, (x1, y1), (x2, y2), color, 2)

#         _draw_abs_xywh(full_bgr, init_bbox_abs,   (0, 0, 255))
#         _draw_abs_xywh(full_bgr, jitter_bbox_abs, (0, 255, 255))
#         cv.imwrite(os.path.join(self.init_vis_dir, f"init_{vid:02d}_full.jpg"), full_bgr)

#         # ===== 2) crop：做 patch mask -> upsample -> overlay -> 画 bbox =====
#         crop_rgb = crop_np[:, :, :3]
#         crop_t = torch.from_numpy(crop_rgb).permute(2, 0, 1).float()  # [3,H,W]

#         # 归一化到 0~1（按你 actor 的写法）
#         crop_t = (crop_t - crop_t.min()) / (crop_t.max() - crop_t.min() + 1e-6)

#         Hc, Wc = crop_rgb.shape[:2]
#         patch_size = int(getattr(self.cfg.MODEL.BACKBONE, "STRIDE", 16))  # 通常=16

#         mask_2d = self._bbox_mask_patch(crop_bbox_norm, Hc, Wc, patch_size=patch_size, device="cpu")  # [g,g]
#         mask_2d = mask_2d.float().unsqueeze(0)  # [1,g,g]
#         mask_up = F.interpolate(mask_2d.unsqueeze(0), size=(Hc, Wc), mode="nearest")[0]  # [1,H,W]
#         mask_3c = mask_up.repeat(3, 1, 1)  # [3,H,W]

#         overlay = crop_t * 0.7 + mask_3c * 0.3  # [3,H,W]

#         # bbox（归一化）转像素坐标，画红框
#         if isinstance(crop_bbox_norm, torch.Tensor):
#             bb = crop_bbox_norm.detach().cpu().numpy()
#         else:
#             bb = np.array(crop_bbox_norm, dtype=np.float32)

#         x, y, w, h = [float(v) for v in bb[:4]]
#         x1 = int(x * Wc); y1 = int(y * Hc)
#         x2 = int((x + w) * Wc); y2 = int((y + h) * Hc)
#         x1 = max(0, min(Wc - 1, x1)); x2 = max(0, min(Wc - 1, x2))
#         y1 = max(0, min(Hc - 1, y1)); y2 = max(0, min(Hc - 1, y2))

#         overlay_np = (overlay.numpy().transpose(1, 2, 0) * 255.0).clip(0, 255).astype(np.uint8)
#         overlay_np = np.ascontiguousarray(overlay_np)
#         cv.rectangle(overlay_np, (x1, y1), (x2, y2), (0, 0, 255), 2)

#         overlay_with_box = torch.from_numpy(overlay_np.astype(np.float32) / 255.0).permute(2, 0, 1)  # [3,H,W]

#         vutils.save_image(crop_t,          os.path.join(self.init_vis_dir, f"init_{vid:02d}_crop.png"))
#         vutils.save_image(mask_3c,         os.path.join(self.init_vis_dir, f"init_{vid:02d}_mask.png"))
#         vutils.save_image(overlay_with_box,os.path.join(self.init_vis_dir, f"init_{vid:02d}_overlay.png"))


# def save_tensor_image(img_t, mean, std, save_path):
#     rgb = tensor_img_to_uint8_rgb(img_t, mean, std, take_3ch=True)
#     bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
#     os.makedirs(os.path.dirname(save_path), exist_ok=True)
#     cv2.imwrite(save_path, bgr)


# def tensor_img_to_uint8_rgb(img_t: torch.Tensor, mean, std, take_3ch=True):
#     t = img_t.detach()
#     if t.is_cuda:
#         t = t.cpu()

#     # CHW, 只取前 3 通道做 RGB 可视化
#     if take_3ch and t.shape[0] >= 3:
#         t = t[:3]

#     mean_t = torch.tensor(mean, dtype=t.dtype).view(-1, 1, 1)[:t.shape[0]]
#     std_t  = torch.tensor(std,  dtype=t.dtype).view(-1, 1, 1)[:t.shape[0]]

#     t = t * std_t + mean_t          # 反归一化
#     t = t.clamp(0, 1)
#     rgb = (t.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)  # HWC RGB
#     return rgb

# def save_tensor_image_with_box(img_t, bbox, mean, std, save_path,
#                                bbox_is_norm=True, fmt="xywh",
#                                color=(0, 0, 255), thickness=2):
#     """
#     img_t: Tensor [C,H,W] after Normalize
#     bbox: Tensor/np/list, 默认 crop 内归一化 0~1
#     fmt: "xywh" 或 "xyxy"
#     color: BGR 颜色（OpenCV 用 BGR）
#     """
#     rgb = tensor_img_to_uint8_rgb(img_t, mean, std, take_3ch=True)
#     H, W = rgb.shape[:2]

#     if isinstance(bbox, torch.Tensor):
#         b = bbox.detach().cpu().float().numpy()
#     else:
#         b = np.array(bbox, dtype=np.float32)

#     if fmt == "xywh":
#         x, y, w, h = b[:4]
#         if bbox_is_norm:
#             x1, y1 = int(round(x * W)), int(round(y * H))
#             x2, y2 = int(round((x + w) * W)), int(round((y + h) * H))
#         else:
#             x1, y1 = int(round(x)), int(round(y))
#             x2, y2 = int(round(x + w)), int(round(y + h))
#     else:  # xyxy
#         x1, y1, x2, y2 = b[:4]
#         if bbox_is_norm:
#             x1, y1 = int(round(x1 * W)), int(round(y1 * H))
#             x2, y2 = int(round(x2 * W)), int(round(y2 * H))
#         else:
#             x1, y1, x2, y2 = map(lambda v: int(round(v)), [x1, y1, x2, y2])

#     x1 = max(0, min(W - 1, x1)); x2 = max(0, min(W - 1, x2))
#     y1 = max(0, min(H - 1, y1)); y2 = max(0, min(H - 1, y2))

#     bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
#     cv2.rectangle(bgr, (x1, y1), (x2, y2), color, thickness)

#     os.makedirs(os.path.dirname(save_path), exist_ok=True)
#     cv2.imwrite(save_path, bgr)


# def get_tracker_class():
#     return BATTrack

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
# class BATTrack(BaseTracker):
#     def __init__(self, params, update_frames=1, update_lr=4e-6, top_k_ratio=0.1, update_lr_init=0.0):
#         super(BATTrack, self).__init__(params)
#         network = build_batrack(params.cfg, training=False)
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
#         # motion constrain
#         self.output_window = hann2d(torch.tensor([self.feat_sz, self.feat_sz]).long(), centered=True).cuda()

#         # for debug
#         if getattr(params, 'debug', None) is None:
#             setattr(params, 'debug', 0)
#         self.debug = params.debug
#         self.frame_id = 0
#         # for save boxes from all queries
#         self.save_all_boxes = params.save_all_boxes
#         # NOTE: test-time training
#         # training params
#         self.batch_size = update_frames
#         self.lr = update_lr
#         self.lr_init = update_lr_init
#         self.top_k_ratio = top_k_ratio
#         self.total_loss = torch.tensor(0., dtype=torch.float).cuda()
#         # optimizer
#         self.optimizer_init = torch.optim.AdamW(self.network.parameters(), lr=self.lr_init, weight_decay=params.cfg.TRAIN.WEIGHT_DECAY)
#         self.optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.lr, weight_decay=params.cfg.TRAIN.WEIGHT_DECAY)
#         self.consistency_loss = nn.MSELoss()
#         print(f'[TTT] test-time training initialized | update frames: {self.batch_size} | lr: {self.lr}, top_k_ratio: {self.top_k_ratio} | init lr:{self.lr_init}')
#         self.modality = 'rgbt'  # initial modality

#     def initialize(self, image, info: dict):
#         # forward the template once
#         z_patch_arr, resize_factor, z_amask_arr = sample_target(
#             image, info['init_bbox'], self.params.template_factor, output_sz=self.params.template_size)
#         self.z_patch_arr = z_patch_arr
#         template = self.preprocessor.process(z_patch_arr)

#         x_patch_arr, resize_factor, x_amask_arr = sample_target(image, info['init_bbox'], self.params.search_factor,
#                                                                 output_sz=self.params.search_size)  # (x1, y1, w, h)
#         search = self.preprocessor.process(x_patch_arr)
#         self.state = info['init_bbox']
#         H, W, _ = image.shape
#         with torch.no_grad():
#             self.z_tensor = template
#         with torch.enable_grad():
#             out_dict = self.network.forward(template=self.z_tensor, search=search)

#         # add hann windows
#         pred_score_map = out_dict['score_map']
#         response = self.output_window * pred_score_map
#         pred_boxes, best_score = self.network.box_head.cal_bbox(response, out_dict['size_map'], out_dict['offset_map'], return_score=True)
#         max_score = best_score[0][0].item()
#         # rgb max score
#         pred_score_map_rgb = out_dict['rgb']['score_map']
#         response_rgb = self.output_window * pred_score_map_rgb
#         pred_boxes_rgb, best_score_rgb = self.network.box_head.cal_bbox(response_rgb, out_dict['rgb']['size_map'], out_dict['rgb']['offset_map'], return_score=True)
#         max_score_rgb = best_score_rgb[0][0].item()
#         # tir max score
#         pred_score_map_tir = out_dict['tir']['score_map']
#         response_tir = self.output_window * pred_score_map_tir
#         pred_boxes_tir, best_score_tir = self.network.box_head.cal_bbox(response_tir, out_dict['tir']['size_map'], out_dict['tir']['offset_map'], return_score=True)
#         max_score_tir = best_score_tir[0][0].item()

#         # 从patch映射回原图坐标系
#         pred_boxes = pred_boxes.view(-1, 4)
#         pred_boxes_nolist = pred_boxes.mean(
#             dim=0) * self.params.search_size / resize_factor
#         pred_box = (pred_boxes.mean(
#             dim=0) * self.params.search_size / resize_factor).tolist()  # (cx, cy, w, h) [0,1]
        
#         # get the final box result
#         self.state_rgbt = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)
        
#         pred_boxes_rgb = pred_boxes_rgb.view(-1, 4)
#         pred_boxes_rgb_nolist = pred_boxes_rgb.mean(
#             dim=0) * self.params.search_size / resize_factor
#         pred_box_rgb = (pred_boxes_rgb.mean(
#             dim=0) * self.params.search_size / resize_factor).tolist()  # (cx, cy, w, h) [0,1]
#         # get the final box result
#         self.state_rgb = clip_box(self.map_box_back(pred_box_rgb, resize_factor), H, W, margin=10)

#         pred_boxes_tir = pred_boxes_tir.view(-1, 4)
#         pred_boxes_tir_nolist = pred_boxes_tir.mean(
#             dim=0) * self.params.search_size / resize_factor
#         pred_box_tir = (pred_boxes_tir.mean(
#             dim=0) * self.params.search_size / resize_factor).tolist()  # (cx, cy, w, h) [0,1]
#         # get the final box result
#         self.state_tir = clip_box(self.map_box_back(pred_box_tir, resize_factor), H, W, margin=10)

#         # Get rgbt boxes
#         pred_boxes_rgbt = copy.deepcopy(self.state_rgbt)
#         pred_boxes_rgbt = box_xywh_to_xyxy(torch.tensor(pred_boxes_rgbt).unsqueeze(0)).squeeze(0)
#         pred_boxes_rgb = copy.deepcopy(self.state_rgb)
#         pred_boxes_rgb = box_xywh_to_xyxy(torch.tensor(pred_boxes_rgb).unsqueeze(0)).squeeze(0)
#         pred_boxes_tir = copy.deepcopy(self.state_tir)
#         pred_boxes_tir = box_xywh_to_xyxy(torch.tensor(pred_boxes_tir).unsqueeze(0)).squeeze(0)
#         gt_boxes = box_xywh_to_xyxy(torch.tensor(info['init_bbox']).unsqueeze(0).to(pred_boxes_rgbt.device)).squeeze(0)
#         # print("pred_boxes_rgbt:", pred_boxes_rgbt)
#         # print("gt_vec:", box_xywh_to_xyxy(torch.tensor(gt).unsqueeze(0))) # tensor([[640., 178., 712., 332.]])
#         giou_rgbt, iou_rgbt = giou_loss(pred_boxes_rgbt.unsqueeze(0), gt_boxes.unsqueeze(0))
#         giou_rgb, iou_rgb = giou_loss(pred_boxes_rgb.unsqueeze(0), gt_boxes.unsqueeze(0))
#         giou_tir, iou_tir = giou_loss(pred_boxes_tir.unsqueeze(0), gt_boxes.unsqueeze(0))

#         if iou_rgbt.item() > iou_rgb.item() and iou_rgbt.item() > iou_tir.item():
#             self.modality = 'rgbt'
#         elif iou_rgb.item() > iou_tir.item():
#             self.modality = 'rgb'
#         else:
#             self.modality = 'tir'
#         print(f'Frame {self.frame_id} | Selected Modality: {self.modality} \
#          IoU RGBT: {iou_rgbt.item():.4f} \
#          IoU RGB: {iou_rgb.item():.4f} \
#          IoU TIR: {iou_tir.item():.4f} \
#         GIOU RGBT: {giou_rgbt.item():.4f} \
#             GIOU RGB: {giou_rgb.item():.4f} \
#                 GIOU TIR: {giou_tir.item():.4f}')

#         self.total_loss = giou_rgbt + giou_rgb + giou_tir

#         self.optimizer_init.zero_grad()
#         self.total_loss.backward()
#         if self.cfg.TRAIN.GRAD_CLIP_NORM > 0:
#             torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.cfg.TRAIN.GRAD_CLIP_NORM)
#         self.optimizer_init.step()
#         # init
#         self.total_loss = torch.tensor(0., dtype=torch.float).cuda()
#         self.box_mask_z = None
#         # save states

#         # print("Initialize with bbox:", self.state)
#         # Initialize with bbox: [698.0, 377.0, 48.0, 87.0]
#         self.frame_id = 0
#         if self.save_all_boxes:
#             '''save all predicted boxes'''
#             all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
#             return {"all_boxes": all_boxes_save}

#     def track(self, image, info: dict):
#         self.network.eval()
#         H, W, _ = image.shape
#         self.frame_id += 1
#         x_patch_arr, resize_factor, x_amask_arr = sample_target(image, self.state, self.params.search_factor,
#                                                                 output_sz=self.params.search_size)  # (x1, y1, w, h)
#         search = self.preprocessor.process(x_patch_arr)

#         with torch.enable_grad():
#             x_tensor = search
#             # merge the template and the search
#             # run the transformer
#             out_dict = self.network.forward(
#                 template=self.z_tensor, search=x_tensor)
#         # add hann windows
#         pred_score_map = out_dict['score_map']
#         response = self.output_window * pred_score_map
#         pred_boxes, best_score = self.network.box_head.cal_bbox(response, out_dict['size_map'], out_dict['offset_map'], return_score=True)
#         max_score = best_score[0][0].item()
#         # rgb max score
#         pred_score_map_rgb = out_dict['rgb']['score_map']
#         response_rgb = self.output_window * pred_score_map_rgb
#         pred_boxes_rgb, best_score_rgb = self.network.box_head.cal_bbox(response_rgb, out_dict['rgb']['size_map'], out_dict['rgb']['offset_map'], return_score=True)
#         max_score_rgb = best_score_rgb[0][0].item()
#         # tir max score
#         pred_score_map_tir = out_dict['tir']['score_map']
#         response_tir = self.output_window * pred_score_map_tir
#         pred_boxes_tir, best_score_tir = self.network.box_head.cal_bbox(response_tir, out_dict['tir']['size_map'], out_dict['tir']['offset_map'], return_score=True)
#         max_score_tir = best_score_tir[0][0].item()

#         # 从patch映射回原图坐标系
#         pred_boxes = pred_boxes.view(-1, 4)
#         pred_box = (pred_boxes.mean(
#             dim=0) * self.params.search_size / resize_factor).tolist()  # (cx, cy, w, h) [0,1]
#         # get the final box result
#         self.state_rgbt = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)
        
#         pred_boxes_rgb = pred_boxes_rgb.view(-1, 4)
#         pred_box_rgb = (pred_boxes_rgb.mean(
#             dim=0) * self.params.search_size / resize_factor).tolist()  # (cx, cy, w, h) [0,1]
#         # get the final box result
#         self.state_rgb = clip_box(self.map_box_back(pred_box_rgb, resize_factor), H, W, margin=10)

#         pred_boxes_tir = pred_boxes_tir.view(-1, 4)
#         pred_box_tir = (pred_boxes_tir.mean(
#             dim=0) * self.params.search_size / resize_factor).tolist()  # (cx, cy, w, h) [0,1]
#         # get the final box result
#         self.state_tir = clip_box(self.map_box_back(pred_box_tir, resize_factor), H, W, margin=10)

#         # Get rgbt boxes
#         # 计算三个模态的主熵
#         spe_rgbt = self.compute_principal_entropy(pred_score_map)
#         spe_rgb = self.compute_principal_entropy(pred_score_map_rgb)
#         spe_tir = self.compute_principal_entropy(pred_score_map_tir)

#         # 堆叠后取最小值（主熵越小越可信）
#         spe_all = torch.stack([spe_rgbt, spe_rgb, spe_tir], dim=1)  # [B, 3]
#         best_modality_idx = torch.argmin(spe_all, dim=1)  # [B]
#         idx = best_modality_idx.item()

#         if idx == 0:
#             self.modality = 'rgbt'
#         elif idx == 1:
#             self.modality = 'rgb'
#         else:
#             self.modality = 'tir'



#         self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)
#         # print(f'Frame {self.frame_id} | IoU RGBT: {iou_rgbt.item():.4f} | IoU RGB: {iou_rgb.item():.4f} | IoU TIR: {iou_tir.item():.4f}')
#         # exit()

#             # self.modality = 2
#         # print(f'Frame {self.frame_id} | Selected Modality: {self.modality}')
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
#                     "best_score": max_score,
#                     "pred_argmax": self.modality}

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
#     def compute_principal_entropy(self, score_map, eps=1e-8):
#         """
#         score_map: Tensor, shape [B, 1, H, W] 或 [B, H, W]
#                    假设输入已经是 Sigmoid 后的值 (0~1)
#         """
#         B = score_map.shape[0]
#         flat_map = score_map.view(B, -1)        # [B, N]
        
#         # -------------------------------------------------------------------------
#         # [修正 1]: 删除 F.softmax
#         # 因为输入已经是 Sigmoid 值，直接将其作为概率强度
#         # -------------------------------------------------------------------------
#         # probs = F.softmax(flat_map, dim=-1)  <-- 删除这行
        
#         # 直接使用 flat_map 作为概率基础
#         probs = flat_map 

#         N = probs.shape[-1]
#         K = max(1, int(N * self.top_k_ratio))

#         # [修正 2]: 直接在 Sigmoid map 上取 Top-K
#         top_probs, _ = torch.topk(probs, K, dim=-1)            # [B, K]
        
#         # [修正 3]: 局部归一化 (L1 Norm)
#         # 将选出的 Top-K 值的和变为 1，构成一个合法的离散概率分布
#         top_probs = top_probs / (top_probs.sum(dim=-1, keepdim=True) + eps)

#         # 计算熵
#         entropy = -(top_probs * torch.log(top_probs + eps)).sum(dim=-1)  # [B]
        
#         return entropy
    
# def get_tracker_class():
#     return BATTrack


# 初始帧利用（可选）+基于maxscore的灵活教师 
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
    def __init__(self, params, update_lr_init=0.0):
        super(BATTrack, self).__init__(params)
        # network = build_batrack(params.cfg, training=False)
        network = build_batrack_two_b(params.cfg, training=False)
        misskey, unexpectkey = network.load_state_dict(torch.load(self.params.checkpoint, map_location='cpu')['net'], strict=False)
        print("miss", misskey)
        print("unexpect", unexpectkey)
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
        self.lr_init = update_lr_init
 
        
        # [Fix] Initialize total_loss correctly
        self.total_loss = torch.tensor(0., dtype=torch.float).cuda()
        
        # optimizer
        self.optimizer_init = torch.optim.AdamW(self.network.parameters(), lr=self.lr_init, weight_decay=params.cfg.TRAIN.WEIGHT_DECAY)
        self.consistency_loss = nn.MSELoss()
        print(f'[TTT] test-time training initialized  | init lr:{self.lr_init}')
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
        
        # init
        self.total_loss = torch.tensor(0., dtype=torch.float).cuda()
        self.box_mask_z = None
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

        # 从patch映射回原图坐标系
        pred_boxes = pred_boxes.view(-1, 4)
        pred_box = (pred_boxes.mean(
            dim=0) * self.params.search_size / resize_factor).tolist()  # (cx, cy, w, h) [0,1]
        # get the final box result
        self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)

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
                    "best_score": max_score}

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