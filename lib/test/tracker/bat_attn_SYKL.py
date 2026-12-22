# import math
# from lib.models.bat import build_batrack
# from lib.test.tracker.basetracker import BaseTracker
# import torch
# from lib.test.tracker.vis_utils import gen_visualization
# from lib.test.utils.hann import hann2d
# from lib.train.data.processing_utils import sample_target
# # for debug
# import cv2
# import os
# # import vot
# from lib.test.tracker.data_utils import PreprocessorMM
# from lib.utils.box_ops import clip_box
# from lib.utils.ce_utils import generate_mask_cond


# class BATTrack(BaseTracker):
#     def __init__(self, params):
#         super(BATTrack, self).__init__(params)
#         network = build_batrack(params.cfg, training=False)
#         network.load_state_dict(torch.load(self.params.checkpoint, map_location='cpu')['net'], strict=True)  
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

#     def initialize(self, image, info: dict):
#         # forward the template once
#         z_patch_arr, resize_factor, z_amask_arr  = sample_target(image, info['init_bbox'], self.params.template_factor,
#                                                     output_sz=self.params.template_size)
#         self.z_patch_arr = z_patch_arr
#         template = self.preprocessor.process(z_patch_arr)
#         with torch.no_grad():
#             self.z_tensor = template

#         self.box_mask_z = None
#         #if self.cfg.MODEL.BACKBONE.CE_LOC:
#         #    template_bbox = self.transform_bbox_to_crop(info['init_bbox'], resize_factor,
#         #                                                template.device).squeeze(1)
#         #    self.box_mask_z = generate_mask_cond(self.cfg, 1, template.device, template_bbox)

#         # save states
#         self.state = info['init_bbox']
#         self.frame_id = 0
#         if self.save_all_boxes:
#             '''save all predicted boxes'''
#             all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
#             return {"all_boxes": all_boxes_save}

#     def track(self, image, info: dict = None):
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
#         pred_boxes = pred_boxes.view(-1, 4)
#         # Baseline: Take the mean of all pred boxes as the final result
#         pred_box = (pred_boxes.mean(
#             dim=0) * self.params.search_size / resize_factor).tolist()  # (cx, cy, w, h) [0,1]
#         # get the final box result
#         self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)

#         #self.debug = 1
        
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


# def get_tracker_class():
#     return BATTrack


import math
from lib.models.bat import build_batrack
from lib.test.tracker.basetracker import BaseTracker
import torch
from lib.test.tracker.vis_utils import gen_visualization
from lib.test.utils.hann import hann2d
from lib.train.data.processing_utils import sample_target
# for debug
import cv2
import os
# import vot
from lib.test.tracker.data_utils import PreprocessorMM
from lib.utils.box_ops import clip_box
from lib.utils.ce_utils import generate_mask_cond


class BATTrack(BaseTracker):
    def __init__(self, params):
        super(BATTrack, self).__init__(params)
        network = build_batrack(params.cfg, training=False)
        network.load_state_dict(torch.load(self.params.checkpoint, map_location='cpu')['net'], strict=True)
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
        self.use_visdom = True  # params.debug
        # self._init_visdom(None, 1)
        self.debug = params.debug
        self.frame_id = 0
        # for save boxes from all queries
        self.save_all_boxes = params.save_all_boxes

        # ================== Test-time Training 配置 ==================
        # 每多少帧做一次参数更新（类似 OSTrack 的 UPDATE_FRAMES）
        self.batch_size = getattr(self.cfg.TEST, "UPDATE_FRAMES", 4)
        # 测试时训练学习率
        self.update_lr = getattr(self.cfg.TEST, "UPDATE_LR", 0.00002)
        # 注意力自监督损失的最大权重
        self.self_loss_weight = getattr(self.cfg.TEST, "SELF_LOSS_WEIGHT", 1.0)
        # 退火帧数：前多少帧不加权，之后线性从 0 -> self_loss_weight
        self.annealing_frames = getattr(self.cfg.TEST, "ANNEALING_FRAMES", 0)

        if self.batch_size > 0 and self.update_lr > 0:
            device = self.output_window.device
            self.total_loss = torch.tensor(0.0, dtype=torch.float, device=device)
            self.optimizer = torch.optim.AdamW(
                self.network.parameters(),
                lr=self.update_lr,
                weight_decay=self.cfg.TRAIN.WEIGHT_DECAY
            )
            self.grad_clip_norm = getattr(self.cfg.TRAIN, "GRAD_CLIP_NORM", 0.0)
        else:
            self.total_loss = None
            self.optimizer = None
            self.grad_clip_norm = 0.0
        # ============================================================

    def initialize(self, image, info: dict):
        # forward the template once
        z_patch_arr, resize_factor, z_amask_arr = sample_target(
            image, info['init_bbox'], self.params.template_factor,
            output_sz=self.params.template_size
        )
        self.z_patch_arr = z_patch_arr
        template = self.preprocessor.process(z_patch_arr)
        with torch.no_grad():
            self.z_tensor = template  # 模板输入张量，后续一直复用

        self.box_mask_z = None
        # 如果后面要用 CE_LOC，可以在这里恢复
        # if self.cfg.MODEL.BACKBONE.CE_LOC:
        #     template_bbox = self.transform_bbox_to_crop(info['init_bbox'], resize_factor,
        #                                                 template.device).squeeze(1)
        #     self.box_mask_z = generate_mask_cond(self.cfg, 1, template.device, template_bbox)

        # save states
        self.state = info['init_bbox']
        self.frame_id = 0
        if self.save_all_boxes:
            '''save all predicted boxes'''
            all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
            return {"all_boxes": all_boxes_save}

    # ================== 注意力一致性损失相关函数 ==================
    @staticmethod
    def _symmetric_kl(p, q, eps: float = 1e-6):
        """
        简单实现一个 symmetric KL:
        KL(p||q) + KL(q||p)，假设在最后一维上为概率分布。
        p, q 形状: B x H x Ns x Nt（这里在最后一维 Nt 上做归一）。
        """
        # 防止 log(0)
        p = p.clamp_min(eps)
        q = q.clamp_min(eps)
        log_p = p.log()
        log_q = q.log()

        # 沿最后一维计算 KL，然后对其它维度取平均
        kl_pq = (p * (log_p - log_q)).sum(dim=-1)
        kl_qp = (q * (log_q - log_p)).sum(dim=-1)
        return (kl_pq + kl_qp).mean()

    def _attention_consistency_loss(self, pred_dict):
        """
        注意力一致性自监督损失 + 简单退火:
        - attn_intra_rgb <-> attn_cross_rgb2dte
        - attn_intra_dte <-> attn_cross_dte2rgb
        """
        # 找个 device
        if 'score_map' in pred_dict:
            device = pred_dict['score_map'].device
        else:
            device = next(self.network.parameters()).device

        self_loss = torch.tensor(0.0, device=device)

        # 检查 key 是否都存在
        keys = ['attn_intra_rgb', 'attn_intra_dte',
                'attn_cross_rgb2dte', 'attn_cross_dte2rgb']
        if not all(k in pred_dict for k in keys):
            return self_loss

        attn_intra_rgb = pred_dict['attn_intra_rgb']        # B x H x Ns x Nt
        attn_intra_dte = pred_dict['attn_intra_dte']        # B x H x Ns x Nt
        attn_cross_rgb2dte = pred_dict['attn_cross_rgb2dte']  # B x H x Ns x Nt
        attn_cross_dte2rgb = pred_dict['attn_cross_dte2rgb']  # B x H x Ns x Nt

        # 对称 KL
        self_loss_rgb = self._symmetric_kl(attn_intra_rgb, attn_cross_rgb2dte)
        self_loss_dte = self._symmetric_kl(attn_intra_dte, attn_cross_dte2rgb)
        raw_self_loss = self_loss_rgb + self_loss_dte

        # ====== 帧级退火：前 annealing_frames 帧不启用，之后线性增加权重 ======
        if self.annealing_frames > 0 and self.frame_id > self.annealing_frames:
            # 例如：从 (annealing_frames) 到 (2 * annealing_frames) 之间线性从 0 -> 1
            progress = (self.frame_id - self.annealing_frames) / float(self.annealing_frames)
            progress = max(0.0, min(progress, 1.0))
            self_weight_cur = progress * self.self_loss_weight
        elif self.annealing_frames == 0:
            # 不退火，直接使用配置的 self_loss_weight
            self_weight_cur = self.self_loss_weight
        else:
            # 还处于退火前期，权重为 0
            self_weight_cur = 0.0

        self_loss = self_weight_cur * raw_self_loss
        return self_loss
    # ========================================================

    def track(self, image, info: dict = None):
        H, W, _ = image.shape
        self.frame_id += 1

        # 1) 正常 crop 搜索区域
        x_patch_arr, resize_factor, x_amask_arr = sample_target(
            image, self.state, self.params.search_factor,
            output_sz=self.params.search_size
        )  # (x1, y1, w, h)
        search = self.preprocessor.process(x_patch_arr)
        x_tensor = search

        # ======================== 前向推理（无梯度） ========================
        self.network.eval()
        with torch.no_grad():
            out_dict = self.network.forward(
                template=self.z_tensor, search=x_tensor
            )

        # add hann windows
        pred_score_map = out_dict['score_map']
        response = self.output_window * pred_score_map
        pred_boxes, best_score = self.network.box_head.cal_bbox(
            response, out_dict['size_map'], out_dict['offset_map'], return_score=True
        )
        max_score = best_score[0][0].item()
        pred_boxes = pred_boxes.view(-1, 4)
        # Baseline: Take the mean of all pred boxes as the final result
        pred_box = (pred_boxes.mean(
            dim=0) * self.params.search_size / resize_factor).tolist()  # (cx, cy, w, h) [0,1]
        # get the final box result
        self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)
        # ================================================================

        # ==================== 测试时训练：注意力一致性 ====================
        if self.optimizer is not None:
            self.network.train()
            # 再跑一遍 forward（这次要保留计算图）
            pred_dict_tta = self.network.forward(
                template=self.z_tensor, search=x_tensor
            )
            self_loss = self._attention_consistency_loss(pred_dict_tta)

            # 累积 loss，到 batch_size 帧再反向传播
            self.total_loss = self.total_loss + self_loss
            if self.frame_id % self.batch_size == 0:
                self.optimizer.zero_grad()
                self.total_loss.backward()
                if self.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.grad_clip_norm)
                self.optimizer.step()
                # 重新初始化累积 loss
                self.total_loss = torch.tensor(
                    0.0, dtype=torch.float, device=self.output_window.device
                )
            # 回到 eval 模式做下一帧推理
            self.network.eval()
        # ================================================================

        # self.debug = 1

        # for debug
        if self.debug == 1:
            x1, y1, w, h = self.state
            image_BGR = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2BGR)
            cv2.rectangle(image_BGR, (int(x1), int(y1)),
                          (int(x1 + w), int(y1 + h)), color=(0, 0, 255), thickness=2)
            cv2.putText(image_BGR, 'max_score:' + str(round(max_score, 3)), (40, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (0, 255, 255), 2)
            cv2.imshow('debug_vis', image_BGR)
            cv2.waitKey(1)

        if self.save_all_boxes:
            '''save all predictions'''
            all_boxes = self.map_box_back_batch(
                pred_boxes * self.params.search_size / resize_factor, resize_factor)
            all_boxes_save = all_boxes.view(-1).tolist()  # (4N, )
            return {"target_bbox": self.state,
                    "all_boxes": all_boxes_save,
                    "best_score": max_score}
        else:
            return {"target_bbox": self.state,
                    "best_score": max_score}

    def map_box_back(self, pred_box: list, resize_factor: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * \
            self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]

    def map_box_back_batch(self, pred_box: torch.Tensor, resize_factor: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * \
            self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box.unbind(-1)  # (N,4) --> (N,)
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return torch.stack([cx_real - 0.5 * w, cx_real - 0.5 * h, w, h], dim=-1)


def get_tracker_class():
    return BATTrack
