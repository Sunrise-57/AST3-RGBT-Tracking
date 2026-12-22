import pdb
import torch.nn as nn
from . import BaseActor
from lib.utils.box_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy
import torch
from ...utils.heapmap_utils import generate_heatmap
from ...utils.ce_utils import generate_mask_cond, adjust_keep_rate
from lib.train.admin import multigpu
import torch
import torch.nn as nn
import torch.nn.functional as F

class BATActor2(BaseActor):
    """ Actor for training BAT models """

    def __init__(self, net, objective, loss_weight, settings, cfg=None):
        super().__init__(net, objective)
        self.loss_weight = loss_weight
        self.settings = settings
        self.bs = self.settings.batchsize  # batch size
        self.cfg = cfg


    def fix_bns(self):
        net = self.net.module if multigpu.is_multi_gpu(self.net) else self.net
        net.box_head.apply(self.fix_bn)

    def fix_bn(self, m):
        classname = m.__class__.__name__
        if classname.find('BatchNorm') != -1:
            m.eval()

    def __call__(self, data):
        """
        args:
            data - The input data, should contain the fields 'template', 'search', 'gt_bbox'.
            template_images: (N_t, batch, 3, H, W)
            search_images: (N_s, batch, 3, H, W)
        returns:
            loss    - the training loss
            status  -  dict containing detailed losses
        """
        # forward pass
        out_dict = self.forward_pass(data)
        # compute losses
        loss, status = self.compute_losses(out_dict, data)

        return loss, status

    def _forward_pass(self, data):
        # currently only support 1 template and 1 search region
        assert len(data['template_images']) == 1
        assert len(data['search_images']) == 1

        template_list = []
        for i in range(self.settings.num_template):
            template_img_i = data['template_images'][i].view(-1,
                                                             *data['template_images'].shape[2:])  # (batch, 6, 128, 128)
            template_list.append(template_img_i)

        search_img = data['search_images'][0].view(-1, *data['search_images'].shape[2:])  # (batch, 6, 320, 320)

        if len(template_list) == 1:
            template_list = template_list[0]

        out_dict = self.net(template=template_list,
                            search=search_img)

        return out_dict


    def forward_pass(self, data):
        # currently only support 1 template and 1 search region
        assert len(data['template_images']) == 1
        assert len(data['search_images']) == 1
        self.epoch = data['epoch']
        
        template_list = []
        for i in range(self.settings.num_template):
            template_img_i = data['template_images'][i].view(-1,
                                                             *data['template_images'].shape[2:])  # (batch, 6, 128, 128)
            template_list.append(template_img_i)

        search_img = data['search_images'][0].view(-1, *data['search_images'].shape[2:])  # (batch, 6, 320, 320)

        if len(template_list) == 1:
            template_list = template_list[0]

        out_dict = self.net(template=template_list,
                            search=search_img
                            )
        
        return out_dict

        
    
    def compute_losses(self, pred_dict, gt_dict, return_status=True):
        # ========= GT =========
        gt_bbox = gt_dict['search_anno'][-1]  # (B,4) xywh
        gt_gaussian_maps = generate_heatmap(
            gt_dict['search_anno'],
            self.cfg.DATA.SEARCH.SIZE,
            self.cfg.MODEL.BACKBONE.STRIDE
        )
        gt_gaussian_maps = gt_gaussian_maps[-1].unsqueeze(1)  # (B,1,H,W)

        # RGBT
        pred_boxes = pred_dict['pred_boxes']             # (B,N,4)
        num_queries = pred_boxes.size(1)

        pred_boxes_vec = box_cxcywh_to_xyxy(pred_boxes).view(-1, 4)
        gt_boxes_vec = box_xywh_to_xyxy(gt_bbox)[:, None, :] \
            .repeat(1, num_queries, 1) \
            .view(-1, 4).clamp(0., 1.)

        giou_loss, iou = self.objective['giou'](pred_boxes_vec, gt_boxes_vec)
        l1_loss = self.objective['l1'](pred_boxes_vec, gt_boxes_vec)

        location_loss = (
            self.objective['focal'](pred_dict['score_map'], gt_gaussian_maps)
            if 'score_map' in pred_dict else
            torch.tensor(0.0, device=l1_loss.device)
        )

        # reshape IoU到batch级别
        B = gt_bbox.size(0)
        iou = iou.view(B, num_queries).mean(dim=1)  # [B]
        # print("iou:", iou.shape) [B]
        # exit()
        # ========= RGB / TIR =========
        loss_modality = torch.tensor(0.0, device=l1_loss.device)
        # 单模态损失
        if 'rgb' in pred_dict and 'tir' in pred_dict:
            # ---- RGB ----
            pred_boxes_rgb = pred_dict['rgb']['pred_boxes']
            pred_boxes_rgb_vec = box_cxcywh_to_xyxy(pred_boxes_rgb).view(-1, 4)
            giou_loss_rgb, iou_rgb = self.objective['giou'](pred_boxes_rgb_vec, gt_boxes_vec)
            l1_loss_rgb = self.objective['l1'](pred_boxes_rgb_vec, gt_boxes_vec)
            location_loss_rgb = (
                self.objective['focal'](pred_dict['rgb']['score_map'], gt_gaussian_maps)
                if 'score_map' in pred_dict['rgb'] else
                torch.tensor(0.0, device=l1_loss.device)
            )
            iou_rgb = iou_rgb.view(B, num_queries).mean(dim=1)

            # ---- TIR ----
            pred_boxes_tir = pred_dict['tir']['pred_boxes']
            pred_boxes_tir_vec = box_cxcywh_to_xyxy(pred_boxes_tir).view(-1, 4)
            giou_loss_tir, iou_tir = self.objective['giou'](pred_boxes_tir_vec, gt_boxes_vec)
            l1_loss_tir = self.objective['l1'](pred_boxes_tir_vec, gt_boxes_vec)
            location_loss_tir = (
                self.objective['focal'](pred_dict['tir']['score_map'], gt_gaussian_maps)
                if 'score_map' in pred_dict['tir'] else
                torch.tensor(0.0, device=l1_loss.device)
            )
            iou_tir = iou_tir.view(B, num_queries).mean(dim=1)

            # 单模态监督
            loss_modality = (
                self.loss_weight['giou'] * (giou_loss_rgb + giou_loss_tir) +
                self.loss_weight['l1'] * (l1_loss_rgb + l1_loss_tir) +
                self.loss_weight['focal'] * (location_loss_rgb + location_loss_tir)
            )

        # batch级别pred_label 三模态的
        pred_label = torch.zeros(B, 3, device=l1_loss.device)  # [RGBT, RGB, TIR]
        if 'rgb' in pred_dict and 'tir' in pred_dict:
            ious = torch.stack([iou, iou_rgb, iou_tir], dim=1)  # [B,3]
            best_teacher = torch.argmax(ious, dim=1)           # [B]
            pred_label[torch.arange(B), best_teacher] = 1.0
        modality_pred_loss = self.objective['modality_pred'](pred_dict['t_pred'], pred_label)
            # worst_teacher = torch.argmin(ious, dim=1)           # [B]
            # pred_label[torch.arange(B), worst_teacher] = 1.0
        # if 'rgb' in pred_dict and 'tir' in pred_dict:
        #     ious = torch.stack([iou, iou_rgb, iou_tir], dim=1)  # [B,3]
        #     best_teacher = torch.argmax(ious, dim=1)           # [B]
        #     pred_label[torch.arange(B), best_teacher] = 1.0
        #     # worst_teacher = torch.argmin(ious, dim=1)           # [B]
        #     # pred_label[torch.arange(B), worst_teacher] = 1.0

        # ========= self-distillation (per-sample, with RGBT) =========
        self_loss = torch.tensor(0.0, device=l1_loss.device)
        # # 原始盲目靠近RGBT版本
        # if 'rgb' in pred_dict and 'tir' in pred_dict:
        #     l1_loss_rgb = self.objective['self'](pred_boxes_rgb_vec, pred_boxes_vec.detach())
        #     l1_loss_tir = self.objective['self'](pred_boxes_tir_vec, pred_boxes_vec.detach())
        #     location_loss_rgb = self.objective['self'](pred_dict['rgb']['score_map'], pred_dict['score_map'].detach())
        #     location_loss_tir = self.objective['self'](pred_dict['tir']['score_map'], pred_dict['score_map'].detach())
        #     self_loss = (
        #                   l1_loss_rgb + l1_loss_tir +
        #                   location_loss_rgb + location_loss_tir
        #                 )
        # # 灵活教师版本
        if 'rgb' in pred_dict and 'tir' in pred_dict:
            teacher = torch.argmax(pred_label, dim=1)  # [B], 0:RGBT, 1:RGB, 2:TIR
            pred_boxes_rgb_b = pred_boxes_rgb_vec.view(B, -1, 4)
            pred_boxes_tir_b = pred_boxes_tir_vec.view(B, -1, 4)
            pred_boxes_rgbt_b = pred_boxes_vec.view(B, -1, 4)

            for i in range(B):
                t = teacher[i].item()
                # ---------- RGBT as teacher ----------
                if t == 0:
                    teacher_boxes = pred_boxes_rgbt_b[i].detach()
                    teacher_score_map = pred_dict['score_map'][i].detach()
                    # RGB ← RGBT
                    self_loss = self_loss + self.objective['self'](
                        pred_boxes_rgb_b[i],
                        teacher_boxes
                    ) + self.objective['self'](
                        pred_dict['rgb']['score_map'][i],
                        teacher_score_map
                    )
                    # TIR ← RGBT
                    self_loss = self_loss + self.objective['self'](
                        pred_boxes_tir_b[i],
                        teacher_boxes
                    ) + self.objective['self'](
                        pred_dict['tir']['score_map'][i],
                        teacher_score_map
                    )

                # ---------- RGB as teacher ----------
                elif t == 1:
                    teacher_boxes = pred_boxes_rgb_b[i].detach()
                    teacher_score_map = pred_dict['rgb']['score_map'][i].detach()
                    # RGBT ← RGB
                    self_loss = self_loss + self.objective['self'](
                        pred_boxes_rgbt_b[i],
                        teacher_boxes
                    ) + self.objective['self'](
                        pred_dict['score_map'][i],
                        teacher_score_map
                    )
                    # TIR ← RGB
                    self_loss = self_loss + self.objective['self'](
                        pred_boxes_tir_b[i],
                        teacher_boxes
                    ) + self.objective['self'](
                        pred_dict['tir']['score_map'][i],
                        teacher_score_map
                    )

                # ---------- TIR as teacher ----------
                elif t == 2:
                    teacher_boxes = pred_boxes_tir_b[i].detach()
                    teacher_score_map = pred_dict['tir']['score_map'][i].detach()
                    # RGBT ← TIR
                    self_loss = self_loss + self.objective['self'](
                        pred_boxes_rgbt_b[i],
                        teacher_boxes
                    ) + self.objective['self'](
                        pred_dict['score_map'][i],
                        teacher_score_map
                    )
                    # RGB ← TIR
                    self_loss = self_loss + self.objective['self'](
                        pred_boxes_rgb_b[i],
                        teacher_boxes
                    ) + self.objective['self'](
                        pred_dict['rgb']['score_map'][i],
                        teacher_score_map
                    )

            self_loss = self_loss/B

        # ========= total =========
        loss = (
            self.loss_weight['giou'] * giou_loss +
            self.loss_weight['l1'] * l1_loss +
            self.loss_weight['focal'] * location_loss +
            loss_modality + #单模态损失
            self.loss_weight['self'] * self_loss + # 自监督损失            
            self.loss_weight['modality_pred'] * modality_pred_loss
        )

        status = {
            "Loss/total": loss.item(),
            "Loss/giou": giou_loss.item(),
            "Loss/l1": l1_loss.item(),
            "Loss/location": location_loss.item(),
            "Loss/self": self_loss.item(),
            "Loss/modality": loss_modality.item(),
            "IoU/rgbt": iou.mean().item(),
            "IoU/rgb": iou_rgb.mean().item() if 'rgb' in pred_dict else 0.0,
            "IoU/tir": iou_tir.mean().item() if 'tir' in pred_dict else 0.0,
            "Loss/modality_pred": modality_pred_loss.item()
        }

        return loss, status
