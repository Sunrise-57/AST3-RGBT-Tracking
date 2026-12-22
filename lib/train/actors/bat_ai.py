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

class BATActor(BaseActor):
    """ Actor for training BAT models """

    def __init__(self, net, objective, loss_weight, settings, cfg=None):
        super().__init__(net, objective)
        self.loss_weight = loss_weight
        self.settings = settings
        self.bs = self.settings.batchsize  # batch size
        self.cfg = cfg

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
        # print("num_queries:", num_queries) #num_queries: 1
        pred_boxes_vec = box_cxcywh_to_xyxy(pred_boxes).view(-1, 4)
        gt_boxes_vec = box_xywh_to_xyxy(gt_bbox)[:, None, :] \
            .repeat(1, num_queries, 1) \
            .view(-1, 4).clamp(0., 1.)

        giou_loss, iou = self.objective['giou'](pred_boxes_vec, gt_boxes_vec)
        l1_loss = self.objective['l1'](pred_boxes_vec, gt_boxes_vec)

        location_loss = self.objective['focal'](pred_dict['score_map'], gt_gaussian_maps)

        B = gt_bbox.size(0)
        iou = iou.view(B, num_queries).mean(dim=1)  # [B]
        # ========= RGB / TIR =========
        loss_modality = torch.tensor(0.0, device=l1_loss.device)
        # 单模态损失
        if 'rgb' in pred_dict and 'tir' in pred_dict:
            # ---- RGB ----
            pred_boxes_rgb = pred_dict['rgb']['pred_boxes']
            pred_boxes_rgb_vec = box_cxcywh_to_xyxy(pred_boxes_rgb).view(-1, 4)
            giou_loss_rgb, iou_rgb = self.objective['giou'](pred_boxes_rgb_vec, gt_boxes_vec)
            l1_loss_rgb = self.objective['l1'](pred_boxes_rgb_vec, gt_boxes_vec)
            location_loss_rgb = self.objective['focal'](pred_dict['rgb']['score_map'], gt_gaussian_maps)
            iou_rgb = iou_rgb.view(B, num_queries).mean(dim=1)

            # ---- TIR ----
            pred_boxes_tir = pred_dict['tir']['pred_boxes']
            pred_boxes_tir_vec = box_cxcywh_to_xyxy(pred_boxes_tir).view(-1, 4)
            giou_loss_tir, iou_tir = self.objective['giou'](pred_boxes_tir_vec, gt_boxes_vec)
            l1_loss_tir = self.objective['l1'](pred_boxes_tir_vec, gt_boxes_vec)
            location_loss_tir = self.objective['focal'](pred_dict['tir']['score_map'], gt_gaussian_maps)
            iou_tir = iou_tir.view(B, num_queries).mean(dim=1)

            # 单模态监督
            loss_modality = (
                self.loss_weight['giou'] * (giou_loss_rgb + giou_loss_tir) +
                self.loss_weight['l1'] * (l1_loss_rgb + l1_loss_tir) +
                self.loss_weight['focal'] * (location_loss_rgb + location_loss_tir)
            )

        # ========= 模态引导 (per-sample, with RGBT) =========
        self_loss = torch.tensor(0.0, device=l1_loss.device)
        # 原始盲目靠近RGBT版本
        if 'rgb' in pred_dict and 'tir' in pred_dict:
            l1_loss_rgb = self.objective['self'](pred_boxes_rgb_vec, pred_boxes_vec.detach())
            l1_loss_tir = self.objective['self'](pred_boxes_tir_vec, pred_boxes_vec.detach())
            location_loss_rgb = self.objective['self'](pred_dict['rgb']['score_map'], pred_dict['score_map'].detach())
            location_loss_tir = self.objective['self'](pred_dict['tir']['score_map'], pred_dict['score_map'].detach())
            self_loss = (
                          l1_loss_rgb + l1_loss_tir +
                          location_loss_rgb + location_loss_tir
                        )
        # ========= total =========
        loss = (
            self.loss_weight['giou'] * giou_loss +
            self.loss_weight['l1'] * l1_loss +
            self.loss_weight['focal'] * location_loss +
            loss_modality + #单模态损失
            self.loss_weight['self'] * self_loss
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
        }

        return loss, status
