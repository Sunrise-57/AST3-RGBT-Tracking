"""
Basic BAT model.
"""
import math
import os
from typing import List
from timm.models.layers import to_2tuple
import torch
from torch import nn
from torch.nn.modules.transformer import _get_clones
from lib.models.layers.head import build_box_head, conv, MLP
#from lib.models.bat.vit_adapter import vit_base_patch16_224_adapter
from lib.models.bat.vit_ce_adapter import vit_base_patch16_224_ce_adapter, vit_base_patch16_224_two_b
from lib.utils.box_ops import box_xyxy_to_cxcywh
import torch.nn.functional as F
from lib.utils.box_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy
from lib.utils.box_ops import giou_loss

class BATrack(nn.Module):
    """ This is the base class for BATrack """
    def __init__(self, transformer_rgb, transformer_tir, box_head, box_head_rgb, box_head_tir, aux_loss=False, head_type="CORNER"):
    # def __init__(self, transformer, box_head, aux_loss=False, head_type="CORNER"):
        """ Initializes the model.
        Parameters:
            transformer: torch module of the transformer architecture.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
        """
        super().__init__()
        # self.backbone = transformer
        hidden_dim = 768
        self.backbone_rgb = transformer_rgb
        self.backbone_tir = transformer_tir
        self.box_head = box_head
        self.box_head_rgb = box_head_rgb
        self.box_head_tir = box_head_tir
        self.tbsi_fuse_search = conv(hidden_dim * 2, hidden_dim)  # Fuse RGB and T search regions, random initialized

        self.aux_loss = aux_loss
        self.head_type = head_type
        if head_type == "CORNER" or head_type == "CENTER":
            self.feat_sz_s = int(box_head.feat_sz)
            self.feat_len_s = int(box_head.feat_sz ** 2)

        if self.aux_loss:
            self.box_head = _get_clones(self.box_head, 6)
        
    def forward(self, 
                template,
                search: torch.Tensor,
                x_mask=None,
                inference=False,
                detach_fusion_backbone=True
                ):
        # print("template", template.shape)
        # print("search", search.shape)
        # exit()
        if isinstance(template, dict):
            # 动态模板推理：RGB/TIR backbone 各自接收自己的 init_t 与 dy_t。
            template_rgb = {
                'init_t': template['init_t'][:, :3, :, :],
                'dy_t': template['dy_t'][:, :3, :, :]
            }
            template_tir = {
                'init_t': template['init_t'][:, 3:, :, :],
                'dy_t': template['dy_t'][:, 3:, :, :]
            }
            x = self.backbone_rgb(z=template_rgb, x=search[:, :3, :, :], inference=True)
            xi = self.backbone_tir(z=template_tir, x=search[:, 3:, :, :], inference=True)
        else:
            # 初始化阶段仍使用原始单模板前向，避免影响原有初始化微调。
            x = self.backbone_rgb(z=template[:, :3, :, :], x=search[:, :3, :, :])
            xi = self.backbone_tir(z=template[:, 3:, :, :], x=search[:, 3:, :, :])        
        aux_dict = {}
        aux_dict['x_backbone']=x
        aux_dict['xi_backbone']=xi
        # Forward head
        out = self.forward_head(x, xi, None, detach_fusion_backbone=detach_fusion_backbone)
        out_rgb = self.forward_head_rgb(aux_dict['x_backbone'], None)
        out_tir = self.forward_head_tir(aux_dict['xi_backbone'], None)
        out.update(aux_dict)
        # out['backbone_feat'] = x
        out['rgb'] = out_rgb
        out['tir'] = out_tir
        return out
    
    def forward_head(self, cat_feature_rgb, cat_feature_tir, gt_score_map=None, detach_fusion_backbone=True):
        """
        cat_feature: output embeddings of the backbone, it can be (HW1+HW2, B, C) or (HW2, B, C)
        """
        num_template_token = 64
        num_search_token = 256
        if detach_fusion_backbone:
            enc_opt1 = cat_feature_rgb[:, -num_search_token:, :].detach()
            enc_opt2 = cat_feature_tir[:, -num_search_token:, :].detach()
        else:
            enc_opt1 = cat_feature_rgb[:, -num_search_token:, :]
            enc_opt2 = cat_feature_tir[:, -num_search_token:, :]
        # =====================================================================
        # enc_opt = cat_feature[:, -self.feat_len_s:]  # encoder output for the search region (B, HW, C)
        # opt = (enc_opt.unsqueeze(-1)).permute((0, 3, 2, 1)).contiguous()
        # bs, Nq, C, HW = opt.size()
        # opt_feat = opt.view(-1, C, self.feat_sz_s, self.feat_sz_s) #torch.Size([1, 768, 16, 16])
        # enc_opt1 = cat_feature_rgb[:, -num_search_token:, :]
        # enc_opt2 = cat_feature_tir[:, -num_search_token:, :]
        out_dict = {}
        enc_opt = torch.cat([enc_opt1, enc_opt2], dim=2)
        opt = (enc_opt.unsqueeze(-1)).permute((0, 3, 2, 1)).contiguous()
        bs, Nq, C, HW = opt.size()
        HW = int(HW/2)
        opt_feat = opt.view(-1, C, self.feat_sz_s, self.feat_sz_s)
        opt_feat = self.tbsi_fuse_search(opt_feat)

        if self.head_type == "CORNER":
            # run the corner head
            pred_box, score_map = self.box_head(opt_feat, True)
            outputs_coord = box_xyxy_to_cxcywh(pred_box)
            outputs_coord_new = outputs_coord.view(bs, Nq, 4)
            out = {'pred_boxes': outputs_coord_new,
                   'score_map': score_map,
                   }
            return out

        elif self.head_type == "CENTER":
            # run the center head
            score_map_ctr, bbox, size_map, offset_map = self.box_head(opt_feat, gt_score_map)
            # print("score_map_ctr",score_map_ctr.shape)
            # exit()
            # outputs_coord = box_xyxy_to_cxcywh(bbox)
            outputs_coord = bbox
            #print("outputs_coord", outputs_coord.shape)
            outputs_coord_new = outputs_coord.view(bs, Nq, 4)
            out = {'pred_boxes': outputs_coord_new,
                   'score_map': score_map_ctr,
                   'size_map': size_map,
                   'offset_map': offset_map}
            return out
        else:
            raise NotImplementedError


    def forward_head_rgb(self, cat_feature, gt_score_map=None):
        """
        cat_feature: output embeddings of the backbone, it can be (HW1+HW2, B, C) or (HW2, B, C)
        """
        #print("cat_feature",cat_feature.shape)
        enc_opt = cat_feature[:, -self.feat_len_s:]  # encoder output for the search region (B, HW, C)
        opt = (enc_opt.unsqueeze(-1)).permute((0, 3, 2, 1)).contiguous()
        bs, Nq, C, HW = opt.size()
        opt_feat = opt.view(-1, C, self.feat_sz_s, self.feat_sz_s) #torch.Size([1, 768, 16, 16])

        if self.head_type == "CORNER":
            # run the corner head
            pred_box, score_map = self.box_head_rgb(opt_feat, True)
            outputs_coord = box_xyxy_to_cxcywh(pred_box)
            outputs_coord_new = outputs_coord.view(bs, Nq, 4)
            out = {'pred_boxes': outputs_coord_new,
                   'score_map': score_map,
                   }
            return out

        elif self.head_type == "CENTER":
            # run the center head
            score_map_ctr, bbox, size_map, offset_map = self.box_head_rgb(opt_feat, gt_score_map)
            # outputs_coord = box_xyxy_to_cxcywh(bbox)
            outputs_coord = bbox
            #print("outputs_coord", outputs_coord.shape)
            outputs_coord_new = outputs_coord.view(bs, Nq, 4)
            out = {'pred_boxes': outputs_coord_new,
                   'score_map': score_map_ctr,
                   'size_map': size_map,
                   'offset_map': offset_map}
            return out
        else:
            raise NotImplementedError


    def forward_head_tir(self, cat_feature, gt_score_map=None):
        """
        cat_feature: output embeddings of the backbone, it can be (HW1+HW2, B, C) or (HW2, B, C)
        """
        #print("cat_feature",cat_feature.shape)
        enc_opt = cat_feature[:, -self.feat_len_s:]  # encoder output for the search region (B, HW, C)
        opt = (enc_opt.unsqueeze(-1)).permute((0, 3, 2, 1)).contiguous()
        bs, Nq, C, HW = opt.size()
        opt_feat = opt.view(-1, C, self.feat_sz_s, self.feat_sz_s) #torch.Size([1, 768, 16, 16])

        if self.head_type == "CORNER":
            # run the corner head
            pred_box, score_map = self.box_head_tir(opt_feat, True)
            outputs_coord = box_xyxy_to_cxcywh(pred_box)
            outputs_coord_new = outputs_coord.view(bs, Nq, 4)
            out = {'pred_boxes': outputs_coord_new,
                   'score_map': score_map,
                   }
            return out

        elif self.head_type == "CENTER":
            # run the center head
            score_map_ctr, bbox, size_map, offset_map = self.box_head_tir(opt_feat, gt_score_map)
            # outputs_coord = box_xyxy_to_cxcywh(bbox)
            outputs_coord = bbox
            #print("outputs_coord", outputs_coord.shape)
            outputs_coord_new = outputs_coord.view(bs, Nq, 4)
            out = {'pred_boxes': outputs_coord_new,
                   'score_map': score_map_ctr,
                   'size_map': size_map,
                   'offset_map': offset_map}
            return out
        else:
            raise NotImplementedError
        



def build_batrack_two_b(cfg, local_rank=0, training=True):
    current_dir = os.path.dirname(os.path.abspath(__file__))  # This is your Project Root
    pretrained_path = os.path.join(current_dir, '../../../pretrained_models')  # use pretrained OSTrack as initialization
    if cfg.MODEL.PRETRAIN_FILE and ('OSTrack' not in cfg.MODEL.PRETRAIN_FILE and "DropTrack" not in cfg.MODEL.PRETRAIN_FILE and "BAT" not in cfg.MODEL.PRETRAIN_FILE) and training:
        pretrained = os.path.join(pretrained_path, cfg.MODEL.PRETRAIN_FILE)
    else:
        pretrained = ''

    if cfg.MODEL.BACKBONE.TYPE == 'vit_base_patch16_224_adapter':
        backbone = vit_base_patch16_224_adapter(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
                                               search_size=to_2tuple(cfg.DATA.SEARCH.SIZE),
                                               template_size=to_2tuple(cfg.DATA.TEMPLATE.SIZE),
                                               new_patch_size=cfg.MODEL.BACKBONE.STRIDE,
                                               adapter_type=cfg.TRAIN.PROMPT.TYPE
                                               )
        hidden_dim = backbone.embed_dim
        patch_start_index = 1
    elif cfg.MODEL.BACKBONE.TYPE == 'vit_base_patch16_224_ce_adapter':
        backbone_rgb = vit_base_patch16_224_two_b(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
                                           ce_loc=cfg.MODEL.BACKBONE.CE_LOC,
                                           ce_keep_ratio=cfg.MODEL.BACKBONE.CE_KEEP_RATIO,
                                           search_size=to_2tuple(cfg.DATA.SEARCH.SIZE),
                                           template_size=to_2tuple(cfg.DATA.TEMPLATE.SIZE),
                                           new_patch_size=cfg.MODEL.BACKBONE.STRIDE,
                                           adapter_type=cfg.TRAIN.PROMPT.TYPE
                                           )
        backbone_tir = vit_base_patch16_224_two_b(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
                                           ce_loc=cfg.MODEL.BACKBONE.CE_LOC,
                                           ce_keep_ratio=cfg.MODEL.BACKBONE.CE_KEEP_RATIO,
                                           search_size=to_2tuple(cfg.DATA.SEARCH.SIZE),
                                           template_size=to_2tuple(cfg.DATA.TEMPLATE.SIZE),
                                           new_patch_size=cfg.MODEL.BACKBONE.STRIDE,
                                           adapter_type=cfg.TRAIN.PROMPT.TYPE
                                           )
        hidden_dim = backbone_rgb.embed_dim
        patch_start_index = 1

    else:
        raise NotImplementedError
    """For adapter no need, because we have OSTrack as initialization"""
    # backbone.finetune_track(cfg=cfg, patch_start_index=patch_start_index)

    box_head = build_box_head(cfg, hidden_dim)
    box_head_rgb = build_box_head(cfg, hidden_dim)
    box_head_tir = build_box_head(cfg, hidden_dim)
    model = BATrack(
        backbone_rgb,
        backbone_tir,
        box_head,
        box_head_rgb,
        box_head_tir,
        aux_loss=False,
        head_type=cfg.MODEL.HEAD.TYPE,
    )

    if 'OSTrack' in cfg.MODEL.PRETRAIN_FILE and training or 'BATrack_ep' in cfg.MODEL.PRETRAIN_FILE and training:
        checkpoint = torch.load(cfg.MODEL.PRETRAIN_FILE, map_location="cpu")
        missing_keys, unexpected_keys = model.load_state_dict(checkpoint["net"], strict=False)
        print('Load pretrained model from: ' + cfg.MODEL.PRETRAIN_FILE)
        print(f"missing_keys: {missing_keys}")
        print(f"unexpected_keys: {unexpected_keys}")
    
    # DropTrack预训练权重的导入,二阶段是导入预训练权重和超网参数，三阶段时导入训练后的权重，不是预训练
    elif 'DropTrack' in cfg.MODEL.PRETRAIN_FILE and training:
        checkpoint = torch.load(cfg.MODEL.PRETRAIN_FILE, map_location="cpu")
        param_dict_rgbt = dict()
        new_encoders = ['module.backbone.blocks.12.norm1.weight','module.backbone.blocks.12.norm1.bias','module.backbone.blocks.12.attn.qkv.weight','module.backbone.blocks.12.attn.qkv.bias',
                        'module.backbone.blocks.12.attn.proj.weight','module.backbone.blocks.12.attn.proj.bias','module.backbone.blocks.12.norm2.weight',
                        'module.backbone.blocks.12.norm2.bias','module.backbone.blocks.12.mlp.fc1.weight','module.backbone.blocks.12.mlp.fc1.bias','module.backbone.blocks.12.mlp.fc2.weight',
                        'module.backbone.blocks.12.mlp.fc2.bias']
        values = []
        print(cfg.MODEL.PRETRAIN_FILE)
        if 'DropTrack' in cfg.MODEL.PRETRAIN_FILE:
            for k,v in checkpoint["net"].items():
                if k in ['box_head.conv1_ctr.0.weight','box_head.conv1_offset.0.weight','box_head.conv1_size.0.weight']:
                    v = v
                elif 'pos_embed_x' in k:
                    v = resize_pos_embed(v, 16, 16) + checkpoint["net"]['backbone.temporal_pos_embed_x']
                elif 'pos_embed_z' in k:
                    v = resize_pos_embed(v, 8, 8) + checkpoint["net"]['backbone.temporal_pos_embed_z']
                else:
                    v = v
                if '11' in k:
                    print(k)
                    values.append(v)
                if 'box_head' in k:
                    k_rgb = k.replace('box_head', 'box_head_rgb')
                    param_dict_rgbt[k_rgb] = v
                    k_tir = k.replace('box_head', 'box_head_tir')
                    param_dict_rgbt[k_tir] = v
                if 'backbone' in k:
                    k_rgb = k.replace('backbone', 'backbone_rgb')
                    param_dict_rgbt[k_rgb] = v
                    k_tir = k.replace('backbone', 'backbone_tir')
                    param_dict_rgbt[k_tir] = v
                param_dict_rgbt[k] = v
                
            for i in range(12):
                print(new_encoders[i])
                param_dict_rgbt[new_encoders[i]] = values[i]
                             
            missing_keys, unexpected_keys = model.load_state_dict(param_dict_rgbt, strict=False)
        else:
            missing_keys, unexpected_keys = model.load_state_dict(checkpoint["net"], strict=False)

        
        if local_rank in [-1, 0]:
            print('\nLoad pretrained model of stage 2 from: ' + cfg.MODEL.PRETRAIN_FILE)
            print("missing_keys of stage 2", missing_keys)
            print("unexpected_keys of stage 2", unexpected_keys)

 
    return model

def resize_pos_embed(posemb, hight, width):
    # Rescale the grid of position embeddings when loading from state_dict. Adapted from
    # https://github.com/google-research/vision_transformer/blob/00883dd691c63a6830751563748663526e811cee/vit_jax/checkpoint.py#L224
    posemb_grid = posemb[0, :]
    
    gs_old = int(math.sqrt(len(posemb_grid)))
    print('Resized position embedding from size:{} to new token with height:{} width: {}'.format(posemb_grid.shape, hight, width))
    posemb_grid = posemb_grid.reshape(1, gs_old, gs_old, -1).permute(0, 3, 1, 2)
    posemb_grid = F.interpolate(posemb_grid, size=(hight, width), mode='bilinear')
    posemb_grid = posemb_grid.permute(0, 2, 3, 1).reshape(1, hight * width, -1)
    # posemb = torch.cat([posemb_token, posemb_grid], dim=1)
    return posemb_grid