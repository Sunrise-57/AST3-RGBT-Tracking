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
from lib.models.bat.vit_ce_adapter import vit_base_patch16_224_ce_adapter
from lib.models.bat.vit_x import vit_base_patch16_224_x
from lib.utils.box_ops import box_xyxy_to_cxcywh
import torch.nn.functional as F
from lib.utils.box_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy
from lib.utils.box_ops import giou_loss

class BATrack(nn.Module):
    """ This is the base class for BATrack """
    def __init__(self, transformer, box_head, box_head_rgb_TTT, box_head_tir_TTT, aux_loss=False, head_type="CORNER"):
    # def __init__(self, transformer, box_head, aux_loss=False, head_type="CORNER"):
        """ Initializes the model.
        Parameters:
            transformer: torch module of the transformer architecture.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
        """
        super().__init__()
        self.backbone = transformer
        # self.backbone_rgb = transformer
        # self.backbone_tir = transformer
        self.box_head = box_head
        self.box_head_rgb_TTT = box_head_rgb_TTT
        self.box_head_tir_TTT = box_head_tir_TTT

        self.aux_loss = aux_loss
        self.head_type = head_type
        if head_type == "CORNER" or head_type == "CENTER":
            self.feat_sz_s = int(box_head.feat_sz)
            self.feat_len_s = int(box_head.feat_sz ** 2)

        if self.aux_loss:
            self.box_head = _get_clones(self.box_head, 6)
        # self.rgb_IOU_TTT = Linear()
        # self.tbsi_fuse_search = conv(768 * 2, 768)  # Fuse RGB and T search regions, random initialized
        # self.wp_TTT = MLP(768, 256, 3, 3) # Modality prediction head, random initialized
        # self.modality_pred_TTT = nn.Sequential(
        #     nn.Linear(768, 1024),
        #     nn.ReLU(),
        #     nn.Linear(1024, 512),
        #     nn.ReLU(),
        #     nn.Linear(512, 256)
        # )
        # self.modality_pred_TTT_2 = nn.Sequential(
        # # nn.Linear(320 * 256, 1024),
        # nn.Linear(960 * 256, 1024),
        # nn.ReLU(),
        # nn.Linear(1024, 1024),
        # nn.ReLU(),
        # nn.Linear(1024, 3))
        # self.modality_pred_TTT = nn.Sequential(
        #     nn.Linear(768, 1024),
        #     nn.ReLU(),
        #     nn.Linear(1024, 512),
        #     nn.ReLU(),
        #     nn.Linear(512, 256),
        #     nn.ReLU(),
        #     nn.Linear(256, 3)
        # )
        
    def forward(self, 
                template,
                search: torch.Tensor,
                x_mask=None,
                inference=False
                ):
        x, aux_dict = self.backbone(z=template, x=search, x_mask=x_mask, inference=inference)

        # Forward head
        feat_last = x
        if isinstance(x, list):
            feat_last = x[-1]
        # cat_feature_ori = torch.cat([aux_dict['x_backbone'], aux_dict['xi_backbone']], dim=1)  # (B, 2*L, C)
        # cat_feature_ori = torch.cat([feat_last, aux_dict['x_backbone'], aux_dict['xi_backbone']], dim=1)  # (B, 3*L, C)
        out = self.forward_head(feat_last, None)
        out_rgb = self.forward_head_rgb_TTT(aux_dict['x_backbone'], None)
        out_tir = self.forward_head_tir_TTT(aux_dict['xi_backbone'], None)
        out.update(aux_dict)
        out['backbone_feat'] = x
        out['rgb'] = out_rgb
        out['tir'] = out_tir
        # sc_map = torch.cat((out_rgb['score_map'].flatten(1), out['score_map'].flatten(1)), dim=1)
        # sc_map = torch.cat((out['score_map'].flatten(1), out_rgb['score_map'].flatten(1), out_tir['score_map'].flatten(1)), dim=1)
        # print( sc_map.shape)
        # print("cat_feature_ori", cat_feature_ori.shape) # 3, 960, 768
        # exit()
        # out['t_pred'] = self.t_modality_pred(cat_feature_ori)
        # out['t_pred'] = self.modality_pred_TTT(sc_map)
        # print("t_pred", out['t_pred'].shape)
        # exit()
        return out




    def forward_head(self, cat_feature, gt_score_map=None):
        """
        cat_feature: output embeddings of the backbone, it can be (HW1+HW2, B, C) or (HW2, B, C)
        """
        enc_opt = cat_feature[:, -self.feat_len_s:]  # encoder output for the search region (B, HW, C)
        opt = (enc_opt.unsqueeze(-1)).permute((0, 3, 2, 1)).contiguous()
        bs, Nq, C, HW = opt.size()
        opt_feat = opt.view(-1, C, self.feat_sz_s, self.feat_sz_s) #torch.Size([1, 768, 16, 16])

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


    def forward_head_rgb_TTT(self, cat_feature, gt_score_map=None):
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
            pred_box, score_map = self.box_head_rgb_TTT(opt_feat, True)
            outputs_coord = box_xyxy_to_cxcywh(pred_box)
            outputs_coord_new = outputs_coord.view(bs, Nq, 4)
            out = {'pred_boxes': outputs_coord_new,
                   'score_map': score_map,
                   }
            return out

        elif self.head_type == "CENTER":
            # run the center head
            score_map_ctr, bbox, size_map, offset_map = self.box_head_rgb_TTT(opt_feat, gt_score_map)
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


    def forward_head_tir_TTT(self, cat_feature, gt_score_map=None):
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
            pred_box, score_map = self.box_head_tir_TTT(opt_feat, True)
            outputs_coord = box_xyxy_to_cxcywh(pred_box)
            outputs_coord_new = outputs_coord.view(bs, Nq, 4)
            out = {'pred_boxes': outputs_coord_new,
                   'score_map': score_map,
                   }
            return out

        elif self.head_type == "CENTER":
            # run the center head
            score_map_ctr, bbox, size_map, offset_map = self.box_head_tir_TTT(opt_feat, gt_score_map)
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
        



def build_batrack(cfg, local_rank=0, training=True):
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
        backbone_1 = vit_base_patch16_224_x(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
                                           ce_loc=cfg.MODEL.BACKBONE.CE_LOC,
                                           ce_keep_ratio=cfg.MODEL.BACKBONE.CE_KEEP_RATIO,
                                           search_size=to_2tuple(cfg.DATA.SEARCH.SIZE),
                                           template_size=to_2tuple(cfg.DATA.TEMPLATE.SIZE),
                                           new_patch_size=cfg.MODEL.BACKBONE.STRIDE,
                                           adapter_type=cfg.TRAIN.PROMPT.TYPE
                                           )
        backbone_2 = vit_base_patch16_224_x(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE,
                                           ce_loc=cfg.MODEL.BACKBONE.CE_LOC,
                                           ce_keep_ratio=cfg.MODEL.BACKBONE.CE_KEEP_RATIO,
                                           search_size=to_2tuple(cfg.DATA.SEARCH.SIZE),
                                           template_size=to_2tuple(cfg.DATA.TEMPLATE.SIZE),
                                           new_patch_size=cfg.MODEL.BACKBONE.STRIDE,
                                           adapter_type=cfg.TRAIN.PROMPT.TYPE
                                           )
        hidden_dim = backbone_1.embed_dim
        patch_start_index = 1

    else:
        raise NotImplementedError
    """For adapter no need, because we have OSTrack as initialization"""
    # backbone.finetune_track(cfg=cfg, patch_start_index=patch_start_index)

    box_head = build_box_head(cfg, hidden_dim)
    box_head_rgb_TTT = build_box_head(cfg, hidden_dim)
    box_head_tir_TTT = build_box_head(cfg, hidden_dim)
    model = BATrack(
        backbone_1,
        backbone_2,
        box_head,
        box_head_rgb_TTT,
        box_head_tir_TTT,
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
                    k_rgb = k.replace('box_head', 'box_head_rgb_TTT')
                    param_dict_rgbt[k_rgb] = v
                    k_tir = k.replace('box_head', 'box_head_tir_TTT')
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