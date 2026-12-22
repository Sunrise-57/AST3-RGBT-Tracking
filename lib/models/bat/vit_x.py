import math
import logging
import pdb
from functools import partial
from collections import OrderedDict
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F

from timm.models.layers import to_2tuple

from lib.models.layers.patch_embed import PatchEmbed
from .utils import combine_tokens, recover_tokens, token2feature, feature2token
from .vit import VisionTransformer, Block, Attention, CrossAttnMLP
from ..layers.attn_blocks import CEBlock, candidate_elimination_adapter

from ..layers.attn_adapt_blocks import CEABlock   ##BAT 
from ..layers.dualstream_attn_blocks import DSBlock ## Dual Stream without adapter

_logger = logging.getLogger(__name__)



class VisionTransformerCE(VisionTransformer):
    """ Vision Transformer with candidate elimination (CE) module

    A PyTorch impl of : `An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale`
        - https://arxiv.org/abs/2010.11929

    Includes distillation token & head support for `DeiT: Data-efficient Image Transformers`
        - https://arxiv.org/abs/2012.12877
    """

    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=True, representation_size=None, distilled=False,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., embed_layer=PatchEmbed, norm_layer=None,
                 act_layer=None, weight_init='', ce_loc=None, ce_keep_ratio=None, search_size=None, template_size=None,
                 new_patch_size=None, adapter_type=None):
        """
        Args:
            img_size (int, tuple): input image size
            patch_size (int, tuple): patch size
            in_chans (int): number of input channels
            num_classes (int): number of classes for classification head
            embed_dim (int): embedding dimension
            depth (int): depth of transformer
            num_heads (int): number of attention heads
            mlp_ratio (int): ratio of mlp hidden dim to embedding dim
            qkv_bias (bool): enable bias for qkv if True
            representation_size (Optional[int]): enable and set representation layer (pre-logits) to this value if set
            distilled (bool): model includes a distillation token and head as in DeiT models
            drop_rate (float): dropout rate
            attn_drop_rate (float): attention dropout rate
            drop_path_rate (float): stochastic depth rate
            embed_layer (nn.Module): patch embedding layer
            norm_layer: (nn.Module): normalization layer
            weight_init: (str): weight init scheme
            new_patch_size: backbone stride
        """
        super().__init__()
        if isinstance(img_size, tuple):
            self.img_size = img_size
        else:
            self.img_size = to_2tuple(img_size)
        self.patch_size = patch_size
        self.in_chans = in_chans

        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        self.num_tokens = 2 if distilled else 1
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        act_layer = act_layer or nn.GELU

        self.patch_embed = embed_layer(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.dist_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if distilled else None
        # self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + self.num_tokens, embed_dim)) # it's redundant
        self.pos_drop = nn.Dropout(p=drop_rate)

        
        H, W = search_size
        new_P_H, new_P_W = H // new_patch_size, W // new_patch_size
        self.num_patches_search=new_P_H * new_P_W
        H, W = template_size
        new_P_H, new_P_W = H // new_patch_size, W // new_patch_size
        self.num_patches_template=new_P_H * new_P_W
        """add here, no need use backbone.finetune_track """     #
        self.pos_embed_z = nn.Parameter(torch.zeros(1, self.num_patches_template, embed_dim))
        self.pos_embed_x = nn.Parameter(torch.zeros(1, self.num_patches_search, embed_dim))

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        blocks = []
        for i in range(depth):
            if i < 20:
                blocks.append(
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, drop=drop_rate,
                attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer, act_layer=act_layer)
                )
        
        self.blocks = nn.Sequential(*blocks)       
        self.norm = norm_layer(embed_dim)
        
        # ===== 交叉注意力模块 (模板-搜索) =====
        # 模态内：RGB / DTE
        self.TTT_cross_intra_rgb = CrossAttnMLP(
            dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias, attn_drop=attn_drop_rate, proj_drop=drop_rate,
            drop_path=0., act_layer=act_layer, norm_layer=norm_layer
        )
        self.TTT_cross_intra_dte = CrossAttnMLP(
            dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias, attn_drop=attn_drop_rate, proj_drop=drop_rate,
            drop_path=0., act_layer=act_layer, norm_layer=norm_layer
        )

        # 模态间：RGB 搜索 ↔ DTE 模板
        self.TTT_cross_inter_rgb2dte = CrossAttnMLP(
            dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias, attn_drop=attn_drop_rate, proj_drop=drop_rate,
            drop_path=0., act_layer=act_layer, norm_layer=norm_layer
        )
        self.TTT_cross_inter_dte2rgb = CrossAttnMLP(
            dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias, attn_drop=attn_drop_rate, proj_drop=drop_rate,
            drop_path=0., act_layer=act_layer, norm_layer=norm_layer
        )
        self.init_weights(weight_init)
       

    def forward_features(self, z, x, mask_z=None, mask_x=None):

        B, H, W = x.shape[0], x.shape[2], x.shape[3]
        # rgb_img
        x_rgb = x[:, :3, :, :]
        z_rgb = z[:, :3, :, :]
        # depth thermal event images
        x_dte = x[:, 3:, :, :]
        z_dte = z[:, 3:, :, :]
        # overwrite x & z
        x, z = x_rgb, z_rgb
        xi, zi = x_dte, z_dte

        #print("input x",x.size())

        z = self.patch_embed(z)
        x = self.patch_embed(x)
        #print("after patch_embed x",x.size())
        xi = self.patch_embed(xi)
        zi = self.patch_embed(zi)

        z += self.pos_embed_z
        x += self.pos_embed_x

        zi += self.pos_embed_z
        xi += self.pos_embed_x

        if self.add_sep_seg:
            x += self.search_segment_pos_embed
            z += self.template_segment_pos_embed
            xi += self.search_segment_pos_embed      #//////////////////////////////////////////////////////////////////
            zi += self.template_segment_pos_embed
        #print(x.shape) #[Batch size, 256, 768]
        
        x = combine_tokens(z, x, mode=self.cat_mode)  ##[Batch size, 320, 768]
        #print("after cat",x.shape)
        xi = combine_tokens(zi, xi, mode=self.cat_mode)

        x = self.pos_drop(x)
        xi = self.pos_drop(xi)

        for i, blk in enumerate(self.blocks):
            x = blk(x)
            xi = blk(xi)
        T_rgb = x[:,:64,:]  # remove cls token
        T_dte = xi[:,:64,:]
        S_rgb = x[:,64:,:]
        S_dte = xi[:,64:,:]
         # ===== 模态内 交叉注意力：用模板增强搜索区域 =====
        # Search 作为 Query，Template 作为 Key/Value
        S_rgb_intra_enh, attn_intra_rgb = self.TTT_cross_intra_rgb(
            S_rgb, T_rgb, return_attention=True
        )  # S_rgb_intra_enh: [B, Ns, C]; attn_intra_rgb: [B, heads, Ns, Nt]

        S_dte_intra_enh, attn_intra_dte = self.TTT_cross_intra_dte(
            S_dte, T_dte, return_attention=True
        )

        # ===== 模态间 交叉注意力：跨模态模板-搜索 =====
        # RGB 搜索 attend 到 DTE 模板
        S_rgb_inter_enh, attn_cross_rgb2dte = self.TTT_cross_inter_rgb2dte(
            S_rgb, T_dte, return_attention=True
        )
        # DTE 搜索 attend 到 RGB 模板
        S_dte_inter_enh, attn_cross_dte2rgb = self.TTT_cross_inter_dte2rgb(
            S_dte, T_rgb, return_attention=True
        )
        # print("attn_cross_dte2rgb", attn_cross_dte2rgb.shape)  # [B, heads, Ns, Nt]
        # print("attn_cross_rgb2dte", attn_cross_rgb2dte.shape)  # [B, heads, Ns, Nt]
        # #attn_cross_dte2rgb torch.Size([1, 12, 256, 64])
        # # attn_cross_rgb2dte torch.Size([1, 12, 256, 64])
        
        x = self.norm(x)
        xi = self.norm(xi)
        x_backbone = x
        xi_backbone = xi

        x = x + xi

        aux_dict = {
            # "attn": attn,
            "x_backbone": x_backbone,
            "xi_backbone": xi_backbone,
            # 模态内模板-搜索交叉注意力 (增强搜索)
            # [B, heads, Ns, Nt]
            "attn_intra_rgb": attn_intra_rgb,
            "attn_intra_dte": attn_intra_dte,

            # 模态间模板-搜索交叉注意力
            # [B, heads, Ns, Nt]
            "attn_cross_rgb2dte": attn_cross_rgb2dte,
            "attn_cross_dte2rgb": attn_cross_dte2rgb,
        }

        return x, aux_dict

    def forward(self, z, x, return_last_attn=False):

        x, aux_dict = self.forward_features(z, x)

        return x, aux_dict


def _create_vision_transformer(pretrained=False, **kwargs):
    model = VisionTransformerCE(**kwargs)

    if pretrained:
        if 'npz' in pretrained:
            model.load_pretrained(pretrained, prefix='')
        else:
            checkpoint = torch.load(pretrained, map_location="cpu")
            missing_keys, unexpected_keys = model.load_state_dict(checkpoint["net"], strict=False)
            print('Load pretrained OSTrack from: ' + pretrained)
            print(f"missing_keys: {missing_keys}")
            print(f"unexpected_keys: {unexpected_keys}")

    return model


def vit_base_patch16_224_ce_adapter(pretrained=False, **kwargs):
    """ ViT-Base model (ViT-B/16) from original paper (https://arxiv.org/abs/2010.11929).
    """
    model_kwargs = dict(
        patch_size=16, embed_dim=768, depth=12, num_heads=12, **kwargs)
    model = _create_vision_transformer(pretrained=pretrained, **model_kwargs)
    return model


def vit_large_patch16_224_ce_adapter(pretrained=False, **kwargs):
    """ ViT-Large model (ViT-L/16) from original paper (https://arxiv.org/abs/2010.11929).
    """
    model_kwargs = dict(
        patch_size=16, embed_dim=1024, depth=24, num_heads=16, **kwargs)
    model = _create_vision_transformer(pretrained=pretrained, **model_kwargs)
    return model
# vit_target_mse
import math
import logging
import pdb
from functools import partial
from collections import OrderedDict
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F

from timm.models.layers import to_2tuple

from lib.models.layers.patch_embed import PatchEmbed
from .utils import combine_tokens, recover_tokens, token2feature, feature2token
from .vit import VisionTransformer, Block, Attention, CrossAttnMLP
from ..layers.attn_blocks import CEBlock, candidate_elimination_adapter

from ..layers.attn_adapt_blocks import CEABlock   ##BAT 
from ..layers.dualstream_attn_blocks import DSBlock ## Dual Stream without adapter

_logger = logging.getLogger(__name__)



class VisionTransformerCE(VisionTransformer):
    """ Vision Transformer with candidate elimination (CE) module

    A PyTorch impl of : `An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale`
        - https://arxiv.org/abs/2010.11929

    Includes distillation token & head support for `DeiT: Data-efficient Image Transformers`
        - https://arxiv.org/abs/2012.12877
    """

    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=True, representation_size=None, distilled=False,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., embed_layer=PatchEmbed, norm_layer=None,
                 act_layer=None, weight_init='', ce_loc=None, ce_keep_ratio=None, search_size=None, template_size=None,
                 new_patch_size=None, adapter_type=None):
        """
        Args:
            img_size (int, tuple): input image size
            patch_size (int, tuple): patch size
            in_chans (int): number of input channels
            num_classes (int): number of classes for classification head
            embed_dim (int): embedding dimension
            depth (int): depth of transformer
            num_heads (int): number of attention heads
            mlp_ratio (int): ratio of mlp hidden dim to embedding dim
            qkv_bias (bool): enable bias for qkv if True
            representation_size (Optional[int]): enable and set representation layer (pre-logits) to this value if set
            distilled (bool): model includes a distillation token and head as in DeiT models
            drop_rate (float): dropout rate
            attn_drop_rate (float): attention dropout rate
            drop_path_rate (float): stochastic depth rate
            embed_layer (nn.Module): patch embedding layer
            norm_layer: (nn.Module): normalization layer
            weight_init: (str): weight init scheme
            new_patch_size: backbone stride
        """
        super().__init__()
        if isinstance(img_size, tuple):
            self.img_size = img_size
        else:
            self.img_size = to_2tuple(img_size)
        self.patch_size = patch_size
        self.in_chans = in_chans

        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        self.num_tokens = 2 if distilled else 1
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        act_layer = act_layer or nn.GELU

        self.patch_embed = embed_layer(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.dist_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if distilled else None
        # self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + self.num_tokens, embed_dim)) # it's redundant
        self.pos_drop = nn.Dropout(p=drop_rate)

        
        H, W = search_size
        new_P_H, new_P_W = H // new_patch_size, W // new_patch_size
        self.num_patches_search=new_P_H * new_P_W
        H, W = template_size
        new_P_H, new_P_W = H // new_patch_size, W // new_patch_size
        self.num_patches_template=new_P_H * new_P_W
        """add here, no need use backbone.finetune_track """     #
        self.pos_embed_z = nn.Parameter(torch.zeros(1, self.num_patches_template, embed_dim))
        self.pos_embed_x = nn.Parameter(torch.zeros(1, self.num_patches_search, embed_dim))

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        blocks = []
        for i in range(depth):
            if i < 20:
                blocks.append(
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, drop=drop_rate,
                attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer, act_layer=act_layer)
                )
        
        self.blocks = nn.Sequential(*blocks)       
        self.norm = norm_layer(embed_dim)
        # # self.modality_pred_TTT = nn.Sequential(
        # #     nn.Linear(768, 256)
        # # )
        # # self.modality_pred_TTT_2 = nn.Sequential(
        # # nn.Linear(256 * 256, 2)
        # # )

        # self.modality_pred_TTT = nn.Sequential(
        #     nn.Linear(768, 1024),
        #     nn.ReLU(),
        #     nn.Linear(1024, 512),
        #     nn.ReLU(),
        #     nn.Linear(512, 256)
        # )
        # self.modality_pred_TTT_2 = nn.Sequential(
        # nn.Linear(256 * 320, 1024),
        # nn.ReLU(),
        # nn.Linear(1024, 1024),
        # nn.ReLU(),
        # nn.Linear(1024, 3)
        # )
        # self.t_corr_TTT = nn.Sequential(
        #     nn.Linear(768, 768)
        # )
        # self.s_corr_TTT = nn.Sequential(
        #     nn.Linear(768, 768)
        # )
        # self.si_corr_TTT = nn.Sequential(
        #     nn.Linear(768, 768)
        # )
        # self.sf_corr_TTT = nn.Sequential(
        #     nn.Linear(768, 768)
        # )
        # self.pred_corr_TTT = nn.Sequential(
        #     nn.Linear(256*3, 1024),
        #     nn.ReLU(),
        #     nn.Linear(1024, 256),
        #     nn.ReLU(),
        #     nn.Linear(256, 3)
        # ) 


        # self.modality_pred_TTT = nn.Sequential(
        #     nn.LayerNorm(768),
        #     nn.Linear(768, 256),
        #     nn.GELU(),
        #     nn.Dropout(0.1)
        # )
        # self.modality_pred_TTT_2 = nn.Sequential(
        #     nn.Linear(512, 128),   # 如果用 mean+max
        #     nn.GELU(),
        #     nn.Dropout(0.1),
        #     nn.Linear(128, 3)
        # )

    #   (0): Linear(in_features=81920, out_features=1024, bias=True)
    #   (1): ReLU()
    #   (2): Linear(in_features=1024, out_features=1024, bias=True)
    #   (3): ReLU()
    #   (4): Linear(in_features=1024, out_features=3, bias=True)
        
        self.init_weights(weight_init)
       

    def forward_features(self, z, x, mask_z=None, mask_x=None, inference=False):
        if inference == False:
            # overwrite z
            # z = z['init_t']
            B, H, W = x.shape[0], x.shape[2], x.shape[3]
            # rgb_img
            x_rgb = x[:, :3, :, :]
            z_rgb = z[:, :3, :, :]
            # depth thermal event images
            x_dte = x[:, 3:, :, :]
            z_dte = z[:, 3:, :, :]
            # overwrite x & z
            x, z = x_rgb, z_rgb
            xi, zi = x_dte, z_dte
            #print("input x",x.size())
            z = self.patch_embed(z)
            x = self.patch_embed(x)
            #print("after patch_embed x",x.size())
            xi = self.patch_embed(xi)
            zi = self.patch_embed(zi)

            z += self.pos_embed_z
            x += self.pos_embed_x

            zi += self.pos_embed_z
            xi += self.pos_embed_x

            if self.add_sep_seg:
                x += self.search_segment_pos_embed
                z += self.template_segment_pos_embed
                xi += self.search_segment_pos_embed      #//////////////////////////////////////////////////////////////////
                zi += self.template_segment_pos_embed
            #print(x.shape) #[Batch size, 256, 768]
            x = combine_tokens(z, x, mode=self.cat_mode)  ##[Batch size, 320, 768]
            xi = combine_tokens(zi, xi, mode=self.cat_mode)
        elif inference == True:
            B, H, W = x.shape[0], x.shape[2], x.shape[3]
            # rgb_img
            x_rgb = x[:, :3, :, :]
            z_rgb_1 = z['init_t'][:, :3, :, :]
            z_rgb_2 = z['dy_t'][:, :3, :, :]
            # depth thermal event images
            x_dte = x[:, 3:, :, :]
            z_dte_1 = z["init_t"][:, 3:, :, :]
            z_dte_2 = z['dy_t'][:, 3:, :, :]
            # overwrite x & z
            x, z_1 = x_rgb, z_rgb_1
            z_2 = z_rgb_2
            xi, zi_1 = x_dte, z_dte_1
            zi_2 = z_dte_2
            #print("input x",x.size())
            z_1 = self.patch_embed(z_1)
            z_2 = self.patch_embed(z_2)
            x = self.patch_embed(x)
            #print("after patch_embed x",x.size())
            xi = self.patch_embed(xi)
            zi_1 = self.patch_embed(zi_1)
            zi_2 = self.patch_embed(zi_2)

            z_1 += self.pos_embed_z
            z_2 += self.pos_embed_z
            x += self.pos_embed_x

            zi_1 += self.pos_embed_z
            zi_2 += self.pos_embed_z
            xi += self.pos_embed_x

            if self.add_sep_seg:
                x += self.search_segment_pos_embed
                xi += self.search_segment_pos_embed
                z_1 += self.template_segment_pos_embed
                zi_1 += self.template_segment_pos_embed
                z_2 += self.template_segment_pos_embed
                zi_2 += self.template_segment_pos_embed
            #print(x.shape) #[Batch size, 256, 768]
            z_1 = combine_tokens(z_1, z_2, mode=self.cat_mode)
            zi_1 = combine_tokens(zi_1, zi_2, mode=self.cat_mode)
            x = combine_tokens(z_1, x, mode=self.cat_mode)  ##[Batch size, 320, 768]
            xi = combine_tokens(zi_1, xi, mode=self.cat_mode)
            
        x = self.pos_drop(x)
        xi = self.pos_drop(xi)

        for i, blk in enumerate(self.blocks):
            x = blk(x)
            xi = blk(xi)
        
        x = self.norm(x)
        xi = self.norm(xi)

        x_backbone = x
        xi_backbone = xi
        x = x + xi
        aux_dict = {
            "x_backbone": x_backbone,
            "xi_backbone": xi_backbone,
        }

        return x, aux_dict

    def forward(self, z, x, x_mask=None, inference=False):

        x, aux_dict = self.forward_features(z, x, inference=inference)

        return x, aux_dict
    

class VisionTransformer_two_b(VisionTransformer):
    """ Vision Transformer with candidate elimination (CE) module

    A PyTorch impl of : `An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale`
        - https://arxiv.org/abs/2010.11929

    Includes distillation token & head support for `DeiT: Data-efficient Image Transformers`
        - https://arxiv.org/abs/2012.12877
    """

    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=True, representation_size=None, distilled=False,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., embed_layer=PatchEmbed, norm_layer=None,
                 act_layer=None, weight_init='', ce_loc=None, ce_keep_ratio=None, search_size=None, template_size=None,
                 new_patch_size=None, adapter_type=None):
        """
        Args:
            img_size (int, tuple): input image size
            patch_size (int, tuple): patch size
            in_chans (int): number of input channels
            num_classes (int): number of classes for classification head
            embed_dim (int): embedding dimension
            depth (int): depth of transformer
            num_heads (int): number of attention heads
            mlp_ratio (int): ratio of mlp hidden dim to embedding dim
            qkv_bias (bool): enable bias for qkv if True
            representation_size (Optional[int]): enable and set representation layer (pre-logits) to this value if set
            distilled (bool): model includes a distillation token and head as in DeiT models
            drop_rate (float): dropout rate
            attn_drop_rate (float): attention dropout rate
            drop_path_rate (float): stochastic depth rate
            embed_layer (nn.Module): patch embedding layer
            norm_layer: (nn.Module): normalization layer
            weight_init: (str): weight init scheme
            new_patch_size: backbone stride
        """
        super().__init__()
        if isinstance(img_size, tuple):
            self.img_size = img_size
        else:
            self.img_size = to_2tuple(img_size)
        self.patch_size = patch_size
        self.in_chans = in_chans

        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        self.num_tokens = 2 if distilled else 1
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        act_layer = act_layer or nn.GELU

        self.patch_embed = embed_layer(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.dist_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if distilled else None
        # self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + self.num_tokens, embed_dim)) # it's redundant
        self.pos_drop = nn.Dropout(p=drop_rate)

        
        H, W = search_size
        new_P_H, new_P_W = H // new_patch_size, W // new_patch_size
        self.num_patches_search=new_P_H * new_P_W
        H, W = template_size
        new_P_H, new_P_W = H // new_patch_size, W // new_patch_size
        self.num_patches_template=new_P_H * new_P_W
        """add here, no need use backbone.finetune_track """     #
        self.pos_embed_z = nn.Parameter(torch.zeros(1, self.num_patches_template, embed_dim))
        self.pos_embed_x = nn.Parameter(torch.zeros(1, self.num_patches_search, embed_dim))

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        blocks = []
        for i in range(depth):
            if i < 20:
                blocks.append(
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, drop=drop_rate,
                attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer, act_layer=act_layer)
                )
        
        self.blocks = nn.Sequential(*blocks)       
        self.norm = norm_layer(embed_dim)
        self.init_weights(weight_init)
       

    def forward_features(self, z, x):
        # overwrite z
        B, H, W = x.shape[0], x.shape[2], x.shape[3]
        #print("input x",x.size())
        z = self.patch_embed(z)
        x = self.patch_embed(x)

        z += self.pos_embed_z
        x += self.pos_embed_x

        if self.add_sep_seg:
            x += self.search_segment_pos_embed
            z += self.template_segment_pos_embed

        #print(x.shape) #[Batch size, 256, 768]
        x = combine_tokens(z, x, mode=self.cat_mode)  ##[Batch size, 320, 768]

        x = self.pos_drop(x)

        for i, blk in enumerate(self.blocks):
            x = blk(x)
        
        x = self.norm(x)

        return x

    def forward(self, z, x):

        x = self.forward_features(z, x)

        return x

def _create_vision_transformer(pretrained=False, **kwargs):
    model = VisionTransformerCE(**kwargs)

    if pretrained:
        if 'npz' in pretrained:
            model.load_pretrained(pretrained, prefix='')
        else:
            checkpoint = torch.load(pretrained, map_location="cpu")
            missing_keys, unexpected_keys = model.load_state_dict(checkpoint["net"], strict=False)
            print('Load pretrained OSTrack from: ' + pretrained)
            print(f"missing_keys: {missing_keys}")
            print(f"unexpected_keys: {unexpected_keys}")

    return model

def _create_vision_transformer_two_b(pretrained=False, **kwargs):
    model = VisionTransformer_two_b(**kwargs)

    if pretrained:
        if 'npz' in pretrained:
            model.load_pretrained(pretrained, prefix='')
        else:
            checkpoint = torch.load(pretrained, map_location="cpu")
            missing_keys, unexpected_keys = model.load_state_dict(checkpoint["net"], strict=False)
            print('Load pretrained OSTrack from: ' + pretrained)
            print(f"missing_keys: {missing_keys}")
            print(f"unexpected_keys: {unexpected_keys}")

    return model

def vit_base_patch16_224_ce_adapter(pretrained=False, **kwargs):
    """ ViT-Base model (ViT-B/16) from original paper (https://arxiv.org/abs/2010.11929).
    """
    model_kwargs = dict(
        patch_size=16, embed_dim=768, depth=12, num_heads=12, **kwargs)
    model = _create_vision_transformer(pretrained=pretrained, **model_kwargs)
    return model

def vit_base_patch16_224_two_b(pretrained=False, **kwargs):
    """ ViT-Base model (ViT-B/16) from original paper (https://arxiv.org/abs/2010.11929).
    """
    model_kwargs = dict(
        patch_size=16, embed_dim=768, depth=12, num_heads=12, **kwargs)
    model = _create_vision_transformer_two_b(pretrained=pretrained, **model_kwargs)
    return model


def vit_large_patch16_224_ce_adapter(pretrained=False, **kwargs):
    """ ViT-Large model (ViT-L/16) from original paper (https://arxiv.org/abs/2010.11929).
    """
    model_kwargs = dict(
        patch_size=16, embed_dim=1024, depth=24, num_heads=16, **kwargs)
    model = _create_vision_transformer(pretrained=pretrained, **model_kwargs)
    return model
