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
from lib.utils.heapmap_utils import generate_heatmap
import lib.train.data.processing_utils as prutils
import cv2 as cv
import torchvision.utils as vutils
import lib.train.data.transforms as tfm
from torchvision.ops import generalized_box_iou
from lib.utils.box_ops import giou_loss


class BATTrack(BaseTracker):
    """
    MaxScore-only dynamic-template tracker.

    Changes relative to the CG3T/TTT version:
    1) remove first-frame supervised initialization fine-tuning;
    2) remove test-time training / CGA parameter update;
    3) remove PE-based RGB/TIR routing and template queues;
    4) if the fused RGBT max score is higher than TEMPLATE_UPDATE_SCORE_THR,
       update the whole dynamic template immediately with the current RGBT prediction.
    """

    def __init__(self, params, update_frames=1, update_lr=0.0, top_k_ratio=0.1,
                 update_lr_init=0.0, template_update_score_thr=0.65,
                 template_update_interval=1, template_vis_dir=None):
        super(BATTrack, self).__init__(params)

        network = build_batrack_two_b(params.cfg, training=False)
        misskey, unexpectkey = network.load_state_dict(
            torch.load(self.params.checkpoint, map_location='cpu')['net'], strict=False
        )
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
        self.output_window = hann2d(torch.tensor([self.feat_sz, self.feat_sz]).long(), centered=True).cuda()

        if getattr(params, 'debug', None) is None:
            setattr(params, 'debug', 0)
        self.debug = params.debug
        self.frame_id = 0
        self.save_all_boxes = params.save_all_boxes

        # Kept only for interface compatibility with existing test scripts.
        self.batch_size = update_frames
        self.lr = update_lr
        self.lr_init = update_lr_init
        self.top_k_ratio = top_k_ratio
        self.template_update_interval = max(1, int(template_update_interval))

        # Only this threshold controls dynamic-template update.
        self.template_update_score_thr = float(template_update_score_thr)
        self.template_vis_dir = template_vis_dir

        if self.template_vis_dir is not None:
            os.makedirs(self.template_vis_dir, exist_ok=True)

        self.template_vis_meta = {
            'rgbt': {
                'first_saved': False, 'first_frame': None, 'last_frame': None,
                'first_score': None, 'last_score': None,
                'first_bbox': None, 'last_bbox': None
            },
            'rgb': {
                'first_saved': False, 'first_frame': None, 'last_frame': None,
                'first_score': None, 'last_score': None,
                'first_bbox': None, 'last_bbox': None
            },
            'tir': {
                'first_saved': False, 'first_frame': None, 'last_frame': None,
                'first_score': None, 'last_score': None,
                'first_bbox': None, 'last_bbox': None
            },
        }

        self.modality = 'rgbt'
        print('[MaxScore-DT] initialized | no init fine-tuning | no TTT | '
              f'template score threshold: {self.template_update_score_thr} | '
              'dynamic template is updated immediately when max-score gate passes.')

    def initialize(self, image, info: dict):
        """
        Initialization without first-frame fine-tuning.
        The initial template is copied to the dynamic template.
        """
        z_patch_arr, resize_factor, z_amask_arr = sample_target(
            image, info['init_bbox'], self.params.template_factor, output_sz=self.params.template_size
        )
        template = self.preprocessor.process(z_patch_arr)

        self.state = info['init_bbox']
        self.state_rgbt = info['init_bbox']
        self.state_rgb = info['init_bbox']
        self.state_tir = info['init_bbox']

        with torch.no_grad():
            self.z_init_tensor = template.detach().clone()
            self.z_dynamic_tensor = template.detach().clone()
            self.z_tensor = {
                'init_t': self.z_init_tensor,
                'dy_t': self.z_dynamic_tensor
            }

        self.box_mask_z = None
        self.frame_id = 0

        if self.save_all_boxes:
            all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
            return {"all_boxes": all_boxes_save}

    def track(self, image, info: dict = None):
        """
        Track with fixed network parameters. No gradient is constructed.
        Dynamic template is updated only by the fused RGBT max-score gate.
        """
        self.network.eval()
        H, W, _ = image.shape
        self.frame_id += 1

        x_patch_arr, resize_factor, x_amask_arr = sample_target(
            image, self.state, self.params.search_factor, output_sz=self.params.search_size
        )
        search = self.preprocessor.process(x_patch_arr)

        with torch.no_grad():
            out_dict = self.network.forward(template=self.z_tensor, search=search)

            # ------------------- fused RGBT final prediction -------------------
            pred_score_map = out_dict['score_map']
            response = self.output_window * pred_score_map
            pred_boxes, best_score = self.network.box_head.cal_bbox(
                response, out_dict['size_map'], out_dict['offset_map'], return_score=True
            )
            max_score = best_score[0][0].item()
            max_score_rgbt_template = float(response.detach().max().item())

            pred_boxes = pred_boxes.view(-1, 4)
            pred_box = (pred_boxes.mean(dim=0) * self.params.search_size / resize_factor).tolist()
            self.state_rgbt = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)
            self.state = self.state_rgbt

            # Optional single-modal predictions are kept for compatibility/debug only.
            if 'rgb' in out_dict:
                pred_score_map_rgb = out_dict['rgb']['score_map']
                response_rgb = self.output_window * pred_score_map_rgb
                pred_boxes_rgb, best_score_rgb = self.network.box_head.cal_bbox(
                    response_rgb, out_dict['rgb']['size_map'], out_dict['rgb']['offset_map'], return_score=True
                )
                pred_boxes_rgb = pred_boxes_rgb.view(-1, 4)
                pred_box_rgb = (pred_boxes_rgb.mean(dim=0) * self.params.search_size / resize_factor).tolist()
                self.state_rgb = clip_box(self.map_box_back(pred_box_rgb, resize_factor), H, W, margin=10)

            if 'tir' in out_dict:
                pred_score_map_tir = out_dict['tir']['score_map']
                response_tir = self.output_window * pred_score_map_tir
                pred_boxes_tir, best_score_tir = self.network.box_head.cal_bbox(
                    response_tir, out_dict['tir']['size_map'], out_dict['tir']['offset_map'], return_score=True
                )
                pred_boxes_tir = pred_boxes_tir.view(-1, 4)
                pred_box_tir = (pred_boxes_tir.mean(dim=0) * self.params.search_size / resize_factor).tolist()
                self.state_tir = clip_box(self.map_box_back(pred_box_tir, resize_factor), H, W, margin=10)

            # ------------------- MaxScore-only full dynamic-template update -------------------
            # No PE routing, no queues, no periodic interval. If the fused RGBT score is high,
            # update the whole RGBT dynamic template using the current fused prediction box.
            if max_score_rgbt_template >= self.template_update_score_thr:
                self.update_dynamic_template_by_maxscore(
                    image=image,
                    crop_box=self.state_rgbt,
                    score_value=max_score_rgbt_template,
                )

        self.modality = 'rgbt'

        if self.debug == 1:
            x1, y1, w, h = self.state
            image_BGR = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2BGR)
            cv2.rectangle(image_BGR, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)),
                          color=(0, 0, 255), thickness=2)
            cv2.putText(image_BGR, 'max_score:' + str(round(max_score, 3)), (40, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.imshow('debug_vis', image_BGR)
            cv2.waitKey(1)

        if self.save_all_boxes:
            all_boxes = self.map_box_back_batch(pred_boxes * self.params.search_size / resize_factor, resize_factor)
            all_boxes_save = all_boxes.view(-1).tolist()
            return {"target_bbox": self.state,
                    "all_boxes": all_boxes_save,
                    "best_score": max_score,
                    "pred_argmax": "rgbt"}
        else:
            return {"target_bbox": self.state,
                    "best_score": max_score,
                    "pred_argmax": "rgbt"}

    def update_dynamic_template_by_maxscore(self, image, crop_box, score_value=None):
        """
        Full dynamic-template update:
        - crop one RGBT template using the fused final prediction box;
        - replace the whole dynamic template tensor;
        - save RGB/TIR/RGBT visual crops when template_vis_dir is provided.
        """
        if crop_box is None:
            return
        with torch.no_grad():
            z_patch, _, _ = sample_target(
                image,
                crop_box,
                self.params.template_factor,
                output_sz=self.params.template_size
            )
            z_tensor = self.preprocessor.process(z_patch).detach().clone()
            self.z_dynamic_tensor = z_tensor
            self.z_tensor = {
                'init_t': self.z_init_tensor,
                'dy_t': self.z_dynamic_tensor
            }

        self._save_dynamic_template_crop(
            z_patch, modality='rgbt', frame_id=self.frame_id,
            bbox=crop_box, score_value=score_value
        )
        self._save_dynamic_template_crop(
            z_patch, modality='rgb', frame_id=self.frame_id,
            bbox=crop_box, score_value=score_value
        )
        self._save_dynamic_template_crop(
            z_patch, modality='tir', frame_id=self.frame_id,
            bbox=crop_box, score_value=score_value
        )

    def _template_patch_to_uint8(self, patch, modality: str):
        """Convert a sample_target RGBT patch into a saveable image."""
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
                # rgbt summary image: use RGB channels for convenient visualization.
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

    def _save_dynamic_template_crop(self, patch, modality: str, frame_id: int, bbox=None, score_value=None):
        """
        Save only the first and last dynamic-template crops.
        The last file is overwritten at each accepted dynamic-template update.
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

        bbox_list = None if bbox is None else [float(x) for x in bbox]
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

    def _write_template_vis_meta(self):
        if self.template_vis_dir is None:
            return
        meta_path = os.path.join(self.template_vis_dir, 'first_last_template_info.json')
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(self.template_vis_meta, f, indent=2, ensure_ascii=False)

    def map_box_back(self, pred_box: list, resize_factor: float):
        cx_prev = self.state[0] + 0.5 * self.state[2]
        cy_prev = self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]

    def map_box_back_batch(self, pred_box: torch.Tensor, resize_factor: float):
        cx_prev = self.state[0] + 0.5 * self.state[2]
        cy_prev = self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box.unbind(-1)
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return torch.stack([cx_real - 0.5 * w, cy_real - 0.5 * h, w, h], dim=-1)

    def compute_principal_entropy(self, score_map, eps=1e-8):
        """
        Kept only for backward compatibility. Not used in this MaxScore-only variant.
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


def get_tracker_class():
    return BATTrack
