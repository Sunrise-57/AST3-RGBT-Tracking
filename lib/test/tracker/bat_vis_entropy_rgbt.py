import copy
import os
import json
import math

import cv2
import numpy as np
import torch
import torch.nn as nn

from lib.models.bat import build_batrack_two_b
from lib.test.tracker.basetracker import BaseTracker
from lib.test.utils.hann import hann2d
from lib.train.data.processing_utils import sample_target
from lib.test.tracker.data_utils import PreprocessorMM
from lib.utils.box_ops import clip_box, box_xywh_to_xyxy, giou_loss


class BATTrack(BaseTracker):
    """
    Paper-oriented visualization version.

    Visual outputs per frame:
      1) three-branch search region + score map
      2) search region + GT box
      3) search region + score map + GT box
      4) search region + GT heatmap + GT box

    Extra outputs:
      - separate per-modality images
      - combined panels
      - raw score maps (.npy)
      - meta_info.json
    """
    def __init__(self, params,
                 update_frames=1,
                 update_lr=4e-6,
                 top_k_ratio=0.1,
                 vis_save_dir='./paper_visualizations_three_branch',
                 save_interval=1,
                 paper_center_mode='gt',
                 paper_side_mode='gtbox',
                 paper_crop_factor=2.0,
                 min_paper_side=32.0,
                 overwrite=False,
                 tta_mode='entropy_rgbt',
                 entropy_steps=1):
        super(BATTrack, self).__init__(params)

        network = build_batrack_two_b(params.cfg, training=False)
        misskey, unexpectkey = network.load_state_dict(
            torch.load(self.params.checkpoint, map_location='cpu')['net'], strict=False
        )
        print('Missing keys:', misskey)
        print('Unexpected keys:', unexpectkey)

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

        # TTT settings
        self.batch_size = update_frames
        self.lr = update_lr
        self.top_k_ratio = top_k_ratio
        self.consistency_loss = nn.MSELoss()
        self.modality = 'rgbt'

        self.branch_params = {'rgbt': [], 'rgb': [], 'tir': []}
        for name, param in self.network.named_parameters():
            if 'backbone_rgb' in name or 'box_head_rgb' in name:
                self.branch_params['rgb'].append(param)
            elif 'backbone_tir' in name or 'box_head_tir' in name:
                self.branch_params['tir'].append(param)
            else:
                self.branch_params['rgbt'].append(param)

        self.optimizers = {
            'rgbt': torch.optim.AdamW(self.branch_params['rgbt'], lr=self.lr,
                                      weight_decay=params.cfg.TRAIN.WEIGHT_DECAY),
            'rgb': torch.optim.AdamW(self.branch_params['rgb'], lr=self.lr,
                                     weight_decay=params.cfg.TRAIN.WEIGHT_DECAY),
            'tir': torch.optim.AdamW(self.branch_params['tir'], lr=self.lr,
                                     weight_decay=params.cfg.TRAIN.WEIGHT_DECAY),
        }
        print(f'[TTT] initialized | update_frames={self.batch_size} | lr={self.lr} | top_k_ratio={self.top_k_ratio}')

        # visualization settings
        self.save_paper_vis = True
        self.vis_save_dir = vis_save_dir
        self.save_interval = max(1, int(save_interval))
        self.paper_center_mode = paper_center_mode
        self.paper_side_mode = paper_side_mode
        self.paper_crop_factor = float(paper_crop_factor)
        self.min_paper_side = float(min_paper_side)
        self.overwrite = overwrite
        self.tta_mode = tta_mode
        self.entropy_steps = max(1, int(entropy_steps))
        self.seq_name = 'unknown'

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

        if self.save_all_boxes:
            all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
            return {'all_boxes': all_boxes_save}

    def track(self, image, info: dict):
        self.network.eval()
        H, W, _ = image.shape
        self.frame_id += 1

        gt = info.get('gt_bbox', None) if info else None
        prev_state = copy.deepcopy(self.state)

        x_patch_arr, resize_factor, x_amask_arr = sample_target(
            image, self.state, self.params.search_factor, output_sz=self.params.search_size)
        search = self.preprocessor.process(x_patch_arr)

        with torch.enable_grad():
            x_tensor = search
            out_dict = self.network.forward(template=self.z_tensor, search=x_tensor)

        # fused / rgbt
        pred_score_map = out_dict['score_map']
        response = self.output_window * pred_score_map
        pred_boxes, best_score = self.network.box_head.cal_bbox(
            response, out_dict['size_map'], out_dict['offset_map'], return_score=True)
        max_score = best_score[0][0].item()

        # rgb
        pred_score_map_rgb = out_dict['rgb']['score_map']
        response_rgb = self.output_window * pred_score_map_rgb
        pred_boxes_rgb, _ = self.network.box_head.cal_bbox(
            response_rgb, out_dict['rgb']['size_map'], out_dict['rgb']['offset_map'], return_score=True)

        # tir
        pred_score_map_tir = out_dict['tir']['score_map']
        response_tir = self.output_window * pred_score_map_tir
        pred_boxes_tir, _ = self.network.box_head.cal_bbox(
            response_tir, out_dict['tir']['size_map'], out_dict['tir']['offset_map'], return_score=True)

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

        spe_rgbt = self.compute_principal_entropy(pred_score_map)
        spe_rgb = self.compute_principal_entropy(pred_score_map_rgb)
        spe_tir = self.compute_principal_entropy(pred_score_map_tir)
        spe_all = torch.stack([spe_rgbt, spe_rgb, spe_tir], dim=1)
        idx = torch.argmin(spe_all, dim=1).item()
        self.modality = 'rgbt' if idx == 0 else ('rgb' if idx == 1 else 'tir')

        # final output state remains fused
        self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)

        # TTT update
        entropy_vis = None
        if self.tta_mode == 'entropy_rgbt':
            # Before entropy minimization: save the original RGBT score map.
            score_rgbt_before = pred_score_map.detach().clone()
            entropy_before = float(self.compute_score_entropy(pred_score_map).detach().item())
            update_applied = (self.frame_id % self.batch_size == 0)

            if update_applied:
                for _ in range(self.entropy_steps):
                    self.network.zero_grad(set_to_none=True)
                    out_entropy = self.network.forward(template=self.z_tensor, search=x_tensor)
                    entropy_loss = self.compute_score_entropy(out_entropy['score_map'])
                    entropy_loss.backward()

                    if self.cfg.TRAIN.GRAD_CLIP_NORM > 0:
                        torch.nn.utils.clip_grad_norm_(self.branch_params['rgbt'], self.cfg.TRAIN.GRAD_CLIP_NORM)

                    self.optimizers['rgbt'].step()
                    self.network.zero_grad(set_to_none=True)

            # After entropy minimization: re-forward on the same search patch for visualization.
            with torch.no_grad():
                out_after_entropy = self.network.forward(template=self.z_tensor, search=x_tensor)
                score_rgbt_after = out_after_entropy['score_map'].detach().clone()
                entropy_after = float(self.compute_score_entropy(score_rgbt_after).detach().item())

            entropy_vis = {
                'score_rgbt_before': score_rgbt_before,
                'score_rgbt_after': score_rgbt_after,
                'entropy_before': entropy_before,
                'entropy_after': entropy_after,
                'update_applied': update_applied,
                'entropy_steps': self.entropy_steps,
            }

        elif self.tta_mode == 'adaptive_anchor':
            if self.modality == 'rgb':
                loss = self.consistency_loss(out_dict['score_map'], out_dict['rgb']['score_map'].detach()) + \
                       self.consistency_loss(out_dict['tir']['score_map'], out_dict['rgb']['score_map'].detach())
            elif self.modality == 'tir':
                loss = self.consistency_loss(out_dict['rgb']['score_map'], out_dict['tir']['score_map'].detach()) + \
                       self.consistency_loss(out_dict['score_map'], out_dict['tir']['score_map'].detach())
            else:
                loss = self.consistency_loss(out_dict['rgb']['score_map'], out_dict['score_map'].detach()) + \
                       self.consistency_loss(out_dict['tir']['score_map'], out_dict['score_map'].detach())
            loss.backward()

            if self.frame_id % self.batch_size == 0:
                if self.cfg.TRAIN.GRAD_CLIP_NORM > 0:
                    torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.cfg.TRAIN.GRAD_CLIP_NORM)
                for branch in ['rgbt', 'rgb', 'tir']:
                    self.optimizers[branch].step()
                for branch in ['rgbt', 'rgb', 'tir']:
                    self.optimizers[branch].zero_grad()

        elif self.tta_mode == 'none':
            pass
        else:
            raise ValueError(f'Unsupported tta_mode: {self.tta_mode}')

        # save visualization
        if self.save_paper_vis and gt is not None and (self.frame_id % self.save_interval == 0):
            gt_tensor = torch.tensor(gt, dtype=torch.float32, device=self.z_tensor.device).unsqueeze(0)
            gt_xyxy = box_xywh_to_xyxy(gt_tensor)
            _, iou_rgbt = giou_loss(box_xywh_to_xyxy(torch.tensor(self.state_rgbt, device=self.z_tensor.device).unsqueeze(0)), gt_xyxy)
            _, iou_rgb = giou_loss(box_xywh_to_xyxy(torch.tensor(self.state_rgb, device=self.z_tensor.device).unsqueeze(0)), gt_xyxy)
            _, iou_tir = giou_loss(box_xywh_to_xyxy(torch.tensor(self.state_tir, device=self.z_tensor.device).unsqueeze(0)), gt_xyxy)

            pred_dict_global = {
                'rgbt': self.state_rgbt,
                'rgb': self.state_rgb,
                'tir': self.state_tir,
            }
            score_dict = {
                'rgb': pred_score_map_rgb,
                'tir': pred_score_map_tir,
                'rgbt': pred_score_map,
            }
            pe_dict = {
                'rgb': float(spe_rgb.item()),
                'tir': float(spe_tir.item()),
                'rgbt': float(spe_rgbt.item()),
            }
            iou_dict = {
                'rgb': float(iou_rgb.item()),
                'tir': float(iou_tir.item()),
                'rgbt': float(iou_rgbt.item()),
            }
            self._save_paper_visualizations(
                image=image,
                prev_state=prev_state,
                gt_box=gt,
                resize_factor=resize_factor,
                score_dict=score_dict,
                pred_dict_global=pred_dict_global,
                pe_dict=pe_dict,
                iou_dict=iou_dict,
                selected_anchor=self.modality,
                entropy_vis=entropy_vis,
            )

        if self.debug == 1:
            x1, y1, w, h = self.state
            image_bgr = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2BGR)
            cv2.rectangle(image_bgr, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), (0, 0, 255), 2)
            cv2.putText(image_bgr, 'max_score:' + str(round(max_score, 3)), (40, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.imshow('debug_vis', image_bgr)
            cv2.waitKey(1)

        if self.save_all_boxes:
            all_boxes = self.map_box_back_batch(pred_boxes * self.params.search_size / resize_factor, resize_factor)
            return {'target_bbox': self.state, 'all_boxes': all_boxes.view(-1).tolist(), 'best_score': max_score}
        else:
            return {'target_bbox': self.state, 'best_score': max_score, 'pred_argmax': self.modality}

    # ---------------- basic geometry ----------------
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
        B = score_map.shape[0]
        probs = score_map.view(B, -1)
        N = probs.shape[-1]
        K = max(1, int(N * self.top_k_ratio))
        top_probs, _ = torch.topk(probs, K, dim=-1)
        top_probs = top_probs / (top_probs.sum(dim=-1, keepdim=True) + eps)
        entropy = -(top_probs * torch.log(top_probs + eps)).sum(dim=-1)
        return entropy

    def compute_score_entropy(self, score_map, eps=1e-8):
        """
        Spatial entropy minimization loss for the fused RGBT score map.
        score_map is treated as a non-negative spatial response map.
        """
        B = score_map.shape[0]
        p = score_map.view(B, -1)
        p = torch.clamp(p, min=0.0)
        p = p / (p.sum(dim=-1, keepdim=True) + eps)
        entropy = -(p * torch.log(p + eps)).sum(dim=-1)
        return entropy.mean()

    # ---------------- visualization helper ----------------
    def _save_paper_visualizations(self, image, prev_state, gt_box, resize_factor,
                                   score_dict, pred_dict_global, pe_dict, iou_dict,
                                   selected_anchor, entropy_vis=None):
        cell_size = self.params.search_size
        frame_dir = os.path.join(self.vis_save_dir, self.seq_name, 'All_Frames', f'Frame{self.frame_id:04d}')
        if os.path.exists(frame_dir) and not self.overwrite:
            return
        os.makedirs(frame_dir, exist_ok=True)

        # model-search geometry and paper-search geometry
        model_cx = prev_state[0] + prev_state[2] / 2.0
        model_cy = prev_state[1] + prev_state[3] / 2.0
        model_side = float(self.params.search_size / resize_factor)

        paper_cx, paper_cy = self._get_paper_center(prev_state, gt_box, selected_anchor, pred_dict_global)
        paper_side = self._get_paper_side(gt_box, model_side)

        paper_patch = self._crop_square_6ch(image, (paper_cx, paper_cy), paper_side, cell_size)
        rgb_patch, tir_patch = self._split_modalities(paper_patch)
        rgb_img = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2BGR)
        tir_img = cv2.cvtColor(tir_patch, cv2.COLOR_RGB2BGR) if tir_patch.ndim == 3 else cv2.cvtColor(tir_patch, cv2.COLOR_GRAY2BGR)
        rgbt_img = cv2.addWeighted(rgb_img, 0.5, tir_img, 0.5, 0)

        gt_patch_box = self._map_box_to_patch(gt_box, (paper_cx, paper_cy), paper_side, cell_size)
        pred_patch_boxes = {
            k: self._map_box_to_patch(v, (paper_cx, paper_cy), paper_side, cell_size)
            for k, v in pred_dict_global.items()
        }

        # shared normalization across 3 branches for fair visual comparison
        norm_rgb, norm_tir, norm_rgbt = self._normalize_score_shared(
            [score_dict['rgb'], score_dict['tir'], score_dict['rgbt']], pct_low=1, pct_high=99)
        score_norm = {'rgb': norm_rgb, 'tir': norm_tir, 'rgbt': norm_rgbt}

        # remap score maps from model-centered search patch to paper-centered search patch
        warped_float = {
            k: self._warp_score_to_paper(v, model_center=(model_cx, model_cy), model_side=model_side,
                                         paper_center=(paper_cx, paper_cy), paper_side=paper_side,
                                         out_size=cell_size)
            for k, v in score_norm.items()
        }

        score_color = {}
        topk_color = {}
        overlay_score = {}
        overlay_score_gt = {}
        overlay_gtheat_gt = {}
        base_imgs = {'rgb': rgb_img, 'tir': tir_img, 'rgbt': rgbt_img}

        gt_heat_float = self._generate_gt_heatmap(gt_patch_box, cell_size)
        gt_heat_color, _ = self._colorize_blue(gt_heat_float, cell_size)

        for key in ['rgb', 'tir', 'rgbt']:
            score_color[key], score_big = self._colorize_blue(warped_float[key], cell_size)
            topk_mask = self._make_topk_norm(warped_float[key], self.top_k_ratio)
            topk_color[key], _ = self._colorize_blue(topk_mask, cell_size)

            overlay_score[key] = self._overlay_heatmap_constant_alpha(
                base_imgs[key], score_color[key], alpha=0.5
            )

            search_gt_base = self._draw_box(
                base_imgs[key].copy(), gt_patch_box, color=(0, 255, 0), thickness=2
            )

            overlay_score_gt[key] = self._overlay_heatmap_constant_alpha(
                search_gt_base, score_color[key], alpha=0.5
            )
            overlay_score_gt[key] = self._draw_box(
                overlay_score_gt[key], gt_patch_box, color=(0, 255, 0), thickness=2
            )

            overlay_gtheat_gt[key] = self._overlay_heatmap_constant_alpha(
                search_gt_base, gt_heat_color, alpha=0.5
            )
            overlay_gtheat_gt[key] = self._draw_box(
                overlay_gtheat_gt[key], gt_patch_box, color=(0, 255, 0), thickness=2
            )

        # search + gt box only
        search_gt = {
            'rgb': self._draw_box(rgb_img.copy(), gt_patch_box, color=(0, 255, 0), thickness=2),
            'tir': self._draw_box(tir_img.copy(), gt_patch_box, color=(0, 255, 0), thickness=2),
            'rgbt': self._draw_box(rgbt_img.copy(), gt_patch_box, color=(0, 255, 0), thickness=2),
        }

        # optional: all prediction boxes on clean search region
        search_pred_gt = {
            'rgb': self._draw_multi_boxes(rgb_img.copy(), pred_patch_boxes, gt_patch_box),
            'tir': self._draw_multi_boxes(tir_img.copy(), pred_patch_boxes, gt_patch_box),
            'rgbt': self._draw_multi_boxes(rgbt_img.copy(), pred_patch_boxes, gt_patch_box),
        }

        # save per-modality images
        # A. search region only
        cv2.imwrite(os.path.join(frame_dir, '01_search_rgb.jpg'), rgb_img)
        cv2.imwrite(os.path.join(frame_dir, '02_search_tir.jpg'), tir_img)
        cv2.imwrite(os.path.join(frame_dir, '03_search_rgbt.jpg'), rgbt_img)

        # B. search + gt box
        cv2.imwrite(os.path.join(frame_dir, '04_search_rgb_gt.jpg'), search_gt['rgb'])
        cv2.imwrite(os.path.join(frame_dir, '05_search_tir_gt.jpg'), search_gt['tir'])
        cv2.imwrite(os.path.join(frame_dir, '06_search_rgbt_gt.jpg'), search_gt['rgbt'])

        # C. pure score maps
        cv2.imwrite(os.path.join(frame_dir, '07_score_rgb.jpg'), score_color['rgb'])
        cv2.imwrite(os.path.join(frame_dir, '08_score_tir.jpg'), score_color['tir'])
        cv2.imwrite(os.path.join(frame_dir, '09_score_rgbt.jpg'), score_color['rgbt'])

        # D. search + score
        cv2.imwrite(os.path.join(frame_dir, '10_search_rgb_score.jpg'), overlay_score['rgb'])
        cv2.imwrite(os.path.join(frame_dir, '11_search_tir_score.jpg'), overlay_score['tir'])
        cv2.imwrite(os.path.join(frame_dir, '12_search_rgbt_score.jpg'), overlay_score['rgbt'])

        # E. search + score + gt
        cv2.imwrite(os.path.join(frame_dir, '13_search_rgb_score_gt.jpg'), overlay_score_gt['rgb'])
        cv2.imwrite(os.path.join(frame_dir, '14_search_tir_score_gt.jpg'), overlay_score_gt['tir'])
        cv2.imwrite(os.path.join(frame_dir, '15_search_rgbt_score_gt.jpg'), overlay_score_gt['rgbt'])

        # F. gt heatmap and search + gt heatmap + gt
        cv2.imwrite(os.path.join(frame_dir, '16_gt_heatmap.jpg'), gt_heat_color)
        cv2.imwrite(os.path.join(frame_dir, '17_search_rgb_gtheat_gt.jpg'), overlay_gtheat_gt['rgb'])
        cv2.imwrite(os.path.join(frame_dir, '18_search_tir_gtheat_gt.jpg'), overlay_gtheat_gt['tir'])
        cv2.imwrite(os.path.join(frame_dir, '19_search_rgbt_gtheat_gt.jpg'), overlay_gtheat_gt['rgbt'])

        # G. extras
        cv2.imwrite(os.path.join(frame_dir, '20_search_rgb_all_boxes.jpg'), search_pred_gt['rgb'])
        cv2.imwrite(os.path.join(frame_dir, '21_search_tir_all_boxes.jpg'), search_pred_gt['tir'])
        cv2.imwrite(os.path.join(frame_dir, '22_search_rgbt_all_boxes.jpg'), search_pred_gt['rgbt'])
        cv2.imwrite(os.path.join(frame_dir, '23_topk_score_rgb.jpg'), topk_color['rgb'])
        cv2.imwrite(os.path.join(frame_dir, '24_topk_score_tir.jpg'), topk_color['tir'])
        cv2.imwrite(os.path.join(frame_dir, '25_topk_score_rgbt.jpg'), topk_color['rgbt'])

        # panels
        panel1 = self._make_triplet_panel(
            [(rgb_img, 'RGB Search'), (score_color['rgb'], 'RGB Score')],
            [(tir_img, 'TIR Search'), (score_color['tir'], 'TIR Score')],
            [(rgbt_img, 'RGBT Search'), (score_color['rgbt'], 'RGBT Score')],
            title='Three-Branch Search Region + Score Map')
        panel2 = self._make_triplet_panel(
            [(search_gt['rgb'], 'RGB + GT')],
            [(search_gt['tir'], 'TIR + GT')],
            [(search_gt['rgbt'], 'RGBT + GT')],
            title='Three-Branch Search Region + GT Box')
        panel3 = self._make_triplet_panel(
            [(overlay_score_gt['rgb'], 'RGB + Score + GT')],
            [(overlay_score_gt['tir'], 'TIR + Score + GT')],
            [(overlay_score_gt['rgbt'], 'RGBT + Score + GT')],
            title='Three-Branch Search Region + Score Map + GT Box')
        panel4 = self._make_triplet_panel(
            [(overlay_gtheat_gt['rgb'], 'RGB + GT Heat + GT')],
            [(overlay_gtheat_gt['tir'], 'TIR + GT Heat + GT')],
            [(overlay_gtheat_gt['rgbt'], 'RGBT + GT Heat + GT')],
            title='Three-Branch Search Region + GT Heatmap + GT Box')
        panel5 = self._make_grid_panel([
            (rgb_img, 'RGB Search'), (tir_img, 'TIR Search'), (rgbt_img, 'RGBT Search'),
            (score_color['rgb'], 'RGB Score'), (score_color['tir'], 'TIR Score'), (score_color['rgbt'], 'RGBT Score'),
            (overlay_score_gt['rgb'], 'RGB Score+GT'), (overlay_score_gt['tir'], 'TIR Score+GT'), (overlay_score_gt['rgbt'], 'RGBT Score+GT')
        ], cols=3, title='Paper Selection Panel')

        cv2.imwrite(os.path.join(frame_dir, '30_panel_search_score.jpg'), panel1)
        cv2.imwrite(os.path.join(frame_dir, '31_panel_search_gt.jpg'), panel2)
        cv2.imwrite(os.path.join(frame_dir, '32_panel_search_score_gt.jpg'), panel3)
        cv2.imwrite(os.path.join(frame_dir, '33_panel_search_gtheat_gt.jpg'), panel4)
        cv2.imwrite(os.path.join(frame_dir, '34_panel_paper_selection.jpg'), panel5)

        # save raw arrays
        np.save(os.path.join(frame_dir, 'score_rgb.npy'), warped_float['rgb'])
        np.save(os.path.join(frame_dir, 'score_tir.npy'), warped_float['tir'])
        np.save(os.path.join(frame_dir, 'score_rgbt.npy'), warped_float['rgbt'])
        np.save(os.path.join(frame_dir, 'gt_heatmap.npy'), gt_heat_float)

        # H. entropy-minimization before/after visualization for the fused RGBT score map
        entropy_meta = None
        if entropy_vis is not None:
            rgbt_search_gt_base = self._draw_box(
                rgbt_img.copy(), gt_patch_box, color=(0, 255, 0), thickness=2
            )

            score_before_np = self._score_to_numpy(entropy_vis['score_rgbt_before'])
            score_after_np = self._score_to_numpy(entropy_vis['score_rgbt_after'])
            norm_before, norm_after = self._normalize_arrays_shared(
                [score_before_np, score_after_np], pct_low=1, pct_high=99
            )

            warped_before = self._warp_score_to_paper(
                norm_before,
                model_center=(model_cx, model_cy), model_side=model_side,
                paper_center=(paper_cx, paper_cy), paper_side=paper_side,
                out_size=cell_size
            )
            warped_after = self._warp_score_to_paper(
                norm_after,
                model_center=(model_cx, model_cy), model_side=model_side,
                paper_center=(paper_cx, paper_cy), paper_side=paper_side,
                out_size=cell_size
            )

            entropy_before_color, _ = self._colorize_blue(warped_before, cell_size)
            entropy_after_color, _ = self._colorize_blue(warped_after, cell_size)

            entropy_before_overlay = self._overlay_heatmap_constant_alpha(
                rgbt_search_gt_base, entropy_before_color, alpha=0.5
            )
            entropy_before_overlay = self._draw_box(
                entropy_before_overlay, gt_patch_box, color=(0, 255, 0), thickness=2
            )

            entropy_after_overlay = self._overlay_heatmap_constant_alpha(
                rgbt_search_gt_base, entropy_after_color, alpha=0.5
            )
            entropy_after_overlay = self._draw_box(
                entropy_after_overlay, gt_patch_box, color=(0, 255, 0), thickness=2
            )

            cv2.imwrite(os.path.join(frame_dir, '35_score_rgbt_before_entropy.jpg'), entropy_before_color)
            cv2.imwrite(os.path.join(frame_dir, '36_score_rgbt_after_entropy.jpg'), entropy_after_color)
            cv2.imwrite(os.path.join(frame_dir, '37_search_rgbt_before_entropy_gt.jpg'), entropy_before_overlay)
            cv2.imwrite(os.path.join(frame_dir, '38_search_rgbt_after_entropy_gt.jpg'), entropy_after_overlay)

            entropy_panel = self._make_grid_panel([
                (rgbt_search_gt_base, 'RGBT Search + GT'),
                (entropy_before_color, 'Before Entropy'),
                (entropy_after_color, 'After Entropy'),
                (entropy_before_overlay, 'Before + GT'),
                (entropy_after_overlay, 'After + GT'),
                (overlay_score_gt['rgbt'], 'Current RGBT Score + GT')
            ], cols=3, title='RGBT Entropy Minimization: Before / After')
            cv2.imwrite(os.path.join(frame_dir, '39_panel_entropy_before_after.jpg'), entropy_panel)

            np.save(os.path.join(frame_dir, 'score_rgbt_before_entropy.npy'), warped_before)
            np.save(os.path.join(frame_dir, 'score_rgbt_after_entropy.npy'), warped_after)

            entropy_meta = {
                'tta_mode': self.tta_mode,
                'update_applied': bool(entropy_vis['update_applied']),
                'entropy_steps': int(entropy_vis['entropy_steps']),
                'entropy_before': float(entropy_vis['entropy_before']),
                'entropy_after': float(entropy_vis['entropy_after']),
                'update_lr': float(self.lr),
                'update_frames': int(self.batch_size),
            }

        meta = {
            'sequence_name': self.seq_name,
            'frame_id': int(self.frame_id),
            'selected_anchor': selected_anchor,
            'tta_mode': self.tta_mode,
            'entropy_visualization': entropy_meta,
            'paper_center_mode': self.paper_center_mode,
            'paper_side_mode': self.paper_side_mode,
            'paper_crop_factor': float(self.paper_crop_factor),
            'paper_center_xy': [float(paper_cx), float(paper_cy)],
            'paper_side': float(paper_side),
            'model_center_xy': [float(model_cx), float(model_cy)],
            'model_side': float(model_side),
            'gt_box_global_xywh': [float(v) for v in gt_box],
            'gt_box_patch_xywh': [int(v) for v in gt_patch_box],
            'pred_box_global_xywh': {k: [float(v) for v in pred_dict_global[k]] for k in pred_dict_global},
            'pred_box_patch_xywh': {k: [int(v) for v in pred_patch_boxes[k]] for k in pred_patch_boxes},
            'peak_entropy': pe_dict,
            'iou': iou_dict,
            'top_k_ratio': float(self.top_k_ratio),
            'score_overlay_alpha': 0.5,
            'files': {
                'main_panel': '34_panel_paper_selection.jpg',
                'search_score_panel': '30_panel_search_score.jpg',
                'search_gt_panel': '31_panel_search_gt.jpg',
                'search_score_gt_panel': '32_panel_search_score_gt.jpg',
                'search_gtheat_gt_panel': '33_panel_search_gtheat_gt.jpg',
                'entropy_before_after_panel': '39_panel_entropy_before_after.jpg'
            }
        }
        with open(os.path.join(frame_dir, 'meta_info.json'), 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

    def _get_paper_center(self, prev_state, gt_box, selected_anchor, pred_dict_global):
        prev_cx = prev_state[0] + prev_state[2] / 2.0
        prev_cy = prev_state[1] + prev_state[3] / 2.0
        gt_cx = gt_box[0] + gt_box[2] / 2.0
        gt_cy = gt_box[1] + gt_box[3] / 2.0

        mode = self.paper_center_mode.lower()
        if mode == 'gt':
            return gt_cx, gt_cy
        elif mode == 'prev':
            return prev_cx, prev_cy
        elif mode == 'mid':
            return 0.5 * (prev_cx + gt_cx), 0.5 * (prev_cy + gt_cy)
        elif mode == 'anchor' and selected_anchor in pred_dict_global:
            box = pred_dict_global[selected_anchor]
            return box[0] + box[2] / 2.0, box[1] + box[3] / 2.0
        else:
            return gt_cx, gt_cy

    def _get_paper_side(self, gt_box, model_side):
        """
        paper_side_mode='gtbox':
            side = max(gt_w, gt_h) * paper_crop_factor.
            This gives a tighter paper crop: more target, less background.

        paper_side_mode='model':
            side = model_side.
            This matches the tracker search area and usually contains more background.
        """
        mode = self.paper_side_mode.lower()
        if mode == 'model':
            return float(model_side)

        gt_w = max(1.0, float(gt_box[2]))
        gt_h = max(1.0, float(gt_box[3]))
        side = max(gt_w, gt_h) * self.paper_crop_factor
        side = max(side, self.min_paper_side)
        return float(side)

    def _crop_square_6ch(self, image6, center_xy, side, out_size):
        cx, cy = float(center_xy[0]), float(center_xy[1])
        side = float(side)
        scale = out_size / side
        x1 = cx - side / 2.0
        y1 = cy - side / 2.0
        M = np.array([[scale, 0, -scale * x1],
                      [0, scale, -scale * y1]], dtype=np.float32)

        rgb = image6[:, :, :3]
        tir = image6[:, :, 3:]
        rgb_out = cv2.warpAffine(rgb, M, (out_size, out_size), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        tir_out = cv2.warpAffine(tir, M, (out_size, out_size), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        if tir_out.ndim == 2:
            tir_out = tir_out[:, :, None]
        return np.concatenate([rgb_out, tir_out], axis=2)

    def _split_modalities(self, patch6):
        if patch6.shape[2] >= 6:
            rgb = patch6[:, :, :3].astype(np.uint8)
            tir = patch6[:, :, 3:6].astype(np.uint8)
        else:
            rgb = patch6[:, :, :3].astype(np.uint8)
            tir = patch6[:, :, :3].astype(np.uint8)
        return rgb, tir

    def _map_box_to_patch(self, box_xywh, crop_center_xy, crop_side, out_size):
        x, y, w, h = [float(v) for v in box_xywh]
        cx = x + w / 2.0
        cy = y + h / 2.0
        crop_x1 = crop_center_xy[0] - crop_side / 2.0
        crop_y1 = crop_center_xy[1] - crop_side / 2.0
        scale = out_size / crop_side
        px = (x - crop_x1) * scale
        py = (y - crop_y1) * scale
        pw = w * scale
        ph = h * scale
        return [int(round(px)), int(round(py)), int(round(pw)), int(round(ph))]

    def _draw_box(self, img, box_xywh, color=(0, 255, 0), thickness=2):
        x, y, w, h = [int(round(v)) for v in box_xywh]
        cv2.rectangle(img, (x, y), (x + w, y + h), color, thickness, cv2.LINE_AA)
        return img

    def _draw_multi_boxes(self, img, pred_patch_boxes, gt_patch_box):
        # GT = green, RGB = blue-ish, TIR = orange-ish, RGBT = purple-ish
        out = img.copy()
        self._draw_box(out, gt_patch_box, color=(0, 255, 0), thickness=2)
        self._draw_box(out, pred_patch_boxes['rgb'], color=(191, 142, 108), thickness=2)
        self._draw_box(out, pred_patch_boxes['tir'], color=(0, 155, 215), thickness=2)
        self._draw_box(out, pred_patch_boxes['rgbt'], color=(166, 115, 150), thickness=2)
        return out

    def _score_to_numpy(self, score_map):
        with torch.no_grad():
            sm = score_map.detach().squeeze().float().cpu().numpy()
        return sm

    def _normalize_score_shared(self, score_maps, eps=1e-8, pct_low=1, pct_high=99):
        arrays = [self._score_to_numpy(s) for s in score_maps]
        all_values = np.concatenate([a.reshape(-1) for a in arrays], axis=0)
        vmin = np.percentile(all_values, pct_low)
        vmax = np.percentile(all_values, pct_high)
        if vmax - vmin < eps:
            return [np.zeros_like(a, dtype=np.float32) for a in arrays]
        normed = []
        for a in arrays:
            n = (a - vmin) / (vmax - vmin + eps)
            normed.append(np.clip(n, 0, 1).astype(np.float32))
        return normed

    def _normalize_arrays_shared(self, arrays, eps=1e-8, pct_low=1, pct_high=99):
        all_values = np.concatenate([a.reshape(-1) for a in arrays], axis=0)
        vmin = np.percentile(all_values, pct_low)
        vmax = np.percentile(all_values, pct_high)
        if vmax - vmin < eps:
            return [np.zeros_like(a, dtype=np.float32) for a in arrays]
        normed = []
        for a in arrays:
            n = (a - vmin) / (vmax - vmin + eps)
            normed.append(np.clip(n, 0, 1).astype(np.float32))
        return normed

    def _make_blue_lut(self):
        xs = np.array([0.00, 0.18, 0.40, 0.65, 0.82, 1.00], dtype=np.float32)
        colors = np.array([
            [5, 10, 125],
            [0, 70, 255],
            [0, 245, 255],
            [255, 240, 60],
            [255, 150, 0],
            [210, 0, 0],
        ], dtype=np.float32)
        lut = np.zeros((256, 3), dtype=np.uint8)
        grid = np.linspace(0, 1, 256, dtype=np.float32)
        for c in range(3):
            lut[:, c] = np.interp(grid, xs, colors[:, c]).clip(0, 255).astype(np.uint8)
        return lut

    def _colorize_blue(self, hm_float, out_size, gamma=0.85):
        hm = np.clip(hm_float.astype(np.float32), 0, 1)
        hm = np.power(hm, gamma)
        hm_big = cv2.resize(hm, (out_size, out_size), interpolation=cv2.INTER_CUBIC)
        hm_big = np.clip(hm_big, 0, 1)
        lut_rgb = self._make_blue_lut()
        idx = np.clip((hm_big * 255).round().astype(np.int32), 0, 255)
        color_rgb = lut_rgb[idx]
        color_bgr = color_rgb[..., ::-1].copy()
        return color_bgr, hm_big

    def _make_topk_norm(self, sm_norm, top_k_ratio=0.1):
        flat = sm_norm.reshape(-1)
        K = max(1, int(flat.size * top_k_ratio))
        threshold = np.partition(flat, -K)[-K]
        topk = np.where(sm_norm >= threshold, sm_norm, 0.0)
        if topk.max() > 1e-8:
            topk = topk / topk.max()
        return topk.astype(np.float32)

    def _overlay_heatmap_constant_alpha(self, img_bgr, heatmap_bgr, alpha=0.5):
        """
        Constant-opacity overlay for paper figures.
        """
        return cv2.addWeighted(
            img_bgr.astype(np.uint8), 1.0 - alpha,
            heatmap_bgr.astype(np.uint8), alpha, 0
        )

    def _overlay_heatmap(self, img_bgr, heatmap_bgr, heatmap_float, alpha=0.55):
        img = img_bgr.astype(np.float32)
        hm = heatmap_bgr.astype(np.float32)
        weight = (np.clip(heatmap_float, 0, 1) ** 0.9)[..., None]
        out = img * (1 - alpha * weight) + hm * (alpha * weight)
        return np.clip(out, 0, 255).astype(np.uint8)

    def _warp_score_to_paper(self, sm_norm, model_center, model_side, paper_center, paper_side, out_size):
        # sm_norm is low-res score map in model search coordinates; first upsample to display size
        sm_big = cv2.resize(sm_norm.astype(np.float32), (out_size, out_size), interpolation=cv2.INTER_CUBIC)
        sm_big = np.clip(sm_big, 0, 1)

        model_x1 = model_center[0] - model_side / 2.0
        model_y1 = model_center[1] - model_side / 2.0
        paper_x1 = paper_center[0] - paper_side / 2.0
        paper_y1 = paper_center[1] - paper_side / 2.0

        scale_x = model_side / paper_side
        scale_y = model_side / paper_side
        shift_x = (model_x1 - paper_x1) * out_size / paper_side
        shift_y = (model_y1 - paper_y1) * out_size / paper_side

        M = np.array([[scale_x, 0, shift_x], [0, scale_y, shift_y]], dtype=np.float32)
        warped = cv2.warpAffine(sm_big, M, (out_size, out_size), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return np.clip(warped, 0, 1).astype(np.float32)

    def _get_gaussian_radius(self, box_size, min_overlap=0.7):
        width, height = float(box_size[0]), float(box_size[1])
        a1 = 1
        b1 = height + width
        c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
        sq1 = math.sqrt(max(0.0, b1 ** 2 - 4 * a1 * c1))
        r1 = (b1 + sq1) / 2

        a2 = 4
        b2 = 2 * (height + width)
        c2 = (1 - min_overlap) * width * height
        sq2 = math.sqrt(max(0.0, b2 ** 2 - 4 * a2 * c2))
        r2 = (b2 + sq2) / 2

        a3 = 4 * min_overlap
        b3 = -2 * min_overlap * (height + width)
        c3 = (min_overlap - 1) * width * height
        sq3 = math.sqrt(max(0.0, b3 ** 2 - 4 * a3 * c3))
        r3 = (b3 + sq3) / 2
        return int(max(0, min(r1, r2, r3)))

    def _draw_gaussian(self, fmap, center, radius, k=1.0):
        diameter = 2 * radius + 1
        sigma = diameter / 6.0
        y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
        gaussian = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
        gaussian[gaussian < np.finfo(gaussian.dtype).eps * gaussian.max()] = 0

        x0, y0 = int(center[0]), int(center[1])
        height, width = fmap.shape[:2]
        left = min(x0, radius)
        right = min(width - x0 - 1, radius)
        top = min(y0, radius)
        bottom = min(height - y0 - 1, radius)
        if left < 0 or right < 0 or top < 0 or bottom < 0:
            return fmap
        masked_fmap = fmap[y0 - top:y0 + bottom + 1, x0 - left:x0 + right + 1]
        masked_gaussian = gaussian[radius - top:radius + bottom + 1, radius - left:radius + right + 1]
        np.maximum(masked_fmap, masked_gaussian * k, out=masked_fmap)
        return fmap

    def _generate_gt_heatmap(self, gt_patch_box, out_size):
        hm = np.zeros((out_size, out_size), dtype=np.float32)
        x, y, w, h = gt_patch_box
        cx = int(round(x + w / 2.0))
        cy = int(round(y + h / 2.0))
        cx = np.clip(cx, 0, out_size - 1)
        cy = np.clip(cy, 0, out_size - 1)
        radius = self._get_gaussian_radius((max(1, w), max(1, h)), min_overlap=0.7)
        return self._draw_gaussian(hm, (cx, cy), radius, k=1.0)

    def _put_text(self, img, text, x=8, y=20):
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return img

    def _make_triplet_panel(self, row1_items, row2_items, row3_items, title=''):
        rows = [row1_items, row2_items, row3_items]
        pad = 10
        label_h = 22
        title_h = 34 if title else 0
        cell_h, cell_w = rows[0][0][0].shape[:2]
        row_widths = [len(r) * cell_w + (len(r) - 1) * pad for r in rows]
        W = max(row_widths) + 2 * pad
        H = title_h + len(rows) * (label_h + cell_h) + (len(rows) + 1) * pad
        canvas = np.full((H, W, 3), 255, dtype=np.uint8)

        if title:
            cv2.putText(canvas, title, (pad, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2, cv2.LINE_AA)
        y = title_h + pad
        for row in rows:
            row_total_w = len(row) * cell_w + (len(row) - 1) * pad
            x = (W - row_total_w) // 2
            for im, label in row:
                canvas[y:y + cell_h, x:x + cell_w] = im
                cv2.putText(canvas, label, (x + 4, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
                x += cell_w + pad
            y += cell_h + label_h + pad
        return canvas

    def _make_grid_panel(self, items, cols=3, title=''):
        pad = 10
        label_h = 22
        title_h = 34 if title else 0
        cell_h, cell_w = items[0][0].shape[:2]
        rows = (len(items) + cols - 1) // cols
        W = cols * cell_w + (cols + 1) * pad
        H = title_h + rows * (cell_h + label_h) + (rows + 1) * pad
        canvas = np.full((H, W, 3), 255, dtype=np.uint8)
        if title:
            cv2.putText(canvas, title, (pad, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2, cv2.LINE_AA)
        for idx, (im, label) in enumerate(items):
            r = idx // cols
            c = idx % cols
            x = pad + c * (cell_w + pad)
            y = title_h + pad + r * (cell_h + label_h)
            canvas[y:y + cell_h, x:x + cell_w] = im
            cv2.putText(canvas, label, (x + 4, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        return canvas


def get_tracker_class():
    return BATTrack
