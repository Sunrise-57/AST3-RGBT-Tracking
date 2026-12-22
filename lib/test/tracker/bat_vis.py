# 纯推理，三模态同时输出，无参数更新
import copy
from lib.models.bat import build_batrack, build_batrack_two_b
from lib.test.tracker.basetracker import BaseTracker
import torch
from lib.test.utils.hann import hann2d
from lib.train.data.processing_utils import sample_target
import cv2
from lib.test.tracker.data_utils import PreprocessorMM
from lib.utils.box_ops import clip_box
from lib.utils.box_ops import box_xywh_to_xyxy
from lib.utils.box_ops import giou_loss


class BATTrack(BaseTracker):
    def __init__(self, params):
        super(BATTrack, self).__init__(params)
        network = build_batrack_two_b(params.cfg, training=False)
        # network = build_batrack(params.cfg, training=False)
        misskey, unexpectkey = network.load_state_dict(
            torch.load(self.params.checkpoint, map_location='cpu')['net'],
            strict=False
        )
        print("miss", misskey)
        print("unexpect", unexpectkey)
        self.cfg = params.cfg
        self.network = network.cuda()
        self.network.eval()
        self.preprocessor = PreprocessorMM()
        self.state = None
        self.state_rgb  = None
        self.state_tir  = None
        self.state_rgbt = None

        self.feat_sz = self.cfg.TEST.SEARCH_SIZE // self.cfg.MODEL.BACKBONE.STRIDE
        self.output_window = hann2d(
            torch.tensor([self.feat_sz, self.feat_sz]).long(), centered=True
        ).cuda()

        if getattr(params, 'debug', None) is None:
            setattr(params, 'debug', 0)
        self.debug = params.debug
        self.frame_id = 0
        self.save_all_boxes = params.save_all_boxes

    def initialize(self, image, info: dict):
        z_patch_arr, resize_factor, z_amask_arr = sample_target(
            image, info['init_bbox'],
            self.params.template_factor,
            output_sz=self.params.template_size
        )
        self.z_patch_arr = z_patch_arr
        template = self.preprocessor.process(z_patch_arr)
        with torch.no_grad():
            self.z_tensor = template

        self.box_mask_z = None
        self.state = info['init_bbox']
        self.frame_id = 0

        if self.save_all_boxes:
            all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
            return {"all_boxes": all_boxes_save}

    def track(self, image, gt=None):
        self.network.eval()
        H, W, _ = image.shape
        self.frame_id += 1

        # ── 关键：先保存上一帧state，三个模态共用同一个参考点 ──
        state_prev = copy.deepcopy(self.state)

        x_patch_arr, resize_factor, x_amask_arr = sample_target(
            image, self.state,
            self.params.search_factor,
            output_sz=self.params.search_size
        )
        search = self.preprocessor.process(x_patch_arr)

        with torch.no_grad():
            out_dict = self.network.forward(
                template=self.z_tensor, search=search
            )

        # ---------- RGBT ----------
        response = self.output_window * out_dict['score_map']
        pred_boxes, best_score = self.network.box_head.cal_bbox(
            response, out_dict['size_map'], out_dict['offset_map'],
            return_score=True
        )
        max_score  = best_score[0][0].item()
        pred_boxes = pred_boxes.view(-1, 4)
        pred_box   = (pred_boxes.mean(dim=0) * self.params.search_size / resize_factor).tolist()
        self.state_rgbt = clip_box(self.map_box_back(pred_box, resize_factor, state_prev), H, W, margin=10)
        self.state      = copy.deepcopy(self.state_rgbt)   # 主state跟RGBT走，与ori保持一致

        # ---------- RGB ----------
        response_rgb = self.output_window * out_dict['rgb']['score_map']
        pred_boxes_rgb, best_score_rgb = self.network.box_head.cal_bbox(
            response_rgb, out_dict['rgb']['size_map'], out_dict['rgb']['offset_map'],
            return_score=True
        )
        max_score_rgb  = best_score_rgb[0][0].item()
        pred_boxes_rgb = pred_boxes_rgb.view(-1, 4)
        pred_box_rgb   = (pred_boxes_rgb.mean(dim=0) * self.params.search_size / resize_factor).tolist()
        self.state_rgb = clip_box(self.map_box_back(pred_box_rgb, resize_factor, state_prev), H, W, margin=10)
        #                                                                         ↑ 用 state_prev，不是 self.state

        # ---------- TIR ----------
        response_tir = self.output_window * out_dict['tir']['score_map']
        pred_boxes_tir, best_score_tir = self.network.box_head.cal_bbox(
            response_tir, out_dict['tir']['size_map'], out_dict['tir']['offset_map'],
            return_score=True
        )
        max_score_tir  = best_score_tir[0][0].item()
        pred_boxes_tir = pred_boxes_tir.view(-1, 4)
        pred_box_tir   = (pred_boxes_tir.mean(dim=0) * self.params.search_size / resize_factor).tolist()
        self.state_tir = clip_box(self.map_box_back(pred_box_tir, resize_factor, state_prev), H, W, margin=10)
        #  
        # ---------- IoU计算（仅统计，不影响网络）----------
        iou_rgbt, iou_rgb, iou_tir = None, None, None
        if gt is not None:
            gt_xyxy = box_xywh_to_xyxy(
                torch.tensor(gt, dtype=torch.float32).unsqueeze(0)
            ).squeeze(0)

            b_rgbt = box_xywh_to_xyxy(
                torch.tensor(self.state_rgbt, dtype=torch.float32).unsqueeze(0)
            ).squeeze(0)
            b_rgb = box_xywh_to_xyxy(
                torch.tensor(self.state_rgb,  dtype=torch.float32).unsqueeze(0)
            ).squeeze(0)
            b_tir = box_xywh_to_xyxy(
                torch.tensor(self.state_tir,  dtype=torch.float32).unsqueeze(0)
            ).squeeze(0)

            _, iou_rgbt = giou_loss(b_rgbt.unsqueeze(0), gt_xyxy.unsqueeze(0))
            _, iou_rgb  = giou_loss(b_rgb.unsqueeze(0),  gt_xyxy.unsqueeze(0))
            _, iou_tir  = giou_loss(b_tir.unsqueeze(0),  gt_xyxy.unsqueeze(0))

            iou_rgbt = iou_rgbt.item()
            iou_rgb  = iou_rgb.item()
            iou_tir  = iou_tir.item()

        return {
            "target_bbox"  : self.state_rgbt,   # 主输出与ori保持一致
            "bbox_rgb"     : self.state_rgb,
            "bbox_tir"     : self.state_tir,
            "bbox_rgbt"    : self.state_rgbt,
            "best_score"   : max_score,
            "score_rgb"    : max_score_rgb,
            "score_tir"    : max_score_tir,
            "iou_rgbt"     : iou_rgbt,
            "iou_rgb"      : iou_rgb,
            "iou_tir"      : iou_tir,
        }

    def map_box_back(self, pred_box: list, resize_factor: float, state: list = None):
        # state 为 None 时退回用 self.state（兼容其他调用方）
        ref = state if state is not None else self.state
        cx_prev  = ref[0] + 0.5 * ref[2]
        cy_prev  = ref[1] + 0.5 * ref[3]
        cx, cy, w, h = pred_box
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real   = cx + (cx_prev - half_side)
        cy_real   = cy + (cy_prev - half_side)
        return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]

    def map_box_back_batch(self, pred_box: torch.Tensor, resize_factor: float):
        cx_prev = self.state[0] + 0.5 * self.state[2]
        cy_prev = self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box.unbind(-1)
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return torch.stack([cx_real - 0.5 * w, cy_real - 0.5 * h, w, h], dim=-1)


def get_tracker_class():
    return BATTrack