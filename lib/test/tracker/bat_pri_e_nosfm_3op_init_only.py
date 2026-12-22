from lib.models.bat import build_batrack_two_b
from lib.test.tracker.basetracker import BaseTracker
from lib.test.utils.hann import hann2d
from lib.train.data.processing_utils import sample_target
from lib.test.tracker.data_utils import PreprocessorMM
from lib.utils.box_ops import clip_box, box_cxcywh_to_xyxy
from lib.utils.box_ops import giou_loss
import torch
import cv2


class BATTrack(BaseTracker):
    """
    Init-only ablation tracker.

    Keep only first-frame supervised fine-tuning:
        first frame GT -> GIoU loss on RGBT/RGB/TIR heads -> one optimizer step.

    Remove all online components after initialization:
        - no PE computation / confidence-guided anchor selection;
        - no CGA / TTT loss in track();
        - no periodic parameter update;
        - no dynamic template queue or dynamic template refresh.
    """

    def __init__(self, params, update_lr_init=4e-6):
        super(BATTrack, self).__init__(params)

        network = build_batrack_two_b(params.cfg, training=False)
        misskey, unexpectkey = network.load_state_dict(
            torch.load(self.params.checkpoint, map_location='cpu')['net'],
            strict=False
        )
        print('miss', misskey)
        print('unexpect', unexpectkey)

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

        self.lr_init = update_lr_init
        self.optimizer_init = torch.optim.AdamW(
            self.network.parameters(),
            lr=self.lr_init,
            weight_decay=params.cfg.TRAIN.WEIGHT_DECAY
        )
        self.total_loss = torch.tensor(0., dtype=torch.float).cuda()
        self.modality = 'rgbt'
        print(f'[Init-only] first-frame supervised fine-tuning enabled | initial lr: {self.lr_init}')

    def initialize(self, image, info: dict):
        z_patch_arr, _, _ = sample_target(
            image,
            info['init_bbox'],
            self.params.template_factor,
            output_sz=self.params.template_size
        )
        template = self.preprocessor.process(z_patch_arr)

        x_patch_arr, resize_factor, _ = sample_target(
            image,
            info['init_bbox'],
            self.params.search_factor,
            output_sz=self.params.search_size
        )
        search = self.preprocessor.process(x_patch_arr)

        self.state = info['init_bbox']
        H, W, _ = image.shape

        # First-frame supervised adaptation. The network remains in eval mode;
        # gradients are enabled only for this single initialization step.
        self.z_tensor = template
        with torch.enable_grad():
            out_dict = self.network.forward(template=self.z_tensor, search=search)

            pred_score_map = out_dict['score_map']
            response = self.output_window * pred_score_map
            pred_boxes, _ = self.network.box_head.cal_bbox(
                response, out_dict['size_map'], out_dict['offset_map'], return_score=True
            )

            pred_score_map_rgb = out_dict['rgb']['score_map']
            response_rgb = self.output_window * pred_score_map_rgb
            pred_boxes_rgb, _ = self.network.box_head.cal_bbox(
                response_rgb, out_dict['rgb']['size_map'], out_dict['rgb']['offset_map'], return_score=True
            )

            pred_score_map_tir = out_dict['tir']['score_map']
            response_tir = self.output_window * pred_score_map_tir
            pred_boxes_tir, _ = self.network.box_head.cal_bbox(
                response_tir, out_dict['tir']['size_map'], out_dict['tir']['offset_map'], return_score=True
            )

            gt_w = info['init_bbox'][2] * resize_factor / self.params.search_size
            gt_h = info['init_bbox'][3] * resize_factor / self.params.search_size
            gt_box_cxcywh = torch.tensor(
                [0.5, 0.5, gt_w, gt_h], dtype=torch.float32
            ).cuda().view(1, 4)
            gt_box_xyxy = box_cxcywh_to_xyxy(gt_box_cxcywh)

            pred_boxes_vec = pred_boxes.view(-1, 4).mean(0, keepdim=True)
            pred_boxes_rgb_vec = pred_boxes_rgb.view(-1, 4).mean(0, keepdim=True)
            pred_boxes_tir_vec = pred_boxes_tir.view(-1, 4).mean(0, keepdim=True)

            giou_rgbt, iou_rgbt = giou_loss(box_cxcywh_to_xyxy(pred_boxes_vec), gt_box_xyxy)
            giou_rgb, iou_rgb = giou_loss(box_cxcywh_to_xyxy(pred_boxes_rgb_vec), gt_box_xyxy)
            giou_tir, iou_tir = giou_loss(box_cxcywh_to_xyxy(pred_boxes_tir_vec), gt_box_xyxy)

            self.total_loss = giou_rgbt + giou_rgb + giou_tir

            self.optimizer_init.zero_grad()
            self.total_loss.backward()
            if self.cfg.TRAIN.GRAD_CLIP_NORM > 0:
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.cfg.TRAIN.GRAD_CLIP_NORM)
            self.optimizer_init.step()

        with torch.no_grad():
            pred_box = (pred_boxes_vec.squeeze(0) * self.params.search_size / resize_factor).tolist()
            self.state_rgbt = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)

            pred_box_rgb = (pred_boxes_rgb_vec.squeeze(0) * self.params.search_size / resize_factor).tolist()
            self.state_rgb = clip_box(self.map_box_back(pred_box_rgb, resize_factor), H, W, margin=10)

            pred_box_tir = (pred_boxes_tir_vec.squeeze(0) * self.params.search_size / resize_factor).tolist()
            self.state_tir = clip_box(self.map_box_back(pred_box_tir, resize_factor), H, W, margin=10)

        print(f'Frame {self.frame_id} '
              f'IoU RGBT: {iou_rgbt.item():.4f} '
              f'IoU RGB: {iou_rgb.item():.4f} '
              f'IoU TIR: {iou_tir.item():.4f}')

        self.optimizer_init.zero_grad(set_to_none=True)
        del self.optimizer_init
        self.optimizer_init = None

        # Only the initial template is retained. No dynamic template is created.
        self.z_tensor = template.detach().clone()
        self.total_loss = torch.tensor(0., dtype=torch.float).cuda()
        self.box_mask_z = None
        self.frame_id = 0
        torch.cuda.empty_cache()

        if self.save_all_boxes:
            all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
            return {'all_boxes': all_boxes_save}

    def track(self, image, info: dict = None):
        self.network.eval()
        H, W, _ = image.shape
        self.frame_id += 1

        x_patch_arr, resize_factor, _ = sample_target(
            image,
            self.state,
            self.params.search_factor,
            output_sz=self.params.search_size
        )
        search = self.preprocessor.process(x_patch_arr)

        # Pure inference after first-frame fine-tuning.
        with torch.no_grad():
            out_dict = self.network.forward(template=self.z_tensor, search=search)

            pred_score_map = out_dict['score_map']
            response = self.output_window * pred_score_map
            pred_boxes, best_score = self.network.box_head.cal_bbox(
                response, out_dict['size_map'], out_dict['offset_map'], return_score=True
            )
            max_score = best_score[0][0].item()

            pred_boxes = pred_boxes.view(-1, 4)
            pred_box = (pred_boxes.mean(dim=0) * self.params.search_size / resize_factor).tolist()
            self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)
            self.state_rgbt = self.state

        if self.debug == 1:
            x1, y1, w, h = self.state
            image_bgr = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2BGR)
            cv2.rectangle(image_bgr, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), color=(0, 0, 255), thickness=2)
            cv2.putText(image_bgr, 'max_score:' + str(round(max_score, 3)), (40, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.imshow('debug_vis', image_bgr)
            cv2.waitKey(1)

        if self.save_all_boxes:
            all_boxes = self.map_box_back_batch(pred_boxes * self.params.search_size / resize_factor, resize_factor)
            all_boxes_save = all_boxes.view(-1).tolist()
            return {
                'target_bbox': self.state,
                'all_boxes': all_boxes_save,
                'best_score': max_score,
                'pred_argmax': 'rgbt'
            }

        return {
            'target_bbox': self.state,
            'best_score': max_score,
            'pred_argmax': 'rgbt'
        }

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


def get_tracker_class():
    return BATTrack
