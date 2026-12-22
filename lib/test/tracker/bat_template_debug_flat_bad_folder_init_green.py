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
import vot
from lib.test.tracker.data_utils import PreprocessorMM
from lib.utils.box_ops import clip_box
from lib.utils.ce_utils import generate_mask_cond
import torch.nn as nn
import numpy as np


def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def _to_uint8_img(arr):
    """Convert an RGB/TIR numpy patch to uint8 image for cv2.imwrite."""
    if arr is None:
        return None
    arr = np.asarray(arr)
    if arr.ndim == 2:
        out = arr
    elif arr.ndim == 3:
        out = arr[:, :, :3] if arr.shape[2] >= 3 else arr[:, :, 0]
    else:
        raise ValueError(f'Unsupported image shape: {arr.shape}')
    if out.dtype != np.uint8:
        out = np.clip(out, 0, 255).astype(np.uint8)
    return out


def _save_img(path, arr):
    _ensure_dir(os.path.dirname(path))
    img = _to_uint8_img(arr)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, img)


def _split_rgb_tir(image):
    rgb = image[:, :, :3]
    if image.shape[2] >= 6:
        tir = image[:, :, 3:6]
    else:
        tir = image[:, :, :3]
    return rgb, tir


def _draw_box_xywh(img, box, color, thickness=2):
    out = _to_uint8_img(img).copy()
    if box is None:
        return out
    x, y, w, h = [float(v) for v in box]
    p1 = (int(round(x)), int(round(y)))
    p2 = (int(round(x + w)), int(round(y + h)))
    cv2.rectangle(out, p1, p2, color=color, thickness=thickness)
    return out




def _map_box_to_crop_xywh(box, crop_box, resize_factor, output_sz):
    """Map a full-image xywh box into the coordinate system of a sample_target crop.

    sample_target crops a square region centered at crop_box and rescales it to output_sz.
    resize_factor is returned by sample_target. The mapped box can be drawn directly on
    the saved crop image.
    """
    if box is None or crop_box is None or resize_factor is None or output_sz is None:
        return None
    bx, by, bw, bh = [float(v) for v in box]
    cx, cy, cw, ch = [float(v) for v in crop_box]
    crop_cx = cx + 0.5 * cw
    crop_cy = cy + 0.5 * ch
    crop_side = float(output_sz) / float(resize_factor)
    crop_x1 = crop_cx - 0.5 * crop_side
    crop_y1 = crop_cy - 0.5 * crop_side
    return [
        (bx - crop_x1) * float(resize_factor),
        (by - crop_y1) * float(resize_factor),
        bw * float(resize_factor),
        bh * float(resize_factor),
    ]

def _iou_xywh(box_a, box_b):
    if box_a is None or box_b is None:
        return np.nan
    ax, ay, aw, ah = [float(v) for v in box_a]
    bx, by, bw, bh = [float(v) for v in box_b]
    ax2, ay2 = ax + max(0.0, aw), ay + max(0.0, ah)
    bx2, by2 = bx + max(0.0, bw), by + max(0.0, bh)
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, aw) * max(0.0, ah)
    area_b = max(0.0, bw) * max(0.0, bh)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0

class BATTrack(BaseTracker):
    def __init__(self, params):
        super(BATTrack, self).__init__(params)
        network = build_batrack(params.cfg, training=False)
        network.load_state_dict(torch.load(self.params.checkpoint, map_location='cpu')['net'], strict=False)  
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
        self.use_visdom = True #params.debug   
        #self._init_visdom(None, 1)
        self.debug = params.debug
        self.frame_id = 0
        # for save boxes from all queries
        self.save_all_boxes = params.save_all_boxes

        self.last_template = None
        self.dynamic_template = None
        self.templates_list = []
        self.search_list = []

        # Template-quality debugging / visualization.
        self.seq_name = getattr(params, 'seq_name', 'unknown_seq')
        self.save_template_debug = bool(getattr(params, 'save_template_debug', False))
        self.template_debug_root = getattr(params, 'template_debug_dir', './RGBT_workspace/template_debug')
        self.template_iou_thr = float(getattr(params, 'template_iou_thr', 0.5))
        self.template_debug_records = []




    def set_sequence_debug_context(self, dataset_name=None, seq_name=None, save_root=None, iou_thr=None, enabled=None):
        if dataset_name is not None:
            self.dataset_name = dataset_name
        if seq_name is not None:
            self.seq_name = seq_name
        if save_root is not None:
            self.template_debug_root = save_root
        if iou_thr is not None:
            self.template_iou_thr = float(iou_thr)
        if enabled is not None:
            self.save_template_debug = bool(enabled)

    def _template_debug_seq_dir(self):
        dataset = getattr(self, 'dataset_name', 'unknown_dataset')
        return os.path.join(self.template_debug_root, dataset, self.seq_name)

    def _save_rgb_tir_pair(self, out_dir, prefix, image_or_patch, pred_box=None, gt_box=None):
        rgb, tir = _split_rgb_tir(image_or_patch)
        if pred_box is not None or gt_box is not None:
            # RGB/TIR are RGB-order arrays; cv2 rectangle color is interpreted after RGB->BGR conversion in _save_img.
            if gt_box is not None:
                rgb = _draw_box_xywh(rgb, gt_box, color=(0, 255, 0), thickness=2)
                tir = _draw_box_xywh(tir, gt_box, color=(0, 255, 0), thickness=2)
            if pred_box is not None:
                rgb = _draw_box_xywh(rgb, pred_box, color=(255, 0, 0), thickness=2)
                tir = _draw_box_xywh(tir, pred_box, color=(255, 0, 0), thickness=2)
        _save_img(os.path.join(out_dir, prefix + '_rgb.jpg'), rgb)
        _save_img(os.path.join(out_dir, prefix + '_tir.jpg'), tir)

    def _save_template_debug_record(self, frame_id, image, template_patch, search_patch,
                                    pred_bbox=None, gt_bbox=None, max_score=None,
                                    threshold=None, tag='candidate',
                                    crop_bbox=None, template_resize_factor=None,
                                    search_resize_factor=None):
        if not self.save_template_debug:
            return
        seq_dir = self._template_debug_seq_dir()
        # 为了方便浏览：初始帧仍单独一个文件夹；所有候选关键模板统一放到一个文件夹。
        # 目录结构：
        #   seq/frame_0000_init/
        #   seq/key_template_candidates/frame_0019_original_frame_rgb.jpg
        if tag == 'init':
            frame_dir = os.path.join(seq_dir, f'frame_{int(frame_id):04d}_init')
            file_prefix = ''
        else:
            frame_dir = os.path.join(seq_dir, 'key_template_candidates')
            file_prefix = f'frame_{int(frame_id):04d}_{tag}_'
        _ensure_dir(frame_dir)

        iou = _iou_xywh(pred_bbox, gt_bbox)
        is_bad = bool((not np.isnan(iou)) and (iou < self.template_iou_thr))

        # 1) 原始模板帧：保存整帧 RGB/TIR，并画 GT/Pred 框。
        self._save_rgb_tir_pair(frame_dir, file_prefix + 'original_frame', image, pred_box=pred_bbox, gt_box=gt_bbox)
        # 2) 裁剪模板：保存 sample_target 得到的 template crop，并把 Pred/GT 映射到模板 crop 坐标系。
        crop_ref = pred_bbox if crop_bbox is None else crop_bbox
        pred_box_template = _map_box_to_crop_xywh(
            pred_bbox, crop_ref, template_resize_factor, self.params.template_size
        )
        gt_box_template = _map_box_to_crop_xywh(
            gt_bbox, crop_ref, template_resize_factor, self.params.template_size
        )
        self._save_rgb_tir_pair(
            frame_dir, file_prefix + 'cropped_template', template_patch,
            pred_box=pred_box_template, gt_box=gt_box_template
        )

        # 3) 该模板对应的 search region：保存同一帧、同一状态下的 search crop，
        #    并把 Pred/GT 映射到 search crop 坐标系。论文动机图主要看这个文件。
        pred_box_search = _map_box_to_crop_xywh(
            pred_bbox, crop_ref, search_resize_factor, self.params.search_size
        )
        gt_box_search = _map_box_to_crop_xywh(
            gt_bbox, crop_ref, search_resize_factor, self.params.search_size
        )
        self._save_rgb_tir_pair(
            frame_dir, file_prefix + 'search_region', search_patch,
            pred_box=pred_box_search, gt_box=gt_box_search
        )

        # 对低质量关键模板额外保存一份到 bad_key_templates/，方便直接挑论文动机图。
        # 初始帧不进入该文件夹；只有 IoU 低于阈值的候选模板会被复制保存。
        bad_save_dir = ''
        if is_bad and tag != 'init':
            bad_dir = os.path.join(seq_dir, 'bad_key_templates')
            _ensure_dir(bad_dir)
            bad_prefix = f'frame_{int(frame_id):04d}_iou_{iou:.3f}_score_{float(max_score) if max_score is not None else float("nan"):.3f}_'
            self._save_rgb_tir_pair(bad_dir, bad_prefix + 'original_frame', image, pred_box=pred_bbox, gt_box=gt_bbox)
            self._save_rgb_tir_pair(
                bad_dir, bad_prefix + 'cropped_template', template_patch,
                pred_box=pred_box_template, gt_box=gt_box_template
            )
            self._save_rgb_tir_pair(
                bad_dir, bad_prefix + 'search_region', search_patch,
                pred_box=pred_box_search, gt_box=gt_box_search
            )
            bad_save_dir = bad_dir

        rec = {
            'frame': int(frame_id),
            'tag': tag,
            'pred_x': np.nan if pred_bbox is None else float(pred_bbox[0]),
            'pred_y': np.nan if pred_bbox is None else float(pred_bbox[1]),
            'pred_w': np.nan if pred_bbox is None else float(pred_bbox[2]),
            'pred_h': np.nan if pred_bbox is None else float(pred_bbox[3]),
            'gt_x': np.nan if gt_bbox is None else float(gt_bbox[0]),
            'gt_y': np.nan if gt_bbox is None else float(gt_bbox[1]),
            'gt_w': np.nan if gt_bbox is None else float(gt_bbox[2]),
            'gt_h': np.nan if gt_bbox is None else float(gt_bbox[3]),
            'iou': iou,
            'max_score': np.nan if max_score is None else float(max_score),
            'score_threshold': np.nan if threshold is None else float(threshold),
            'is_bad_template': int(is_bad),
            'save_dir': frame_dir,
            'file_prefix': file_prefix,
            'bad_save_dir': bad_save_dir,
        }
        self.template_debug_records.append(rec)
        self._flush_template_debug_records()

    def _flush_template_debug_records(self):
        if not self.save_template_debug or len(self.template_debug_records) == 0:
            return
        seq_dir = self._template_debug_seq_dir()
        _ensure_dir(seq_dir)
        cols = ['frame', 'tag', 'pred_x', 'pred_y', 'pred_w', 'pred_h',
                'gt_x', 'gt_y', 'gt_w', 'gt_h', 'iou', 'max_score',
                'score_threshold', 'is_bad_template', 'save_dir', 'file_prefix', 'bad_save_dir']
        all_path = os.path.join(seq_dir, 'template_quality_all.csv')
        bad_path = os.path.join(seq_dir, 'bad_key_templates.csv')
        with open(all_path, 'w') as f:
            f.write(','.join(cols) + '\n')
            for rec in self.template_debug_records:
                f.write(','.join(str(rec[c]) for c in cols) + '\n')
        bad = [r for r in self.template_debug_records if int(r['is_bad_template']) == 1]
        with open(bad_path, 'w') as f:
            f.write(','.join(cols) + '\n')
            for rec in bad:
                f.write(','.join(str(rec[c]) for c in cols) + '\n')

    def initialize(self, image, info: dict):
        # forward the template once
        H, W, _ = image.shape
        z_patch_arr, z_resize_factor, z_amask_arr  = sample_target(image, info['init_bbox'], self.params.template_factor,
                                                    output_sz=self.params.template_size)
        self.z_patch_arr = z_patch_arr
        #uncertainty note
        self.u_min = None
        self.ui_min = None
        self.new_template = None
        self.rgb_update = False
        self.tir_update = False
        self.count = 0 
        self.score_list = []
        self.ulist = []
        self.score_mean = None
        self.u_mean = None
        self.score_var  = None
        self.u_var = None

        # 清理缓存
        torch.cuda.empty_cache()
        self.new_template_list = []
        self.search_lists = []
        self.max_score_list = []
        

        x_patch_arr, x_resize_factor, x_amask_arr = sample_target(image, info['init_bbox'], self.params.search_factor,
                                                                output_sz=self.params.search_size)  # (x1, y1, w, h)
       
        self.search_init = self.preprocessor.process(x_patch_arr)

        template = self.preprocessor.process(z_patch_arr)
        # print('template',template.size())
        self.initial_template = template
        self.last_template = template


        
        with torch.no_grad():
            self.z_tensor = template

        self.box_mask_z = None
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            template_bbox = self.transform_bbox_to_crop(info['init_bbox'], z_resize_factor,
                                                        template.device).squeeze(1)
            self.box_mask_z = generate_mask_cond(self.cfg, 1, template.device, template_bbox)
        H,W,_ = z_patch_arr.shape
        self.template_mask = self.get_bboxes_masks(template_bbox,1,H,W)
        self.template_bboxes_masks = self.template_mask.view(1, -1)
        self.template_mask = torch.where(self.template_bboxes_masks.to('cuda:0'), torch.tensor(1).to('cuda:0'), torch.tensor(0).to('cuda:0')).to('cuda:0') 

        # 保存初始模板、初始裁剪模板及其对应搜索区域。
        # 初始帧只有人工标注真值，图中只画绿色 GT 框，避免红色预测框覆盖绿色真值框。
        self._save_template_debug_record(
            frame_id=0,
            image=image,
            template_patch=z_patch_arr,
            search_patch=x_patch_arr,
            pred_bbox=None,
            gt_bbox=info['init_bbox'],
            max_score=None,
            threshold=None,
            tag='init',
            crop_bbox=info['init_bbox'],
            template_resize_factor=z_resize_factor,
            search_resize_factor=x_resize_factor
        )

        # save states
        self.state = info['init_bbox']
        self.frame_id = 0
        if self.save_all_boxes:
            '''save all predicted boxes'''
            all_boxes_save = info['init_bbox'] * self.cfg.MODEL.NUM_OBJECT_QUERIES
            return {"all_boxes": all_boxes_save}

    def track(self, image, info: dict = None,vis_feat = None):
        
        H, W, _ = image.shape
        self.frame_id += 1
        gt_bbox = None
        if info is not None:
            gt_bbox = info.get('gt_bbox', None)

        z_patch_arr, resize_factor, z_amask_arr  = sample_target(image, self.state, self.params.template_factor,
                                                    output_sz=self.params.template_size)
        new_template = self.preprocessor.process(z_patch_arr)

        x_patch_arr, resize_factor, x_amask_arr = sample_target(image, self.state, self.params.search_factor,
                                                                output_sz=self.params.search_size)  # (x1, y1, w, h)
       
        search = self.preprocessor.process(x_patch_arr)
        search_init = search
        # print('search',search.size())
        if self.frame_id == 1:
            self.templates_list = [self.initial_template,self.initial_template]
            self.search_list = [search_init,search_init]
            x_tensor = torch.cat(self.search_list,dim=0)
            self.z_tensor = torch.cat(self.templates_list,dim=0)

        elif self.frame_id % 20 == 1 and self.frame_id !=1 and self.new_template is not None:
            self.search_list = [search,search,self.new_search,self.new_search]
            x_tensor = torch.cat(self.search_list,dim=0)
            self.templates_list = [self.initial_template,self.last_template,self.initial_template,self.new_template]
            self.z_tensor = torch.cat(self.templates_list,dim=0)
        else:
            self.search_list = [search,search]
            x_tensor = torch.cat(self.search_list,dim=0)
            self.templates_list = [self.initial_template,self.last_template]
            self.z_tensor = torch.cat(self.templates_list,dim=0)        

        if self.frame_id == 1:
            c = 1

        with torch.no_grad():
            # x_tensor = search
            x_tensor = x_tensor
            # merge the template and the search
            # run the transformer
            out_dict = self.network.forward(
                template=self.z_tensor, search=x_tensor, ce_template_mask=self.box_mask_z,Test=True,frame_id =self.frame_id,template_masks=self.template_mask)
            # if self.frame_id % 4 == 0:
            #     self.search_list.pop()
            

        # add hann windows
        #torch.Size([1, 1, 16, 16])
        [u_m,u,ui] = out_dict['u_m']
        # print(u_m[0],u[0],ui[0])
        self.u_m = u_m[0]        
        # if self.u_min == None:
        #     self.u_min = u
        # elif self.u_min > u:
        #     self.rgb_update = True
        #     self.u_min  = u
        # if self.ui_min == None:
        #     self.ui_min = ui
        # elif self.ui_min > ui:
        #     self.tir_update = True
        #     self.ui_min  = ui  
        template_scores = out_dict["relative_score"]
        scores = out_dict["score"]
        if self.frame_id % 20 == 1 and self.frame_id != 1 and self.new_template is not None:
            # print(self.frame_id)
            init_t,new_t = template_scores[1,0],template_scores[1,1]
            # print(self.frame_id,template_scores[1,0],template_scores[1,1])
            # print(scores[0,0],scores[0,1])
            if init_t < new_t:
                self.last_template = self.new_template
            #     print(self.frame_id,"模板更新！")
            # else:
            #     print(self.frame_id,"模板未更新！")


        pred_score_map = out_dict['score_map']
        response = self.output_window * pred_score_map
        pred_boxes, best_score = self.network.box_head.cal_bbox(response, out_dict['size_map'], out_dict['offset_map'], return_score=True)
        max_score = best_score[0][0].item()
        pred_boxes = pred_boxes[0].view(-1, 4)
        # Baseline: Take the mean of all pred boxes as the final result
        pred_box = (pred_boxes.mean(
            dim=0) * self.params.search_size / resize_factor).tolist()  # (cx, cy, w, h) [0,1]
        # get the final box result
        self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)
        self.max_score_list.append(max_score)
        threshold = np.mean(self.max_score_list)



        if max_score > threshold:
            # 关键模板候选：由当前帧预测框裁剪得到。
            # 使用该帧预测框与 GT 的 IoU 标记模板裁剪质量；IoU 低说明该模板很可能已经裁偏。
            pred_bbox_for_template = list(self.state)
            candidate_template_patch, template_resize_factor, z_amask_arr = sample_target(
                image, pred_bbox_for_template, self.params.template_factor, output_sz=self.params.template_size
            )
            candidate_search_patch, search_resize_factor, x_amask_arr = sample_target(
                image, pred_bbox_for_template, self.params.search_factor, output_sz=self.params.search_size
            )
            self.new_template = self.preprocessor.process(candidate_template_patch)
            self._save_template_debug_record(
                frame_id=self.frame_id,
                image=image,
                template_patch=candidate_template_patch,
                search_patch=candidate_search_patch,
                pred_bbox=pred_bbox_for_template,
                gt_bbox=gt_bbox,
                max_score=max_score,
                threshold=threshold,
                tag='key_template_candidate',
                crop_bbox=pred_bbox_for_template,
                template_resize_factor=template_resize_factor,
                search_resize_factor=search_resize_factor
            )
            # self.new_template_list.append(new_template)
        if self.frame_id % 10 == 0:
            self.search_lists.append(search)
            if self.frame_id % 20 == 0:
                num = int(len(self.search_lists)/2)
                self.new_search = self.search_lists[num]
                z_patch_arr, resize_factor, z_amask_arr  = sample_target(image, self.state , self.params.template_factor,
                                                            output_sz=self.params.template_size)
                # self.new_template = self.preprocessor.process(z_patch_arr)
                # self.new_template_list.append(new_template)

            


        if vis_feat:
            x_rs = search[0, :3, :, :]
            x_is = search[0, 3:, :, :]
            T_r = new_template[:, :3, :, :]
            T_i = new_template[:, 3:, :, :]
            x_dict = [x_rs,x_is,T_r,T_i]
            u_m = out_dict['u_m']         
            # return x_dict,out_dict,u_m,max_score,self.score_mean,self.u_mean,self.score_var,self.u_var 
            return x_dict,out_dict,u_m,max_score  
        
        # for debug
        if self.debug == 1:
            x1, y1, w, h = self.state
            image_BGR = cv2.cvtColor(image[:,:,:3], cv2.COLOR_RGB2BGR)
            cv2.rectangle(image_BGR, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), color=(0, 0, 255), thickness=2)
            cv2.putText(image_BGR, 'max_score:' + str(round(max_score, 3)), (40, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1,
                            (0, 255, 255), 2)
            cv2.imshow('debug_vis', image_BGR)
            cv2.waitKey(1)

        #get new template for next predict#
        # z_patch_arr, resize_factor, z_amask_arr  = sample_target(image, info['init_bbox'], self.params.template_factor,
        #                                             output_sz=self.params.template_size)
        # self.z_patch_arr = z_patch_arr
        ###-------###

        if self.save_all_boxes:
            '''save all predictions'''
            all_boxes = self.map_box_back_batch(pred_boxes * self.params.search_size / resize_factor, resize_factor)
            all_boxes_save = all_boxes.view(-1).tolist()  # (4N, )
            return {"target_bbox": self.state,
                    "all_boxes": all_boxes_save,
                    "best_score": max_score,
                    "gt_iou": _iou_xywh(self.state, gt_bbox)}
        else:
            return {"target_bbox": self.state,
                    "best_score": max_score,
                    "gt_iou": _iou_xywh(self.state, gt_bbox)}

    def map_box_back(self, pred_box: list, resize_factor: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]

    def map_box_back_batch(self, pred_box: torch.Tensor, resize_factor: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box.unbind(-1) # (N,4) --> (N,)
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return torch.stack([cx_real - 0.5 * w, cy_real - 0.5 * h, w, h], dim=-1)
    def find_median(self,lst):
        # 先对列表进行排序
        sorted_lst = sorted(lst)
        n = len(sorted_lst)
        
        # 找到中位数的位置
        if n % 2 == 1:
            # 如果列表长度为奇数，中位数是中间的数
            median_index = (n + 1) // 2 - 1
            return sorted_lst[median_index]
        else:
            # 如果列表长度为偶数，中位数是中间两个数的平均值
            median_index1 = median_index2 = n // 2 - 1
            return (sorted_lst[median_index1] + sorted_lst[median_index1 + 1]) / 2
  
    def get_bboxes_masks(self, bboxes, B, H, W, patch_size=16):
        # 计算grid大小
        grid_size = H // patch_size

        # 初始化mask，大小为[B, grid_size, grid_size]
        bboxes_masks = torch.zeros(B, grid_size, grid_size, dtype=torch.bool, device=bboxes.device)

        # 获取所有bbox的归一化坐标
        x1, y1, w, h = bboxes[:, 0], bboxes[:, 1], bboxes[:, 2], bboxes[:, 3]

        # 将归一化坐标转换为像素坐标
        x1_pixel = x1 * W
        y1_pixel = y1 * H
        w_pixel = w * W
        h_pixel = h * H
        x2_pixel = x1_pixel + w_pixel
        y2_pixel = y1_pixel + h_pixel

        # 计算patch的索引
        patch_x1 = (x1_pixel // patch_size).long()
        patch_y1 = (y1_pixel // patch_size).long()
        patch_x2 = (x2_pixel // patch_size).long()
        patch_y2 = (y2_pixel // patch_size).long()

        # 手动限制索引在有效范围内 (0 - grid_size - 1)
        patch_x1 = torch.clamp(patch_x1, 0, grid_size - 1)
        patch_y1 = torch.clamp(patch_y1, 0, grid_size - 1)
        patch_x2 = torch.clamp(patch_x2, 0, grid_size - 1)
        patch_y2 = torch.clamp(patch_y2, 0, grid_size - 1)

        # 使用广播将bbox位置标记在mask中
        for b in range(B):
            bboxes_masks[b, patch_y1[b]:patch_y2[b] + 1, patch_x1[b]:patch_x2[b] + 1] = True

        return bboxes_masks 

    def calculate_p_mean(self,classification_confidences):
        """
        计算改进的动态阈值 p_mean。
        
        参数:
        classification_confidences (list): 每一帧的分类置信度列表。
        
        返回:
        float: 计算得到的改进动态阈值 p_mean。
        """
        n = len(classification_confidences)
        p_mean = 0.0
        
        for m in range(1, n + 1):
            # 计算从第1帧到第m帧的置信度之和
            sum_confidences = sum(classification_confidences[:m])
            # 计算加权和
            p_mean += sum_confidences / m
        mean = sum(classification_confidences)/n
        # 计算平均值
        p_mean /= n
        return p_mean,mean 


def get_tracker_class():
    return BATTrack
