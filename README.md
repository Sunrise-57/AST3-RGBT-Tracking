# Test-Time Training with Adaptive Supervision for RGB-T Tracking

Code for the paper **“Test-Time Training with Adaptive Supervision for RGB-T Tracking”** (2026).

The paper introduces **AST3** (Adaptive-Supervision Test-Time Training) for RGB-Thermal tracking. AST3 uses a two-stream backbone with three prediction heads for RGB, TIR, and fused RGBT outputs. For each frame it selects the most reliable prediction using Peak Entropy (PE) as a detached supervision anchor, then applies Confidence-Guided Alignment (CGA) to the remaining predictions during test-time training.

## Repository layout

| Path | Contents |
| --- | --- |
| `lib/models/bat/` | Two-stream backbone, adapters, prediction heads, and fusion modules |
| `lib/train/actors/` | Training actors and AST3 objectives |
| `lib/train/data/` | Data loading, sampling, augmentation, and crop utilities |
| `lib/train/trainers/` | Training and validation loops |
| `lib/test/tracker/` | AST3 tracker (`bat_pri_e_nosfm_3op_init.py`) and related tracker implementations |
| `lib/test/parameter/` | Tracker parameter and checkpoint loading |
| `experiments/bat/` | Training configuration files |
| `tracking/` | Training launcher utilities |
| `TEST/test_pri_e_nosfm_3op_init.py` | Main RGBT evaluation entry |

## Setup

The code was developed for Python 3.7+ with CUDA GPUs and PyTorch. Install a PyTorch/CUDA build for your machine and then:

```bash
pip install -r requirements.txt
```

Some optional legacy data loaders use packages that are not needed for the main LasHeR experiment. `jpeg4py` may require system JPEG headers when no prebuilt wheel is available.

## Data and checkpoints

Datasets, pretrained weights, checkpoints, and tracking outputs are not included.

- Update `MODEL.PRETRAIN_FILE` in the selected config under `experiments/bat/` to the path of the AST3 or backbone checkpoint.
- Update dataset roots in `lib/train/admin/local.py` and `lib/test/evaluation/local.py`.
- Update dataset roots in `TEST/test_pri_e_nosfm_3op_init.py` if needed. Lab-specific paths are replaced by `/path/to/...` placeholders in this release.
- Checkpoint paths passed to evaluation are resolved relative to the repository root through the tracker parameter loader.

Evaluation expects the standard RGBT layouts:

- **GTOT**: `v/`, `i/`, `groundTruth_v.txt`, `groundTruth_i.txt`
- **RGBT210 / RGBT234**: `visible/`, `infrared/`, plus `init.txt` for RGBT210 or `visible.txt` / `infrared.txt` for RGBT234
- **LasHeR**: `visible/`, `infrared/`, `visible.txt`, `infrared.txt`

## Training

Example two-GPU training with the main AST3 configuration:

```bash
python -m torch.distributed.run --standalone --nproc_per_node=2 \
  lib/train/run_training.py \
  --script bat --config rgbt \
  --save_dir output --seed 0 --use_wandb 0
```

Configuration variants live under `experiments/bat/`.

## Evaluation

After placing a checkpoint in the output directory expected by the parameter loader (for example `output/checkpoints/train/bat/rgbt/BATrack_ep0020.pth.tar`):

```bash
python TEST/test_pri_e_nosfm_3op_init.py \
  --yaml_name rgbt \
  --dataset_name RGBT210 \
  --output_dir output \
  --epoch 20 \
  --threads 2 --num_gpus 2
```

See `python TEST/test_pri_e_nosfm_3op_init.py --help` for the update interval, learning-rate, and Top-K options. The script writes predicted boxes and modality labels under `test_workspace_pri_e_nosfm_3op_init*`.

## Citation

If you use this code, please cite:

> **Test-Time Training with Adaptive Supervision for RGB-T Tracking** (2026).

## License

MIT — see [LICENSE](LICENSE).
