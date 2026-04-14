# 4DGS Human MoCap — Sprint 1

Core 4DGS rendering pipeline from iPhone RGB + LiDAR input.

## Cấu trúc

```
src/
├── module1_calibration/      # @kiên  — LiDAR-Camera sync, Rolling Shutter (KHÔNG CHỈNH SỬA)
├── module2_pose_estimation/  # @Trọng — SMPL fitting, LBS weights (KHÔNG CHỈNH SỬA)
├── module3_lidar_fusion/     # @CowTcT — LiGSM loss, GCS, metric anchoring
│   ├── joint_loss/           #   photometric + LiDAR depth loss
│   ├── gcs/                  #   Geometric Confidence Score per Gaussian
│   ├── metric_anchoring/     #   scale alignment + ground plane
│   └── utils/
├── module4_4dgs_core/        # @Trần Huy — Gaussian init, binding, training, HexPlane
│   ├── gaussian_init/        #   seed from LiDAR point cloud
│   ├── binding/              #   LBS bind Gaussians to skeleton
│   ├── training/             #   training loop + data loader
│   ├── hexplane/             #   HexPlane 4D space-time representation
│   ├── mlp_deformation/      #   MLP deformation field
│   └── utils/
└── module5_renderer/         # Cả nhóm — gsplat rasterizer, eval, demo
    ├── rasterizer/           #   GSplatRenderer wrapper
    ├── evaluation/           #   PSNR / SSIM / LPIPS / Chamfer
    ├── demo/                 #   end-to-end demo pipeline
    └── profiling/            #   FPS benchmark (target: >80 FPS)
```

## Data flow

```
iPhone (RGB + LiDAR)
  → [Module 1] calibrated frames: {image, depth, K, pose, point_cloud}
  → [Module 2] skeleton trajectory: {joints, bone_transforms, lbs_weights}
  → [Module 3] GCS scores + metric scale
  → [Module 4] trained 4D Gaussians
  → [Module 5] free-viewpoint render + evaluation
```

## Chạy nhanh

```bash
pip install -r requirements.txt

# Training
python scripts/run_training.py --session data/processed/session_001

# Eval
python scripts/run_eval.py --checkpoint outputs/checkpoints/iter_30000.pt --session data/processed/session_001

# Demo
python scripts/run_demo.py --session data/processed/session_001
```

## Tests

```bash
pytest tests/
```

## Format dữ liệu

Xem README trong từng module:
- Module 1 output: `src/module1_calibration/README.md`
- Module 2 output: `src/module2_pose_estimation/README.md`
