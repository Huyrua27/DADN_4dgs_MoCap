# Module 1 — Calibration & Sensor Fusion
> Owner: @kiên

**Không chỉnh sửa** — module này do @kiên phụ trách.

## Output format (input cho Module 3 & 4)

Mỗi frame xuất ra một dict dạng:
```python
{
    "frame_id": int,
    "image": np.ndarray,        # (H, W, 3) uint8 RGB
    "depth": np.ndarray,        # (H, W) float32 meters
    "K": np.ndarray,            # (3, 3) camera intrinsics
    "pose": np.ndarray,         # (4, 4) camera extrinsics world-to-cam
    "point_cloud": np.ndarray,  # (N, 3) float32 LiDAR points in world frame
}
```

Load data từ `data/processed/calibrated/` hoặc dùng loader:
```python
from src.module1_calibration import CalibrationLoader
loader = CalibrationLoader("data/processed/calibrated/session_001")
frames = loader.load_all()
```
