# Module 2 — Human Pose Estimation & Skinning
> Owner: @Trọng

**Không chỉnh sửa** — module này do @Trọng phụ trách.

## Output format (input cho Module 3 & 4)

```python
{
    "frame_id": int,
    "smpl_params": {
        "betas": np.ndarray,       # (10,) shape coefficients
        "thetas": np.ndarray,      # (72,) pose parameters (axis-angle)
        "trans": np.ndarray,       # (3,) global translation
    },
    "joints": np.ndarray,          # (24, 3) joint positions world frame
    "bone_transforms": np.ndarray, # (24, 4, 4) per-bone LBS transforms
    "lbs_weights": np.ndarray,     # (V, 24) skinning weights per vertex
}
```

Load bằng:
```python
from src.module2_pose_estimation import PoseLoader
loader = PoseLoader("data/processed/skeleton_trajectory/session_001")
trajectory = loader.load_trajectory()  # List[dict] sorted by frame
```
