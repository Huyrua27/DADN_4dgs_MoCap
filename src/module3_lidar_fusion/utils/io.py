"""I/O helpers for Module 3 — load LiDAR frames, save results."""
import numpy as np
from pathlib import Path


def _load_colmap_points(points_txt: Path) -> np.ndarray:
    pts = []
    with points_txt.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            cols = line.split()
            if len(cols) < 4:
                continue
            pts.append([float(cols[1]), float(cols[2]), float(cols[3])])
    if not pts:
        return np.zeros((0, 3), dtype=np.float32)
    return np.asarray(pts, dtype=np.float32)


def _load_intrinsics_from_colmap(cameras_txt: Path) -> np.ndarray:
    with cameras_txt.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            cols = line.split()
            model = cols[1]
            if model not in {"PINHOLE", "SIMPLE_PINHOLE"}:
                continue
            if model == "PINHOLE":
                fx, fy, cx, cy = map(float, cols[4:8])
            else:
                fval, cx, cy = map(float, cols[4:7])
                fx = fy = fval
            K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
            return K
    return np.eye(3, dtype=np.float32)


def _quat_to_rot(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    q /= np.linalg.norm(q) + 1e-12
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def _load_poses_from_colmap(images_txt: Path) -> dict:
    poses = {}
    with images_txt.open("r", encoding="utf-8", errors="ignore") as f:
        non_comment = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]

    for i in range(0, len(non_comment), 2):
        cols = non_comment[i].split()
        if len(cols) < 10:
            continue
        qw, qx, qy, qz = map(float, cols[1:5])
        tx, ty, tz = map(float, cols[5:8])
        name = cols[9]

        pose = np.eye(4, dtype=np.float32)
        pose[:3, :3] = _quat_to_rot(qw, qx, qy, qz)
        pose[:3, 3] = np.array([tx, ty, tz], dtype=np.float32)
        poses[name] = pose
    return poses


def load_lidar_frame(session_dir: str, frame_id: int) -> np.ndarray:
    """
    Load (N, 3) LiDAR point cloud for a given frame.
    Expects output format from Module 1.
    """
    sdir = Path(session_dir)
    candidates = [
        sdir / "point_cloud" / f"{frame_id:05d}.npy",
        sdir / "lidar" / f"{frame_id:05d}.npy",
        sdir / "depth_maps" / f"{frame_id:05d}.npy",
        sdir / "sparse" / "points3D.npy",
        sdir / "sparse" / "points3D.txt",
    ]
    for p in candidates:
        if not p.exists():
            continue
        if p.suffix == ".npy":
            arr = np.load(p, allow_pickle=True)
            arr = np.asarray(arr, dtype=np.float32)
            return arr.reshape(-1, 3)
        if p.suffix == ".txt":
            return _load_colmap_points(p)
    raise FileNotFoundError(f"No LiDAR/point-cloud source found for frame {frame_id} in {session_dir}")


def save_gcs_scores(scores: np.ndarray, out_path: str):
    """Persist GCS scores as .npy for downstream use."""
    np.save(out_path, scores)
    print(f"[GCS] Saved scores to {out_path}")


def load_calibrated_frames(calibrated_dir: str) -> list:
    """
    Load all frames from Module 1 output directory.
    Returns list of dicts: {frame_id, image, depth, K, pose, point_cloud}
    """
    cdir = Path(calibrated_dir)
    if not cdir.exists():
        raise FileNotFoundError(f"Directory not found: {calibrated_dir}")

    rgb_dir = cdir / "rgb"
    if not rgb_dir.exists():
        rgb_dir = cdir / "images"

    depth_dir = cdir / "depth"
    if not depth_dir.exists():
        depth_dir = cdir / "mono_depth"

    sparse_dir = cdir / "sparse"
    K = np.eye(3, dtype=np.float32)
    poses = {}
    if sparse_dir.exists():
        cam_txt = sparse_dir / "cameras.txt"
        img_txt = sparse_dir / "images.txt"
        if cam_txt.exists():
            K = _load_intrinsics_from_colmap(cam_txt)
        if img_txt.exists():
            poses = _load_poses_from_colmap(img_txt)

    if not rgb_dir.exists():
        return []

    img_files = sorted(rgb_dir.glob("*.png")) + sorted(rgb_dir.glob("*.jpg"))
    frames = []
    for idx, img_path in enumerate(img_files):
        frame_id = int(img_path.stem) if img_path.stem.isdigit() else idx
        depth_path = depth_dir / f"{img_path.stem}.png"

        entry = {
            "frame_id": frame_id,
            "image_path": str(img_path),
            "depth_path": str(depth_path) if depth_path.exists() else None,
            "K": K.copy(),
            "pose": poses.get(img_path.name, np.eye(4, dtype=np.float32)),
            "point_cloud": load_lidar_frame(str(cdir), frame_id),
        }
        frames.append(entry)
    return frames
