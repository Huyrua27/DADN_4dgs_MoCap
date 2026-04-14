"""Debug visualizations for LiDAR fusion — GCS heatmaps, depth overlays."""


def visualize_gcs(gaussian_positions, scores, lidar_points=None, out_path=None):
    """
    Color Gaussians by confidence: green = reliable, red = uncertain.
    TODO: implement with plotly or open3d.
    """
    raise NotImplementedError


def visualize_depth_overlay(image, rendered_depth, lidar_depth, out_path=None):
    """
    Side-by-side: RGB | rendered depth | LiDAR sparse depth overlay.
    TODO: implement with matplotlib.
    """
    raise NotImplementedError
