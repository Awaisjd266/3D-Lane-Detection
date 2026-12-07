"""Optional metric-camera projection loss; requires measured image-plane labels."""
import torch


def project(points, matrix):
    homogeneous = points @ matrix[:, :3].T
    if matrix.shape[1] == 4:
        homogeneous = homogeneous + matrix[:, 3]
    depth = homogeneous[..., 2]
    return homogeneous[..., :2] / depth.clamp_min(1e-6)[..., None], depth


def projection_loss(mu, target_uv, valid, matrix):
    uv, depth = project(mu.float(), matrix.float())
    mask = valid & (depth > 0) & torch.isfinite(target_uv).all(-1)
    return (uv[mask] - target_uv[mask]).abs().mean() if mask.any() else mu.sum() * 0
