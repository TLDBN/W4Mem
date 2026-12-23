import torch


def pose_to_rotation(pose):
    """Camera-to-world rotation for poses [..., x, y, z, pitch, yaw] in degrees."""
    pitch = torch.deg2rad(pose[..., 3])
    yaw = torch.deg2rad(pose[..., 4])
    cp, sp = torch.cos(pitch), torch.sin(pitch)
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    one, zero = torch.ones_like(pitch), torch.zeros_like(pitch)
    r_pitch = torch.stack((one, zero, zero, zero, cp, -sp, zero, sp, cp), dim=-1).reshape(*pose.shape[:-1], 3, 3)
    r_yaw = torch.stack((cy, zero, sy, zero, one, zero, -sy, zero, cy), dim=-1).reshape(*pose.shape[:-1], 3, 3)
    return torch.matmul(r_yaw, r_pitch)


def pose_to_c2w(pose):
    c2w = torch.eye(4, device=pose.device, dtype=pose.dtype).expand(*pose.shape[:-1], 4, 4).clone()
    c2w[..., :3, :3] = pose_to_rotation(pose)
    c2w[..., :3, 3] = pose[..., :3]
    return c2w


def intrinsics(image_hw, vertical_fov):
    """[..., fx, fy, cx, cy] of a square-pixel pinhole camera."""
    image_hw = image_hw.to(dtype=torch.float32)
    image_h, image_w = image_hw.unbind(dim=-1)
    half_fov = torch.deg2rad(torch.as_tensor(float(vertical_fov), device=image_hw.device, dtype=image_hw.dtype)) * 0.5
    focal = 0.5 * image_h / torch.tan(half_fov)
    return torch.stack((focal, focal, 0.5 * image_w, 0.5 * image_h), dim=-1)
