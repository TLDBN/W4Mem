"""Memory selection over the causal history of a trajectory.

A query frame reads three kinds of memory:
    anchor         pose-diverse frames of the observed context, fixed for a whole rollout
    revisit        past frames whose view covers the query's field of view
    complementary  past frames that share area with the query and the revisits but see it from new poses
"""

from functools import lru_cache

import numpy as np
import torch

from .camera import intrinsics, pose_to_rotation

ROLES = ("anchor", "complementary", "revisit")
FOV_RADIUS = 30.0
FOV_POINTS = 4096
COARSE_GRID = (4, 6, 2)
FINE_GRID = (8, 14, 8)


def _pose_tensor(poses):
    return torch.as_tensor(poses, dtype=torch.float32)[:, :5]


def _wrap_degrees(diff):
    return torch.abs(torch.remainder(diff + 180.0, 360.0) - 180.0)


def _forward_dirs(poses):
    return pose_to_rotation(poses)[..., :, 2]


def _focal(cfg, device):
    image_hw = torch.as_tensor(np.asarray(cfg.image_hw, dtype=np.float32), device=device)
    fx, fy = intrinsics(image_hw, cfg.vertical_fov)[:2]
    return image_hw, fx, fy


def _inside_fov(points, poses, cfg):
    """[num_poses, num_points] visibility of world points in each camera frustum."""
    vectors = points[None, :, :] - poses[:, None, :3]
    camera = torch.einsum("bij,bnj->bni", pose_to_rotation(poses).transpose(-1, -2), vectors)
    image_hw, fx, fy = _focal(cfg, points.device)
    image_h, image_w = image_hw.unbind(dim=-1)
    z = camera[..., 2]
    return (z > 0) & (camera[..., 0].abs() <= z * (0.5 * image_w / fx)) & (camera[..., 1].abs() <= z * (0.5 * image_h / fy))


@lru_cache(maxsize=1)
def _unit_ball(num_points):
    """Deterministic Fibonacci points filling the unit ball."""
    idx = torch.arange(num_points, dtype=torch.float32)
    z = 1.0 - 2.0 * ((idx + 0.5) * (1.0 / float(num_points)))
    xy = torch.sqrt((1.0 - z * z).clamp_min(0.0))
    theta = idx * 2.399963229728653
    directions = torch.stack([xy * torch.cos(theta), xy * torch.sin(theta), z], dim=-1)
    return directions * torch.pow((idx + 0.5) * (1.0 / float(num_points)), 1.0 / 3.0)[:, None]


@lru_cache(maxsize=4)
def _frustum_points(grid, image_hw, vertical_fov):
    """Camera-frame probe points on a pixel grid at several depths."""
    grid_h, grid_w, depth_count = grid
    hw = torch.as_tensor(image_hw, dtype=torch.float32)
    image_h, image_w = hw.unbind(dim=-1)
    fx, fy, cx, cy = intrinsics(hw, vertical_fov)
    ys = (torch.arange(grid_h, dtype=torch.float32) + 0.5) * image_h / grid_h
    xs = (torch.arange(grid_w, dtype=torch.float32) + 0.5) * image_w / grid_w
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    directions = torch.stack(((xx - cx) / fx, (yy - cy) / fy, torch.ones_like(xx)), dim=-1)
    directions = directions / directions.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    depths = torch.linspace(FOV_RADIUS / depth_count, FOV_RADIUS, depth_count, dtype=torch.float32)
    return (depths[:, None, None, None] * directions[None]).reshape(-1, 3)


def _pose_distance(left, right):
    translation = torch.linalg.vector_norm(left[:, None, :3] - right[None, :, :3], dim=-1) / FOV_RADIUS
    dot = (_forward_dirs(left)[:, None] * _forward_dirs(right)[None]).sum(dim=-1).clamp(-1.0, 1.0)
    return translation + torch.acos(dot) / torch.pi


def history(target, history_start, cfg):
    """Causal candidates of a query frame, excluding the local window that the model already sees."""
    return np.arange(history_start, max(history_start, target - cfg.local_exclusion), dtype=np.int64)


def select_anchors(poses, candidates, count):
    """Farthest-point sampling in pose space, seeded with the earliest candidate."""
    if count <= 0 or len(candidates) == 0:
        return np.empty((0,), dtype=np.int64)
    if len(candidates) <= count:
        return candidates[:count]
    poses = _pose_tensor(poses)
    candidate_poses = poses[torch.as_tensor(candidates, device=poses.device)]
    spatial = torch.cdist(candidate_poses[:, :3], candidate_poses[:, :3])
    angular = torch.linalg.vector_norm(_wrap_degrees(candidate_poses[:, None, 3:] - candidate_poses[None, :, 3:]), dim=-1)
    pairwise = torch.sqrt(spatial.square() + angular.square())
    if not bool((pairwise > 0).any()):
        return candidates[:count]
    available = torch.ones(len(candidates), dtype=torch.bool, device=poses.device)
    selected = [0]
    available[0] = False
    dists = pairwise[selected].min(dim=0).values.masked_fill(~available, float("-inf"))
    for _ in range(count - 1):
        farthest = int(dists.argmax())
        if not bool(available[farthest]):
            break
        selected.append(farthest)
        available[farthest] = False
        dists = torch.minimum(dists, pairwise[farthest]).masked_fill(~available, float("-inf"))
    return candidates[sorted(selected)]


def select_revisit(poses, target, history_start, cfg):
    """Greedy cover of the query's view by past views, each covering at least ``revisit_fov_threshold`` of it."""
    candidates = history(target, history_start, cfg)
    if cfg.revisit <= 0 or len(candidates) == 0:
        return np.empty((0,), dtype=np.int64)
    poses = _pose_tensor(poses)
    target_pose = poses[target : target + 1]

    if len(candidates) > cfg.revisit_preselect_topk:
        cand = torch.as_tensor(candidates)
        rank = _pose_distance(poses[cand], target_pose).min(dim=1).values.to(torch.float64) - cand.to(torch.float64) * 1e-12
        candidates = cand[torch.topk(rank, k=cfg.revisit_preselect_topk, largest=False, sorted=True).indices].numpy()
    cand = torch.as_tensor(candidates)
    cand_poses = poses[cand]

    points = target_pose[0, :3] + _unit_ball(FOV_POINTS) * FOV_RADIUS
    points = points[_inside_fov(points, target_pose, cfg).any(dim=0)]
    if points.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)
    inside = _inside_fov(points, cand_poses, cfg)
    fov = inside.float().mean(dim=1)

    rotation_t = pose_to_rotation(target_pose).transpose(-1, -2)
    origin = torch.einsum("tij,ctj->cti", rotation_t, cand_poses[:, None, :3] - target_pose[None, :, :3])
    direction = torch.einsum("tij,cj->cti", rotation_t, _forward_dirs(cand_poses))
    moment = torch.linalg.vector_norm(torch.linalg.cross(origin, direction, dim=-1), dim=-1)
    plucker = (direction[..., 2].clamp(0.0, 1.0) * torch.exp(-moment / cfg.plucker_moment_radius)).max(dim=1).values
    gaps = target - cand

    keep = torch.nonzero(fov >= cfg.revisit_fov_threshold, as_tuple=False).flatten()
    if keep.numel() == 0:
        return np.empty((0,), dtype=np.int64)
    cand, inside, fov, plucker, gaps = cand[keep], inside[keep], fov[keep], plucker[keep], gaps[keep]

    remaining = torch.ones(len(cand), dtype=torch.bool)
    covered = torch.zeros(inside.shape[1], dtype=torch.bool)
    selected = []
    for _ in range(cfg.revisit):
        rows = torch.nonzero(remaining, as_tuple=False).flatten()
        if rows.numel() == 0:
            break
        gains = (inside & ~covered[None]).float().mean(dim=1)
        for values in (gains, fov, plucker, -gaps.float()):
            vals = values[rows]
            rows = rows[vals == vals.max()]
            if rows.numel() == 1:
                break
        row = int(rows[0])
        selected.append(row)
        covered |= inside[row]
        remaining[row] = False
    if float(covered.float().mean()) < cfg.revisit_min_coverage:
        return np.empty((0,), dtype=np.int64)
    return np.sort(cand[selected].numpy())


def _frustum_overlap(poses, candidates, references, cfg, grid):
    """[C, R] fraction of each reference frustum probe that is visible to each candidate."""
    ref_poses = poses[references]
    probes = torch.einsum("rij,pj->rpi", pose_to_rotation(ref_poses), _frustum_points(grid, tuple(cfg.image_hw), cfg.vertical_fov))
    probes = probes + ref_poses[:, None, :3]
    cand_poses = poses[candidates]
    vectors = probes[:, None] - cand_poses[None, :, None, :3]
    camera = torch.einsum("cij,rcpj->rcpi", pose_to_rotation(cand_poses).transpose(-1, -2), vectors)
    image_hw, fx, fy = _focal(cfg, poses.device)
    image_h, image_w = image_hw.unbind(dim=-1)
    z = camera[..., 2]
    inside = (
        (z > 0)
        & (camera[..., 0].abs() <= z * (0.5 * image_w / fx))
        & (camera[..., 1].abs() <= z * (0.5 * image_h / fy))
        & (vectors.square().sum(dim=-1) <= FOV_RADIUS**2)
    )
    return inside.float().mean(dim=-1).transpose(0, 1)


def select_complementary(poses, target, history_start, revisit, cfg):
    """Views sharing area with the query or its revisits, chosen by farthest-point sampling in pose space."""
    candidates = history(target, history_start, cfg)
    candidates = candidates[~np.isin(candidates, revisit)]
    if cfg.complementary <= 0 or len(candidates) == 0:
        return np.empty((0,), dtype=np.int64)
    poses = _pose_tensor(poses)
    cand = torch.as_tensor(candidates)
    references = torch.as_tensor(np.concatenate([[target], revisit]).astype(np.int64))

    coarse = _frustum_overlap(poses, cand, references, cfg, COARSE_GRID)
    distance = _pose_distance(poses[cand], poses[references])
    recency = cand.to(torch.float64) * 1e-12
    per_score = max(1, cfg.complementary_shortlist // 2)
    per_view = max(1, cfg.complementary_shortlist - per_score)
    shortlist = []
    for r in range(len(references)):
        shortlist.append(torch.topk(coarse[:, r].to(torch.float64) + recency, k=min(per_score, len(cand))).indices)
        shortlist.append(torch.topk((coarse[:, r] * distance[:, r]).to(torch.float64) + recency, k=min(per_view, len(cand))).indices)
    cand = cand[torch.unique(torch.cat(shortlist), sorted=True)]

    fine = _frustum_overlap(poses, cand, references, cfg, FINE_GRID).max(dim=1).values
    keep = fine >= cfg.complementary_overlap_threshold
    if not bool(keep.any()):
        return np.empty((0,), dtype=np.int64)
    cand, fine = cand[keep], fine[keep]
    cand_poses = poses[cand]

    min_dist = _pose_distance(cand_poses, poses[torch.unique(references, sorted=True)]).min(dim=1).values
    available = torch.ones(len(cand), dtype=torch.bool)
    selected = []
    for _ in range(min(cfg.complementary, len(cand))):
        rows = torch.nonzero(available, as_tuple=False).flatten()
        vals = min_dist[rows]
        if float(vals.max()) < cfg.complementary_min_pose_novelty:
            break
        tied = rows[vals == vals.max()]
        if tied.numel() > 1:
            scores = fine[tied]
            tied = tied[scores == scores.max()]
        row = int(tied[torch.argmax(cand[tied])])
        selected.append(row)
        available[row] = False
        min_dist = torch.minimum(min_dist, _pose_distance(cand_poses, cand_poses[row : row + 1]).flatten())
        min_dist = min_dist.masked_fill(~available, float("-inf"))
    return np.sort(cand[selected].numpy())


def select_memory(poses, target, history_start, anchors, cfg):
    """Memory of one query frame: fixed anchors plus revisit and complementary views."""
    revisit = select_revisit(poses, target, history_start, cfg)
    complementary = select_complementary(poses, target, history_start, revisit, cfg)
    return {"anchor": anchors, "complementary": complementary, "revisit": revisit}
