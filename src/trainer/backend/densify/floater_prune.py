# Copyright (c) 2026 Debashish Sahu. BSD 3-Clause License, as the rest of this repository (see LICENSE).

"""Geometric in-loop floater pruning: near-camera clearance, multi-view visibility, and angular haze."""

from __future__ import annotations

import numpy as np

from trainer.data.dataset import Camera


def compute_floater_keep_mask(
    xyz: np.ndarray,
    log_scales: np.ndarray,
    opacity_logits: np.ndarray,
    cameras: list[Camera],
    *,
    cam_clearance: float = 0.0,
    min_views: int = 0,
    haze_ang_scale: float = 0.0,
    haze_opacity: float = 0.35,
    max_ang_scale: float = 0.0,
    min_opacity: float = 0.0,
    z_near: float = 0.05,
    max_drop_fraction: float = 0.5,
) -> tuple[np.ndarray, dict[str, int]]:
    """Build a boolean keep mask flagging near-lens, low-visibility, and angularly oversized haze splats."""
    n = int(len(xyz))
    if n == 0:
        return np.ones(0, dtype=bool), {"pre_count": 0, "final_count": 0, "dropped": 0}

    drop = np.zeros(n, dtype=bool)
    opa = 1.0 / (1.0 + np.exp(-np.clip(np.asarray(opacity_logits, dtype=np.float32), -30.0, 30.0)))
    smax = np.exp(np.asarray(log_scales, dtype=np.float32)).max(axis=1)

    need_dist = cam_clearance > 0.0 or haze_ang_scale > 0.0 or max_ang_scale > 0.0
    min_d = np.full(n, 1e9, dtype=np.float32)
    if need_dist and cameras:
        cam_centers = np.array(
            [-(c.view_matrix[:3, :3].T @ c.view_matrix[:3, 3]) for c in cameras],
            dtype=np.float32,
        )
        for center in cam_centers:
            np.minimum(min_d, np.linalg.norm(xyz - center[None, :], axis=1), out=min_d)

    ang = smax / np.maximum(min_d, 1e-4)

    dropped_near = 0
    if cam_clearance > 0.0 and cameras:
        m = min_d < float(cam_clearance)
        dropped_near = int(m.sum())
        drop |= m

    dropped_vis = 0
    if min_views > 0 and cameras:
        from trainer.data.fisheye import project_fisheye_thin_prism

        Rs = np.stack([c.view_matrix[:3, :3] for c in cameras])
        ts = np.stack([c.view_matrix[:3, 3] for c in cameras])
        Ps = np.stack([c.proj_matrix for c in cameras])
        vis = np.zeros(n, dtype=np.int32)
        chunk = 200_000
        for i0 in range(0, n, chunk):
            sub = xyz[i0:i0 + chunk]
            vc = np.zeros(len(sub), dtype=np.int32)
            for k, cam in enumerate(cameras):
                vs = sub @ Rs[k].T + ts[k]
                if getattr(cam, "is_fisheye", False):
                    uv, dist, ok = project_fisheye_thin_prism(vs, cam)
                    w, h = cam.image_size
                    vc += (ok & (dist > float(z_near))
                           & (uv[:, 0] >= 0.0) & (uv[:, 0] < float(w))
                           & (uv[:, 1] >= 0.0) & (uv[:, 1] < float(h)))
                else:
                    z = vs[:, 2]
                    ok = z > float(z_near)
                    inv_z = np.where(ok, 1.0 / np.maximum(z, 1e-6), 0.0)
                    x_ndc = (Ps[k, 0, 0] * vs[:, 0] + Ps[k, 0, 2] * z) * inv_z
                    y_ndc = (Ps[k, 1, 1] * vs[:, 1] + Ps[k, 1, 2] * z) * inv_z
                    vc += (ok & (np.abs(x_ndc) <= 1.0) & (np.abs(y_ndc) <= 1.0))
            vis[i0:i0 + chunk] = vc
        m = vis < int(min_views)
        dropped_vis = int(m.sum())
        drop |= m

    dropped_haze = 0
    if haze_ang_scale > 0.0 and cameras:
        m = (ang > float(haze_ang_scale)) & (opa < float(haze_opacity))
        dropped_haze = int(m.sum())
        drop |= m

    dropped_giant = 0
    if max_ang_scale > 0.0 and cameras:
        m = ang > float(max_ang_scale)
        dropped_giant = int(m.sum())
        drop |= m

    dropped_opacity = 0
    if min_opacity > 0.0:
        m = opa < float(min_opacity)
        dropped_opacity = int(m.sum())
        drop |= m

    dropped_total = int(drop.sum())
    if dropped_total > int(max_drop_fraction * n):
        return np.ones(n, dtype=bool), {
            "pre_count": n,
            "final_count": n,
            "dropped": 0,
            "skipped_over_cap": 1,
            "near": dropped_near,
            "vis": dropped_vis,
            "haze": dropped_haze,
            "giant": dropped_giant,
            "opacity": dropped_opacity,
        }

    keep = ~drop
    return keep, {
        "pre_count": n,
        "final_count": n - dropped_total,
        "dropped": dropped_total,
        "skipped_over_cap": 0,
        "near": dropped_near,
        "vis": dropped_vis,
        "haze": dropped_haze,
        "giant": dropped_giant,
        "opacity": dropped_opacity,
    }


def prune_floaters(
    pipeline,
    cameras: list[Camera],
    *,
    cam_clearance: float = 0.0,
    min_views: int = 0,
    haze_ang_scale: float = 0.0,
    haze_opacity: float = 0.35,
    max_ang_scale: float = 0.0,
    min_opacity: float = 0.0,
    z_near: float = 0.05,
    max_drop_fraction: float = 0.5,
) -> dict[str, int]:
    """Prune flagged floater splats from ``pipeline`` in place and compact GPU buffers."""
    pipeline.runtime.wait_for_idle()
    count = int(pipeline.primitives.count())
    if count <= 0:
        return {"pre_count": 0, "final_count": 0, "dropped": 0}
    raw = pipeline.buffers.primitive.values.to_numpy().view(np.float32).reshape(-1, 14)[:count]
    xyz = np.ascontiguousarray(raw[:, 0:3], dtype=np.float32)
    log_scales = np.ascontiguousarray(raw[:, 3:6], dtype=np.float32)
    opacity_logits = np.ascontiguousarray(raw[:, 10], dtype=np.float32)

    keep, stats = compute_floater_keep_mask(
        xyz,
        log_scales,
        opacity_logits,
        cameras,
        cam_clearance=cam_clearance,
        min_views=min_views,
        haze_ang_scale=haze_ang_scale,
        haze_opacity=haze_opacity,
        max_ang_scale=max_ang_scale,
        min_opacity=min_opacity,
        z_near=z_near,
        max_drop_fraction=max_drop_fraction,
    )
    if stats["dropped"] > 0:
        mask = np.zeros(pipeline.max_splats, dtype=np.uint32)
        mask[:count] = keep.astype(np.uint32)
        pipeline.simple_densifier.compact_mask(mask)
        pipeline.runtime.wait_for_idle()
    return stats
