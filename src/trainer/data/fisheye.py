# Copyright (c) 2026 Debashish Sahu. BSD 3-Clause License, as the rest of this repository (see LICENSE).

"""Shared Thin-Prism Fisheye camera layout, CPU projection/unprojection, and packing for CameraData."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

CAMERA_MODEL_PINHOLE = 0
CAMERA_MODEL_FISHEYE_THIN_PRISM = 1
CAMERA_DATA_FLOATS = 48
CAMERA_DATA_BYTES = CAMERA_DATA_FLOATS * 4


def camera_intrinsics(camera) -> tuple[float, float, float, float]:
    """Return (fx, fy, cx, cy) in pixels for ``camera``."""
    w, h = camera.image_size
    p = camera.proj_matrix
    fx = float(p[0, 0]) * float(w) * 0.5
    fy = float(p[1, 1]) * float(h) * 0.5
    cx = (1.0 + float(p[0, 2])) * float(w) * 0.5
    cy = (1.0 + float(p[1, 2])) * float(h) * 0.5
    return fx, fy, cx, cy


def compute_fisheye_max_theta(
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
    dist_k: tuple[float, float, float, float],
    safety_scale: float = 1.15,
) -> float:
    """Largest safe off-axis angle (radians) before distortion folds back or exceeds the frame circle."""
    k1, k2, k3, k4 = (float(x) for x in dist_k)
    max_rx = max(abs(0.0 - cx), abs(float(width) - cx)) / max(abs(fx), 1e-6)
    max_ry = max(abs(0.0 - cy), abs(float(height) - cy)) / max(abs(fy), 1e-6)
    r_limit = float(np.hypot(max_rx, max_ry)) * float(safety_scale)

    thetas = np.linspace(0.0, 0.95 * np.pi, 1900, dtype=np.float64)
    t2 = thetas * thetas
    rd = thetas * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
    drd = 1.0 + t2 * (3.0 * k1 + t2 * (5.0 * k2 + t2 * (7.0 * k3 + t2 * 9.0 * k4)))

    valid = np.where((drd <= 0.15) | (rd > r_limit) | (rd < 0.0))[0]
    if len(valid) > 0:
        idx = max(int(valid[0]) - 1, 10)
        return float(thetas[idx])
    return float(thetas[-1])


def pack_camera_data(camera, lens_exponent: float = 0.0) -> np.ndarray:
    """Pack a Camera into the 48-float (192-byte) ``CameraData`` GPU buffer layout."""
    w, h = camera.image_size
    data = np.zeros(CAMERA_DATA_FLOATS, dtype=np.float32)
    data[0:16] = camera.view_matrix.flatten()
    data[16:32] = camera.proj_matrix.flatten()
    data[32:34] = np.array([w, h], dtype=np.float32)
    data[34] = np.float32(lens_exponent)
    is_fisheye = getattr(camera, "is_fisheye", False)
    data.view(np.uint32)[35] = CAMERA_MODEL_FISHEYE_THIN_PRISM if is_fisheye else CAMERA_MODEL_PINHOLE
    if is_fisheye:
        data[36:40] = np.asarray(camera.dist_k, dtype=np.float32)
        data[40:44] = np.asarray(camera.dist_tp, dtype=np.float32)
        max_theta = float(getattr(camera, "max_theta", 0.0) or 0.0)
        if max_theta <= 0.0:
            fx, fy, cx, cy = camera_intrinsics(camera)
            max_theta = compute_fisheye_max_theta(fx, fy, cx, cy, int(w), int(h), camera.dist_k)
        data[44] = np.float32(max_theta)
    return data


def project_fisheye_thin_prism(
    pts_vs: np.ndarray,
    camera,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project view-space 3D points ``(N, 3)`` using COLMAP THIN_PRISM_FISHEYE.

    Returns ``(uv (N, 2), dist (N,), valid (N,))`` matching ``fisheyeThinPrismProject``.
    """
    pts = np.asarray(pts_vs, dtype=np.float64)
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    r2_xy = x * x + y * y
    r_xy = np.sqrt(r2_xy)
    dist = np.sqrt(r2_xy + z * z)
    theta = np.arctan2(r_xy, z)

    w, h = camera.image_size
    fx, fy, cx, cy = camera_intrinsics(camera)
    max_theta = float(getattr(camera, "max_theta", 0.0) or 0.0)
    if max_theta <= 0.0:
        max_theta = compute_fisheye_max_theta(fx, fy, cx, cy, int(w), int(h), camera.dist_k)

    valid = (dist > 1e-4) & (theta <= max_theta)
    scale = np.where(r_xy > 1e-8, theta / np.maximum(r_xy, 1e-12), 1.0 / np.where(z >= 0.0, np.maximum(z, 1e-6), np.minimum(z, -1e-6)))
    u0 = x * scale
    v0 = y * scale

    k1, k2, k3, k4 = (float(v) for v in camera.dist_k)
    p1, p2, sx1, sy1 = (float(v) for v in camera.dist_tp)
    r2 = u0 * u0 + v0 * v0
    radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * (k3 + r2 * k4)))
    du = u0 * radial + 2.0 * p1 * u0 * v0 + p2 * (r2 + 2.0 * u0 * u0) + sx1 * r2
    dv = v0 * radial + 2.0 * p2 * u0 * v0 + p1 * (r2 + 2.0 * v0 * v0) + sy1 * r2

    px = fx * du + cx
    py = fy * dv + cy
    return np.stack([px, py], axis=-1), dist, valid


def unproject_fisheye_rays(
    u: np.ndarray,
    v: np.ndarray,
    camera,
    iters: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert ``THIN_PRISM_FISHEYE`` pixel coords ``(u, v)`` into unit 3D camera rays and validity mask."""
    fx, fy, cx, cy = camera_intrinsics(camera)
    k1, k2, k3, k4 = (float(val) for val in camera.dist_k)
    p1, p2, sx1, sy1 = (float(val) for val in camera.dist_tp)
    w, h = camera.image_size
    max_theta = float(getattr(camera, "max_theta", 0.0) or 0.0)
    if max_theta <= 0.0:
        max_theta = compute_fisheye_max_theta(fx, fy, cx, cy, int(w), int(h), camera.dist_k)

    xd = (np.asarray(u, dtype=np.float64) - cx) / fx
    yd = (np.asarray(v, dtype=np.float64) - cy) / fy

    # Newton-Raphson inversion of radial + tangential + thin-prism distortion starting from (xd, yd).
    ux = xd.copy()
    uy = yd.copy()
    for _ in range(iters):
        r2 = ux * ux + uy * uy
        radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * (k3 + r2 * k4)))
        drad = k1 + r2 * (2.0 * k2 + r2 * (3.0 * k3 + r2 * 4.0 * k4))
        fx_val = ux * radial + 2.0 * p1 * ux * uy + p2 * (r2 + 2.0 * ux * ux) + sx1 * r2 - xd
        fy_val = uy * radial + 2.0 * p2 * ux * uy + p1 * (r2 + 2.0 * uy * uy) + sy1 * r2 - yd

        j00 = radial + 2.0 * ux * ux * drad + 2.0 * p1 * uy + 6.0 * p2 * ux + 2.0 * sx1 * ux
        j01 = 2.0 * ux * uy * drad + 2.0 * p1 * ux + 2.0 * p2 * uy + 2.0 * sx1 * uy
        j10 = 2.0 * ux * uy * drad + 2.0 * p2 * uy + 2.0 * p1 * ux + 2.0 * sy1 * ux
        j11 = radial + 2.0 * uy * uy * drad + 2.0 * p2 * ux + 6.0 * p1 * uy + 2.0 * sy1 * uy
        det = j00 * j11 - j01 * j10
        inv_det = np.where(np.abs(det) > 1e-12, 1.0 / np.where(np.abs(det) > 1e-12, det, 1.0), 0.0)
        ux = ux - (j11 * fx_val - j01 * fy_val) * inv_det
        uy = uy - (-j10 * fx_val + j00 * fy_val) * inv_det

    theta = np.hypot(ux, uy)
    valid = theta <= max_theta
    sinc = np.where(theta > 1e-6, np.sin(theta) / np.maximum(theta, 1e-12), 1.0 - theta * theta / 6.0)
    rays = np.stack([ux * sinc, uy * sinc, np.cos(theta)], axis=-1)
    rays /= np.maximum(np.linalg.norm(rays, axis=-1, keepdims=True), 1e-12)
    return rays, valid


def fisheye_camera_group_key(camera) -> tuple:
    """Calibration key grouping views that share the same fisheye sensor and optics."""
    fx, fy, cx, cy = camera_intrinsics(camera)
    return (
        tuple(int(s) for s in camera.image_size),
        round(float(fx), 1),
        round(float(fy), 1),
        round(float(cx), 1),
        round(float(cy), 1),
        tuple(round(float(k), 5) for k in camera.dist_k),
        tuple(round(float(t), 5) for t in camera.dist_tp),
    )


def detect_fisheye_mask(
    images_rgb: Sequence[np.ndarray],
    camera,
    *,
    margin: float = 0.09,
    fov_degrees: float = 0.0,
) -> np.ndarray:
    """Detect the illuminated lens circle for a fisheye camera (uint8 255=keep, 0=drop).

    Adapts per lens across circular, cropped, or wide-FoV captures without hardcoded radii:
    flood-fills border-connected dark corners (preserving dark interior objects), optionally
    insets the rim via a border-replicated distance transform, and intersects with valid
    fisheye unprojection rays (plus optional ``fov_degrees`` cap).
    """
    import cv2

    if not images_rgb:
        raise ValueError("detect_fisheye_mask requires at least one sample image")

    lums: list[np.ndarray] = []
    for img in images_rgb:
        arr = np.asarray(img)
        if arr.ndim == 3:
            lum = arr[..., :3].max(axis=2)
        else:
            lum = arr
        if np.issubdtype(lum.dtype, np.floating):
            lum = lum.astype(np.float32) * 255.0
        else:
            lum = lum.astype(np.float32)
        lums.append(lum)

    lum_p90 = np.percentile(np.stack(lums, axis=0), 90, axis=0).astype(np.float32) if len(lums) > 1 else lums[0]
    h, w = lum_p90.shape

    u, v = np.meshgrid(np.arange(w, dtype=np.float64) + 0.5, np.arange(h, dtype=np.float64) + 0.5)
    rays, ray_valid = unproject_fisheye_rays(u, v, camera)
    if fov_degrees > 0.0:
        theta = np.arccos(np.clip(rays[..., 2], -1.0, 1.0))
        ray_valid = ray_valid & (theta <= np.deg2rad(0.5 * float(fov_degrees)))

    if not ray_valid.any():
        return np.zeros((h, w), dtype=np.uint8)

    ref_lum = float(np.percentile(lum_p90[ray_valid], 75))
    thresh = max(20.0, min(35.0, 0.14 * ref_lum))

    # Flood-fill only dark pixels connected to the image edges so interior dark objects stay kept.
    ff = (lum_p90 <= thresh).astype(np.uint8)
    mask_ff = np.zeros((h + 2, w + 2), dtype=np.uint8)
    for x in range(w):
        if ff[0, x] == 1:
            cv2.floodFill(ff, mask_ff, (x, 0), 2)
        if ff[h - 1, x] == 1:
            cv2.floodFill(ff, mask_ff, (x, h - 1), 2)
    for y in range(h):
        if ff[y, 0] == 1:
            cv2.floodFill(ff, mask_ff, (0, y), 2)
        if ff[y, w - 1] == 1:
            cv2.floodFill(ff, mask_ff, (w - 1, y), 2)
    border_dark = ff == 2

    if border_dark.any():
        keep_raw = (~border_dark).astype(np.uint8)
        # Drop stray glare arcs/specks in dark corners while keeping the main illuminated aperture.
        ksize = max(3, min(11, int(round(0.006 * min(h, w))) | 1))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        opened = cv2.morphologyEx(keep_raw, cv2.MORPH_OPEN, kernel)
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
        if n_labels > 1:
            best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            keep_clean = (labels == best).astype(np.uint8)
        else:
            keep_clean = keep_raw

        # Fit a clean circle/oval from unobstructed dark-border rim pixels so dark clothes or
        # shadows near the edge never deform the mask.
        dil_dark = cv2.dilate((1 - keep_clean), np.ones((3, 3), dtype=np.uint8)) > 0
        rim = (keep_clean > 0) & dil_dark
        if h > 6 and w > 6:
            rim[:3, :] = False
            rim[-3:, :] = False
            rim[:, :3] = False
            rim[:, -3:] = False

        ry_pts, rx_pts = np.nonzero(rim)
        if len(rx_pts) >= 32:
            fx_cam, fy_cam, cx_cam, cy_cam = camera_intrinsics(camera)
            cw, ch = camera.image_size
            sx = float(w) / float(cw)
            sy = float(h) / float(ch)
            cx = cx_cam * sx
            cy = cy_cam * sy
            aspect = (fx_cam * sx) / max(fy_cam * sy, 1e-6)

            r_rim_pts = np.hypot((rx_pts.astype(np.float64) + 0.5 - cx) / max(aspect, 1e-6),
                                 ry_pts.astype(np.float64) + 0.5 - cy)
            ang_pts = np.arctan2(ry_pts.astype(np.float64) + 0.5 - cy,
                                 (rx_pts.astype(np.float64) + 0.5 - cx) / max(aspect, 1e-6))
            bins = np.floor((ang_pts + np.pi) / (2.0 * np.pi) * 180.0).astype(int) % 180
            sector_r = [float(np.median(r_rim_pts[bins == b])) for b in np.unique(bins)]
            r_lens = float(np.percentile(sector_r, 75))

            cx_fit, cy_fit = cx, cy
            if len(sector_r) > 150:
                good = r_rim_pts >= np.percentile(r_rim_pts, 50)
                xs = (rx_pts[good].astype(np.float64) + 0.5) / max(aspect, 1e-6)
                ys = ry_pts[good].astype(np.float64) + 0.5
                mat = np.column_stack([2.0 * xs, 2.0 * ys, np.ones_like(xs)])
                sol, _, _, _ = np.linalg.lstsq(mat, xs * xs + ys * ys, rcond=None)
                cx_c = float(sol[0]) * aspect
                cy_c = float(sol[1])
                r_c = float(np.sqrt(max(float(sol[2]) + float(sol[0]) ** 2 + float(sol[1]) ** 2, 1.0)))
                if np.hypot(cx_c - cx, cy_c - cy) < 0.25 * float(min(h, w)):
                    cx_fit, cy_fit, r_lens = cx_c, cy_c, r_c

            r_keep = r_lens * (1.0 - max(0.0, float(margin)))
            keep = (np.hypot((u - cx_fit) / max(aspect, 1e-6), v - cy_fit) <= r_keep) & ray_valid
        else:
            keep = ray_valid
    else:
        keep = ray_valid

    return np.where(keep, 255, 0).astype(np.uint8)
