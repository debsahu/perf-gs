# Copyright (c) 2026 Debashish Sahu. BSD 3-Clause License, as the rest of this repository (see LICENSE).

"""Unit & GPU tests for native THIN_PRISM_FISHEYE + 3DGUT support."""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from _pipeline_testkit import TestPipeline
from test_gradients import PARAM_TABLE
from trainer.backend.compute.device import create_device
from trainer.backend.densify.floater_prune import compute_floater_keep_mask
from trainer.config.config import GeometryConfig, LossConfig, RasterConfig
from trainer.config.validation import ConfigError
from trainer.data.colmap import ColmapDataset, ColmapImageEntry, load_colmap
from trainer.data.dataset import Camera, simple_camera
from trainer.data.fisheye import (
    CAMERA_DATA_FLOATS,
    CAMERA_MODEL_FISHEYE_THIN_PRISM,
    CAMERA_MODEL_PINHOLE,
    compute_fisheye_max_theta,
    detect_fisheye_mask,
    pack_camera_data,
    project_fisheye_thin_prism,
    unproject_fisheye_rays,
)
from trainer.data.priors import PriorDataset
from trainer.frontend.scene import load_scene_context

B2_DINING = Path("/Users/debsahu/Workspace/slam/work/b2_dining")


def _make_fisheye_camera(
    width: int = 64,
    height: int = 64,
    fx: float = 18.0,
    fy: float = 18.0,
    cx: float | None = None,
    cy: float | None = None,
    dist_k: tuple[float, float, float, float] = (0.05, 0.01, -0.001, -0.008),
    dist_tp: tuple[float, float, float, float] = (0.001, -0.001, 0.0005, -0.0005),
) -> Camera:
    cx = float(width) * 0.5 if cx is None else float(cx)
    cy = float(height) * 0.5 if cy is None else float(cy)
    proj = np.zeros((4, 4), dtype=np.float32)
    proj[0, 0] = np.float32(2.0 * fx / float(width))
    proj[1, 1] = np.float32(2.0 * fy / float(height))
    proj[0, 2] = np.float32(2.0 * cx / float(width) - 1.0)
    proj[1, 2] = np.float32(2.0 * cy / float(height) - 1.0)
    proj[2, 2] = np.float32(1.0)
    proj[3, 2] = np.float32(1.0)
    max_theta = compute_fisheye_max_theta(fx, fy, cx, cy, width, height, dist_k)
    return Camera(
        view_matrix=np.eye(4, dtype=np.float32),
        proj_matrix=proj,
        image_size=(width, height),
        camera_model="fisheye_thin_prism",
        dist_k=dist_k,
        dist_tp=dist_tp,
        max_theta=max_theta,
    )


def _gpu_device(**defines):
    try:
        return create_device(backend="vulkan", defines=defines or None)
    except Exception as exc:
        pytest.skip(f"vulkan unavailable: {exc}")


@pytest.mark.skipif(not (B2_DINING / "sparse/0").exists(), reason="b2_dining dataset not present")
def test_load_colmap_b2_dining_and_init_ply() -> None:
    ds = load_colmap(
        B2_DINING,
        width=1280,
        height=1280,
        init_ply=B2_DINING / "dense" / "roma_dining.ply",
    )
    assert len(ds.images) == 132
    assert all(img.camera.camera_model == "fisheye_thin_prism" for img in ds.images)
    assert all(img.camera.is_fisheye for img in ds.images)
    assert all(img.camera.max_theta > 1.5 for img in ds.images)
    pts = ds.initial_points
    assert pts["means"].shape == (714_882, 3)
    assert np.all(np.isfinite(pts["means"]))
    assert np.all(np.isfinite(pts["log_scales"]))
    assert np.all(np.isfinite(pts["color_logits"]))


def test_fisheye_roundtrip_and_camera_packing() -> None:
    cam = _make_fisheye_camera(
        width=1024,
        height=1024,
        fx=180.0,
        fy=180.0,
        dist_k=(0.02, 0.005, 0.0, 0.0),
        dist_tp=(0.001, -0.001, 0.0005, -0.0005),
    )
    assert cam.max_theta > np.deg2rad(108.0)
    thetas = np.deg2rad(np.array([0.0, 15.0, 45.0, 75.0, 90.0, 105.0], dtype=np.float64))
    phis = np.linspace(0.2, 5.4, len(thetas), dtype=np.float64)
    rays = np.stack([
        np.sin(thetas) * np.cos(phis),
        np.sin(thetas) * np.sin(phis),
        np.cos(thetas),
    ], axis=-1)
    pts_vs = rays * 2.5
    uv, dist, valid = project_fisheye_thin_prism(pts_vs, cam)
    assert np.all(valid)
    np.testing.assert_allclose(dist, 2.5, atol=1e-6)

    unproj, uvalid = unproject_fisheye_rays(uv[:, 0], uv[:, 1], cam)
    assert np.all(uvalid)
    dots = np.clip(np.sum(rays * unproj, axis=-1), -1.0, 1.0)
    ang_err = np.arccos(dots)
    assert np.max(ang_err) < 1e-5, f"max round-trip error {np.max(ang_err)}"

    pin = simple_camera(64, 64, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0))
    pin_buf = pack_camera_data(pin, lens_exponent=0.25)
    assert pin_buf.shape == (CAMERA_DATA_FLOATS,)
    assert pin_buf.view(np.uint32)[35] == CAMERA_MODEL_PINHOLE

    fish_buf = pack_camera_data(cam, lens_exponent=0.25)
    assert fish_buf.shape == (CAMERA_DATA_FLOATS,)
    assert fish_buf.view(np.uint32)[35] == CAMERA_MODEL_FISHEYE_THIN_PRISM
    np.testing.assert_allclose(fish_buf[36:40], cam.dist_k, rtol=1e-6)
    np.testing.assert_allclose(fish_buf[40:44], cam.dist_tp, rtol=1e-6)
    assert float(fish_buf[44]) == pytest.approx(cam.max_theta, rel=1e-6)


def test_fisheye_gpu_forward_wide_fov_beyond_90_deg() -> None:
    device = _gpu_device()
    cam = _make_fisheye_camera(width=64, height=64, fx=15.0, fy=15.0, dist_k=(0.0, 0.0, 0.0, 0.0),
                               dist_tp=(0.0, 0.0, 0.0, 0.0))
    assert cam.max_theta > np.deg2rad(105.0)

    # One on-axis splat (z > 0) and one beyond 90 deg (z < 0 at theta = 100 deg).
    theta_wide = np.deg2rad(100.0)
    means = np.array([
        [0.0, 0.0, 2.0],
        [2.0 * np.sin(theta_wide), 0.0, 2.0 * np.cos(theta_wide)],
    ], dtype=np.float32)
    assert means[1, 2] < 0.0

    p = TestPipeline(device=device, width=64, height=64, max_splats=16,
                     loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0))
    p.set_primitive_from_numpy(
        means=means,
        log_scales=np.log(np.full((2, 3), 0.14, dtype=np.float32)),
        rot_quats=np.tile(np.array([1.0, 0.0, 0.0, 0.0], np.float32), (2, 1)),
        opacities=np.array([0.95, 0.95], dtype=np.float32),
        color_logits=np.array([[3.0, -3.0, -3.0], [-3.0, 3.0, -3.0]], dtype=np.float32),
    )
    p.targets.set_image(np.zeros((64, 64, 3), dtype=np.float32))
    with p.commands.recording("fisheye_fwd"):
        p.rasterize(cam)
    p.runtime.wait_for_idle()

    img = p.buffers.raster.output_image.to_numpy()[..., :3]
    uv, _, valid = project_fisheye_thin_prism(means, cam)
    assert np.all(valid)

    u0, v0 = int(round(uv[0, 0])), int(round(uv[0, 1]))
    u1, v1 = int(round(uv[1, 0])), int(round(uv[1, 1]))
    assert img[v0, u0, 0] > 0.3, f"on-axis red splat missing at ({u0},{v0}): {img[v0, u0]}"
    assert img[v1, u1, 1] > 0.3, f"theta=100deg green splat missing at ({u1},{v1}): {img[v1, u1]}"
    assert float(img[0, 0].max()) < 1e-3, "far background pixel unexpectedly lit"


@pytest.mark.parametrize("mip_enabled", [False, True])
def test_fisheye_3dgut_backward_finite_difference(mip_enabled: bool) -> None:
    device = _gpu_device()
    w = h = 24
    cam = _make_fisheye_camera(
        width=w, height=h, fx=7.2, fy=7.2,
        dist_k=(0.02, 0.005, 0.0, 0.0),
        dist_tp=(0.001, -0.001, 0.0005, -0.0005),
    )
    assert cam.max_theta > np.deg2rad(105.0)
    p = TestPipeline(
        device=device,
        width=w,
        height=h,
        max_splats=16,
        loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0),
        raster_config=RasterConfig(mip_enabled=mip_enabled, kernel_size=0.1 if mip_enabled else 0.3),
    )

    theta_wide = np.deg2rad(96.0)
    scene = {
        "means": np.array([
            [0.08, 0.05, 2.5],
            [0.9, 0.35, 1.4],
            [2.0 * np.sin(theta_wide) * 0.7, 2.0 * np.sin(theta_wide) * 0.7, 2.0 * np.cos(theta_wide)],
        ], dtype=np.float32),
        "log_scales": np.log(np.array([
            [0.45, 0.32, 0.22],
            [0.36, 0.24, 0.30],
            [0.38, 0.26, 0.33],
        ], dtype=np.float32)),
        "rot_quats": np.array([
            [0.96, 0.14, -0.18, 0.15],
            [0.90, -0.20, 0.32, 0.22],
            [0.88, 0.25, 0.15, -0.37],
        ], dtype=np.float32),
        "opacities": np.array([0.8, 0.65, 0.75], dtype=np.float32),
        "color_logits": np.array([
            [1.2, -1.0, -0.8],
            [-1.1, 1.3, -0.9],
            [-0.8, -1.0, 1.4],
        ], dtype=np.float32),
    }
    scene["rot_quats"] /= np.linalg.norm(scene["rot_quats"], axis=-1, keepdims=True)

    target = np.ones((h, w, 3), dtype=np.float32)
    p.targets.set_image(target)
    p.set_primitive_from_numpy(**scene)
    if mip_enabled:
        p.mip_filter.set_cameras([cam])
        p.mip_filter.compute()
        p.runtime.wait_for_idle()
        f3d = np.frombuffer(p.buffers.primitive.filter_3d.to_numpy().tobytes(), dtype=np.float32)[:3]
        assert np.all(f3d > 0.0), f"fisheye mip filter should be > 0 for all splats: {f3d}"

    p.forward_and_loss(cam)
    p.optimizer.zero_grad()
    p.run_backward()
    analytic = p.read_gradients()

    max_grad = max(float(np.max(np.abs(analytic[k][:3]))) for k, _, _ in PARAM_TABLE)
    assert max_grad > 1.0, f"expected substantial analytic gradients, got {max_grad}"

    def _loss_f64(scn: dict) -> float:
        p.set_primitive_from_numpy(**scn)
        p.forward_and_loss(cam)
        p.runtime.wait_for_idle()
        rendered = p.buffers.raster.output_image.to_numpy()[..., :3].astype(np.float64)
        return float(np.sum(np.abs(rendered - 1.0)))

    eps = 5e-4
    mismatches: list[str] = []
    n = scene["means"].shape[0]
    for grad_name, field_name, idx in PARAM_TABLE:
        analytic_col = analytic[grad_name]
        for gi in range(n):
            sp = {k: v.copy() for k, v in scene.items()}
            sm = {k: v.copy() for k, v in scene.items()}
            if grad_name == "opacity":
                pr = min(max(float(scene[field_name][gi]), 1e-5), 1.0 - 1e-5)
                bl = np.log(pr / (1.0 - pr))
                sp[field_name][gi] = 1.0 / (1.0 + np.exp(-(bl + eps)))
                sm[field_name][gi] = 1.0 / (1.0 + np.exp(-(bl - eps)))
            else:
                sp[field_name][gi, idx] += eps
                sm[field_name][gi, idx] -= eps

            lp = _loss_f64(sp)
            lm = _loss_f64(sm)
            numerical = (lp - lm) / (2.0 * eps)

            a = float(analytic_col[gi])
            abs_diff = abs(numerical - a)
            denom = max(abs(numerical), abs(a), 1e-2)
            rel_err = abs_diff / denom
            if rel_err > 0.10 and abs_diff > 2e-2:
                mismatches.append(
                    f"g{gi} {grad_name:14s}: analytic={a:+.4e} numerical={numerical:+.4e} rel_err={rel_err:.3f}"
                )

    assert not mismatches, "Fisheye 3DGUT gradient mismatches:\n" + "\n".join(mismatches)


@pytest.mark.skipif(not (B2_DINING / "normals").exists(), reason="b2_dining normals not present")
def test_b2_dining_normal_priors_pass() -> None:
    ds = load_colmap(B2_DINING, width=1280, height=1280)
    images = ds.images
    intrinsics = []
    for img in images:
        p = img.camera.proj_matrix
        intrinsics.append((
            float(p[0, 0]) * 1280 * 0.5,
            float(p[1, 1]) * 1280 * 0.5,
            (1.0 + float(p[0, 2])) * 1280 * 0.5,
            (1.0 + float(p[1, 2])) * 1280 * 0.5,
        ))
    priors = PriorDataset(
        [img.image_name for img in images],
        (1280, 1280),
        intrinsics,
        native_sizes=[img.native_size for img in images],
        normal_dir=B2_DINING / "normals",
        normal_encoding="spirula",
        train_indices=[0, 1],
        cameras=[img.camera for img in images],
    )
    assert priors.counts["normal"] == 2
    priors.close()


def test_fisheye_geom_priors_gpu() -> None:
    device = _gpu_device(GEOM_PRIORS="1")
    w = h = 32
    # Small focal guarantees corners lie outside max_theta so geomPixelRay == 0 paths are exercised.
    cam = _make_fisheye_camera(
        width=w, height=h, fx=5.5, fy=5.5,
        dist_k=(0.15, 0.05, 0.0, 0.0),
        dist_tp=(0.0, 0.0, 0.0, 0.0),
    )
    cam = Camera(
        view_matrix=cam.view_matrix,
        proj_matrix=cam.proj_matrix,
        image_size=cam.image_size,
        camera_model=cam.camera_model,
        dist_k=cam.dist_k,
        dist_tp=cam.dist_tp,
        max_theta=1.8,
    )
    cfg = GeometryConfig(normal_weight=1.0, depth_normal_weight=0.5, start_iter=0)
    p = TestPipeline(device=device, width=w, height=h, max_splats=16,
                     geometry_config=cfg, loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0))
    p.geometry.set_prior_grids((1, 1), (h, w))

    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    rays, valid = unproject_fisheye_rays(u, v, cam)
    assert np.any(~valid), "expected corners beyond max_theta"
    n_target = -rays
    codes = np.zeros((h, w, 4), dtype=np.uint8)
    q = np.clip(np.round((n_target * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    codes[..., :3] = q
    codes[..., 3] = 255
    codes[~valid] = 128

    p.targets.set_image(np.ones((h, w, 3), dtype=np.float32))
    p.geometry.select(None, codes)
    p.set_primitive_from_numpy(
        means=np.array([[0.0, 0.0, 1.5], [0.5, -0.3, 1.8]], dtype=np.float32),
        log_scales=np.log(np.array([[0.45, 0.45, 0.08], [0.40, 0.40, 0.08]], dtype=np.float32)),
        rot_quats=np.array([[0.98, 0.1, -0.1, 0.05], [0.95, -0.15, 0.2, 0.1]], dtype=np.float32),
        opacities=np.array([0.85, 0.85], dtype=np.float32),
        color_logits=np.zeros((2, 3), dtype=np.float32),
    )
    p.forward_and_loss(cam)
    p.optimizer.zero_grad()
    p.run_backward()
    p.runtime.wait_for_idle()

    dL_dAux = p.geometry.dL_dAux.to_numpy()
    dL_dA = p.geometry.dL_dA.to_numpy()
    assert np.all(np.isfinite(dL_dAux))
    assert np.all(np.isfinite(dL_dA))
    assert np.all(dL_dAux[~valid] == 0.0)
    grads = p.read_gradients()
    for name in ("mean_x", "mean_y", "mean_z", "rot_w", "rot_x"):
        assert np.all(np.isfinite(grads[name][:2]))
        assert np.any(np.abs(grads[name][:2]) > 1e-4)


def test_fisheye_guards_floater_prune_and_crop_scales() -> None:
    cam = _make_fisheye_camera(width=64, height=64, fx=15.0, fy=15.0,
                               dist_k=(0.0, 0.0, 0.0, 0.0), dist_tp=(0.0, 0.0, 0.0, 0.0))
    theta_in = np.deg2rad(100.0)
    theta_out = np.deg2rad(165.0)
    xyz = np.array([
        [2.0 * np.sin(theta_in), 0.0, 2.0 * np.cos(theta_in)],
        [2.0 * np.sin(theta_out), 0.0, 2.0 * np.cos(theta_out)],
    ], dtype=np.float32)
    log_scales = np.log(np.full((2, 3), 0.02, dtype=np.float32))
    op_logits = np.full(2, 2.0, dtype=np.float32)

    keep, _ = compute_floater_keep_mask(
        xyz, log_scales, op_logits, [cam],
        cam_clearance=0.25,
        min_views=1,
        haze_ang_scale=0.1,
        haze_opacity=0.35,
        max_ang_scale=0.2,
        min_opacity=0.03,
        max_drop_fraction=0.99,
    )
    assert keep.tolist() == [True, False]

    prepared = ColmapDataset(
        images=[ColmapImageEntry(
            image_id=1,
            image_name="dummy.jpg",
            camera=cam,
            native_size=(64, 64),
        )],
        image_dir=Path("."),
        initial_points={
            "means": np.zeros((4, 3), dtype=np.float32),
            "log_scales": np.log(np.full((4, 3), 0.05, dtype=np.float32)),
            "rot_quats": np.tile(np.array([1.0, 0.0, 0.0, 0.0], np.float32), (4, 1)),
            "opacities": np.full(4, 0.5, dtype=np.float32),
            "color_logits": np.zeros((4, 3), dtype=np.float32),
        },
        scene_extent=2.0,
    )
    args = Namespace(
        scene="dummy", width=64, height=64, downsample=1, init_opacity=0.1,
        init_ply=None, max_splats=100, eval_holdout_stride=8, eval_holdout=0,
        crop_scales="1,2", stereo_init=False, masks=None, invert_masks=False,
        densify_from=500, densify_to=5000, densify_every=100,
    )
    with pytest.raises(ConfigError, match="crop-scales"):
        load_scene_context(args, prepared=prepared)


def test_detect_fisheye_mask_inscribed_circle_and_interior_dark() -> None:
    w, h = 160, 128
    cx, cy = 76.0, 62.0
    cam = _make_fisheye_camera(
        width=w, height=h, fx=32.0, fy=32.0, cx=cx, cy=cy,
        dist_k=(0.0, 0.0, 0.0, 0.0), dist_tp=(0.0, 0.0, 0.0, 0.0),
    )
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    r = np.hypot(u - cx, v - cy)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[r < 54.0] = (140, 130, 120)
    # Interior pitch-black object disconnected from outer corners (must remain kept).
    img[52:72, 66:86] = 0

    m0 = detect_fisheye_mask([img], cam, margin=0.0)
    m4 = detect_fisheye_mask([img], cam, margin=0.04)
    assert m0.dtype == np.uint8 and m0.shape == (h, w)
    assert m0[0, 0] == 0 and m0[h - 1, w - 1] == 0
    assert m0[int(cy), int(cx)] == 255  # interior dark object preserved
    assert np.count_nonzero(m4) < np.count_nonzero(m0)
    assert np.all(m4[m4 > 0] == 255)


def test_detect_fisheye_mask_fullframe_and_fov_cap() -> None:
    w = h = 96
    cam = _make_fisheye_camera(
        width=w, height=h, fx=28.0, fy=28.0,
        dist_k=(0.0, 0.0, 0.0, 0.0), dist_tp=(0.0, 0.0, 0.0, 0.0),
    )
    bright = np.full((h, w, 3), 200, dtype=np.uint8)
    m_full = detect_fisheye_mask([bright], cam, margin=0.04, fov_degrees=0.0)
    m_fov = detect_fisheye_mask([bright], cam, margin=0.04, fov_degrees=140.0)
    assert m_full[h // 2, w // 2] == 255
    assert np.count_nonzero(m_fov) < np.count_nonzero(m_full)
    # Pixel at ~82 deg off-axis should be excluded by 140-deg FoV cutoff (70 deg half-angle).
    assert m_fov[h // 2, int(w // 2 + 28.0 * np.deg2rad(82.0))] == 0


@pytest.mark.skipif(not (B2_DINING / "images").exists(), reason="b2_dining dataset not present")
@pytest.mark.parametrize("residency", ["decoded", "compressed"])
def test_target_dataset_auto_fisheye_mask_b2_dining(residency: str) -> None:
    from trainer.data.targets import TargetDataset

    ds = load_colmap(B2_DINING, width=320, height=320)
    sub_ds = ColmapDataset(
        images=[ds.images[0], ds.images[1], ds.images[66], ds.images[67]],
        image_dir=ds.image_dir,
        initial_points=ds.initial_points,
        scene_extent=ds.scene_extent,
        downsample=ds.downsample,
        native_image_dir=ds.native_image_dir,
    )
    targets = TargetDataset(
        scene=sub_ds,
        width=320,
        height=320,
        use_alpha=False,
        masks_dir=None,
        residency=residency,
        auto_fisheye_mask=True,
        fisheye_mask_margin=0.09,
    )
    try:
        assert targets.masked is True
        assert targets.mask_count == 4
        masks = [targets.keep_mask(i) for i in range(4)]
        for km in masks:
            assert km is not None
            assert km.shape == (320, 320) and km.dtype == bool
            assert not km[0, 0] and not km[0, -1] and not km[-1, 0] and not km[-1, -1]
            assert km[160, 160]
            frac = float(km.mean())
            assert 0.65 <= frac <= 0.82, f"unexpected kept fraction {frac}"
    finally:
        targets.close()


def test_slang_session_enables_loss_mask_for_auto_fisheye() -> None:
    from types import SimpleNamespace
    from trainer.config.resolve import shader_specialization
    from trainer.frontend.app import TrainingApplication, require_loss_mask
    from trainer.frontend.cli import parse_args

    args = parse_args(["--scene", "dummy", "--no-viewer"])
    assert shader_specialization(args).loss_mask is False

    app = TrainingApplication(args)
    captured = {}

    class _FakeSessions:
        def session_for(self, spec):
            captured["spec"] = spec
            return spec

    app.slang_sessions = _FakeSessions()
    app.targets = SimpleNamespace(masked=True)
    app.slang_session()
    assert captured["spec"].loss_mask is True

    with pytest.raises(RuntimeError, match="loss masks are active"):
        require_loss_mask(args, SimpleNamespace(loss_mask=False), targets=app.targets)


def test_detect_fisheye_mask_circular_rim_trims_bright_edge_halo() -> None:
    w = h = 128
    cx = cy = 64.0
    cam = _make_fisheye_camera(
        width=w, height=h, fx=30.0, fy=30.0, cx=cx, cy=cy,
        dist_k=(0.0, 0.0, 0.0, 0.0), dist_tp=(0.0, 0.0, 0.0, 0.0),
    )
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    r = np.hypot(u - cx, v - cy)
    # Bright circular lens area (radius 64 px touching top/bottom/left/right frame edges)
    # plus a bright gray lens-barrel reflection band from r=62..67 reaching top/bottom edges.
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[r <= 66.0] = (140, 140, 140)
    mask = detect_fisheye_mask([img], cam, margin=0.06)
    assert mask[64, 64] == 255
    # Top/bottom halo right at the edge (r=63.5) should be trimmed uniformly just like corners.
    assert mask[0, 64] == 0 and mask[h - 1, 64] == 0
    assert mask[64, 0] == 0 and mask[64, w - 1] == 0


def test_detect_fisheye_mask_ignores_dark_edge_operator_and_stays_circular() -> None:
    w = h = 160
    cx = cy = 80.0
    cam = _make_fisheye_camera(
        width=w, height=h, fx=36.0, fy=36.0, cx=cx, cy=cy,
        dist_k=(0.0, 0.0, 0.0, 0.0), dist_tp=(0.0, 0.0, 0.0, 0.0),
    )
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    r = np.hypot(u - cx, v - cy)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[r <= 74.0] = (150, 145, 140)
    # Dark operator block touching bottom ~25% of the circle rim: must NOT notch the circle.
    img[118:, 40:120] = 0

    mask = detect_fisheye_mask([img], cam, margin=0.04)
    # Check symmetry at equal top/bottom distance from center (y = 80 +/- 65 -> pixels 15 and 145)
    assert mask[15, 80] == 255
    assert mask[144, 80] == 255
    # Corners outside circle still masked.
    assert mask[0, 0] == 0 and mask[h - 1, w - 1] == 0
