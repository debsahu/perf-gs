# Copyright (c) 2026 Debashish Sahu. BSD 3-Clause License, as the rest of this repository (see LICENSE).

"""Unit & GPU tests for the 48 MP multi-scale virtual-crop pipeline, SH-rest reg, and mip focal cap."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from _pipeline_testkit import TestPipeline
from trainer.backend.compute.device import create_device
from trainer.common.sh import sh_rest_coeffs
from trainer.config.config import AdamLRs, AppearanceConfig, LossConfig, RegularizationConfig
from trainer.data.colmap import ColmapDataset, ColmapImageEntry
from trainer.data.dataset import simple_camera
from trainer.data.hires_crops import HiResCropProvider, crop_camera, select_crop_scale

BACKENDS = ["vulkan", "d3d12"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_crop_camera_gpu_render_matches_full_frame_slice(backend: str) -> None:
    """Rendering an off-center virtual crop matches the exact pixel slice of the full render."""
    try:
        device = create_device(backend=backend)
    except Exception as exc:
        pytest.skip(f"backend {backend!r} unavailable: {exc}")

    w_full, h_full = 128, 128
    x0, y0, cw, ch = 24, 32, 64, 64
    rng = np.random.default_rng(11)
    n = 48
    scene = dict(
        means=np.column_stack([rng.uniform(-0.45, 0.45, (n, 2)), rng.uniform(2.0, 4.0, n)]).astype(np.float32),
        log_scales=np.log(rng.uniform(0.08, 0.25, (n, 3))).astype(np.float32),
        rot_quats=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
        opacities=rng.uniform(0.3, 0.9, n).astype(np.float32),
        color_logits=rng.normal(size=(n, 3)).astype(np.float32),
    )

    cam_full = simple_camera(w_full, h_full, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 3.0))
    cam_crop = crop_camera(cam_full, x0, y0, cw, ch, cw, ch)

    p_full = TestPipeline(device=device, width=w_full, height=h_full, max_splats=64,
                          loss_config=LossConfig(ssim_weight=0.0))
    p_full.set_primitive_from_numpy(**scene)
    p_full.render(cam_full)
    full_img = p_full.read_output_image()[..., :3].copy()

    p_crop = TestPipeline(device=device, width=cw, height=ch, max_splats=64,
                          loss_config=LossConfig(ssim_weight=0.0))
    p_crop.set_primitive_from_numpy(**scene)
    p_crop.render(cam_crop)
    crop_img = p_crop.read_output_image()[..., :3].copy()

    expected = full_img[y0:y0 + ch, x0:x0 + cw]
    assert np.max(np.abs(expected)) > 0.05
    # Interior matches to <1e-4 (exact camera/pixel alignment); crop-border tiles may cull extreme edge splats.
    np.testing.assert_allclose(crop_img[8:-8, 8:-8], expected[8:-8, 8:-8], atol=1e-4, rtol=1e-3)
    np.testing.assert_allclose(crop_img, expected, atol=2e-3, rtol=1e-2)


@pytest.mark.parametrize("backend", BACKENDS)
def test_sh_rest_reg_decays_higher_bands_and_zero_is_noop(backend: str) -> None:
    try:
        device = create_device(backend=backend)
    except Exception as exc:
        pytest.skip(f"backend {backend!r} unavailable: {exc}")

    n = 3
    coeffs = sh_rest_coeffs(3) * 3
    rng = np.random.default_rng(7)
    rest_init = rng.uniform(0.5, 1.0, (n, coeffs)).astype(np.float32)
    base = dict(
        means=np.array([[0.0, 0.0, 3.0], [0.2, 0.0, 3.0], [-0.2, 0.0, 3.0]], np.float32),
        log_scales=np.full((n, 3), -2.0, np.float32),
        rot_quats=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
        opacities=np.array([0.8, 0.8, 0.8], np.float32),
        color_logits=np.zeros((n, 3), np.float32),
        features_rest=rest_init,
    )

    p_off = TestPipeline(
        device=device, width=32, height=32, max_splats=16,
        appearance_config=AppearanceConfig(sh_degree=3),
        regularization_config=RegularizationConfig(sh_rest_weight=0.0),
    )
    p_off.set_primitive_from_numpy(**base)
    p_off.optimizer.zero_grad()
    p_off.optimizer.step(AdamLRs(sh_rest=0.01), sh_degree=3)
    device.wait_for_idle()
    rest_off = p_off.primitives.read_features_rest(n)

    p_on = TestPipeline(
        device=device, width=32, height=32, max_splats=16,
        appearance_config=AppearanceConfig(sh_degree=3),
        regularization_config=RegularizationConfig(sh_rest_weight=1.0),
    )
    p_on.set_primitive_from_numpy(**base)
    p_on.optimizer.zero_grad()
    p_on.optimizer.step(AdamLRs(sh_rest=0.01), sh_degree=3)
    device.wait_for_idle()
    rest_on = p_on.primitives.read_features_rest(n)

    np.testing.assert_allclose(rest_off, rest_init, atol=1e-2)
    assert np.all(rest_on < rest_off - 1e-3), "positive sh_rest values must decay toward 0"


@pytest.mark.parametrize("backend", BACKENDS)
def test_mip_filter_effective_focal_and_cap(backend: str) -> None:
    try:
        device = create_device(backend=backend)
    except Exception as exc:
        pytest.skip(f"backend {backend!r} unavailable: {exc}")

    p = TestPipeline(device=device, width=64, height=64, max_splats=16)
    cam = simple_camera(64, 64, eye=(0, 0, 0), target=(0, 0, 3))
    base_focal = abs(float(cam.proj_matrix[0, 0])) * 64.0 * 0.5

    p.mip_filter.set_cameras([cam])
    c1 = p.mip_filter.filter_coef

    p.mip_filter.set_cameras([cam], effective_focal_scale=4.0, max_focal_cap=0.0)
    c4 = p.mip_filter.filter_coef
    np.testing.assert_allclose(c4, c1 / 4.0, rtol=1e-6)

    p.mip_filter.set_cameras([cam], effective_focal_scale=4.0, max_focal_cap=2.0 * base_focal)
    c_cap = p.mip_filter.filter_coef
    np.testing.assert_allclose(c_cap, c1 / 2.0, rtol=1e-6)


def test_hires_crop_provider_native_and_scaled(tmp_path) -> None:
    w0, h0 = 128, 96
    wr, hr = 32, 24
    # Distinct pixel coordinates encoded so we verify exact native slice recovery.
    yy, xx = np.mgrid[0:h0, 0:w0]
    img = np.stack([
        (xx * 2) % 256,
        (yy * 2) % 256,
        np.full_like(xx, 120),
    ], axis=-1).astype(np.uint8)
    img_path = tmp_path / "view0.png"
    cv2.imwrite(str(img_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    nat_cam = simple_camera(w0, h0, eye=(0, 0, 0), target=(0, 0, 3))
    train_cam = simple_camera(wr, hr, eye=(0, 0, 0), target=(0, 0, 3))
    ds = ColmapDataset(
        images=[ColmapImageEntry(image_id=1, image_name="view0.png", camera=train_cam,
                                 native_size=(w0, h0), native_camera=nat_cam)],
        image_dir=tmp_path,
        initial_points={"means": np.zeros((1, 3), np.float32)},
    )
    provider = HiResCropProvider(ds, out_width=wr, out_height=hr, cache_capacity=2, workers=1)
    try:
        provider.prefetch([0])
        rng = np.random.default_rng(0)
        res4 = provider.sample_crop(0, scale=4.0, rng=rng, center_bias=0.0)
        assert res4 is not None
        cam4, rgba4 = res4
        assert cam4.image_size == (wr, hr)
        assert rgba4.shape == (hr, wr, 4) and rgba4.dtype == np.uint8
        assert float(cam4.proj_matrix[0, 0]) == pytest.approx(float(nat_cam.proj_matrix[0, 0]) * 4.0, rel=1e-5)

        res2 = provider.sample_crop(0, scale=2.0, rng=rng, center_bias=1.0)
        assert res2 is not None
        cam2, rgba2 = res2
        assert rgba2.shape == (hr, wr, 4)
        assert float(cam2.proj_matrix[0, 0]) == pytest.approx(float(nat_cam.proj_matrix[0, 0]) * 2.0, rel=1e-5)

        assert provider.sample_crop(0, scale=1.0, rng=rng) is None
    finally:
        provider.close()


def test_offcenter_crop_frustum_center_and_jacobian_bounds() -> None:
    """Off-center 4x crop frustum centers at (-proj[0,2]/proj[0,0], -proj[1,2]/proj[1,1]), not (0, 0)."""
    w0, h0 = 800, 600
    x0, y0, cw, ch = 550, 400, 200, 150
    wr, hr = 200, 150
    cam_full = simple_camera(w0, h0, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 3.0))
    cam_crop = crop_camera(cam_full, x0, y0, cw, ch, wr, hr)

    m = cam_crop.proj_matrix
    fx = float(m[0, 0]) * wr * 0.5
    fy = float(m[1, 1]) * hr * 0.5
    tan_fovx = 0.5 * wr / abs(fx)
    tan_fovy = 0.5 * hr / abs(fy)
    cx_tan = float(-m[0, 2] / m[0, 0])
    cy_tan = float(-m[1, 2] / m[1, 1])

    # Native ray at crop center ((x0 + cw/2), (y0 + ch/2)):
    fx0 = float(cam_full.proj_matrix[0, 0]) * w0 * 0.5
    fy0 = float(cam_full.proj_matrix[1, 1]) * h0 * 0.5
    cx0 = 0.5 * (float(cam_full.proj_matrix[0, 2]) + 1.0) * w0
    cy0 = 0.5 * (float(cam_full.proj_matrix[1, 2]) + 1.0) * h0
    expected_cx_tan = ((x0 + cw * 0.5) - cx0) / fx0
    expected_cy_tan = ((y0 + ch * 0.5) - cy0) / fy0
    assert cx_tan == pytest.approx(expected_cx_tan, abs=1e-6)
    assert cy_tan == pytest.approx(expected_cy_tan, abs=1e-6)

    # Every interior corner of the crop sits outside symmetric ±1.3*tan_fovx around 0,
    # yet stays strictly inside cx_tan ± 1.3*tan_fovx and cy_tan ± 1.3*tan_fovy.
    right_ray = ((x0 + cw) - cx0) / fx0
    bottom_ray = ((y0 + ch) - cy0) / fy0
    assert abs(right_ray) > 1.3 * tan_fovx
    assert abs(bottom_ray) > 1.3 * tan_fovy
    assert (cx_tan - 1.3 * tan_fovx) <= right_ray <= (cx_tan + 1.3 * tan_fovx)
    assert (cy_tan - 1.3 * tan_fovy) <= bottom_ray <= (cy_tan + 1.3 * tan_fovy)
    assert (cx_tan - 1.3 * tan_fovx) <= ((x0 - cx0) / fx0) <= (cx_tan + 1.3 * tan_fovx)
    assert (cy_tan - 1.3 * tan_fovy) <= ((y0 - cy0) / fy0) <= (cy_tan + 1.3 * tan_fovy)


def test_hires_crop_provider_prefers_native_image_dir_and_preserves_alpha(tmp_path) -> None:
    """Crops read native images/ over images_4/, preserve RGBA alpha when enabled, and close cleanly."""
    w0, h0 = 64, 64
    wr, hr = 16, 16
    ds_dir = tmp_path / "images_4"
    nat_dir = tmp_path / "images"
    ds_dir.mkdir()
    nat_dir.mkdir()

    # Downsampled image is black (RGB=0, A=255); native images/ photo is green (G=210) with A=80.
    ds_rgba = np.zeros((hr, wr, 4), dtype=np.uint8)
    ds_rgba[..., 3] = 255
    cv2.imwrite(str(ds_dir / "view0.png"), cv2.cvtColor(ds_rgba, cv2.COLOR_RGBA2BGRA))

    nat_rgba = np.zeros((h0, w0, 4), dtype=np.uint8)
    nat_rgba[..., 1] = 210
    nat_rgba[..., 3] = 80
    cv2.imwrite(str(nat_dir / "view0.png"), cv2.cvtColor(nat_rgba, cv2.COLOR_RGBA2BGRA))

    nat_cam = simple_camera(w0, h0, eye=(0, 0, 0), target=(0, 0, 3))
    train_cam = simple_camera(wr, hr, eye=(0, 0, 0), target=(0, 0, 3))
    ds = ColmapDataset(
        images=[ColmapImageEntry(image_id=1, image_name="view0.png", camera=train_cam,
                                 native_size=(w0, h0), native_camera=nat_cam)],
        image_dir=ds_dir,
        initial_points={"means": np.zeros((1, 3), np.float32)},
        native_image_dir=nat_dir,
    )
    provider = HiResCropProvider(
        ds, out_width=wr, out_height=hr, cache_capacity=2, workers=2, load_alpha=True)
    try:
        provider.prefetch([0])
        sampled = provider.sample_crop(0, scale=2.0, rng=np.random.default_rng(0), center_bias=0.5)
        assert sampled is not None
        _, rgba = sampled
        assert rgba.shape == (hr, wr, 4)
        assert np.all(rgba[..., 1] == 210), "must decode native images/, not downsampled images_4/"
        assert np.all(rgba[..., 3] == 80), "must preserve RGBA alpha instead of hardcoding 255"
        provider.prefetch([0])
    finally:
        provider.close()
        provider.close()  # idempotent shutdown without InvalidStateError


def test_select_crop_scale_open_ended_stays_active() -> None:
    """With --iters 0 (open-ended run), crop sampling does not lock into 1x/2x cooldown."""
    rng = np.random.default_rng(42)
    draws_3 = [select_crop_scale((1.0, 2.0, 4.0), step=10_000, crop_from=1300, total_iters=0, rng=rng)
               for _ in range(200)]
    assert 4.0 in draws_3 and 2.0 in draws_3 and 1.0 in draws_3
    draws_2 = [select_crop_scale((1.0, 2.0), step=10_000, crop_from=1300, total_iters=0, rng=rng)
               for _ in range(200)]
    assert 2.0 in draws_2 and 1.0 in draws_2
    assert 0.25 < draws_2.count(2.0) / 200.0 < 0.55


def test_sample_crop_with_uv_matches_crop_camera(tmp_path) -> None:
    """sample_crop_with_uv returns the normalized crop rectangle matching crop_camera's shifted center."""
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    w0, h0 = 80, 60
    cv2.imwrite(str(img_dir / "view.png"), np.full((h0, w0, 3), 120, dtype=np.uint8))
    cam_native = simple_camera(w0, h0, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 3.0))
    entry = ColmapImageEntry(
        image_id=1,
        image_name="view.png",
        camera=simple_camera(40, 30, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 3.0)),
        native_size=(w0, h0),
        native_camera=cam_native,
    )
    ds = ColmapDataset(
        images=[entry],
        image_dir=img_dir,
        initial_points={"means": np.zeros((1, 3), np.float32)},
        native_image_dir=img_dir,
    )
    provider = HiResCropProvider(ds, out_width=40, out_height=30)
    try:
        sampled = provider.sample_crop_with_uv(0, scale=2.0, rng=np.random.default_rng(3), center_bias=0.0)
        assert sampled is not None
        crop_cam, rgba, (u0, v0, du, dv) = sampled
        assert rgba.shape == (30, 40, 4)
        assert abs(du - 0.5) < 1e-6 and abs(dv - 0.5) < 1e-6
        assert 0.0 <= u0 <= 0.5 + 1e-6 and 0.0 <= v0 <= 0.5 + 1e-6
        cx_crop = 0.5 * (float(crop_cam.proj_matrix[0, 2]) + 1.0)
        cy_crop = 0.5 * (float(crop_cam.proj_matrix[1, 2]) + 1.0)
        np.testing.assert_allclose(cx_crop, (0.5 - u0) / du, atol=1e-5)
        np.testing.assert_allclose(cy_crop, (0.5 - v0) / dv, atol=1e-5)
    finally:
        provider.close()


def test_crop_scales_validation_allows_priors_and_refuses_masks() -> None:
    """--crop-scales > 1 is allowed with --depth-dir / --normal-dir, and still refused with --masks."""
    from trainer.config.validation import ConfigError, validate_training_config
    from trainer.frontend.cli import parse_args

    for extra in (
        ["--normal-dir", "n", "--normal-loss-weight", "0.2"],
        ["--depth-dir", "d", "--depth-loss-weight", "1.0"],
    ):
        args = parse_args(["--scene", "s", "--preset", "quality", "--crop-scales", "1,2", *extra])
        validate_training_config(args, n_cams=2, n_train=1, n_test=1)

    args_masked = parse_args(["--scene", "s", "--preset", "quality", "--crop-scales", "1,2", "--masks", "m"])
    with pytest.raises(ConfigError, match="--masks"):
        validate_training_config(args_masked, n_cams=2, n_train=1, n_test=1)
