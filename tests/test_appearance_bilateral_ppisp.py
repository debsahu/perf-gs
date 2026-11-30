# Copyright (c) 2026 Debashish Sahu. BSD 3-Clause License, as the rest of this repository (see LICENSE).

"""GPU tests for BilateralPpispAppearance (9-channel) and ChainedPpispBilateralAppearance."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import slangpy as spy

from trainer.backend.compute.device import create_device
from trainer.backend.compute.gpu import CommandRecorder, GpuRuntime
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.render.appearance_bilateral_ppisp import BilateralPpispAppearance
from trainer.backend.render.photometric import PhotometricAppearance, photometric_estimate_bytes
from trainer.config.config import PhotometricAppearanceConfig

_TEX_USAGE = spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access
BACKENDS = ["vulkan", "d3d12"]


def _make_device(backend: str, *, loss_mask: bool = False) -> spy.Device:
    defines = {"LOSS_MASK": "1"} if loss_mask else None
    try:
        return create_device(backend=backend, defines=defines)
    except Exception as exc:
        pytest.skip(f"backend {backend!r} unavailable: {exc}")


def _tex_f32(device: spy.Device, arr: np.ndarray, label: str) -> spy.Texture:
    h, w, c = arr.shape
    assert c == 4
    tex = device.create_texture(
        type=spy.TextureType.texture_2d,
        format=spy.Format.rgba32_float,
        width=w,
        height=h,
        usage=_TEX_USAGE,
        label=label,
    )
    tex.copy_from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
    return tex


def _empty_tex(device: spy.Device, width: int, height: int, label: str) -> spy.Texture:
    return device.create_texture(
        type=spy.TextureType.texture_2d,
        format=spy.Format.rgba32_float,
        width=width,
        height=height,
        usage=_TEX_USAGE,
        label=label,
    )


def _make_bp(
    device: spy.Device,
    *,
    width: int = 24,
    height: int = 20,
    num_frames: int = 2,
    grid_shape: tuple[int, int, int] = (6, 5, 4),
    tv_weight: float = 0.05,
    id_weight: float = 0.01,
    loss_mask: bool = False,
) -> tuple[BilateralPpispAppearance, GpuRuntime, CommandRecorder]:
    runtime = GpuRuntime(device)
    commands = CommandRecorder(runtime)
    kernels = KernelLibrary(device)
    cfg = SimpleNamespace(
        bilateral_grid_shape=grid_shape,
        bilateral_tv_weight=tv_weight,
        bilateral_id_weight=id_weight,
    )
    app = BilateralPpispAppearance(
        device,
        commands,
        kernels,
        width=width,
        height=height,
        num_frames=num_frames,
        num_lenses=1,
        config=cfg,
        loss_mask=loss_mask,
    )
    return app, runtime, commands


@pytest.mark.parametrize("backend", BACKENDS)
def test_identity_and_black_preservation(backend: str) -> None:
    device = _make_device(backend)
    app, runtime, commands = _make_bp(device, width=16, height=16, num_frames=2, grid_shape=(4, 4, 4))

    rng = np.random.default_rng(7)
    raw = rng.uniform(0.05, 0.9, size=(16, 16, 4)).astype(np.float32)
    raw[0, 0, :3] = 0.0
    raw[..., 3] = 0.75
    raw_tex = _tex_f32(device, raw, "raw")
    adj_tex = _empty_tex(device, 16, 16, "adj")

    # Zero-initialized grid must be exact identity
    with commands.recording("id_fwd"):
        app.record_forward(raw_image=raw_tex, adjusted_image=adj_tex, frame_idx=0, lens_idx=0)
    runtime.wait_for_idle()
    np.testing.assert_allclose(adj_tex.to_numpy(), raw, atol=1e-6, rtol=1e-6)

    # Non-zero parameters still map pure black (0, 0, 0) strictly to (0, 0, 0)
    grids = app.read_grids()
    grids[0] = rng.normal(0.0, 0.2, size=grids[0].shape).astype(np.float32)
    app.write_grids(grids)
    with commands.recording("black_fwd"):
        app.record_forward(raw_image=raw_tex, adjusted_image=adj_tex, frame_idx=0, lens_idx=0)
    runtime.wait_for_idle()
    adj = adj_tex.to_numpy()
    np.testing.assert_allclose(adj[0, 0, :3], 0.0, atol=1e-7)
    assert np.allclose(adj[..., 3], 0.75)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("loss_mask", [False, True])
def test_fd_gradient_parity_and_subcrop(backend: str, loss_mask: bool) -> None:
    device = _make_device(backend, loss_mask=loss_mask)
    w, h = 16, 12
    grid_shape = (4, 4, 4)
    app, runtime, commands = _make_bp(
        device, width=w, height=h, num_frames=2, grid_shape=grid_shape,
        tv_weight=0.0, id_weight=0.0, loss_mask=loss_mask,
    )

    rng = np.random.default_rng(19)
    raw = rng.uniform(0.08, 0.85, size=(h, w, 4)).astype(np.float32)
    raw[..., 3] = 1.0
    target = rng.uniform(0.1, 0.8, size=(h, w, 4)).astype(np.float32)
    mask = np.ones((h, w), dtype=bool)
    if loss_mask:
        mask[:, : w // 2] = False
        target[..., 3] = mask.astype(np.float32)
    else:
        target[..., 3] = 1.0

    grids = app.read_grids()
    grids[0] = rng.normal(0.0, 0.12, size=grids[0].shape).astype(np.float32)
    app.write_grids(grids)

    raw_tex = _tex_f32(device, raw, "raw")
    adj_tex = _empty_tex(device, w, h, "adj")
    tgt_tex = _tex_f32(device, target, "tgt") if loss_mask else None
    uv_rect = (0.15, 0.2, 0.7, 0.65)

    def eval_loss(raw_arr: np.ndarray, grid_arr: np.ndarray) -> float:
        app.write_grids(grid_arr)
        raw_tex.copy_from_numpy(np.ascontiguousarray(raw_arr, dtype=np.float32))
        with commands.recording("fd_fwd"):
            app.record_forward(
                raw_image=raw_tex, adjusted_image=adj_tex, frame_idx=0, lens_idx=0, uv_rect=uv_rect
            )
        runtime.wait_for_idle()
        diff = adj_tex.to_numpy()[..., :3].astype(np.float64) - target[..., :3].astype(np.float64)
        if loss_mask:
            diff = diff * mask[..., None]
        return float(0.5 * np.sum(diff * diff))

    # Reference analytic pass
    app.write_grids(grids)
    raw_tex.copy_from_numpy(raw)
    with commands.recording("ref_fwd"):
        app.record_forward(raw_image=raw_tex, adjusted_image=adj_tex, frame_idx=0, lens_idx=0, uv_rect=uv_rect)
    runtime.wait_for_idle()
    adj_ref = adj_tex.to_numpy()[..., :3]
    grad_img = np.zeros_like(raw)
    grad_img[..., :3] = adj_ref - target[..., :3]
    if loss_mask:
        grad_img[mask == False, :3] = 1e6  # NaN/garbage sentinel on dropped pixels must be cleared
        grad_img[0, 0, :3] = np.nan
    grad_tex = _tex_f32(device, grad_img, "grad")

    app.zero_grad()
    with commands.recording("ref_bwd"):
        app.record_backward(
            raw_image=raw_tex,
            image_gradient=grad_tex,
            target_image=tgt_tex,
            frame_idx=0,
            lens_idx=0,
            uv_rect=uv_rect,
        )
    runtime.wait_for_idle()

    dL_draw = grad_tex.to_numpy()[..., :3]
    dL_dgrid = app.read_active_grad()
    if loss_mask:
        np.testing.assert_allclose(dL_draw[:, : w // 2], 0.0, atol=1e-7)

    eps = 1e-3
    # Spot-check pixel gradients
    for py, px in [(2, w - 3), (h // 2, w - 2), (h - 2, w - 4)]:
        for ch in range(3):
            rp, rm = raw.copy(), raw.copy()
            rp[py, px, ch] += eps
            rm[py, px, ch] -= eps
            fd = (eval_loss(rp, grids) - eval_loss(rm, grids)) / (2.0 * eps)
            np.testing.assert_allclose(dL_draw[py, px, ch], fd, rtol=1.5e-2, atol=1e-4)

    # Check active grid voxel gradients across several entries & channels
    nz = np.argwhere(np.abs(dL_dgrid) > 1e-4)
    assert len(nz) > 10
    for iz, iy, ix, ch in nz[:: max(1, len(nz) // 12)]:
        gp, gm = grids.copy(), grids.copy()
        gp[0, iz, iy, ix, ch] += eps
        gm[0, iz, iy, ix, ch] -= eps
        fd = (eval_loss(raw, gp) - eval_loss(raw, gm)) / (2.0 * eps)
        np.testing.assert_allclose(dL_dgrid[iz, iy, ix, ch], fd, rtol=1.5e-2, atol=2e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_memory_savings_vs_affine_grid(backend: str) -> None:
    device = _make_device(backend)
    app, _, _ = _make_bp(device, width=32, height=32, num_frames=120, grid_shape=(16, 16, 8))
    usage = app.resource_bytes()
    # 121 * (16*16*8 * 9 * 4 bytes) * 3 (grids + m + v) ~ 25.5 MiB (25% less than 12-float affine ~34 MiB)
    expected_bytes = 121 * 16 * 16 * 8 * 9 * 4
    assert usage["grids"] == expected_bytes
    assert usage["active_grad"] == 16 * 16 * 8 * 9 * 4
    cfg_affine = PhotometricAppearanceConfig(mode="bilateral_grid", bilateral_grid_shape=(16, 16, 8))
    cfg_ppisp = PhotometricAppearanceConfig(mode="bilateral_ppisp", bilateral_grid_shape=(16, 16, 8))
    assert photometric_estimate_bytes(cfg_ppisp, width=64, height=64, num_frames=120) < (
        photometric_estimate_bytes(cfg_affine, width=64, height=64, num_frames=120)
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_chained_ppisp_bilateral_fd_warmup_and_eval_fit(backend: str) -> None:
    device = _make_device(backend)
    runtime = GpuRuntime(device)
    commands = CommandRecorder(runtime)
    kernels = KernelLibrary(device)
    w, h = 16, 12

    cfg = PhotometricAppearanceConfig(
        mode="ppisp_bilateral",
        start_iter=5,
        bilateral_delay_iters=10,
        bilateral_grid_shape=(4, 4, 4),
        bilateral_tv_weight=0.0,
        bilateral_id_weight=0.0,
        ppisp_reg_weight=0.0,
        eval_fit_appearance=True,
        eval_fit_iters=20,
    )
    photo = PhotometricAppearance(
        device, commands, kernels,
        width=w, height=h, num_frames=2, num_lenses=1, config=cfg, loss_mask=False,
    )
    chain = photo.backend

    rng = np.random.default_rng(42)
    raw = rng.uniform(0.1, 0.85, size=(h, w, 4)).astype(np.float32)
    raw[..., 3] = 1.0
    target = rng.uniform(0.15, 0.8, size=(h, w, 4)).astype(np.float32)
    target[..., 3] = 1.0

    raw_tex = _tex_f32(device, raw, "raw")
    grad_tex = _empty_tex(device, w, h, "grad")

    # 1) Staggered warmup: step < 5 + 10 (e.g. step=6) updates ONLY Stage 1, NOT Stage 2; lens remains 0
    fp = rng.normal(0.0, 0.1, size=(3, 9)).astype(np.float32)
    chain.ppisp.write_frame_params(fp)
    bg = chain.bilateral.read_grids()
    bg[0] = rng.normal(0.0, 0.08, size=bg[0].shape).astype(np.float32)
    chain.bilateral.write_grids(bg)

    with commands.recording("warmup_fwd"):
        adj_tex = photo.record_forward(raw_image=raw_tex, frame_idx=0, lens_idx=0, step_number=6)
    runtime.wait_for_idle()
    grad_init = np.zeros_like(raw)
    grad_init[..., :3] = adj_tex.to_numpy()[..., :3] - target[..., :3]
    grad_tex.copy_from_numpy(grad_init)
    with commands.recording("warmup_bwd"):
        photo.record_backward(raw_image=raw_tex, image_gradient=grad_tex, target_image=None, frame_idx=0, lens_idx=0)
        photo.record_step(frame_idx=0, lens_idx=0, lr=0.01, global_step=6)
    runtime.wait_for_idle()

    np.testing.assert_allclose(chain.ppisp.read_lens_params(), 0.0, atol=1e-7)
    assert chain.bilateral.step_counts[0] == 0
    np.testing.assert_array_equal(chain.bilateral.read_grids()[0], bg[0])

    # 2) Active 2-stage FD parity at step >= 15 (e.g. step=20)
    chain.ppisp.reset_parameters()
    chain.bilateral.reset_parameters()
    chain.ppisp.write_frame_params(fp)
    chain.bilateral.write_grids(bg)

    def eval_chain_loss(raw_arr: np.ndarray, fp_arr: np.ndarray, bg_arr: np.ndarray) -> float:
        raw_tex.copy_from_numpy(np.ascontiguousarray(raw_arr, dtype=np.float32))
        chain.ppisp.write_frame_params(fp_arr)
        chain.bilateral.write_grids(bg_arr)
        with commands.recording("chain_fd"):
            out = photo.record_forward(raw_image=raw_tex, frame_idx=0, lens_idx=0, step_number=20)
        runtime.wait_for_idle()
        diff = out.to_numpy()[..., :3].astype(np.float64) - target[..., :3].astype(np.float64)
        return float(0.5 * np.sum(diff * diff))

    with commands.recording("chain_ref_fwd"):
        out_tex = photo.record_forward(raw_image=raw_tex, frame_idx=0, lens_idx=0, step_number=20)
    runtime.wait_for_idle()
    g_arr = np.zeros_like(raw)
    g_arr[..., :3] = out_tex.to_numpy()[..., :3] - target[..., :3]
    grad_tex.copy_from_numpy(g_arr)
    chain.bilateral.zero_grad()
    with commands.recording("chain_ref_bwd"):
        photo.record_backward(raw_image=raw_tex, image_gradient=grad_tex, target_image=None, frame_idx=0, lens_idx=0)
    runtime.wait_for_idle()

    dL_draw = grad_tex.to_numpy()[..., :3]
    dL_dfp, dL_dlp = chain.ppisp.read_active_grads()
    dL_dbg = chain.bilateral.read_active_grad()

    eps = 1e-3
    for py, px in [(2, 3), (h // 2, w // 2), (h - 2, w - 3)]:
        rp, rm = raw.copy(), raw.copy()
        rp[py, px, 1] += eps
        rm[py, px, 1] -= eps
        fd = (eval_chain_loss(rp, fp, bg) - eval_chain_loss(rm, fp, bg)) / (2.0 * eps)
        np.testing.assert_allclose(dL_draw[py, px, 1], fd, rtol=1.5e-2, atol=2e-4)

    for k in [0, 1, 4, 8]:
        fpp, fpm = fp.copy(), fp.copy()
        fpp[0, k] += 1e-4
        fpm[0, k] -= 1e-4
        fd = (eval_chain_loss(raw, fpp, bg) - eval_chain_loss(raw, fpm, bg)) / (2.0 * 1e-4)
        np.testing.assert_allclose(dL_dfp[k], fd, rtol=1.5e-2, atol=5e-4)

    # Active gradient for Stage 2 matches FD as well
    nz = np.argwhere(np.abs(dL_dbg) > 1e-4)
    assert len(nz) > 5
    for iz, iy, ix, ch in nz[:: max(1, len(nz) // 6)]:
        bgp, bgm = bg.copy(), bg.copy()
        bgp[0, iz, iy, ix, ch] += eps
        bgm[0, iz, iy, ix, ch] -= eps
        fd = (eval_chain_loss(raw, fp, bgp) - eval_chain_loss(raw, fp, bgm)) / (2.0 * eps)
        np.testing.assert_allclose(dL_dbg[iz, iy, ix, ch], fd, rtol=1.5e-2, atol=2e-4)

    # Lens params receive no gradient updates via record_step
    np.testing.assert_allclose(chain.ppisp.read_lens_params(), 0.0, atol=1e-7)
    assert dL_dlp.shape == (23,)

    # 3) Optimization convergence + scratch-slot isolation (eval_fit mode)
    chain.ppisp.reset_parameters()
    chain.bilateral.reset_parameters()
    gt_fp = np.zeros((3, 9), dtype=np.float32)
    gt_fp[2, 0] = 0.55
    gt_fp[2, 1] = 0.12
    gt_bg = chain.bilateral.read_grids()
    gt_bg[2, ..., 0] = -0.15
    gt_bg[2, ..., 2] = 0.1
    chain.ppisp.write_frame_params(gt_fp)
    chain.bilateral.write_grids(gt_bg)
    with commands.recording("synth_gt"):
        gt_out = photo.record_forward(raw_image=raw_tex, frame_idx=0, lens_idx=0, use_scratch=True, step_number=20)
    runtime.wait_for_idle()
    synth_tgt = gt_out.to_numpy()

    chain.ppisp.reset_parameters()
    chain.bilateral.reset_parameters()
    losses = []
    for s in range(1, 35):
        with commands.recording(f"fit_fwd_{s}"):
            adj_tex = photo.record_forward(raw_image=raw_tex, frame_idx=0, lens_idx=0, use_scratch=True, step_number=20)
        runtime.wait_for_idle()
        diff = adj_tex.to_numpy()[..., :3] - synth_tgt[..., :3]
        losses.append(float(0.5 * np.sum(diff * diff)))
        g_fit = np.zeros_like(raw)
        g_fit[..., :3] = diff
        grad_tex.copy_from_numpy(g_fit)
        with commands.recording(f"fit_bwd_{s}"):
            photo.record_backward(raw_image=raw_tex, image_gradient=grad_tex, target_image=None,
                                  frame_idx=0, lens_idx=0, use_scratch=True)
            photo.record_step(frame_idx=0, lens_idx=0, lr=0.03, global_step=s, use_scratch=True)
    runtime.wait_for_idle()
    assert losses[-1] < losses[0] * 0.05, f"did not converge: {losses[0]:.4f} -> {losses[-1]:.4f}"
    # Training slots 0 & 1 remain completely untouched during scratch fitting
    np.testing.assert_allclose(chain.ppisp.read_frame_params()[:2], 0.0, atol=1e-7)
    np.testing.assert_allclose(chain.bilateral.read_grids()[:2], 0.0, atol=1e-7)
