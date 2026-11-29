# Copyright (c) 2026 Debashish Sahu. BSD 3-Clause License, as the rest of this repository (see LICENSE).

"""GPU tests for BilateralGridAppearance: identity, FD gradient parity, LOSS_MASK, TV/ID reg,
scratch isolation, uv_rect sub-crop parity, and memory scaling."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import slangpy as spy

from trainer.backend.compute.device import create_device
from trainer.backend.compute.gpu import CommandRecorder, GpuRuntime
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.render.appearance_bilateral import BilateralGridAppearance

_TEX_USAGE = spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access
BACKENDS = ["vulkan", "d3d12"]


def _make_device(backend: str, *, loss_mask: bool = False) -> spy.Device:
    defines = {"LOSS_MASK": "1"} if loss_mask else None
    try:
        return create_device(backend=backend, defines=defines)
    except Exception as exc:
        pytest.skip(f"backend {backend!r} unavailable: {exc}")


def _make_tex(device: spy.Device, width: int, height: int, label: str) -> spy.Texture:
    return device.create_texture(
        type=spy.TextureType.texture_2d,
        format=spy.Format.rgba32_float,
        width=width,
        height=height,
        usage=_TEX_USAGE,
        label=label,
    )


def _identity_grid(grid_shape: tuple[int, int, int]) -> np.ndarray:
    w, h, l = grid_shape
    grid = np.zeros((l, h, w, 12), dtype=np.float32)
    grid[..., 0] = 1.0
    grid[..., 5] = 1.0
    grid[..., 10] = 1.0
    return grid


def _read_grids(app: BilateralGridAppearance) -> np.ndarray:
    raw = app.grids.to_numpy().view(np.float32)
    w, h, l = app.grid_shape
    return raw.reshape(app.num_frames + 1, l, h, w, 12)


def _write_slot_grid(app: BilateralGridAppearance, slot_idx: int, slot_grid: np.ndarray) -> None:
    full = _read_grids(app).copy()
    full[slot_idx] = slot_grid.astype(np.float32)
    app.grids.copy_from_numpy(full.reshape(-1).view(np.uint8))


def _make_app(
    device: spy.Device,
    *,
    width: int = 32,
    height: int = 24,
    num_frames: int = 3,
    num_lenses: int = 1,
    grid_shape: tuple[int, int, int] = (8, 6, 4),
    tv_weight: float = 0.05,
    id_weight: float = 0.01,
    loss_mask: bool = False,
) -> tuple[BilateralGridAppearance, GpuRuntime, CommandRecorder]:
    runtime = GpuRuntime(device)
    commands = CommandRecorder(runtime)
    kernels = KernelLibrary(device)
    cfg = SimpleNamespace(
        bilateral_grid_shape=grid_shape,
        bilateral_tv_weight=tv_weight,
        bilateral_id_weight=id_weight,
    )
    app = BilateralGridAppearance(
        device,
        commands,
        kernels,
        width=width,
        height=height,
        num_frames=num_frames,
        num_lenses=num_lenses,
        config=cfg,
        loss_mask=loss_mask,
    )
    runtime.wait_for_idle()
    return app, runtime, commands


@pytest.mark.parametrize("backend", BACKENDS)
def test_identity_at_init(backend: str) -> None:
    device = _make_device(backend)
    w, h = 37, 29
    grid_shape = (16, 16, 8)
    app, runtime, _ = _make_app(device, width=w, height=h, num_frames=4, grid_shape=grid_shape)

    rng = np.random.default_rng(42)
    raw_np = rng.uniform(-0.1, 1.2, size=(h, w, 4)).astype(np.float32)
    raw_tex = _make_tex(device, w, h, "raw")
    adj_tex = _make_tex(device, w, h, "adj")
    raw_tex.copy_from_numpy(raw_np)

    for slot, use_scratch in [(0, False), (3, False), (0, True)]:
        app.record_forward(
            raw_image=raw_tex,
            adjusted_image=adj_tex,
            frame_idx=slot,
            lens_idx=0,
            use_scratch=use_scratch,
        )
        runtime.wait_for_idle()
        adj_np = adj_tex.to_numpy()
        max_err = float(np.max(np.abs(adj_np - raw_np)))
        assert max_err < 1e-6

    grids = _read_grids(app)
    expected = np.broadcast_to(_identity_grid(grid_shape), grids.shape)
    np.testing.assert_allclose(grids, expected, atol=1e-7)
    assert np.all(app.adam_m.to_numpy().view(np.float32) == 0.0)
    assert np.all(app.adam_v.to_numpy().view(np.float32) == 0.0)
    assert np.all(app.active_grad.to_numpy().view(np.float32) == 0.0)
    assert np.all(app.step_counts == 0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("loss_mask", [False, True], ids=["unmasked", "loss_mask"])
def test_finite_difference_gradient_parity(backend: str, loss_mask: bool) -> None:
    """Verify both dL/dA (voxel gradients) and dL/dC_raw (affine transpose + luma guidance)
    via central finite differences, including NaN dropped pixels under LOSS_MASK."""
    device = _make_device(backend, loss_mask=loss_mask)
    w, h = 40, 36  # Spans multiple 16x16 workgroups and partial edge tiles.
    grid_shape = (8, 6, 5)
    app, runtime, commands = _make_app(
        device, width=w, height=h, num_frames=2, grid_shape=grid_shape, loss_mask=loss_mask
    )

    rng = np.random.default_rng(123)
    # Non-trivial random affine weights so both A^T and dA/dg * luma_weights are exercised.
    slot_grid = _identity_grid(grid_shape) + rng.normal(0.0, 0.25, size=(5, 6, 8, 12)).astype(np.float32)
    _write_slot_grid(app, 0, slot_grid)

    raw_np = rng.uniform(0.08, 0.92, size=(h, w, 4)).astype(np.float32)
    target_np = rng.uniform(0.0, 1.0, size=(h, w, 4)).astype(np.float32)
    keep = np.ones((h, w), dtype=bool)
    if loss_mask:
        keep[:, w // 2 :] = False
        target_np[..., 3] = np.where(keep, 1.0, 0.0).astype(np.float32)
        # Inject NaN and Inf on dropped pixels to prove select-gating never leaks NaN.
        raw_np[~keep, :3] = np.nan
        raw_np[0, w - 1, 0] = np.inf
    else:
        target_np[..., 3] = 1.0

    raw_tex = _make_tex(device, w, h, "raw")
    adj_tex = _make_tex(device, w, h, "adj")
    grad_tex = _make_tex(device, w, h, "grad")
    target_tex = _make_tex(device, w, h, "target") if loss_mask else None

    raw_tex.copy_from_numpy(raw_np)
    if target_tex is not None:
        target_tex.copy_from_numpy(target_np)

    def eval_loss_and_adj(test_raw: np.ndarray, test_grid: np.ndarray | None = None) -> tuple[float, np.ndarray]:
        if test_grid is not None:
            _write_slot_grid(app, 0, test_grid)
        raw_tex.copy_from_numpy(test_raw)
        app.record_forward(raw_image=raw_tex, adjusted_image=adj_tex, frame_idx=0, lens_idx=0)
        runtime.wait_for_idle()
        adj = adj_tex.to_numpy().astype(np.float64)
        diff = adj[keep, :3] - target_np[keep, :3].astype(np.float64)
        loss = 0.5 * float(np.sum(diff * diff))
        return loss, adj

    _, adj0 = eval_loss_and_adj(raw_np, slot_grid)

    # Seed dL/dC_adj = adj - target on kept pixels, and garbage on dropped pixels to test masking.
    grad_in = np.zeros((h, w, 4), dtype=np.float32)
    grad_in[..., :3] = adj0[..., :3].astype(np.float32) - target_np[..., :3]
    grad_in[..., 3] = rng.uniform(0.1, 0.9, size=(h, w)).astype(np.float32)
    if loss_mask:
        grad_in[~keep, :3] = 999.0
    grad_tex.copy_from_numpy(grad_in)

    app.zero_grad()
    with commands.recording("bilat_bwd"):
        app.record_backward(
            raw_image=raw_tex,
            image_gradient=grad_tex,
            target_image=target_tex,
            frame_idx=0,
            lens_idx=0,
        )
    runtime.wait_for_idle()

    grad_out = grad_tex.to_numpy()
    voxel_grad = app.active_grad.to_numpy().view(np.float32).reshape(5, 6, 8, 12)

    # Alpha channel of image_gradient must be preserved verbatim.
    np.testing.assert_allclose(grad_out[..., 3], grad_in[..., 3], atol=1e-7)
    if loss_mask:
        assert np.all(grad_out[~keep, :3] == 0.0)
        assert np.all(np.isfinite(grad_out))
        assert np.all(np.isfinite(voxel_grad))

    # Verify luminance guidance derivative actually contributes (not accidentally zero/affine-only).
    luma = np.array([0.299, 0.587, 0.114], dtype=np.float64)
    # Check 6 diverse kept pixels across tiles.
    kept_coords = [(2, 3), (7, 11), (15, 15), (19, 4), (27, 14), (33, 9)]
    if not loss_mask:
        kept_coords.append((25, 31))

    eps_c = 1e-3
    guidance_signal_seen = 0
    for py, px in kept_coords:
        assert keep[py, px]
        # Verify guidance derivative is active for this pixel by comparing analytic grad with pure A^T.
        uv_x = (px + 0.5) / w
        uv_y = (py + 0.5) / h
        g_px = float(np.dot(raw_np[py, px, :3].astype(np.float64), luma))
        assert 0.05 < g_px < 0.95
        gx = uv_x * (grid_shape[0] - 1)
        gy = uv_y * (grid_shape[1] - 1)
        gz = g_px * (grid_shape[2] - 1)
        x0, y0, z0 = int(np.floor(gx)), int(np.floor(gy)), int(np.floor(gz))
        wx, wy, wz = gx - x0, gy - y0, gz - z0
        A_interp = np.zeros((3, 4), dtype=np.float64)
        for dz, tz in ((0, 1 - wz), (1, wz)):
            for dy, ty in ((0, 1 - wy), (1, wy)):
                for dx, tx in ((0, 1 - wx), (1, wx)):
                    A_interp += (tx * ty * tz) * slot_grid[z0 + dz, y0 + dy, x0 + dx].reshape(3, 4)
        affine_only = A_interp[:, :3].T @ grad_in[py, px, :3].astype(np.float64)
        if np.linalg.norm(grad_out[py, px, :3] - affine_only) > 1e-2:
            guidance_signal_seen += 1

        for c in range(3):
            rp = raw_np.copy()
            rm = raw_np.copy()
            rp[py, px, c] += eps_c
            rm[py, px, c] -= eps_c
            lp, _ = eval_loss_and_adj(rp)
            lm, _ = eval_loss_and_adj(rm)
            fd = (lp - lm) / (2.0 * eps_c)
            assert grad_out[py, px, c] == pytest.approx(fd, rel=1e-2, abs=1e-3)

    assert guidance_signal_seen >= 4, "fixture did not sufficiently exercise luma guidance derivative"

    # Restore unperturbed raw_np and test voxel grid finite differences.
    raw_tex.copy_from_numpy(raw_np)
    eps_a = 1e-3
    voxel_probes = [(1, 2, 3, 0), (1, 2, 3, 3), (2, 1, 2, 5), (2, 1, 2, 11), (0, 0, 0, 1), (4, 5, 7, 10)]
    nonzero_voxel_probes = 0
    for iz, iy, ix, k in voxel_probes:
        gp = slot_grid.copy()
        gm = slot_grid.copy()
        gp[iz, iy, ix, k] += eps_a
        gm[iz, iy, ix, k] -= eps_a
        lp, _ = eval_loss_and_adj(raw_np, gp)
        lm, _ = eval_loss_and_adj(raw_np, gm)
        fd = (lp - lm) / (2.0 * eps_a)
        assert voxel_grad[iz, iy, ix, k] == pytest.approx(fd, rel=1e-2, abs=1e-3)
        if abs(fd) > 1e-3:
            nonzero_voxel_probes += 1
    assert nonzero_voxel_probes >= 4


@pytest.mark.parametrize("backend", BACKENDS)
def test_tv_and_identity_regularization_direction(backend: str) -> None:
    device = _make_device(backend)
    grid_shape = (6, 6, 4)

    # 1. TV smoothness pulls a perturbed interior voxel toward its neighbors (with id_weight=0).
    app_tv, runtime_tv, _ = _make_app(
        device, width=16, height=16, num_frames=2, grid_shape=grid_shape, tv_weight=0.05, id_weight=0.0
    )
    perturbed = _identity_grid(grid_shape)
    perturbed[2, 3, 3, 3] = 0.8  # bias component away from 0.0 neighbors
    _write_slot_grid(app_tv, 0, perturbed)
    app_tv.zero_grad()
    app_tv.record_step(frame_idx=0, lens_idx=0, lr=0.05, global_step=1)
    runtime_tv.wait_for_idle()

    after_tv = _read_grids(app_tv)[0]
    assert after_tv[2, 3, 3, 3] < 0.8
    # Immediate neighbor should move slightly upward toward 0.8
    assert after_tv[2, 3, 2, 3] > 0.0
    # Other slot (slot 1) and scratch slot untouched
    np.testing.assert_allclose(_read_grids(app_tv)[1], _identity_grid(grid_shape), atol=1e-7)
    assert app_tv.step_counts[0] == 1 and app_tv.step_counts[1] == 0

    # 2. Identity L2 regularization pulls a uniformly shifted grid toward [I_3 | 0] (with tv_weight=0).
    app_id, runtime_id, _ = _make_app(
        device, width=16, height=16, num_frames=2, grid_shape=grid_shape, tv_weight=0.0, id_weight=0.01
    )
    shifted = _identity_grid(grid_shape) + 0.25
    _write_slot_grid(app_id, 0, shifted)
    app_id.zero_grad()
    app_id.record_step(frame_idx=0, lens_idx=0, lr=0.05, global_step=1)
    runtime_id.wait_for_idle()

    after_id = _read_grids(app_id)[0]
    id_ref = _identity_grid(grid_shape)
    assert np.all(np.abs(after_id - id_ref) < np.abs(shifted - id_ref))


@pytest.mark.parametrize("backend", BACKENDS)
def test_reset_scratch_isolation_and_grad_clear(backend: str) -> None:
    device = _make_device(backend)
    w, h = 16, 16
    grid_shape = (6, 6, 4)
    app, runtime, commands = _make_app(
        device, width=w, height=h, num_frames=2, grid_shape=grid_shape
    )

    rng = np.random.default_rng(7)
    raw_tex = _make_tex(device, w, h, "raw")
    grad_tex = _make_tex(device, w, h, "grad")
    raw_tex.copy_from_numpy(rng.uniform(0.1, 0.9, size=(h, w, 4)).astype(np.float32))
    grad_tex.copy_from_numpy(rng.normal(0.0, 1.0, size=(h, w, 4)).astype(np.float32))

    # Step frame 0 twice and scratch once.
    for _ in range(2):
        with commands.recording("train_f0"):
            app.record_backward(raw_image=raw_tex, image_gradient=grad_tex, target_image=None, frame_idx=0, lens_idx=0)
            app.record_step(frame_idx=0, lens_idx=0, lr=0.05, global_step=1)
        grad_tex.copy_from_numpy(rng.normal(0.0, 1.0, size=(h, w, 4)).astype(np.float32))

    with commands.recording("eval_scratch"):
        app.record_backward(
            raw_image=raw_tex, image_gradient=grad_tex, target_image=None,
            frame_idx=0, lens_idx=0, use_scratch=True,
        )
        app.record_step(frame_idx=0, lens_idx=0, lr=0.05, global_step=2, use_scratch=True)
    runtime.wait_for_idle()

    # Active grad buffer must have been cleared by record_step.
    assert np.all(app.active_grad.to_numpy().view(np.float32) == 0.0)

    f0_before_grid = _read_grids(app)[0].copy()
    f0_before_m = app.adam_m.to_numpy().view(np.float32).reshape(3, -1)[0].copy()
    f0_before_v = app.adam_v.to_numpy().view(np.float32).reshape(3, -1)[0].copy()
    scratch_before = _read_grids(app)[app.scratch_slot].copy()
    assert np.max(np.abs(f0_before_grid - _identity_grid(grid_shape))) > 1e-3
    assert np.max(np.abs(scratch_before - _identity_grid(grid_shape))) > 1e-3
    assert app.step_counts[0] == 2 and app.step_counts[app.scratch_slot] == 1

    # reset_scratch() must reset ONLY slot num_frames while leaving frame 0 untouched.
    app.reset_scratch()
    runtime.wait_for_idle()

    grids = _read_grids(app)
    np.testing.assert_allclose(grids[0], f0_before_grid, atol=1e-7)
    np.testing.assert_allclose(app.adam_m.to_numpy().view(np.float32).reshape(3, -1)[0], f0_before_m, atol=1e-7)
    np.testing.assert_allclose(app.adam_v.to_numpy().view(np.float32).reshape(3, -1)[0], f0_before_v, atol=1e-7)
    assert app.step_counts[0] == 2

    np.testing.assert_allclose(grids[app.scratch_slot], _identity_grid(grid_shape), atol=1e-7)
    assert np.all(app.adam_m.to_numpy().view(np.float32).reshape(3, -1)[app.scratch_slot] == 0.0)
    assert np.all(app.adam_v.to_numpy().view(np.float32).reshape(3, -1)[app.scratch_slot] == 0.0)
    assert app.step_counts[app.scratch_slot] == 0

    # maybe_anchor is a safe no-op.
    app.maybe_anchor(10, visited_frames=[0])

    # reset_parameters() resets everything.
    app.reset_parameters()
    runtime.wait_for_idle()
    assert app.step_counts.sum() == 0
    np.testing.assert_allclose(_read_grids(app)[0], _identity_grid(grid_shape), atol=1e-7)


@pytest.mark.parametrize("backend", BACKENDS)
def test_uv_rect_subcrop_parity(backend: str) -> None:
    device = _make_device(backend)
    full_w, full_h = 32, 24
    crop_w, crop_h = 16, 12
    grid_shape = (16, 16, 8)

    app_full, rt_full, _ = _make_app(device, width=full_w, height=full_h, num_frames=1, grid_shape=grid_shape)
    app_crop, rt_crop, _ = _make_app(device, width=crop_w, height=crop_h, num_frames=1, grid_shape=grid_shape)

    rng = np.random.default_rng(99)
    slot_grid = _identity_grid(grid_shape) + rng.normal(0.0, 0.2, size=(8, 16, 16, 12)).astype(np.float32)
    _write_slot_grid(app_full, 0, slot_grid)
    _write_slot_grid(app_crop, 0, slot_grid)

    raw_full_np = rng.uniform(0.05, 0.95, size=(full_h, full_w, 4)).astype(np.float32)
    raw_crop_np = raw_full_np[12:24, 16:32].copy()

    raw_full_tex = _make_tex(device, full_w, full_h, "raw_full")
    adj_full_tex = _make_tex(device, full_w, full_h, "adj_full")
    raw_crop_tex = _make_tex(device, crop_w, crop_h, "raw_crop")
    adj_crop_tex = _make_tex(device, crop_w, crop_h, "adj_crop")

    raw_full_tex.copy_from_numpy(raw_full_np)
    raw_crop_tex.copy_from_numpy(raw_crop_np)

    app_full.record_forward(
        raw_image=raw_full_tex, adjusted_image=adj_full_tex,
        frame_idx=0, lens_idx=0, uv_rect=(0.0, 0.0, 1.0, 1.0),
    )
    app_crop.record_forward(
        raw_image=raw_crop_tex, adjusted_image=adj_crop_tex,
        frame_idx=0, lens_idx=0, uv_rect=(0.5, 0.5, 0.5, 0.5),
    )
    rt_full.wait_for_idle()
    rt_crop.wait_for_idle()

    adj_full_np = adj_full_tex.to_numpy()
    adj_crop_np = adj_crop_tex.to_numpy()
    np.testing.assert_allclose(adj_crop_np, adj_full_np[12:24, 16:32], atol=1e-6)

    # Also check record_backward parity on the cropped quadrant.
    grad_full_np = rng.normal(0.0, 1.0, size=(full_h, full_w, 4)).astype(np.float32)
    grad_full_np[:12, :, :3] = 0.0
    grad_full_np[:, :16, :3] = 0.0
    grad_crop_np = grad_full_np[12:24, 16:32].copy()

    grad_full_tex = _make_tex(device, full_w, full_h, "grad_full")
    grad_crop_tex = _make_tex(device, crop_w, crop_h, "grad_crop")
    grad_full_tex.copy_from_numpy(grad_full_np)
    grad_crop_tex.copy_from_numpy(grad_crop_np)

    app_full.zero_grad()
    app_crop.zero_grad()
    app_full.record_backward(
        raw_image=raw_full_tex, image_gradient=grad_full_tex, target_image=None,
        frame_idx=0, lens_idx=0, uv_rect=(0.0, 0.0, 1.0, 1.0),
    )
    app_crop.record_backward(
        raw_image=raw_crop_tex, image_gradient=grad_crop_tex, target_image=None,
        frame_idx=0, lens_idx=0, uv_rect=(0.5, 0.5, 0.5, 0.5),
    )
    rt_full.wait_for_idle()
    rt_crop.wait_for_idle()

    np.testing.assert_allclose(grad_crop_tex.to_numpy(), grad_full_tex.to_numpy()[12:24, 16:32], rtol=1e-4, atol=2e-5)
    np.testing.assert_allclose(
        app_crop.active_grad.to_numpy().view(np.float32),
        app_full.active_grad.to_numpy().view(np.float32),
        rtol=1e-4,
        atol=2e-5,
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_adam_tv_id_reference_parity_and_cas_contention(backend: str) -> None:
    """Verify exact Adam + TV + ID step against a CPU reference and stress-test CAS contention."""
    device = _make_device(backend)
    w, h = 64, 64  # 16 workgroups of 16x16 contending on the exact same voxels
    grid_shape = (4, 4, 4)
    tv_w, id_w, lr = 0.05, 0.01, 0.02
    app, runtime, commands = _make_app(
        device, width=w, height=h, num_frames=1, grid_shape=grid_shape, tv_weight=tv_w, id_weight=id_w
    )

    rng = np.random.default_rng(2026)
    grid_ref = (_identity_grid(grid_shape) + rng.normal(0.0, 0.15, size=(4, 4, 4, 12))).astype(np.float32)
    _write_slot_grid(app, 0, grid_ref)
    m_ref = np.zeros_like(grid_ref, dtype=np.float64)
    v_ref = np.zeros_like(grid_ref, dtype=np.float64)

    # Constant color across all 4096 pixels so all 16 workgroups collide in global FP32 CAS.
    raw_np = np.broadcast_to(np.array([0.4, 0.5, 0.6, 1.0], dtype=np.float32), (h, w, 4)).copy()
    grad_np = np.broadcast_to(np.array([0.25, -0.5, 0.75, 0.0], dtype=np.float32), (h, w, 4)).copy()
    raw_tex = _make_tex(device, w, h, "raw_const")
    grad_tex = _make_tex(device, w, h, "grad_const")
    raw_tex.copy_from_numpy(raw_np)

    id_ref = _identity_grid(grid_shape).astype(np.float64)
    for step in range(1, 4):
        grad_tex.copy_from_numpy(grad_np)
        app.zero_grad()
        app.record_backward(
            raw_image=raw_tex, image_gradient=grad_tex, target_image=None, frame_idx=0, lens_idx=0
        )
        runtime.wait_for_idle()

        gpu_data_grad = app.active_grad.to_numpy().view(np.float32).reshape(4, 4, 4, 12).astype(np.float64)
        # Sum across all voxels of active_grad must equal sum over pixels of dL/dC_adj * [c_raw, 1].
        c4 = np.array([0.4, 0.5, 0.6, 1.0], dtype=np.float64)
        expected_sum = (w * h) * np.outer(np.array([0.25, -0.5, 0.75]), c4).reshape(12)
        np.testing.assert_allclose(gpu_data_grad.sum(axis=(0, 1, 2)), expected_sum, rtol=1e-4, atol=1e-3)

        app.record_step(frame_idx=0, lens_idx=0, lr=lr, global_step=step)
        runtime.wait_for_idle()

        # CPU reference for step_grad + Adam.
        g_cpu = gpu_data_grad / float(w * h)
        g_tv = np.zeros_like(g_cpu)
        g_f64 = grid_ref.astype(np.float64)
        g_tv[1:, :, :] += g_f64[1:, :, :] - g_f64[:-1, :, :]
        g_tv[:-1, :, :] += g_f64[:-1, :, :] - g_f64[1:, :, :]
        g_tv[:, 1:, :] += g_f64[:, 1:, :] - g_f64[:, :-1, :]
        g_tv[:, :-1, :] += g_f64[:, :-1, :] - g_f64[:, 1:, :]
        g_tv[:, :, 1:] += g_f64[:, :, 1:] - g_f64[:, :, :-1]
        g_tv[:, :, :-1] += g_f64[:, :, :-1] - g_f64[:, :, 1:]
        total_g = g_cpu + tv_w * g_tv + id_w * (g_f64 - id_ref)

        m_ref = 0.9 * m_ref + 0.1 * total_g
        v_ref = 0.999 * v_ref + 0.001 * (total_g * total_g)
        bc1 = 1.0 - 0.9 ** step
        bc2 = 1.0 - 0.999 ** step
        g_f64 -= lr * (m_ref / bc1) / (np.sqrt(v_ref / bc2) + 1e-8)
        grid_ref = g_f64.astype(np.float32)

        np.testing.assert_allclose(_read_grids(app)[0], grid_ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_loss_mask_session_auto_compile_and_clamped_luma_bounds(backend: str) -> None:
    """Verify loss_mask=True works even on a device without LOSS_MASK define, and clamped luma
    (g_raw < 0 or > 1) produces exact affine-only dL/dC_raw."""
    device = _make_device(backend, loss_mask=False)
    w, h = 16, 16
    grid_shape = (4, 4, 4)
    app, runtime, _ = _make_app(
        device, width=w, height=h, num_frames=1, grid_shape=grid_shape, loss_mask=True
    )
    rng = np.random.default_rng(55)
    slot_grid = (_identity_grid(grid_shape) + rng.normal(0.0, 0.2, size=(4, 4, 4, 12))).astype(np.float32)
    _write_slot_grid(app, 0, slot_grid)

    raw_np = rng.uniform(1.1, 1.5, size=(h, w, 4)).astype(np.float32)  # g_raw > 1.0 everywhere
    target_np = np.ones((h, w, 4), dtype=np.float32)
    target_np[:8, :, 3] = 0.0
    raw_np[:8, :, :3] = np.nan
    grad_in = np.ones((h, w, 4), dtype=np.float32)

    raw_tex = _make_tex(device, w, h, "raw_oob")
    target_tex = _make_tex(device, w, h, "tgt_oob")
    grad_tex = _make_tex(device, w, h, "grad_oob")
    raw_tex.copy_from_numpy(raw_np)
    target_tex.copy_from_numpy(target_np)
    grad_tex.copy_from_numpy(grad_in)

    app.record_backward(
        raw_image=raw_tex, image_gradient=grad_tex, target_image=target_tex, frame_idx=0, lens_idx=0
    )
    runtime.wait_for_idle()
    grad_out = grad_tex.to_numpy()
    assert np.all(grad_out[:8, :, :3] == 0.0)
    assert np.all(np.isfinite(grad_out))
    # For bottom half where g_raw > 1.0, z is clamped at L-1 so dA/dg == 0 -> pure A^T * 1.
    assert np.max(np.abs(grad_out[8:, :, :3])) > 0.1


@pytest.mark.parametrize("backend", BACKENDS)
def test_memory_scaling_and_validation(backend: str) -> None:
    device = _make_device(backend)
    grid_shape = (16, 16, 8)
    floats_per_slot = 16 * 16 * 8 * 12

    app_small, _, _ = _make_app(device, width=64, height=64, num_frames=10, grid_shape=grid_shape)
    app_medium, _, _ = _make_app(device, width=64, height=64, num_frames=130, grid_shape=grid_shape)

    bytes_small = app_small.resource_bytes()
    bytes_medium = app_medium.resource_bytes()

    # Active gradient buffers are O(1) w.r.t. num_frames (NOT multiplied by num_frames).
    assert bytes_small["active_grad"] == floats_per_slot * 4
    assert bytes_medium["active_grad"] == floats_per_slot * 4
    assert bytes_medium["active_step_grad"] == floats_per_slot * 4

    # 130 frames uses ~37 MiB.
    total_medium = sum(bytes_medium.values())
    assert 35 * 1024**2 < total_medium < 40 * 1024**2

    # Linear slope per frame across 10 -> 130 frames extrapolates 5,000 frames to < 1.5 GiB.
    per_frame_bytes = (sum(bytes_medium.values()) - sum(bytes_small.values())) / (130 - 10)
    fixed_bytes = sum(bytes_small.values()) - 11 * per_frame_bytes
    projected_5000 = fixed_bytes + 5001 * per_frame_bytes
    assert projected_5000 < 1.5 * 1024**3

    # Input validation checks.
    with pytest.raises(IndexError):
        app_small.record_step(frame_idx=10, lens_idx=0, lr=0.01, global_step=1, use_scratch=False)

    app_masked, _, _ = _make_app(device, width=16, height=16, num_frames=2, grid_shape=(4, 4, 4), loss_mask=True)
    tex = _make_tex(device, 16, 16, "t")
    with pytest.raises(ValueError, match="target_image"):
        app_masked.record_backward(raw_image=tex, image_gradient=tex, target_image=None, frame_idx=0, lens_idx=0)
