# Copyright (c) 2026 Debashish Sahu. BSD 3-Clause License, as the rest of this repository (see LICENSE).

"""GPU tests for PpispAppearance (identity, finite-diff parity, LOSS_MASK, uv_rect, scratch, anchoring, memory)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import slangpy as spy

from trainer.backend.compute.device import create_device
from trainer.backend.compute.gpu import CommandRecorder, GpuRuntime
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.render.appearance_ppisp import (
    FRAME_PARAM_COUNT,
    LENS_PARAM_COUNT,
    PpispAppearance,
)

_TEX_USAGE = spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access


def _make_device(loss_mask_define: bool = False) -> spy.Device:
    defines = {"LOSS_MASK": "1"} if loss_mask_define else None
    try:
        return create_device(backend="vulkan", defines=defines)
    except Exception as exc:  # pragma: no cover - hardware availability
        pytest.skip(f"vulkan unavailable: {exc}")


def _make_ppisp(
    device: spy.Device,
    *,
    width: int = 32,
    height: int = 32,
    num_frames: int = 4,
    num_lenses: int = 2,
    loss_mask: bool = False,
    ppisp_reg_weight: float = 0.01,
    ppisp_anchor_every: int = 50,
):
    runtime = GpuRuntime(device)
    commands = CommandRecorder(runtime)
    kernels = KernelLibrary(device)
    cfg = SimpleNamespace(
        mode="ppisp",
        ppisp_reg_weight=ppisp_reg_weight,
        ppisp_anchor_every=ppisp_anchor_every,
        lr=1e-2,
    )
    ppisp = PpispAppearance(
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
    return runtime, commands, ppisp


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


def _empty_tex_f32(device: spy.Device, w: int, h: int, label: str) -> spy.Texture:
    return device.create_texture(
        type=spy.TextureType.texture_2d,
        format=spy.Format.rgba32_float,
        width=w,
        height=h,
        usage=_TEX_USAGE,
        label=label,
    )


def _nonzero_params(seed: int = 42, num_frames: int = 4, num_lenses: int = 2):
    rng = np.random.default_rng(seed)
    fp = np.zeros((num_frames + 1, FRAME_PARAM_COUNT), dtype=np.float32)
    fp[:, 0] = rng.uniform(-0.35, 0.35, size=num_frames + 1)
    fp[:, 1:] = rng.uniform(-0.12, 0.12, size=(num_frames + 1, 8))

    lp = np.zeros((num_lenses, LENS_PARAM_COUNT), dtype=np.float32)
    lp[:, 0:2] = rng.uniform(-0.08, 0.08, size=(num_lenses, 2))      # dcx, dcy
    lp[:, 2:5] = rng.uniform(-0.15, 0.08, size=(num_lenses, 3))      # R vig
    lp[:, 5:8] = rng.uniform(-0.15, 0.08, size=(num_lenses, 3))      # G vig
    lp[:, 8:11] = rng.uniform(-0.15, 0.08, size=(num_lenses, 3))     # B vig
    lp[:, 11:23] = rng.uniform(-0.45, 0.45, size=(num_lenses, 12))   # CRF (tau, eta, gamma_raw, alpha) x 3
    return fp, lp


def _loss_and_grad(adj: np.ndarray, target: np.ndarray, keep: np.ndarray | None):
    """Smooth quadratic loss L = 0.5 * sum_{kept} (adj - target)^2, avoiding kinks for finite diffs."""
    diff = adj[..., :3].astype(np.float64) - target[..., :3].astype(np.float64)
    if keep is not None:
        diff = np.where(keep[..., None], diff, 0.0)
        grad_rgb = np.where(keep[..., None], diff, 0.0)
    else:
        grad_rgb = diff
    loss = 0.5 * float(np.sum(diff * diff))
    grad = np.zeros_like(adj, dtype=np.float32)
    grad[..., :3] = grad_rgb.astype(np.float32)
    grad[..., 3] = 0.375  # sentinel dL/dA to verify alpha gradient preservation
    return loss, grad


# ------------------------------------------------------------------ tests

def test_identity_at_init():
    device = _make_device(False)
    w, h = 29, 23  # non-multiple of 16
    runtime, commands, ppisp = _make_ppisp(device, width=w, height=h)

    rng = np.random.default_rng(7)
    raw = np.zeros((h, w, 4), dtype=np.float32)
    raw[..., :3] = rng.uniform(0.0, 1.0, size=(h, w, 3)).astype(np.float32)
    # Include exact sRGB boundary/segment points
    raw[0, 0, :3] = [0.0, 0.02, 0.04045]
    raw[0, 1, :3] = [0.04046, 0.5, 1.0]
    raw[..., 3] = rng.uniform(0.1, 1.0, size=(h, w)).astype(np.float32)

    raw_tex = _tex_f32(device, raw, "raw")
    adj_tex = _empty_tex_f32(device, w, h, "adj")

    with commands.recording("id"):
        ppisp.record_forward(
            raw_image=raw_tex,
            adjusted_image=adj_tex,
            frame_idx=0,
            lens_idx=0,
        )
    runtime.wait_for_idle()

    adj = adj_tex.to_numpy()
    err = np.max(np.abs(adj - raw))
    assert err < 1e-6, f"max identity error {err}"


@pytest.mark.parametrize("loss_mask_define", [False, True], ids=["unmasked", "loss_mask_define"])
def test_finite_difference_pixel_and_param_gradients(loss_mask_define):
    device = _make_device(loss_mask_define)
    w, h = 37, 29  # exercises multiple 16x16 tiles + partial edge tiles
    runtime, commands, ppisp = _make_ppisp(
        device,
        width=w,
        height=h,
        num_frames=3,
        num_lenses=2,
        loss_mask=loss_mask_define,
    )

    fp, lp = _nonzero_params(seed=11, num_frames=3, num_lenses=2)
    ppisp.write_frame_params(fp)
    ppisp.write_lens_params(lp)

    rng = np.random.default_rng(19)
    raw = np.zeros((h, w, 4), dtype=np.float32)
    # Keep raw strictly inside (0.06, 0.92) to avoid the sRGB 0.04045 kink during finite diff
    raw[..., :3] = rng.uniform(0.06, 0.92, size=(h, w, 3)).astype(np.float32)
    raw[..., 3] = 0.8

    target = np.zeros((h, w, 4), dtype=np.float32)
    target[..., :3] = rng.uniform(0.1, 0.9, size=(h, w, 3)).astype(np.float32)
    keep = None
    if loss_mask_define:
        keep = np.ones((h, w), dtype=bool)
        keep[: h // 3, : w // 2] = False
        target[..., 3] = np.where(keep, 1.0, 0.0).astype(np.float32)
        # Poison dropped pixels with NaN / Inf in raw & grad to test select-gating
        raw[0:4, 0:4, :3] = np.nan
        raw[4:8, 0:4, :3] = np.inf
    else:
        target[..., 3] = 0.0  # when loss_mask=False, target.a=0 must NOT drop pixels!

    raw_tex = _tex_f32(device, raw, "raw")
    adj_tex = _empty_tex_f32(device, w, h, "adj")
    target_tex = _tex_f32(device, target, "target") if loss_mask_define else None

    frame_idx, lens_idx = 1, 1
    uv_rect = (0.1, 0.15, 0.75, 0.7)
    principal_uv = (0.48, 0.52)

    with commands.recording("fwd_bwd"):
        ppisp.record_forward(
            raw_image=raw_tex,
            adjusted_image=adj_tex,
            frame_idx=frame_idx,
            lens_idx=lens_idx,
            uv_rect=uv_rect,
            principal_uv=principal_uv,
        )
    runtime.wait_for_idle()
    adj = adj_tex.to_numpy()
    base_loss, init_grad = _loss_and_grad(adj, target, keep)
    if loss_mask_define:
        init_grad[0:4, 0:4, :3] = np.nan
        init_grad[4:8, 0:4, :3] = -np.inf

    grad_tex = _tex_f32(device, init_grad, "grad")
    with commands.recording("bwd"):
        ppisp.record_backward(
            raw_image=raw_tex,
            image_gradient=grad_tex,
            target_image=target_tex,
            frame_idx=frame_idx,
            lens_idx=lens_idx,
            uv_rect=uv_rect,
            principal_uv=principal_uv,
        )
    runtime.wait_for_idle()

    dL_draw = grad_tex.to_numpy()
    assert np.isfinite(dL_draw).all()
    # Alpha gradient (.a) preserved everywhere
    np.testing.assert_allclose(dL_draw[..., 3], 0.375, atol=1e-6)
    if keep is not None:
        assert np.all(dL_draw[~keep, :3] == 0.0)

    anal_frame_grad, anal_lens_grad = ppisp.read_active_grads()
    assert np.isfinite(anal_frame_grad).all()
    assert np.isfinite(anal_lens_grad).all()

    def eval_loss(raw_arr, f_arr, l_arr):
        raw_tex.copy_from_numpy(np.ascontiguousarray(raw_arr, dtype=np.float32))
        ppisp.write_frame_params(f_arr)
        ppisp.write_lens_params(l_arr)
        with commands.recording("fd"):
            ppisp.record_forward(
                raw_image=raw_tex,
                adjusted_image=adj_tex,
                frame_idx=frame_idx,
                lens_idx=lens_idx,
                uv_rect=uv_rect,
                principal_uv=principal_uv,
            )
        runtime.wait_for_idle()
        loss_val, _ = _loss_and_grad(adj_tex.to_numpy(), target, keep)
        return loss_val

    # 1. Check pixel gradients dL/dC_raw on sampled kept pixels
    eps_px = 1e-3
    sample_pixels = [(h - 3, w - 5), (h // 2, w // 2), (2, w - 2)]
    for py, px in sample_pixels:
        for ch in range(3):
            r_p = raw.copy()
            r_m = raw.copy()
            r_p[py, px, ch] += eps_px
            r_m[py, px, ch] -= eps_px
            fd = (eval_loss(r_p, fp, lp) - eval_loss(r_m, fp, lp)) / (2.0 * eps_px)
            np.testing.assert_allclose(
                dL_draw[py, px, ch], fd, rtol=1e-2, atol=1e-4,
                err_msg=f"pixel grad mismatch at ({py},{px},{ch})",
            )

    # 2. Check all 9 frame parameter gradients (exposure + 8 WB)
    eps_param = 1e-3
    for k in range(FRAME_PARAM_COUNT):
        fp_p = fp.copy()
        fp_m = fp.copy()
        fp_p[frame_idx, k] += eps_param
        fp_m[frame_idx, k] -= eps_param
        fd = (eval_loss(raw, fp_p, lp) - eval_loss(raw, fp_m, lp)) / (2.0 * eps_param)
        np.testing.assert_allclose(
            anal_frame_grad[k], fd, rtol=1e-2, atol=1e-3,
            err_msg=f"frame param {k} grad mismatch",
        )

    # 3. Check all 23 lens parameter gradients (11 vignetting + 12 CRF)
    for k in range(LENS_PARAM_COUNT):
        lp_p = lp.copy()
        lp_m = lp.copy()
        lp_p[lens_idx, k] += eps_param
        lp_m[lens_idx, k] -= eps_param
        fd = (eval_loss(raw, fp, lp_p) - eval_loss(raw, fp, lp_m)) / (2.0 * eps_param)
        np.testing.assert_allclose(
            anal_lens_grad[k], fd, rtol=1e-2, atol=1e-3,
            err_msg=f"lens param {k} grad mismatch",
        )


def test_loss_mask_uniform_gate_without_compile_define():
    """loss_mask=True works even when device lacks LOSS_MASK=1 compile define, and target_image=None works unmasked."""
    device = _make_device(False)
    w, h = 16, 16
    runtime, commands, ppisp = _make_ppisp(device, width=w, height=h, num_frames=2, num_lenses=1, loss_mask=True)
    fp, lp = _nonzero_params(seed=3, num_frames=2, num_lenses=1)
    ppisp.write_frame_params(fp)
    ppisp.write_lens_params(lp)

    raw = np.full((h, w, 4), 0.5, dtype=np.float32)
    raw[:8, :, :3] = np.nan
    target = np.full((h, w, 4), 0.25, dtype=np.float32)
    target[:8, :, 3] = 0.0
    target[8:, :, 3] = 1.0
    grad = np.ones((h, w, 4), dtype=np.float32)
    grad[:8, :, :3] = np.nan

    raw_tex = _tex_f32(device, raw, "raw")
    grad_tex = _tex_f32(device, grad, "grad")
    target_tex = _tex_f32(device, target, "target")

    with commands.recording("bwd_masked"):
        ppisp.record_backward(
            raw_image=raw_tex,
            image_gradient=grad_tex,
            target_image=target_tex,
            frame_idx=0,
            lens_idx=0,
        )
    runtime.wait_for_idle()
    out_grad = grad_tex.to_numpy()
    assert np.isfinite(out_grad).all()
    assert np.all(out_grad[:8, :, :3] == 0.0)
    assert np.all(out_grad[8:, :, :3] != 0.0)

    # Also verify unmasked with target_image=None
    _, commands2, ppisp_unmasked = _make_ppisp(device, width=w, height=h, loss_mask=False)
    raw2 = np.full((h, w, 4), 0.5, dtype=np.float32)
    grad2 = np.ones((h, w, 4), dtype=np.float32)
    raw2_tex = _tex_f32(device, raw2, "raw2")
    grad2_tex = _tex_f32(device, grad2, "grad2")
    with commands2.recording("bwd_none"):
        ppisp_unmasked.record_backward(
            raw_image=raw2_tex,
            image_gradient=grad2_tex,
            target_image=None,
            frame_idx=0,
            lens_idx=0,
        )
    runtime.wait_for_idle()
    assert np.all(grad2_tex.to_numpy()[..., :3] != 0.0)


def test_uv_rect_subcrop_invariance():
    device = _make_device(False)
    full_w, full_h = 64, 64
    x0, y0, cw, ch = 16, 20, 16, 16
    uv_rect = (x0 / full_w, y0 / full_h, cw / full_w, ch / full_h)
    principal_uv = (0.45, 0.55)

    runtime, cmd_full, ppisp_full = _make_ppisp(device, width=full_w, height=full_h, num_frames=2, num_lenses=1)
    ppisp_crop = PpispAppearance(
        device,
        cmd_full,
        KernelLibrary(device),
        width=cw,
        height=ch,
        num_frames=2,
        num_lenses=1,
        config=ppisp_full.config,
    )

    fp, lp = _nonzero_params(seed=23, num_frames=2, num_lenses=1)
    ppisp_full.write_frame_params(fp)
    ppisp_full.write_lens_params(lp)
    ppisp_crop.write_frame_params(fp)
    ppisp_crop.write_lens_params(lp)

    rng = np.random.default_rng(5)
    raw_full = rng.uniform(0.05, 0.95, size=(full_h, full_w, 4)).astype(np.float32)
    raw_crop = raw_full[y0 : y0 + ch, x0 : x0 + cw].copy()
    grad_full = rng.uniform(-1.0, 1.0, size=(full_h, full_w, 4)).astype(np.float32)
    grad_crop = grad_full[y0 : y0 + ch, x0 : x0 + cw].copy()

    raw_full_tex = _tex_f32(device, raw_full, "raw_full")
    adj_full_tex = _empty_tex_f32(device, full_w, full_h, "adj_full")
    grad_full_tex = _tex_f32(device, grad_full, "grad_full")

    raw_crop_tex = _tex_f32(device, raw_crop, "raw_crop")
    adj_crop_tex = _empty_tex_f32(device, cw, ch, "adj_crop")
    grad_crop_tex = _tex_f32(device, grad_crop, "grad_crop")

    with cmd_full.recording("crop_parity"):
        ppisp_full.record_forward(
            raw_image=raw_full_tex,
            adjusted_image=adj_full_tex,
            frame_idx=0,
            lens_idx=0,
            principal_uv=principal_uv,
        )
        ppisp_crop.record_forward(
            raw_image=raw_crop_tex,
            adjusted_image=adj_crop_tex,
            frame_idx=0,
            lens_idx=0,
            uv_rect=uv_rect,
            principal_uv=principal_uv,
        )
        ppisp_full.record_backward(
            raw_image=raw_full_tex,
            image_gradient=grad_full_tex,
            target_image=None,
            frame_idx=0,
            lens_idx=0,
            principal_uv=principal_uv,
        )
        ppisp_crop.record_backward(
            raw_image=raw_crop_tex,
            image_gradient=grad_crop_tex,
            target_image=None,
            frame_idx=0,
            lens_idx=0,
            uv_rect=uv_rect,
            principal_uv=principal_uv,
        )
    runtime.wait_for_idle()

    adj_slice = adj_full_tex.to_numpy()[y0 : y0 + ch, x0 : x0 + cw]
    np.testing.assert_allclose(adj_crop_tex.to_numpy(), adj_slice, atol=1e-6)

    grad_slice = grad_full_tex.to_numpy()[y0 : y0 + ch, x0 : x0 + cw]
    np.testing.assert_allclose(grad_crop_tex.to_numpy(), grad_slice, atol=1e-5)


def test_reset_scratch_and_step_isolation():
    device = _make_device(False)
    w, h = 16, 16
    runtime, commands, ppisp = _make_ppisp(device, width=w, height=h, num_frames=3, num_lenses=2)

    raw_tex = _tex_f32(device, np.full((h, w, 4), 0.4, dtype=np.float32), "raw")
    adj_tex = _empty_tex_f32(device, w, h, "adj")
    grad_tex = _tex_f32(device, np.full((h, w, 4), 0.25, dtype=np.float32), "grad")

    # 1. Step frame 0 + lens 0 twice
    for s in range(1, 3):
        with commands.recording(f"train_{s}"):
            ppisp.record_forward(raw_image=raw_tex, adjusted_image=adj_tex, frame_idx=0, lens_idx=0)
            grad_tex.copy_from_numpy(np.full((h, w, 4), 0.25, dtype=np.float32))
            ppisp.record_backward(raw_image=raw_tex, image_gradient=grad_tex, target_image=None, frame_idx=0, lens_idx=0)
            ppisp.record_step(frame_idx=0, lens_idx=0, lr=0.05, global_step=s, update_lens=True)
    runtime.wait_for_idle()

    fp_before = ppisp.read_frame_params()
    lp_before = ppisp.read_lens_params()
    fs_before, ls_before = ppisp.read_step_counts()
    assert fs_before[0] == 2 and fs_before[1] == 0 and fs_before[2] == 0 and fs_before[3] == 0
    assert ls_before[0] == 2 and ls_before[1] == 0
    assert np.any(fp_before[0] != 0.0)
    assert np.all(fp_before[1:] == 0.0)
    assert np.any(lp_before[0] != 0.0)
    assert np.all(lp_before[1] == 0.0)

    # Active grads must be cleared to 0 after record_step
    fg, lg = ppisp.read_active_grads()
    np.testing.assert_array_equal(fg, 0.0)
    np.testing.assert_array_equal(lg, 0.0)

    # 2. Run scratch fit (use_scratch=True, update_lens=False)
    for s in range(1, 4):
        with commands.recording(f"scratch_{s}"):
            ppisp.record_forward(raw_image=raw_tex, adjusted_image=adj_tex, frame_idx=1, lens_idx=0, use_scratch=True)
            grad_tex.copy_from_numpy(np.full((h, w, 4), -0.3, dtype=np.float32))
            ppisp.record_backward(
                raw_image=raw_tex, image_gradient=grad_tex, target_image=None,
                frame_idx=1, lens_idx=0, use_scratch=True,
            )
            ppisp.record_step(frame_idx=1, lens_idx=0, lr=0.05, global_step=s, use_scratch=True, update_lens=False)
    runtime.wait_for_idle()

    fp_after = ppisp.read_frame_params()
    lp_after = ppisp.read_lens_params()
    fs_after, ls_after = ppisp.read_step_counts()
    # Training slots & lens slots completely untouched!
    np.testing.assert_array_equal(fp_after[:3], fp_before[:3])
    np.testing.assert_array_equal(lp_after, lp_before)
    assert fs_after[3] == 3
    assert ls_after[0] == 2
    assert np.any(fp_after[3] != 0.0)

    # 3. reset_scratch() resets ONLY scratch slot (3)
    ppisp.reset_scratch()
    runtime.wait_for_idle()
    fp_reset = ppisp.read_frame_params()
    fs_reset, ls_reset = ppisp.read_step_counts()
    np.testing.assert_array_equal(fp_reset[:3], fp_before[:3])
    np.testing.assert_array_equal(fp_reset[3], 0.0)
    assert fs_reset[0] == 2 and fs_reset[3] == 0
    assert ls_reset[0] == 2

    # 4. reset_parameters() resets ALL slots
    ppisp.reset_parameters()
    runtime.wait_for_idle()
    np.testing.assert_array_equal(ppisp.read_frame_params(), 0.0)
    np.testing.assert_array_equal(ppisp.read_lens_params(), 0.0)
    fs_all, ls_all = ppisp.read_step_counts()
    np.testing.assert_array_equal(fs_all, 0)
    np.testing.assert_array_equal(ls_all, 0)


def test_maybe_anchor_zero_mean_property():
    device = _make_device(False)
    runtime, commands, ppisp = _make_ppisp(
        device, width=16, height=16, num_frames=5, num_lenses=1, ppisp_anchor_every=50
    )

    fp = np.zeros((6, FRAME_PARAM_COUNT), dtype=np.float32)
    fp[0] = [0.2, 0.1, -0.2, 0.05, 0.0, 0.1, -0.1, 0.02, 0.08]
    fp[1] = [0.4, 0.3, 0.0, 0.15, -0.1, 0.3, 0.1, -0.02, 0.12]
    fp[2] = [0.6, -0.1, 0.2, -0.05, 0.1, -0.1, 0.0, 0.06, -0.02]
    fp[3] = [9.0] * FRAME_PARAM_COUNT   # unvisited frame
    fp[5] = [-7.0] * FRAME_PARAM_COUNT  # scratch slot
    ppisp.write_frame_params(fp)

    # Non-multiple of 50 -> no-op
    ppisp.maybe_anchor(49, visited_frames=[0, 1, 2])
    runtime.wait_for_idle()
    np.testing.assert_array_equal(ppisp.read_frame_params(), fp)

    # Multiple of 50 -> subtracts mean of [0, 1, 2], leaves frame 3 & scratch 5 untouched
    ppisp.maybe_anchor(50, visited_frames=[0, 1, 2])
    runtime.wait_for_idle()
    anchored = ppisp.read_frame_params()
    np.testing.assert_allclose(anchored[:3].mean(axis=0), 0.0, atol=1e-6)
    np.testing.assert_array_equal(anchored[3], fp[3])
    np.testing.assert_array_equal(anchored[4], fp[4])
    np.testing.assert_array_equal(anchored[5], fp[5])

    # Also test visited_frames=None using step_count > 0
    ppisp.reset_parameters()
    runtime.wait_for_idle()
    ppisp.write_frame_params(fp)
    sc = np.array([1, 2, 0, 0, 1, 5], dtype=np.uint32)
    ppisp.frame_step_count.copy_from_numpy(sc)
    with commands.recording("anchor_batch"):
        ppisp.maybe_anchor(100, visited_frames=None)
    runtime.wait_for_idle()
    anchored2 = ppisp.read_frame_params()
    # Visited slots are {0, 1, 4}; 2, 3, and scratch 5 must remain untouched
    np.testing.assert_allclose(anchored2[[0, 1, 4]].mean(axis=0), 0.0, atol=1e-6)
    np.testing.assert_array_equal(anchored2[2], fp[2])
    np.testing.assert_array_equal(anchored2[3], fp[3])
    np.testing.assert_array_equal(anchored2[5], fp[5])


def test_reg_pulls_toward_identity_with_zero_data_grad():
    device = _make_device(False)
    runtime, commands, ppisp = _make_ppisp(
        device, width=16, height=16, num_frames=2, num_lenses=1, ppisp_reg_weight=0.1
    )
    fp, lp = _nonzero_params(seed=99, num_frames=2, num_lenses=1)
    # Keep all entries well above lr so a single Adam step does not overshoot 0
    fp = np.where(np.abs(fp) < 0.05, np.where(fp >= 0, 0.05, -0.05), fp).astype(np.float32)
    lp = np.where(np.abs(lp) < 0.05, np.where(lp >= 0, 0.05, -0.05), lp).astype(np.float32)
    ppisp.write_frame_params(fp)
    ppisp.write_lens_params(lp)

    with commands.recording("reg_only"):
        ppisp.record_step(frame_idx=0, lens_idx=0, lr=1e-3, global_step=1, update_lens=True)
    runtime.wait_for_idle()

    fp_new = ppisp.read_frame_params()
    lp_new = ppisp.read_lens_params()
    assert np.all(np.abs(fp_new[0]) < np.abs(fp[0]))
    assert np.all(np.abs(lp_new[0]) < np.abs(lp[0]))
    np.testing.assert_array_equal(fp_new[1], fp[1])  # frame 1 untouched


def test_large_frame_count_memory_budget():
    device = _make_device(False)
    _, _, ppisp = _make_ppisp(device, width=1920, height=1080, num_frames=5000, num_lenses=4)
    usage = ppisp.resource_bytes()
    total_bytes = sum(usage.values())
    assert total_bytes > 0
    assert total_bytes < 10 * 1024 * 1024, f"expected < 10 MiB, got {total_bytes / (1024 * 1024):.2f} MiB: {usage}"
    # Frame + lens parameter & active grad buffers alone should be < 2 MiB
    param_and_grad_bytes = sum(
        v for k, v in usage.items() if k != "partial_grads"
    )
    assert param_and_grad_bytes < 2 * 1024 * 1024, (
        f"expected < 2 MiB for 5000 frames + active grads, got {param_and_grad_bytes / (1024 * 1024):.2f} MiB"
    )


def test_bright_dark_and_nonfinite_kept_pixel_guard():
    """Verify finite-diff parity in sRGB linear segment (<0.04045) and CRF >1.0 branch, plus NaN grad skip."""
    device = _make_device(False)
    w, h = 16, 16
    runtime, commands, ppisp = _make_ppisp(device, width=w, height=h, num_frames=1, num_lenses=1)

    fp = np.zeros((2, FRAME_PARAM_COUNT), dtype=np.float32)
    fp[0, 0] = 0.9  # brightens so some pixels exceed 1.0 before CRF
    fp[0, 1:] = [0.05, -0.04, 0.03, 0.02, -0.05, 0.01, 0.03, -0.04]
    lp = np.zeros((1, LENS_PARAM_COUNT), dtype=np.float32)
    lp[0, 11:23] = [0.3, -0.25, 0.2, 0.15, -0.2, 0.3, -0.15, -0.1, 0.1, 0.2, -0.1, 0.25]
    ppisp.write_frame_params(fp)
    ppisp.write_lens_params(lp)

    raw = np.full((h, w, 4), 0.85, dtype=np.float32)
    raw[:4, :, :3] = 0.02  # strictly inside sRGB linear segment (< 0.04045)
    target = np.full((h, w, 4), 0.5, dtype=np.float32)

    raw_tex = _tex_f32(device, raw, "raw")
    adj_tex = _empty_tex_f32(device, w, h, "adj")
    with commands.recording("fwd"):
        ppisp.record_forward(raw_image=raw_tex, adjusted_image=adj_tex, frame_idx=0, lens_idx=0)
    runtime.wait_for_idle()
    _, grad = _loss_and_grad(adj_tex.to_numpy(), target, None)
    grad_tex = _tex_f32(device, grad, "grad")

    with commands.recording("bwd"):
        ppisp.record_backward(
            raw_image=raw_tex, image_gradient=grad_tex, target_image=None, frame_idx=0, lens_idx=0
        )
    runtime.wait_for_idle()
    dL_draw = grad_tex.to_numpy()
    fg, lg = ppisp.read_active_grads()

    def eval_loss(raw_arr, f_arr, l_arr):
        raw_tex.copy_from_numpy(np.ascontiguousarray(raw_arr, dtype=np.float32))
        ppisp.write_frame_params(f_arr)
        ppisp.write_lens_params(l_arr)
        with commands.recording("fd"):
            ppisp.record_forward(raw_image=raw_tex, adjusted_image=adj_tex, frame_idx=0, lens_idx=0)
        runtime.wait_for_idle()
        lv, _ = _loss_and_grad(adj_tex.to_numpy(), target, None)
        return lv

    eps = 1e-3
    for py, px in [(1, 1), (10, 10)]:
        r_p, r_m = raw.copy(), raw.copy()
        r_p[py, px, 0] += eps
        r_m[py, px, 0] -= eps
        fd = (eval_loss(r_p, fp, lp) - eval_loss(r_m, fp, lp)) / (2.0 * eps)
        np.testing.assert_allclose(dL_draw[py, px, 0], fd, rtol=1e-2, atol=1e-4)

    for k in [0, 11, 12, 13, 14]:
        if k == 0:
            fp_p, fp_m = fp.copy(), fp.copy()
            fp_p[0, 0] += eps
            fp_m[0, 0] -= eps
            fd = (eval_loss(raw, fp_p, lp) - eval_loss(raw, fp_m, lp)) / (2.0 * eps)
            np.testing.assert_allclose(fg[0], fd, rtol=1e-2, atol=1e-3)
        else:
            lp_p, lp_m = lp.copy(), lp.copy()
            lp_p[0, k] += eps
            lp_m[0, k] -= eps
            fd = (eval_loss(raw, fp, lp_p) - eval_loss(raw, fp, lp_m)) / (2.0 * eps)
            np.testing.assert_allclose(lg[k], fd, rtol=1e-2, atol=1e-3)

    # Non-finite gradient on a kept pixel must be skipped cleanly without poisoning active grads
    ppisp.reset_parameters()
    runtime.wait_for_idle()
    ppisp.write_frame_params(fp)
    ppisp.write_lens_params(lp)
    bad_grad = grad.copy()
    bad_grad[0, 0, 1] = np.nan
    bad_grad[0, 1, 2] = np.inf
    grad_tex.copy_from_numpy(bad_grad)
    with commands.recording("bwd_bad"):
        ppisp.record_backward(
            raw_image=raw_tex, image_gradient=grad_tex, target_image=None, frame_idx=0, lens_idx=0
        )
    runtime.wait_for_idle()
    fg_bad, lg_bad = ppisp.read_active_grads()
    assert np.isfinite(fg_bad).all() and np.isfinite(lg_bad).all()
    assert np.isfinite(grad_tex.to_numpy()).all()


def test_optimization_convergence_reduces_photometric_loss():
    """Fitting PPISP parameters via forward -> backward -> step reduces photometric error."""
    device = _make_device(False)
    w, h = 24, 24
    runtime, commands, ppisp = _make_ppisp(
        device, width=w, height=h, num_frames=1, num_lenses=1, ppisp_reg_weight=1e-4
    )

    # Generate synthetic target by applying ground-truth PPISP parameters
    gt_fp = np.zeros((2, FRAME_PARAM_COUNT), dtype=np.float32)
    gt_fp[0, 0] = 0.45
    gt_fp[0, 1] = 0.08
    gt_fp[0, 8] = -0.06
    gt_lp = np.zeros((1, LENS_PARAM_COUNT), dtype=np.float32)
    gt_lp[0, 2] = -0.25
    gt_lp[0, 5] = -0.22
    gt_lp[0, 8] = -0.28
    gt_lp[0, 11] = 0.25

    rng = np.random.default_rng(101)
    raw = np.zeros((h, w, 4), dtype=np.float32)
    raw[..., :3] = rng.uniform(0.1, 0.85, size=(h, w, 3)).astype(np.float32)
    raw[..., 3] = 1.0
    raw_tex = _tex_f32(device, raw, "raw")
    target_tex = _empty_tex_f32(device, w, h, "target")
    adj_tex = _empty_tex_f32(device, w, h, "adj")

    ppisp.write_frame_params(gt_fp)
    ppisp.write_lens_params(gt_lp)
    with commands.recording("gt"):
        ppisp.record_forward(raw_image=raw_tex, adjusted_image=target_tex, frame_idx=0, lens_idx=0)
    runtime.wait_for_idle()
    target = target_tex.to_numpy()

    ppisp.reset_parameters()
    runtime.wait_for_idle()

    grad_tex = _empty_tex_f32(device, w, h, "grad")
    losses = []
    for step in range(1, 61):
        with commands.recording(f"fwd_{step}"):
            ppisp.record_forward(raw_image=raw_tex, adjusted_image=adj_tex, frame_idx=0, lens_idx=0)
        runtime.wait_for_idle()
        lv, grad = _loss_and_grad(adj_tex.to_numpy(), target, None)
        losses.append(lv)
        grad_tex.copy_from_numpy(grad)
        with commands.recording(f"step_{step}"):
            ppisp.record_backward(
                raw_image=raw_tex, image_gradient=grad_tex, target_image=None, frame_idx=0, lens_idx=0
            )
            ppisp.record_step(frame_idx=0, lens_idx=0, lr=0.03, global_step=step, update_lens=True)
    runtime.wait_for_idle()

    assert losses[-1] < losses[0] * 0.02, f"did not converge: start={losses[0]:.4f}, end={losses[-1]:.4f}"

