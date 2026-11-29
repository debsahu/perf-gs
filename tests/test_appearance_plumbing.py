# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Tests for photometric appearance plumbing (data, config, CLI, pipeline, eval, crops)."""

from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import slangpy as spy
from PIL import Image

from trainer.backend.compute.device import create_device
from trainer.backend.render.photometric import PhotometricAppearance, photometric_estimate_bytes
from trainer.backend.render.pipeline import TrainingPipeline, estimate_pipeline_bytes
from trainer.config.config import (
    AdamLRs,
    IterationContextualVariables,
    LossConfig,
    PhotometricAppearanceConfig,
    PhotometricVariables,
)
from trainer.config.resolve import RunConfig, parse_bilateral_grid_shape, photometric_config
from trainer.config.validation import ConfigError
from trainer.data.colmap import ColmapDataset, ColmapImageEntry, _projection_matrix, load_colmap
from trainer.data.dataset import Camera, simple_camera
from trainer.frontend.app import TrainingLoop
from trainer.frontend.cli import build_parser
from trainer.frontend.evaluation import run_report
from trainer.frontend.factory import create_pipeline
from trainer.frontend.scene import camera_principal_uv, compute_frame_lens_indices, load_scene_context
from trainer.frontend.schedule import AppearanceSchedule, LearningRateSchedule


def _parse(*flags: str):
    return build_parser().parse_args(["--scene", "unused", *flags])


# ------------------------------------------------------------------ 1. COLMAP & SceneContext


def _write_multi_lens_colmap_scene(root: Path, width: int = 32, height: int = 24) -> Path:
    sparse = root / "sparse" / "0"
    images_dir = root / "images"
    sparse.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    # Non-sorted camera IDs (7 and 3) with distinct non-centered principal points.
    (sparse / "cameras.txt").write_text(
        "# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
        f"7 PINHOLE {width} {height} 30.0 30.0 12.0 18.0\n"
        f"3 SIMPLE_PINHOLE {width} {height} 28.0 19.2 7.2\n"
    )
    img_lines = ["# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"]
    specs = [
        (1, 7, "frame_00.png", 0.0),
        (2, 3, "frame_01.png", 0.5),
        (3, 7, "frame_02.png", -0.5),
    ]
    for img_id, cam_id, name, tx in specs:
        img_lines.append(f"{img_id} 1 0 0 0 {tx} 0 3 {cam_id} {name}\n0 0 -1\n")
        arr = np.full((height, width, 3), 128, dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(images_dir / name)
    (sparse / "images.txt").write_text("".join(img_lines))
    (sparse / "points3D.txt").write_text(
        "# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]\n"
        "1 0.0 0.0 0.0 200 150 100 0.1\n"
        "2 0.2 0.1 0.0 100 180 220 0.1\n"
    )
    return root


def test_colmap_camera_id_and_scene_context_lens_mapping(tmp_path: Path) -> None:
    scene_dir = _write_multi_lens_colmap_scene(tmp_path / "scene")
    ds = load_colmap(scene_dir, downsample=1)
    assert [e.camera_id for e in ds.images] == [7, 3, 7]

    args = _parse("--scene", str(scene_dir), "--downsample", "1")
    ctx = load_scene_context(args)
    assert ctx.num_lenses == 2
    # Sorted unique camera IDs: [3, 7] -> 3 maps to 0, 7 maps to 1.
    assert ctx.frame_lens_indices == (1, 0, 1)
    assert len(ctx.frame_principal_uvs) == 3
    assert ctx.frame_principal_uvs[0] == pytest.approx((12.0 / 32.0, 18.0 / 24.0), abs=1e-5)
    assert ctx.frame_principal_uvs[1] == pytest.approx((19.2 / 32.0, 7.2 / 24.0), abs=1e-5)
    assert ctx.frame_principal_uvs[2] == pytest.approx((12.0 / 32.0, 18.0 / 24.0), abs=1e-5)


# ------------------------------------------------------------------ 2. Config, CLI & validation


def test_cli_defaults_and_run_config_photometric() -> None:
    args = _parse()
    cfg = RunConfig.from_args(args, 1.0)
    assert cfg.photometric == PhotometricAppearanceConfig()
    assert not cfg.photometric.enabled
    assert cfg.photometric.mode == "none"
    assert cfg.photometric.start_iter == 500
    assert cfg.photometric.lr is None
    assert cfg.photometric.bilateral_grid_shape == (16, 16, 8)
    assert cfg.photometric.bilateral_tv_weight == pytest.approx(0.05)
    assert cfg.photometric.bilateral_id_weight == pytest.approx(0.01)
    assert cfg.photometric.ppisp_reg_weight == pytest.approx(0.01)
    assert cfg.photometric.ppisp_anchor_every == 50
    assert cfg.photometric.eval_fit_appearance is False
    assert cfg.photometric.eval_fit_iters == 100

    custom = _parse(
        "--appearance-mode", "bilateral_grid",
        "--appearance-start-iter", "250",
        "--appearance-lr", "0.005",
        "--bilateral-grid-shape", "8, 12, 6",
        "--bilateral-tv-weight", "0.1",
        "--bilateral-id-weight", "0.02",
        "--ppisp-reg-weight", "0.03",
        "--eval-fit-appearance",
        "--eval-fit-iters", "40",
    )
    rc = RunConfig.from_args(custom, 1.0)
    assert rc.photometric.enabled is True
    assert rc.photometric.mode == "bilateral_grid"
    assert rc.photometric.start_iter == 250
    assert rc.photometric.lr == pytest.approx(0.005)
    assert rc.photometric.bilateral_grid_shape == (8, 12, 6)
    assert rc.photometric.bilateral_tv_weight == pytest.approx(0.1)
    assert rc.photometric.bilateral_id_weight == pytest.approx(0.02)
    assert rc.photometric.ppisp_reg_weight == pytest.approx(0.03)
    assert rc.photometric.eval_fit_appearance is True
    assert rc.photometric.eval_fit_iters == 40

    ctx = IterationContextualVariables(hardness_value=1.0, sh_degree=0)
    assert ctx.photometric is None
    pv = PhotometricVariables()
    assert pv == PhotometricVariables(0, 0, (0.0, 0.0, 1.0, 1.0), (0.5, 0.5), 0)


@pytest.mark.parametrize("bad_shape", ["16,16", "16,1,8", "16,0,8", "16,-4,8", "a,16,8", "", "16,16,8,4"])
def test_invalid_bilateral_grid_shape_rejected(bad_shape: str) -> None:
    with pytest.raises(ConfigError):
        parse_bilateral_grid_shape(bad_shape)
    with pytest.raises(ConfigError):
        photometric_config(_parse("--bilateral-grid-shape", bad_shape))


@pytest.mark.parametrize("flags", [
    ("--appearance-start-iter", "-1"),
    ("--appearance-lr", "0"),
    ("--appearance-lr", "-0.01"),
    ("--appearance-lr", "nan"),
    ("--bilateral-tv-weight", "-0.1"),
    ("--bilateral-id-weight", "inf"),
    ("--ppisp-reg-weight", "-1.0"),
    ("--eval-fit-iters", "0"),
])
def test_invalid_photometric_scalars_rejected(flags: tuple[str, str]) -> None:
    with pytest.raises(ConfigError):
        photometric_config(_parse(*flags))


# ------------------------------------------------------------------ 3. PhotometricAppearance lazy import & contract


def test_photometric_none_does_not_import_backends_and_costs_zero(monkeypatch) -> None:
    orig_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if "appearance_ppisp" in name or "appearance_bilateral" in name:
            raise AssertionError(f"unexpected backend import: {name}")
        return orig_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    device = create_device(backend="vulkan")
    try:
        from trainer.backend.compute.gpu import CommandRecorder, GpuRuntime
        from trainer.backend.compute.kernels import KernelLibrary

        runtime = GpuRuntime(device)
        commands = CommandRecorder(runtime)
        kernels = KernelLibrary(device, device.slang_session)
        p = PhotometricAppearance(
            device, commands, kernels,
            width=16, height=12, num_frames=4, num_lenses=2,
            config=PhotometricAppearanceConfig(mode="none"),
        )
        assert not p.enabled
        assert p.adjusted_image is None
        assert p.resource_bytes() == {}
        assert photometric_estimate_bytes(PhotometricAppearanceConfig(), width=16, height=12) == 0
    finally:
        device.close()


def test_photometric_lazy_import_and_forwarding_with_stub_modules(monkeypatch) -> None:
    calls: list[tuple[str, dict]] = []

    class FakeBackend:
        def __init__(self, device, commands, kernels, *, width, height, num_frames, num_lenses, config, loss_mask):
            calls.append(("init", dict(width=width, height=height, num_frames=num_frames,
                                       num_lenses=num_lenses, mode=config.mode, loss_mask=loss_mask)))

        def resource_bytes(self):
            return {"params": 1024}

        def reset_parameters(self):
            calls.append(("reset_parameters", {}))

        def reset_scratch(self):
            calls.append(("reset_scratch", {}))

        def record_forward(self, **kw):
            calls.append(("record_forward", kw))

        def record_backward(self, **kw):
            calls.append(("record_backward", kw))

        def record_step(self, **kw):
            calls.append(("record_step", kw))

        def maybe_anchor(self, global_step, visited_frames=None):
            calls.append(("maybe_anchor", {"global_step": global_step, "visited_frames": visited_frames}))

    fake_mod = ModuleType("trainer.backend.render.appearance_ppisp")
    fake_mod.PpispAppearance = FakeBackend
    monkeypatch.setitem(sys.modules, "trainer.backend.render.appearance_ppisp", fake_mod)

    device = create_device(backend="vulkan")
    try:
        from trainer.backend.compute.gpu import CommandRecorder, GpuRuntime
        from trainer.backend.compute.kernels import KernelLibrary

        runtime = GpuRuntime(device)
        commands = CommandRecorder(runtime)
        kernels = KernelLibrary(device, device.slang_session)
        cfg = PhotometricAppearanceConfig(mode="ppisp", start_iter=10, lr=0.003)
        p = PhotometricAppearance(
            device, commands, kernels,
            width=16, height=12, num_frames=5, num_lenses=2,
            config=cfg, loss_mask=True,
        )
        assert p.enabled
        assert p.adjusted_image is not None
        assert p.adjusted_image.format == spy.Format.rgba32_float
        rb = p.resource_bytes()
        assert rb["adjusted_image"] > 0 and rb["params"] == 1024
        assert not p.is_active(9) and p.is_active(10)

        raw_tex = p.adjusted_image
        grad_tex = p.adjusted_image
        p.record_forward(raw_image=raw_tex, frame_idx=2, lens_idx=1,
                         uv_rect=(0.1, 0.2, 0.5, 0.5), principal_uv=(0.4, 0.6))
        p.record_backward(raw_image=raw_tex, image_gradient=grad_tex, target_image=None,
                          frame_idx=2, lens_idx=1, uv_rect=(0.1, 0.2, 0.5, 0.5), principal_uv=(0.4, 0.6))
        p.record_step(frame_idx=2, lens_idx=1, global_step=10)
        p.maybe_anchor(10)
        p.reset_scratch()
        p.reset_parameters()

        names = [c[0] for c in calls]
        assert names == [
            "init", "record_forward", "record_backward", "record_step",
            "maybe_anchor", "reset_scratch", "reset_parameters",
        ]
        assert calls[1][1]["adjusted_image"] is p.adjusted_image
        assert calls[3][1]["lr"] == pytest.approx(0.003)
        assert calls[4][1]["visited_frames"] == [2]
    finally:
        device.close()


# ------------------------------------------------------------------ 4. GPU pipeline & eval_fit_frame integration


_STUB_SLANG = """
struct Params { float exposure; float _pad; };

[shader("compute")]
[numthreads(8, 8, 1)]
void stubForward(
    uint3 tid : SV_DispatchThreadID,
    RWStructuredBuffer<Params> params,
    RWTexture2D<float4> raw_image,
    RWTexture2D<float4> adjusted_image,
    uniform uint2 frame_dim,
    uniform uint slot
) {
    if (tid.x >= frame_dim.x || tid.y >= frame_dim.y) return;
    float4 c = raw_image[tid.xy];
    float gain = exp2(params[slot].exposure);
    adjusted_image[tid.xy] = float4(c.rgb * gain, c.a);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void stubBackward(
    uint3 tid : SV_DispatchThreadID,
    RWStructuredBuffer<Params> params,
    RWTexture2D<float4> raw_image,
    RWTexture2D<float4> image_gradient,
    Texture2D<float4> target_image,
    uniform uint2 frame_dim,
    uniform uint slot,
    uniform uint use_loss_mask
) {
    if (tid.x >= frame_dim.x || tid.y >= frame_dim.y) return;
    float4 g = image_gradient[tid.xy];
    float keep = (use_loss_mask != 0u) ? ((target_image[tid.xy].a > 0.0) ? 1.0 : 0.0) : 1.0;
    float gain = exp2(params[slot].exposure);
    float3 d_raw = (keep > 0.0) ? (g.rgb * gain) : float3(0.0);
    image_gradient[tid.xy] = float4(d_raw, g.a);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void stubComputeExposureGrad(
    uint3 tid : SV_DispatchThreadID,
    RWStructuredBuffer<Params> params,
    RWStructuredBuffer<float> grad_acc,
    RWTexture2D<float4> adjusted_image,
    RWTexture2D<float4> image_gradient,
    Texture2D<float4> target_image,
    uniform uint2 frame_dim,
    uniform uint slot,
    uniform uint use_loss_mask
) {
    if (tid.x > 0) return;
    float gain = exp2(params[slot].exposure);
    float sum_g = 0.0;
    for (uint y = 0; y < frame_dim.y; y++) {
        for (uint x = 0; x < frame_dim.x; x++) {
            float keep = (use_loss_mask != 0u) ? ((target_image[uint2(x, y)].a > 0.0) ? 1.0 : 0.0) : 1.0;
            if (keep > 0.0) {
                float3 adj = adjusted_image[uint2(x, y)].rgb;
                float3 g = image_gradient[uint2(x, y)].rgb / max(gain, 1e-6);
                sum_g += dot(g, adj) * 0.69314718;
            }
        }
    }
    grad_acc[0] = sum_g;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void stubStep(
    uint3 tid : SV_DispatchThreadID,
    RWStructuredBuffer<Params> params,
    RWStructuredBuffer<float> grad_acc,
    RWStructuredBuffer<int> step_log,
    uniform uint slot,
    uniform float lr
) {
    if (tid.x > 0) return;
    float g = grad_acc[0];
    if (g > 1e-8) params[slot].exposure -= lr;
    else if (g < -1e-8) params[slot].exposure += lr;
    step_log[slot] += 1;
}
"""


class _GpuExposureStubBackend:
    """Minimal real-GPU exposure stub implementing the exact backend contract for plumbing tests."""

    def __init__(self, device, commands, kernels, *, width, height, num_frames, num_lenses, config, loss_mask):
        self.device = device
        self.commands = commands
        self.width = width
        self.height = height
        self.num_frames = num_frames
        self.num_lenses = num_lenses
        self.loss_mask = loss_mask
        self.forward_calls: list[dict] = []
        self.backward_calls: list[dict] = []
        self.step_calls: list[dict] = []
        self.anchor_calls: list[tuple[int, list[int] | None]] = []
        self.scratch_resets = 0

        mod = device.load_module_from_source("photometric_stub", _STUB_SLANG)
        self.k_fwd = device.create_compute_kernel(device.link_program([mod], [mod.entry_point("stubForward")]))
        self.k_bwd = device.create_compute_kernel(device.link_program([mod], [mod.entry_point("stubBackward")]))
        self.k_exp_grad = device.create_compute_kernel(device.link_program([mod], [mod.entry_point("stubComputeExposureGrad")]))
        self.k_step = device.create_compute_kernel(device.link_program([mod], [mod.entry_point("stubStep")]))

        usage = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access
        self.params = device.create_buffer(size=(num_frames + 1) * 8, usage=usage)
        self.grad_acc = device.create_buffer(size=4, usage=usage)
        self.step_log = device.create_buffer(size=(num_frames + 1) * 4, usage=usage)
        self.dummy_target = device.create_texture(
            type=spy.TextureType.texture_2d, format=spy.Format.rgba8_unorm, width=1, height=1,
            usage=spy.TextureUsage.shader_resource,
        )
        self.reset_parameters()

    def resource_bytes(self):
        return {
            "params": int(self.params.memory_usage.device),
            "grad_acc": int(self.grad_acc.memory_usage.device),
        }

    def reset_parameters(self):
        self.params.copy_from_numpy(np.zeros((self.num_frames + 1) * 2, dtype=np.float32))
        self.grad_acc.copy_from_numpy(np.zeros(1, dtype=np.float32))
        self.step_log.copy_from_numpy(np.zeros(self.num_frames + 1, dtype=np.int32))

    def reset_scratch(self):
        self.scratch_resets += 1
        arr = self.params.to_numpy().view(np.float32).copy()
        arr[self.num_frames * 2:self.num_frames * 2 + 2] = 0.0
        self.params.copy_from_numpy(arr)
        logs = self.step_log.to_numpy().view(np.int32).copy()
        logs[self.num_frames] = 0
        self.step_log.copy_from_numpy(logs)

    def _slot(self, frame_idx: int, use_scratch: bool) -> int:
        return self.num_frames if use_scratch else int(frame_idx)

    def record_forward(self, *, raw_image, adjusted_image, frame_idx, lens_idx,
                       uv_rect=(0.0, 0.0, 1.0, 1.0), principal_uv=(0.5, 0.5), use_scratch=False):
        self.forward_calls.append(dict(frame_idx=frame_idx, lens_idx=lens_idx, uv_rect=uv_rect,
                                       principal_uv=principal_uv, use_scratch=use_scratch))
        slot = self._slot(frame_idx, use_scratch)
        self.commands.dispatch(
            self.k_fwd, "stub_fwd",
            thread_count=[self.width, self.height, 1],
            params=self.params, raw_image=raw_image, adjusted_image=adjusted_image,
            frame_dim=spy.uint2(self.width, self.height), slot=slot,
        )
        self._last_adjusted = adjusted_image

    def record_backward(self, *, raw_image, image_gradient, target_image, frame_idx, lens_idx,
                        uv_rect=(0.0, 0.0, 1.0, 1.0), principal_uv=(0.5, 0.5), use_scratch=False):
        self.backward_calls.append(dict(frame_idx=frame_idx, lens_idx=lens_idx, uv_rect=uv_rect,
                                        principal_uv=principal_uv, use_scratch=use_scratch))
        slot = self._slot(frame_idx, use_scratch)
        use_mask = int(self.loss_mask and target_image is not None)
        tgt = target_image if target_image is not None else self.dummy_target
        self.commands.dispatch(
            self.k_bwd, "stub_bwd",
            thread_count=[self.width, self.height, 1],
            params=self.params, raw_image=raw_image, image_gradient=image_gradient,
            target_image=tgt, frame_dim=spy.uint2(self.width, self.height),
            slot=slot, use_loss_mask=use_mask,
        )
        self.commands.dispatch(
            self.k_exp_grad, "stub_exp_grad",
            thread_count=[1, 1, 1],
            params=self.params, grad_acc=self.grad_acc,
            adjusted_image=self._last_adjusted, image_gradient=image_gradient,
            target_image=tgt, frame_dim=spy.uint2(self.width, self.height),
            slot=slot, use_loss_mask=use_mask,
        )

    def record_step(self, *, frame_idx, lens_idx, lr, global_step, use_scratch=False, update_lens=True):
        self.step_calls.append(dict(frame_idx=frame_idx, lens_idx=lens_idx, lr=lr,
                                    global_step=global_step, use_scratch=use_scratch, update_lens=update_lens))
        slot = self._slot(frame_idx, use_scratch)
        self.commands.dispatch(
            self.k_step, "stub_step",
            thread_count=[1, 1, 1],
            params=self.params, grad_acc=self.grad_acc, step_log=self.step_log,
            slot=slot, lr=float(lr),
        )

    def maybe_anchor(self, global_step, visited_frames=None):
        self.anchor_calls.append((global_step, list(visited_frames) if visited_frames is not None else None))


def _install_stub_ppisp(monkeypatch):
    fake_mod = ModuleType("trainer.backend.render.appearance_ppisp")
    fake_mod.PpispAppearance = _GpuExposureStubBackend
    monkeypatch.setitem(sys.modules, "trainer.backend.render.appearance_ppisp", fake_mod)


def _setup_small_pipeline(device, cfg: PhotometricAppearanceConfig, *, loss_mask: bool = False):
    defines = {"LOSS_MASK": "1"} if loss_mask else None
    session = device.slang_session if defines is None else device.create_slang_session(
        compiler_options={"defines": defines, "include_paths": device.slang_session.desc.compiler_options.include_paths}
    )
    p = TrainingPipeline(
        device, width=16, height=16, max_splats=16, max_sort_pairs=512,
        loss_config=LossConfig(ssim_weight=0.0),
        photometric_config=cfg, num_frames=4, num_lenses=2,
        slang_session=session,
    )
    # 1 large bright neutral splat covering the whole 16x16 frame (~0.45 sRGB)
    p.set_gaussians(
        means=np.array([[0.0, 0.0, 2.0]], dtype=np.float32),
        log_scales=np.log(np.full((1, 3), 3.0, dtype=np.float32)),
        rot_quats=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        opacities=np.array([0.95], dtype=np.float32),
        color_logits=np.zeros((1, 3), dtype=np.float32),
    )
    return p


def test_pipeline_start_iter_gating_render_purity_and_eval_fit(monkeypatch) -> None:
    _install_stub_ppisp(monkeypatch)
    device = create_device(backend="vulkan")
    try:
        # Viewer pipeline never builds photometric even when config is enabled.
        viewer_p = TrainingPipeline(
            device, width=16, height=16, max_splats=16, max_sort_pairs=512,
            viewer_only=True, photometric_config=PhotometricAppearanceConfig(mode="ppisp"),
        )
        assert viewer_p.photometric is None

        cfg = PhotometricAppearanceConfig(mode="ppisp", start_iter=5, eval_fit_appearance=True, eval_fit_iters=25)
        p = _setup_small_pipeline(device, cfg)
        assert p.photometric is not None
        assert "photometric.adjusted_image" in p.allocated_bytes()
        assert "photometric.params" in p.allocated_bytes()

        cam = simple_camera(width=16, height=16, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0))
        p.targets.set_image(np.full((16, 16, 3), 0.8, dtype=np.float32))
        lrs = AdamLRs()

        # Before start_iter=5: photometric must NOT run.
        ctx_before = IterationContextualVariables(
            hardness_value=1.0, sh_degree=0,
            photometric=PhotometricVariables(frame_idx=1, lens_idx=0, step_number=4),
        )
        p.train_step(cam, lrs=lrs, contextual=ctx_before)
        p.runtime.wait_for_idle()
        backend = p.photometric.backend
        assert len(backend.forward_calls) == 0
        assert len(backend.step_calls) == 0

        # At start_iter=5: forward -> loss -> backward -> step -> anchor all fire.
        ctx_at = IterationContextualVariables(
            hardness_value=1.0, sh_degree=0,
            photometric=PhotometricVariables(
                frame_idx=2, lens_idx=1, uv_rect=(0.1, 0.2, 0.5, 0.5),
                principal_uv=(0.45, 0.55), step_number=5,
            ),
        )
        p.train_step(cam, lrs=lrs, contextual=ctx_at)
        p.runtime.wait_for_idle()
        assert len(backend.forward_calls) == 1
        assert len(backend.backward_calls) == 1
        assert len(backend.step_calls) == 1
        assert backend.forward_calls[0]["uv_rect"] == pytest.approx((0.1, 0.2, 0.5, 0.5))
        assert backend.forward_calls[0]["principal_uv"] == pytest.approx((0.45, 0.55))
        assert backend.anchor_calls == [(5, [2])]

        # pipeline.render(cam) must remain neutral (never run photometric).
        fwd_before_render = len(backend.forward_calls)
        p.render(cam)
        raw_rendered = p.read_output_image()[..., :3].copy()
        assert len(backend.forward_calls) == fwd_before_render

        # eval_fit_frame optimizes scratch slot only, keeping splats and train slots untouched.
        target_bright = np.full((16, 16, 3), 0.85, dtype=np.float32)
        splats_before = p.buffers.primitive.values.to_numpy().copy()
        raw_srgb, fitted_srgb = p.photometric.eval_fit_frame(
            p, cam, target_bright, lens_idx=1, iters=30, lr=0.05,
        )
        splats_after = p.buffers.primitive.values.to_numpy()
        np.testing.assert_array_equal(splats_before, splats_after)
        np.testing.assert_allclose(raw_srgb, np.clip(raw_rendered, 0.0, 1.0), atol=1e-5)
        assert np.mean((fitted_srgb - target_bright) ** 2) < np.mean((raw_srgb - target_bright) ** 2)
        assert backend.scratch_resets >= 1
        assert all(c["update_lens"] is False for c in backend.step_calls[-30:])
        assert all(c["use_scratch"] is True for c in backend.step_calls[-30:])

        # evaluate_test_views records raw AND fitted metrics in run_report format.
        scene = ColmapDataset(
            images=[ColmapImageEntry(1, "v0.png", cam, camera_id=5)],
            image_dir=Path("."),
            initial_points={},
        )
        per_view, summary = run_report.evaluate_test_views(
            p, scene, [0], [target_bright], render_dir=None, eval_fit_appearance=True,
        )
        assert len(per_view) == 1
        assert per_view[0]["psnr_srgb_appearance_fitted"] > per_view[0]["psnr_srgb"]
        assert "ssim_srgb_appearance_fitted" in per_view[0]
        assert summary["psnr_srgb_appearance_fitted"] == pytest.approx(per_view[0]["psnr_srgb_appearance_fitted"])
        assert summary["ssim_srgb_appearance_fitted"] == pytest.approx(per_view[0]["ssim_srgb_appearance_fitted"])
    finally:
        device.close()


def test_eval_fit_frame_respects_loss_mask_and_run_report_records_lossmask_fitted(monkeypatch) -> None:
    _install_stub_ppisp(monkeypatch)
    device = create_device(backend="vulkan")
    try:
        cfg = PhotometricAppearanceConfig(mode="ppisp", start_iter=0, eval_fit_appearance=True, eval_fit_iters=25)
        p = _setup_small_pipeline(device, cfg, loss_mask=True)
        cam = simple_camera(width=16, height=16, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0))

        # Kept top half wants darker (~0.25); dropped bottom half has extreme bright (0.99).
        p.render(cam)
        raw_val = float(np.mean(np.clip(p.read_output_image()[..., :3], 0.0, 1.0)))
        target = np.full((16, 16, 3), 0.25, dtype=np.float32)
        target[8:, :, :] = 0.99
        keep_mask = np.zeros((16, 16), dtype=bool)
        keep_mask[:8, :] = True

        raw_srgb, fitted_srgb = p.photometric.eval_fit_frame(
            p, cam, target, keep_mask=keep_mask, iters=30, lr=0.05,
        )
        # Fitted should move DOWN toward 0.25 (kept region), NOT up toward 0.99 (dropped region).
        assert float(np.mean(fitted_srgb[:8])) < raw_val
        assert np.mean((fitted_srgb[:8] - 0.25) ** 2) < np.mean((raw_srgb[:8] - 0.25) ** 2)

        scene = ColmapDataset(
            images=[ColmapImageEntry(1, "v0.png", cam, camera_id=1)],
            image_dir=Path("."),
            initial_points={},
        )
        per_view, summary = run_report.evaluate_test_views(
            p, scene, [0], [target], render_dir=None, keep_masks=[keep_mask], eval_fit_appearance=True,
        )
        assert per_view[0]["psnr_srgb_lossmask_appearance_fitted"] > per_view[0]["psnr_srgb_lossmask"]
        assert summary["psnr_srgb_lossmask_appearance_fitted"] == pytest.approx(
            per_view[0]["psnr_srgb_lossmask_appearance_fitted"]
        )
    finally:
        device.close()


# ------------------------------------------------------------------ 5. TrainingLoop crop_uv & factory plumbing


def test_training_loop_populates_photometric_vars_and_crop_uv(tmp_path: Path) -> None:
    scene_dir = _write_multi_lens_colmap_scene(tmp_path / "scene")
    args = _parse(
        "--scene", str(scene_dir), "--downsample", "1",
        "--appearance-mode", "ppisp", "--appearance-start-iter", "1",
        "--eval", "0",
    )
    scene = load_scene_context(args)
    cfg = RunConfig.from_args(args, scene.extent)

    captured_contextual: list[IterationContextualVariables] = []

    class FakePipeline:
        stbn_config = cfg.stbn
        loss_config = cfg.loss
        loss = SimpleNamespace()
        last_submit_id = 0

        def train_step(self, cam, *, lrs, contextual):
            captured_contextual.append(contextual)

    loop = TrainingLoop(
        args=args, scene=scene, targets=None,
        runtime=SimpleNamespace(
            pipeline=FakePipeline(), profiler=None,
            viewer=SimpleNamespace(push_snapshot=lambda *_: None),
            queue_limiter=SimpleNamespace(before_submit=lambda: None, record=lambda *_: None),
        ),
        config=cfg, target_textures={i: None for i in scene.train_indices},
        structure_textures={},
        learning_rate_scheduler=LearningRateSchedule(
            cfg.base_lrs, scene.extent, cfg.position_lr_max_steps,
            cfg.schedule.optimization_steps, cfg.scale_rotation_lr_decay,
        ),
        appearance_scheduler=AppearanceSchedule(cfg.appearance),
        paths=None,
    )
    # Remove instrumentation dependency for direct step test
    from contextlib import nullcontext
    loop.instrumentation = SimpleNamespace(step=lambda *a, **kw: nullcontext())

    ctx = loop._next_iteration()
    loop._step_camera = scene.colmapScene.images[ctx.camera_index].camera
    loop._step_crop_uv = (0.25, 0.125, 0.5, 0.5)
    loop._execute_training_step(ctx)

    assert len(captured_contextual) == 1
    pv = captured_contextual[0].photometric
    assert pv is not None
    assert pv.frame_idx == ctx.camera_index
    assert pv.lens_idx == scene.frame_lens_indices[ctx.camera_index]
    assert pv.principal_uv == pytest.approx(scene.frame_principal_uvs[ctx.camera_index])
    assert pv.uv_rect == pytest.approx((0.25, 0.125, 0.5, 0.5))
    assert pv.step_number == 1


def test_create_pipeline_forwards_photometric_and_lens_counts(monkeypatch) -> None:
    captured = {}

    def fake_pipeline(**kwargs):
        captured.update(kwargs)
        return "ok"

    monkeypatch.setattr("trainer.frontend.factory.TrainingPipeline", fake_pipeline)
    args = _parse("--appearance-mode", "bilateral_grid")
    cfg = RunConfig.from_args(args, 1.0)
    scene = SimpleNamespace(width=64, height=48, camera_count=12, num_lenses=3)
    assert create_pipeline(device="dev", gpu_lock=None, scene=scene, max_splats=100, config=cfg) == "ok"
    assert captured["photometric_config"] == cfg.photometric
    assert captured["num_frames"] == 12
    assert captured["num_lenses"] == 3
