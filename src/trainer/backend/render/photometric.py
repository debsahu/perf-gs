# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Photometric appearance wrapper (PPISP / Bilateral Grid) around the raw rasterizer output."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import slangpy as spy

from trainer.backend.compute.gpu import CommandRecorder
from trainer.backend.compute.kernels import KernelLibrary
from trainer.config.config import PhotometricAppearanceConfig
from trainer.data.dataset import Camera

if TYPE_CHECKING:
    from trainer.backend.render.pipeline import TrainingPipeline

_TEX_USAGE = spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access

DEFAULT_APPEARANCE_LRS: dict[str, float] = {
    "ppisp": 2e-3,
    "bilateral_grid": 2e-3,
    "bilateral_ppisp": 2e-3,
    "ppisp_bilateral": 2e-3,
}

DEFAULT_EVAL_FIT_LR = 1e-2


def _bilateral_grid_bytes(grid_shape: tuple[int, int, int], *, slots: int, floats_per_voxel: int) -> int:
    gx, gy, gz = grid_shape
    coeffs = int(gx) * int(gy) * int(gz) * int(floats_per_voxel)
    # grids + Adam m/v (fp32) per frame slot + one active_grad + one active_step_grad buffer
    return slots * coeffs * 12 + coeffs * 8


def photometric_estimate_bytes(
    config: PhotometricAppearanceConfig | None,
    *,
    width: int,
    height: int,
    num_frames: int = 1,
    num_lenses: int = 1,
) -> int:
    """Estimate GPU device bytes owned by PhotometricAppearance (0 when disabled)."""
    if config is None or not config.enabled:
        return 0
    adjusted_bytes = 16 * max(1, int(width)) * max(1, int(height))
    slots = max(1, int(num_frames)) + 1
    lenses = max(1, int(num_lenses))
    ppisp_bytes = slots * 36 * 12 + lenses * 32 * 12 + 8192
    if config.mode == "bilateral_grid":
        return adjusted_bytes + _bilateral_grid_bytes(config.bilateral_grid_shape, slots=slots, floats_per_voxel=12)
    if config.mode == "bilateral_ppisp":
        return adjusted_bytes + _bilateral_grid_bytes(config.bilateral_grid_shape, slots=slots, floats_per_voxel=9)
    if config.mode == "ppisp":
        return adjusted_bytes + ppisp_bytes
    if config.mode == "ppisp_bilateral":
        return (
            2 * adjusted_bytes
            + ppisp_bytes
            + _bilateral_grid_bytes(config.bilateral_grid_shape, slots=slots, floats_per_voxel=9)
        )
    return adjusted_bytes


def _camera_principal_uv(camera: Camera) -> tuple[float, float]:
    p = camera.proj_matrix
    return (0.5 * (1.0 + float(p[0, 2])), 0.5 * (1.0 + float(p[1, 2])))


class ChainedPpispBilateralAppearance:
    """Spirula-style 2-stage photometric chain:
      Stage 1: global zero-mean PPISP exposure + 3x3 WB (``update_lens=False``, no CRF/vignetting)
      Stage 2: residual 9-channel per-frame PPISP bilateral grid (activated after ``bilateral_delay_iters``)
    """

    def __init__(
        self,
        device: spy.Device,
        commands: CommandRecorder,
        kernels: KernelLibrary,
        *,
        width: int,
        height: int,
        num_frames: int,
        num_lenses: int,
        config: PhotometricAppearanceConfig,
        loss_mask: bool = False,
    ) -> None:
        from trainer.backend.render.appearance_bilateral_ppisp import BilateralPpispAppearance
        from trainer.backend.render.appearance_ppisp import PpispAppearance

        self.device = device
        self.config = config
        self.ppisp = PpispAppearance(
            device,
            commands,
            kernels,
            width=width,
            height=height,
            num_frames=num_frames,
            num_lenses=num_lenses,
            config=config,
            loss_mask=loss_mask,
        )
        self.bilateral = BilateralPpispAppearance(
            device,
            commands,
            kernels,
            width=width,
            height=height,
            num_frames=num_frames,
            num_lenses=num_lenses,
            config=config,
            loss_mask=loss_mask,
        )
        self.mid_image = device.create_texture(
            type=spy.TextureType.texture_2d,
            format=spy.Format.rgba32_float,
            width=int(width),
            height=int(height),
            usage=_TEX_USAGE,
            label="photometric_chain_mid_image",
        )
        self._last_bilateral_active = False

    def is_bilateral_active(self, step_number: int | None, *, use_scratch: bool = False) -> bool:
        if use_scratch or step_number is None:
            return True
        return int(step_number) >= int(self.config.start_iter) + int(self.config.bilateral_delay_iters)

    def resource_bytes(self) -> dict[str, int]:
        out: dict[str, int] = {"mid_image": int(self.mid_image.memory_usage.device)}
        for prefix, sub in (("ppisp", self.ppisp), ("bilateral", self.bilateral)):
            for key, size in sub.resource_bytes().items():
                out[f"{prefix}.{key}"] = int(size)
        return out

    def reset_parameters(self) -> None:
        self._last_bilateral_active = False
        self.ppisp.reset_parameters()
        self.bilateral.reset_parameters()

    def reset_scratch(self) -> None:
        self.ppisp.reset_scratch()
        self.bilateral.reset_scratch()

    def record_forward(
        self,
        *,
        raw_image: spy.Texture,
        adjusted_image: spy.Texture,
        frame_idx: int,
        lens_idx: int,
        uv_rect: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        principal_uv: tuple[float, float] = (0.5, 0.5),
        use_scratch: bool = False,
        step_number: int | None = None,
    ) -> None:
        stage2 = self.is_bilateral_active(step_number, use_scratch=use_scratch)
        self._last_bilateral_active = stage2
        if stage2:
            self.ppisp.record_forward(
                raw_image=raw_image,
                adjusted_image=self.mid_image,
                frame_idx=frame_idx,
                lens_idx=lens_idx,
                uv_rect=uv_rect,
                principal_uv=principal_uv,
                use_scratch=use_scratch,
            )
            self.bilateral.record_forward(
                raw_image=self.mid_image,
                adjusted_image=adjusted_image,
                frame_idx=frame_idx,
                lens_idx=lens_idx,
                uv_rect=uv_rect,
                principal_uv=principal_uv,
                use_scratch=use_scratch,
            )
        else:
            self.ppisp.record_forward(
                raw_image=raw_image,
                adjusted_image=adjusted_image,
                frame_idx=frame_idx,
                lens_idx=lens_idx,
                uv_rect=uv_rect,
                principal_uv=principal_uv,
                use_scratch=use_scratch,
            )

    def record_backward(
        self,
        *,
        raw_image: spy.Texture,
        image_gradient: spy.Texture,
        target_image: spy.Texture | None,
        frame_idx: int,
        lens_idx: int,
        uv_rect: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        principal_uv: tuple[float, float] = (0.5, 0.5),
        use_scratch: bool = False,
    ) -> None:
        if self._last_bilateral_active:
            self.bilateral.record_backward(
                raw_image=self.mid_image,
                image_gradient=image_gradient,
                target_image=target_image,
                frame_idx=frame_idx,
                lens_idx=lens_idx,
                uv_rect=uv_rect,
                principal_uv=principal_uv,
                use_scratch=use_scratch,
            )
        self.ppisp.record_backward(
            raw_image=raw_image,
            image_gradient=image_gradient,
            target_image=target_image,
            frame_idx=frame_idx,
            lens_idx=lens_idx,
            uv_rect=uv_rect,
            principal_uv=principal_uv,
            use_scratch=use_scratch,
        )

    def record_step(
        self,
        *,
        frame_idx: int,
        lens_idx: int,
        lr: float,
        global_step: int,
        use_scratch: bool = False,
        update_lens: bool = True,
    ) -> None:
        del update_lens
        # Stage 1 stays strictly per-frame global exposure + WB (no radial vignette / CRF).
        self.ppisp.record_step(
            frame_idx=frame_idx,
            lens_idx=lens_idx,
            lr=lr,
            global_step=global_step,
            use_scratch=use_scratch,
            update_lens=False,
        )
        if use_scratch or self._last_bilateral_active:
            self.bilateral.record_step(
                frame_idx=frame_idx,
                lens_idx=lens_idx,
                lr=lr,
                global_step=global_step,
                use_scratch=use_scratch,
                update_lens=False,
            )

    def maybe_anchor(self, global_step: int, visited_frames: Sequence[int] | None = None) -> None:
        self.ppisp.maybe_anchor(global_step, visited_frames=visited_frames)


class PhotometricAppearance:
    """Shared photometric appearance wrapper owning ``adjusted_image`` and delegating to
    ``PpispAppearance``, ``BilateralGridAppearance``, ``BilateralPpispAppearance``, or
    ``ChainedPpispBilateralAppearance`` (lazily imported when enabled).
    """

    def __init__(
        self,
        device: spy.Device,
        commands: CommandRecorder,
        kernels: KernelLibrary,
        *,
        width: int,
        height: int,
        num_frames: int,
        num_lenses: int,
        config: PhotometricAppearanceConfig,
        loss_mask: bool = False,
        backend: Any | None = None,
    ) -> None:
        self.device = device
        self._commands = commands
        self._kernels = kernels
        self.width = int(width)
        self.height = int(height)
        self.num_frames = max(1, int(num_frames))
        self.num_lenses = max(1, int(num_lenses))
        self.config = config
        self.loss_mask = bool(loss_mask)
        self._visited_frames: set[int] = set()

        if not config.enabled:
            self.adjusted_image: spy.Texture | None = None
            self.backend: Any = None
            return

        self.adjusted_image = device.create_texture(
            type=spy.TextureType.texture_2d,
            format=spy.Format.rgba32_float,
            width=self.width,
            height=self.height,
            usage=_TEX_USAGE,
            label="photometric_adjusted_image",
        )
        if backend is not None:
            self.backend = backend
        elif config.mode == "ppisp":
            from trainer.backend.render.appearance_ppisp import PpispAppearance
            self.backend = PpispAppearance(
                device,
                commands,
                kernels,
                width=self.width,
                height=self.height,
                num_frames=self.num_frames,
                num_lenses=self.num_lenses,
                config=config,
                loss_mask=self.loss_mask,
            )
        elif config.mode == "bilateral_grid":
            from trainer.backend.render.appearance_bilateral import BilateralGridAppearance
            self.backend = BilateralGridAppearance(
                device,
                commands,
                kernels,
                width=self.width,
                height=self.height,
                num_frames=self.num_frames,
                num_lenses=self.num_lenses,
                config=config,
                loss_mask=self.loss_mask,
            )
        elif config.mode == "bilateral_ppisp":
            from trainer.backend.render.appearance_bilateral_ppisp import BilateralPpispAppearance
            self.backend = BilateralPpispAppearance(
                device,
                commands,
                kernels,
                width=self.width,
                height=self.height,
                num_frames=self.num_frames,
                num_lenses=self.num_lenses,
                config=config,
                loss_mask=self.loss_mask,
            )
        elif config.mode == "ppisp_bilateral":
            self.backend = ChainedPpispBilateralAppearance(
                device,
                commands,
                kernels,
                width=self.width,
                height=self.height,
                num_frames=self.num_frames,
                num_lenses=self.num_lenses,
                config=config,
                loss_mask=self.loss_mask,
            )
        else:
            raise ValueError(f"unsupported photometric appearance mode {config.mode!r}")

    @property
    def enabled(self) -> bool:
        return self.config.enabled and self.backend is not None

    def is_active(self, step_number: int) -> bool:
        return self.enabled and int(step_number) >= int(self.config.start_iter)

    def effective_lr(self) -> float:
        if self.config.lr is not None:
            return float(self.config.lr)
        return DEFAULT_APPEARANCE_LRS.get(self.config.mode, 2e-3)

    def eval_lr(self) -> float:
        if self.config.lr is not None:
            return float(self.config.lr)
        return DEFAULT_EVAL_FIT_LR

    def resource_bytes(self) -> dict[str, int]:
        if not self.enabled:
            return {}
        out: dict[str, int] = {}
        if self.adjusted_image is not None:
            out["adjusted_image"] = int(self.adjusted_image.memory_usage.device)
        if self.backend is not None:
            for name, size in self.backend.resource_bytes().items():
                out[name] = int(size)
        return out

    def reset_parameters(self) -> None:
        self._visited_frames.clear()
        if self.backend is not None:
            self.backend.reset_parameters()

    def reset_scratch(self) -> None:
        if self.backend is not None:
            self.backend.reset_scratch()

    def record_forward(
        self,
        *,
        raw_image: spy.Texture,
        frame_idx: int,
        lens_idx: int = 0,
        uv_rect: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        principal_uv: tuple[float, float] = (0.5, 0.5),
        use_scratch: bool = False,
        step_number: int | None = None,
    ) -> spy.Texture:
        if not self.enabled or self.adjusted_image is None:
            raise RuntimeError("PhotometricAppearance is disabled")
        kwargs: dict[str, Any] = {
            "raw_image": raw_image,
            "adjusted_image": self.adjusted_image,
            "frame_idx": int(frame_idx),
            "lens_idx": int(lens_idx),
            "uv_rect": uv_rect,
            "principal_uv": principal_uv,
            "use_scratch": bool(use_scratch),
        }
        if isinstance(self.backend, ChainedPpispBilateralAppearance):
            kwargs["step_number"] = step_number
        self.backend.record_forward(**kwargs)
        return self.adjusted_image

    def record_backward(
        self,
        *,
        raw_image: spy.Texture,
        image_gradient: spy.Texture,
        target_image: spy.Texture | None,
        frame_idx: int,
        lens_idx: int = 0,
        uv_rect: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        principal_uv: tuple[float, float] = (0.5, 0.5),
        use_scratch: bool = False,
    ) -> None:
        if not self.enabled:
            raise RuntimeError("PhotometricAppearance is disabled")
        self.backend.record_backward(
            raw_image=raw_image,
            image_gradient=image_gradient,
            target_image=target_image,
            frame_idx=int(frame_idx),
            lens_idx=int(lens_idx),
            uv_rect=uv_rect,
            principal_uv=principal_uv,
            use_scratch=bool(use_scratch),
        )

    def record_step(
        self,
        *,
        frame_idx: int,
        lens_idx: int = 0,
        lr: float | None = None,
        global_step: int,
        use_scratch: bool = False,
        update_lens: bool = True,
    ) -> None:
        if not self.enabled:
            raise RuntimeError("PhotometricAppearance is disabled")
        if not use_scratch:
            self._visited_frames.add(int(frame_idx))
        resolved_lr = self.effective_lr() if lr is None else float(lr)
        self.backend.record_step(
            frame_idx=int(frame_idx),
            lens_idx=int(lens_idx),
            lr=resolved_lr,
            global_step=int(global_step),
            use_scratch=bool(use_scratch),
            update_lens=bool(update_lens),
        )

    def maybe_anchor(self, global_step: int, visited_frames: Sequence[int] | None = None) -> None:
        if not self.enabled:
            return
        frames = sorted(self._visited_frames) if visited_frames is None else list(visited_frames)
        self.backend.maybe_anchor(int(global_step), visited_frames=frames)

    def eval_fit_frame(
        self,
        pipeline: "TrainingPipeline",
        camera: Camera,
        target_srgb: np.ndarray,
        *,
        lens_idx: int = 0,
        uv_rect: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        principal_uv: tuple[float, float] | None = None,
        keep_mask: np.ndarray | None = None,
        iters: int | None = None,
        lr: float | None = None,
        frame_idx: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Optimize only the scratch per-frame slot on a single held-out view (splats & lens frozen).

        Rasterizes ``camera`` once, resets the scratch slot, runs ``eval_fit_iters`` photometric
        forward/loss/backward/step iterations (respecting ``LOSS_MASK`` when present), and returns
        ``(raw_srgb, fitted_srgb)``.
        """
        if not self.enabled or self.adjusted_image is None:
            raise RuntimeError("PhotometricAppearance is disabled")

        pipeline.render(camera)
        raw_srgb = np.clip(pipeline.read_output_image()[..., :3], 0.0, 1.0)

        n_iters = int(self.config.eval_fit_iters) if iters is None else int(iters)
        if n_iters <= 0:
            return raw_srgb, raw_srgb.copy()

        resolved_principal = _camera_principal_uv(camera) if principal_uv is None else principal_uv
        fit_lr = self.eval_lr() if lr is None else float(lr)

        if keep_mask is not None:
            rgb = np.asarray(target_srgb[..., :3], dtype=np.float32)
            alpha = np.asarray(keep_mask, dtype=np.float32)[..., None]
            target_input = np.concatenate([rgb, alpha], axis=-1)
        else:
            target_input = target_srgb

        self.reset_scratch()
        prev_active = pipeline.targets.active
        try:
            with pipeline.gpu_lock:
                pipeline.targets.set_image(target_input)

            raw_image = pipeline.buffers.raster.output_image
            image_gradient = pipeline.buffers.loss.image_gradient
            target_tex = pipeline.targets.active
            loss_mask_tex = target_tex if pipeline.loss_mask else None
            stbn_kwargs = pipeline.stbn.step_kwargs(None)

            with pipeline.commands.recording("eval_fit_frame"):
                for step_idx in range(n_iters):
                    self.record_forward(
                        raw_image=raw_image,
                        frame_idx=frame_idx,
                        lens_idx=lens_idx,
                        uv_rect=uv_rect,
                        principal_uv=resolved_principal,
                        use_scratch=True,
                    )
                    pipeline.loss.record(
                        rendered=self.adjusted_image,
                        target=target_tex,
                        stbn_kwargs=stbn_kwargs,
                    )
                    self.record_backward(
                        raw_image=raw_image,
                        image_gradient=image_gradient,
                        target_image=loss_mask_tex,
                        frame_idx=frame_idx,
                        lens_idx=lens_idx,
                        uv_rect=uv_rect,
                        principal_uv=resolved_principal,
                        use_scratch=True,
                    )
                    self.record_step(
                        frame_idx=frame_idx,
                        lens_idx=lens_idx,
                        lr=fit_lr,
                        global_step=step_idx + 1,
                        use_scratch=True,
                        update_lens=False,
                    )
                self.record_forward(
                    raw_image=raw_image,
                    frame_idx=frame_idx,
                    lens_idx=lens_idx,
                    uv_rect=uv_rect,
                    principal_uv=resolved_principal,
                    use_scratch=True,
                )

            pipeline.runtime.wait_for_idle()
            with pipeline.gpu_lock:
                fitted_srgb = np.clip(self.adjusted_image.to_numpy()[..., :3], 0.0, 1.0)
        finally:
            pipeline.targets.active = prev_active

        return raw_srgb, fitted_srgb
