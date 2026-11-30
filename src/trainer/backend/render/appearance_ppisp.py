# Copyright (c) 2026 Debashish Sahu. BSD 3-Clause License, as the rest of this repository (see LICENSE).

"""Physically-Plausible ISP (PPISP, Deutsch et al. 2026) photometric appearance model.

Per-frame exposure (1) + 3x3 white-balance matrix delta (8) and per-lens radial
vignetting (11) + smooth monotonic rational CRF (12). Uses a single active-frame
and active-lens FP32 gradient buffer filled via zero-atomic 2-pass workgroup
reduction so thousands of frames take < 1 MiB of parameter/optimizer memory.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import slangpy as spy

from trainer.backend.compute.gpu import CommandRecorder
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.memory.buffers import ceil_div, check_storage_range

FRAME_PARAM_COUNT = 9     # exposure (1) + traceless 3x3 WB delta (8)
LENS_PARAM_COUNT = 23     # vignetting (11) + CRF (12)
TOTAL_GRAD_COUNT = FRAME_PARAM_COUNT + LENS_PARAM_COUNT

_TILE_SIZE = 16
_DEFAULT_PPISP_LR = 1e-3
_BUF_USAGE = (
    spy.BufferUsage.shader_resource
    | spy.BufferUsage.unordered_access
    | spy.BufferUsage.copy_source
    | spy.BufferUsage.copy_destination
)
_TEX_USAGE = spy.TextureUsage.shader_resource | spy.TextureUsage.unordered_access


def _buffer(device: spy.Device, byte_size: int, label: str) -> spy.Buffer:
    size = max(4, int(byte_size))
    check_storage_range(label, size)
    return device.create_buffer(size=size, usage=_BUF_USAGE, label=label)


class PpispAppearance:
    """GPU PPISP appearance transform, backward gradient reduction, and per-slot Adam."""

    KERNELS = {
        "forward": ("appearance/ppisp.slang", "ppispForward"),
        "backward": ("appearance/ppisp.slang", "ppispBackward"),
        "reduce_partial": ("appearance/ppisp.slang", "ppispReducePartial"),
        "step": ("appearance/ppisp.slang", "ppispStep"),
        "reset_scratch": ("appearance/ppisp.slang", "ppispResetScratch"),
        "reset_all": ("appearance/ppisp.slang", "ppispResetAll"),
        "anchor_mean": ("appearance/ppisp.slang", "ppispAnchorComputeMean"),
        "anchor_subtract": ("appearance/ppisp.slang", "ppispAnchorSubtractMean"),
    }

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
        config,
        loss_mask: bool = False,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError(f"invalid dimensions ({width}, {height})")
        if num_frames < 0:
            raise ValueError(f"num_frames must be >= 0, got {num_frames}")

        self.device = device
        self._commands = commands
        self._k = kernels.load(self.KERNELS)
        self.width = int(width)
        self.height = int(height)
        self.num_frames = int(num_frames)
        self.frame_slots = self.num_frames + 1  # slot num_frames is eval scratch
        self.num_lenses = max(1, int(num_lenses))
        self.config = config
        self.loss_mask = bool(loss_mask)

        self._num_groups_x = ceil_div(self.width, _TILE_SIZE)
        self._num_groups_y = ceil_div(self.height, _TILE_SIZE)
        self._num_groups = self._num_groups_x * self._num_groups_y

        # Per-frame & scratch parameters and Adam state
        frame_floats = self.frame_slots * FRAME_PARAM_COUNT
        self.frame_params = _buffer(device, frame_floats * 4, "ppisp_frame_params")
        self.frame_adam_m = _buffer(device, frame_floats * 4, "ppisp_frame_adam_m")
        self.frame_adam_v = _buffer(device, frame_floats * 4, "ppisp_frame_adam_v")
        self.frame_step_count = _buffer(device, self.frame_slots * 4, "ppisp_frame_step_count")

        # Per-lens parameters and Adam state
        lens_floats = self.num_lenses * LENS_PARAM_COUNT
        self.lens_params = _buffer(device, lens_floats * 4, "ppisp_lens_params")
        self.lens_adam_m = _buffer(device, lens_floats * 4, "ppisp_lens_adam_m")
        self.lens_adam_v = _buffer(device, lens_floats * 4, "ppisp_lens_adam_v")
        self.lens_step_count = _buffer(device, self.num_lenses * 4, "ppisp_lens_step_count")

        # Single active-frame & active-lens gradient accumulators + workgroup partial buffer
        self.active_frame_grad = _buffer(device, FRAME_PARAM_COUNT * 4, "ppisp_active_frame_grad")
        self.active_lens_grad = _buffer(device, LENS_PARAM_COUNT * 4, "ppisp_active_lens_grad")
        self.partial_grads = _buffer(
            device, self._num_groups * TOTAL_GRAD_COUNT * 4, "ppisp_partial_grads"
        )

        # Anchoring scratch buffers (mean[0..8] + mode uint bits[9])
        self.anchor_mean = _buffer(device, (FRAME_PARAM_COUNT + 1) * 4, "ppisp_anchor_mean")
        self.anchor_mask = _buffer(device, max(1, self.num_frames) * 4, "ppisp_anchor_mask")

        # Dummy 1x1 mask texture bound when unmasked or target_image is None
        self._dummy_mask_tex = device.create_texture(
            type=spy.TextureType.texture_2d,
            format=spy.Format.rgba8_unorm,
            width=1,
            height=1,
            usage=_TEX_USAGE,
            label="ppisp_dummy_mask",
        )
        self._dummy_mask_tex.copy_from_numpy(np.ones((1, 1, 4), dtype=np.uint8) * 255)

        self._zero_init_host()

    def _zero_init_host(self) -> None:
        self.frame_params.copy_from_numpy(np.zeros(self.frame_slots * FRAME_PARAM_COUNT, dtype=np.float32))
        self.frame_adam_m.copy_from_numpy(np.zeros(self.frame_slots * FRAME_PARAM_COUNT, dtype=np.float32))
        self.frame_adam_v.copy_from_numpy(np.zeros(self.frame_slots * FRAME_PARAM_COUNT, dtype=np.float32))
        self.frame_step_count.copy_from_numpy(np.zeros(self.frame_slots, dtype=np.uint32))

        self.lens_params.copy_from_numpy(np.zeros(self.num_lenses * LENS_PARAM_COUNT, dtype=np.float32))
        self.lens_adam_m.copy_from_numpy(np.zeros(self.num_lenses * LENS_PARAM_COUNT, dtype=np.float32))
        self.lens_adam_v.copy_from_numpy(np.zeros(self.num_lenses * LENS_PARAM_COUNT, dtype=np.float32))
        self.lens_step_count.copy_from_numpy(np.zeros(self.num_lenses, dtype=np.uint32))

        self.active_frame_grad.copy_from_numpy(np.zeros(FRAME_PARAM_COUNT, dtype=np.float32))
        self.active_lens_grad.copy_from_numpy(np.zeros(LENS_PARAM_COUNT, dtype=np.float32))
        self.anchor_mean.copy_from_numpy(np.zeros(FRAME_PARAM_COUNT + 1, dtype=np.float32))
        self.anchor_mask.copy_from_numpy(np.zeros(max(1, self.num_frames), dtype=np.uint32))

    def _resolve_slots(self, frame_idx: int, lens_idx: int, use_scratch: bool) -> tuple[int, int]:
        if use_scratch:
            f_slot = self.num_frames
        else:
            f_slot = int(frame_idx)
            if not (0 <= f_slot < self.num_frames):
                raise IndexError(f"frame_idx {frame_idx} out of range [0, {self.num_frames})")
        l_slot = int(lens_idx)
        if not (0 <= l_slot < self.num_lenses):
            raise IndexError(f"lens_idx {lens_idx} out of range [0, {self.num_lenses})")
        return f_slot, l_slot

    def resource_bytes(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for name, value in vars(self).items():
            if isinstance(value, (spy.Buffer, spy.Texture)):
                size = int(value.memory_usage.device)
                if size:
                    out[name] = size
        return out

    def reset_parameters(self) -> None:
        n = max(self.frame_slots * FRAME_PARAM_COUNT, self.num_lenses * LENS_PARAM_COUNT, TOTAL_GRAD_COUNT)
        self._commands.dispatch(
            self._k.reset_all,
            "ppisp_reset_all",
            thread_count=[n, 1, 1],
            frame_params=self.frame_params,
            frame_adam_m=self.frame_adam_m,
            frame_adam_v=self.frame_adam_v,
            frame_step_count=self.frame_step_count,
            lens_params=self.lens_params,
            lens_adam_m=self.lens_adam_m,
            lens_adam_v=self.lens_adam_v,
            lens_step_count=self.lens_step_count,
            active_frame_grad=self.active_frame_grad,
            active_lens_grad=self.active_lens_grad,
            frame_slots=self.frame_slots,
            num_lenses=self.num_lenses,
        )

    def reset_scratch(self) -> None:
        self._commands.dispatch(
            self._k.reset_scratch,
            "ppisp_reset_scratch",
            thread_count=[TOTAL_GRAD_COUNT, 1, 1],
            frame_params=self.frame_params,
            frame_adam_m=self.frame_adam_m,
            frame_adam_v=self.frame_adam_v,
            frame_step_count=self.frame_step_count,
            active_frame_grad=self.active_frame_grad,
            active_lens_grad=self.active_lens_grad,
            scratch_slot=self.num_frames,
        )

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
        del step_number
        f_slot, l_slot = self._resolve_slots(frame_idx, lens_idx, use_scratch)
        with self._commands.marker_group("ppisp_forward"):
            self._commands.dispatch(
                self._k.forward,
                "ppisp_forward",
                thread_count=[self.width, self.height, 1],
                raw_image=raw_image,
                adjusted_image=adjusted_image,
                frame_params=self.frame_params,
                lens_params=self.lens_params,
                frame_dim=spy.uint2(self.width, self.height),
                frame_slot=f_slot,
                lens_slot=l_slot,
                uv_rect=spy.float4(*uv_rect),
                principal_uv=spy.float2(*principal_uv),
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
        f_slot, l_slot = self._resolve_slots(frame_idx, lens_idx, use_scratch)
        masked = self.loss_mask and (target_image is not None)
        target_tex = target_image if masked else self._dummy_mask_tex
        with self._commands.marker_group("ppisp_backward"):
            self._commands.dispatch(
                self._k.backward,
                "ppisp_backward",
                thread_count=[self.width, self.height, 1],
                raw_image=raw_image,
                image_gradient=image_gradient,
                target_image=target_tex,
                frame_params=self.frame_params,
                lens_params=self.lens_params,
                partial_grads=self.partial_grads,
                frame_dim=spy.uint2(self.width, self.height),
                num_groups_x=self._num_groups_x,
                frame_slot=f_slot,
                lens_slot=l_slot,
                uv_rect=spy.float4(*uv_rect),
                principal_uv=spy.float2(*principal_uv),
                use_loss_mask=int(masked),
            )
            self._commands.dispatch(
                self._k.reduce_partial,
                "ppisp_reduce_partial",
                thread_count=[TOTAL_GRAD_COUNT * 256, 1, 1],
                partial_grads=self.partial_grads,
                active_frame_grad=self.active_frame_grad,
                active_lens_grad=self.active_lens_grad,
                num_groups=self._num_groups,
            )

    def record_step(
        self,
        *,
        frame_idx: int,
        lens_idx: int,
        lr: float | None,
        global_step: int,
        use_scratch: bool = False,
        update_lens: bool = True,
    ) -> None:
        del global_step  # bias correction uses per-slot step_count
        f_slot, l_slot = self._resolve_slots(frame_idx, lens_idx, use_scratch)
        if lr is None:
            cfg_lr = getattr(self.config, "lr", None)
            step_lr = float(_DEFAULT_PPISP_LR if cfg_lr is None else cfg_lr)
        else:
            step_lr = float(lr)
        reg_weight = float(getattr(self.config, "ppisp_reg_weight", 0.01))
        inv_pixels = 1.0 / float(max(self.width * self.height, 1))
        do_update_lens = bool(update_lens and not use_scratch)
        with self._commands.marker_group("ppisp_step"):
            self._commands.dispatch(
                self._k.step,
                "ppisp_step",
                thread_count=[TOTAL_GRAD_COUNT, 1, 1],
                frame_params=self.frame_params,
                frame_adam_m=self.frame_adam_m,
                frame_adam_v=self.frame_adam_v,
                frame_step_count=self.frame_step_count,
                lens_params=self.lens_params,
                lens_adam_m=self.lens_adam_m,
                lens_adam_v=self.lens_adam_v,
                lens_step_count=self.lens_step_count,
                active_frame_grad=self.active_frame_grad,
                active_lens_grad=self.active_lens_grad,
                frame_slot=f_slot,
                lens_slot=l_slot,
                update_lens=int(do_update_lens),
                lr=step_lr,
                inv_pixels=inv_pixels,
                reg_weight=reg_weight,
            )

    def maybe_anchor(
        self,
        global_step: int,
        visited_frames: Sequence[int] | None = None,
    ) -> None:
        every = int(getattr(self.config, "ppisp_anchor_every", 50))
        if every <= 0 or global_step <= 0 or (global_step % every) != 0:
            return
        if self.num_frames == 0:
            return

        use_mask = 0
        if visited_frames is not None:
            indices = [int(i) for i in visited_frames if 0 <= int(i) < self.num_frames]
            if not indices:
                return
            mask = np.zeros(self.num_frames, dtype=np.uint32)
            mask[indices] = 1
            if self._commands.batch is not None:
                self._commands.batch.encoder.upload_buffer_data(self.anchor_mask, 0, mask)
            else:
                self.anchor_mask.copy_from_numpy(mask)
            use_mask = 1

        with self._commands.marker_group("ppisp_anchor"):
            self._commands.dispatch(
                self._k.anchor_mean,
                "ppisp_anchor_mean",
                thread_count=[256, 1, 1],
                frame_params=self.frame_params,
                frame_step_count=self.frame_step_count,
                anchor_mask=self.anchor_mask,
                anchor_mean=self.anchor_mean,
                num_frames=self.num_frames,
                use_mask=use_mask,
            )
            self._commands.dispatch(
                self._k.anchor_subtract,
                "ppisp_anchor_subtract",
                thread_count=[self.num_frames, 1, 1],
                frame_params=self.frame_params,
                frame_step_count=self.frame_step_count,
                anchor_mask=self.anchor_mask,
                anchor_mean=self.anchor_mean,
                num_frames=self.num_frames,
                use_mask=use_mask,
            )

    # ------------------------------------------------------------------ inspection helpers

    def read_frame_params(self) -> np.ndarray:
        """Read (num_frames + 1, 9) float32 array (call after GPU is idle)."""
        raw = np.frombuffer(self.frame_params.to_numpy().tobytes(), dtype=np.float32)
        return raw.reshape(self.frame_slots, FRAME_PARAM_COUNT).copy()

    def write_frame_params(self, values: np.ndarray) -> None:
        arr = np.ascontiguousarray(values, dtype=np.float32)
        assert arr.shape == (self.frame_slots, FRAME_PARAM_COUNT)
        self.frame_params.copy_from_numpy(arr.ravel())

    def read_lens_params(self) -> np.ndarray:
        """Read (num_lenses, 23) float32 array (call after GPU is idle)."""
        raw = np.frombuffer(self.lens_params.to_numpy().tobytes(), dtype=np.float32)
        return raw.reshape(self.num_lenses, LENS_PARAM_COUNT).copy()

    def write_lens_params(self, values: np.ndarray) -> None:
        arr = np.ascontiguousarray(values, dtype=np.float32)
        assert arr.shape == (self.num_lenses, LENS_PARAM_COUNT)
        self.lens_params.copy_from_numpy(arr.ravel())

    def read_active_grads(self) -> tuple[np.ndarray, np.ndarray]:
        """Read unscaled accumulated (frame_grad[9], lens_grad[23]) float32 arrays."""
        fg = np.frombuffer(self.active_frame_grad.to_numpy().tobytes(), dtype=np.float32).copy()
        lg = np.frombuffer(self.active_lens_grad.to_numpy().tobytes(), dtype=np.float32).copy()
        return fg, lg

    def read_step_counts(self) -> tuple[np.ndarray, np.ndarray]:
        """Read (frame_step_count[num_frames+1], lens_step_count[num_lenses]) uint32 arrays."""
        fs = np.frombuffer(self.frame_step_count.to_numpy().tobytes(), dtype=np.uint32).copy()
        ls = np.frombuffer(self.lens_step_count.to_numpy().tobytes(), dtype=np.uint32).copy()
        return fs, ls
