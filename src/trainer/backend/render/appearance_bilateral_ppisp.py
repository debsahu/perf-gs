# Copyright (c) 2026 Debashish Sahu. BSD 3-Clause License, as the rest of this repository (see LICENSE).

"""Per-frame 9-channel 3D PPISP bilateral grid photometric appearance model."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import slangpy as spy

from trainer.backend.compute.device import define_enabled
from trainer.backend.compute.gpu import CommandRecorder
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.memory.buffers import check_storage_range

_BUF_USAGE = (
    spy.BufferUsage.shader_resource
    | spy.BufferUsage.unordered_access
    | spy.BufferUsage.copy_source
    | spy.BufferUsage.copy_destination
)

_FLOATS_PER_VOXEL = 9
_ADAM_BETA1 = 0.9
_ADAM_BETA2 = 0.999
_MAX_DISPATCH_GROUPS_X = 65_535
_RESET_GROUP_SIZE = 256


def _create_buffer(device: spy.Device, size: int, label: str) -> spy.Buffer:
    check_storage_range(label, size)
    return device.create_buffer(size=size, usage=_BUF_USAGE, label=label)


def _session_with_loss_mask(device: spy.Device, base_session: spy.SlangSession, loss_mask: bool) -> spy.SlangSession:
    own = base_session.desc.compiler_options
    defines = dict(own.defines or {})
    defines["LOSS_MASK"] = "1" if loss_mask else "0"
    return device.create_slang_session(compiler_options=spy.SlangCompilerOptions({
        "include_paths": own.include_paths,
        "debug_info": own.debug_info,
        "defines": defines,
    }))


class BilateralPpispAppearance:
    """Per-frame 3D bilateral grid storing 9 linear-light PPISP parameters per voxel.

    Each voxel stores 1 exposure delta + 8 traceless 3x3 white-balance delta floats
    (25% less memory than the 12-float affine grid, with no additive black-level shift).
    Allocates ``num_frames + 1`` parameter/moment slots and one O(1) FP32 CAS gradient buffer.
    """

    KERNELS = {
        "reset_slots": ("appearance/bilateral_ppisp.slang", "bilateralPpispResetSlots"),
        "clear_grad": ("appearance/bilateral_ppisp.slang", "bilateralPpispClearGrad"),
        "forward": ("appearance/bilateral_ppisp.slang", "bilateralPpispForward"),
        "backward": ("appearance/bilateral_ppisp.slang", "bilateralPpispBackward"),
        "step_grad": ("appearance/bilateral_ppisp.slang", "bilateralPpispStepGrad"),
        "step_adam": ("appearance/bilateral_ppisp.slang", "bilateralPpispStepAdam"),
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
            raise ValueError(f"frame dimensions must be positive, got ({width}, {height})")
        if num_frames < 0:
            raise ValueError(f"num_frames must be non-negative, got {num_frames}")
        if num_lenses < 0:
            raise ValueError(f"num_lenses must be non-negative, got {num_lenses}")

        raw_shape = getattr(config, "bilateral_grid_shape", (16, 16, 8))
        grid_shape = tuple(int(v) for v in raw_shape)
        if len(grid_shape) != 3 or any(v <= 1 for v in grid_shape):
            raise ValueError(f"bilateral_grid_shape must be 3 ints > 1, got {raw_shape!r}")

        self.device = device
        self._commands = commands
        self.width = int(width)
        self.height = int(height)
        self.num_frames = int(num_frames)
        self.num_lenses = int(num_lenses)
        self.grid_shape = grid_shape
        self.tv_weight = float(getattr(config, "bilateral_tv_weight", 0.05))
        self.id_weight = float(getattr(config, "bilateral_id_weight", 0.01))
        self.loss_mask = bool(loss_mask)

        session_defines = kernels.session.desc.compiler_options.defines or {}
        if self.loss_mask != define_enabled(session_defines, "LOSS_MASK"):
            session = _session_with_loss_mask(device, kernels.session, self.loss_mask)
            kernels = KernelLibrary(device, session)
        self._k = kernels.load(self.KERNELS)

        w, h, l = grid_shape
        self._voxels_per_slot = w * h * l
        self._floats_per_slot = self._voxels_per_slot * _FLOATS_PER_VOXEL
        self._scratch_slot = self.num_frames
        self._num_slots = self.num_frames + 1
        self._grid_dim = spy.uint3(w, h, l)
        self._frame_dim = spy.uint2(self.width, self.height)

        slot_table_bytes = self._num_slots * self._floats_per_slot * 4
        active_grad_bytes = self._floats_per_slot * 4
        self.grids = _create_buffer(device, slot_table_bytes, "bilateral_ppisp.grids")
        self.adam_m = _create_buffer(device, slot_table_bytes, "bilateral_ppisp.adam_m")
        self.adam_v = _create_buffer(device, slot_table_bytes, "bilateral_ppisp.adam_v")
        self.active_grad = _create_buffer(device, active_grad_bytes, "bilateral_ppisp.active_grad")
        self.active_step_grad = _create_buffer(device, active_grad_bytes, "bilateral_ppisp.active_step_grad")
        self._step_counts = np.zeros(self._num_slots, dtype=np.uint32)

        self.reset_parameters()

    @property
    def scratch_slot(self) -> int:
        return self._scratch_slot

    @property
    def step_counts(self) -> np.ndarray:
        return self._step_counts

    def resource_bytes(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for name, value in vars(self).items():
            if isinstance(value, spy.Buffer):
                out[name] = int(value.memory_usage.device)
        return out

    def _resolve_slot(self, frame_idx: int, use_scratch: bool) -> int:
        if use_scratch:
            return self._scratch_slot
        idx = int(frame_idx)
        if not 0 <= idx < self.num_frames:
            raise IndexError(f"frame_idx {idx} out of range [0, {self.num_frames})")
        return idx

    def _dispatch_reset_slots(self, start_slot: int, slot_count: int) -> None:
        total_voxels = slot_count * self._voxels_per_slot
        threads = min(total_voxels, _MAX_DISPATCH_GROUPS_X * _RESET_GROUP_SIZE)
        groups = (threads + _RESET_GROUP_SIZE - 1) // _RESET_GROUP_SIZE
        dispatch_threads = groups * _RESET_GROUP_SIZE
        self._commands.dispatch(
            self._k.reset_slots,
            "bilateral_ppisp_reset_slots",
            thread_count=[threads, 1, 1],
            grids=self.grids,
            adam_m=self.adam_m,
            adam_v=self.adam_v,
            grid_dim=self._grid_dim,
            start_slot=int(start_slot),
            slot_count=int(slot_count),
            dispatch_threads=int(dispatch_threads),
        )

    def zero_grad(self) -> None:
        self._commands.dispatch(
            self._k.clear_grad,
            "bilateral_ppisp_clear_grad",
            thread_count=[self._floats_per_slot, 1, 1],
            grad_buf=self.active_grad,
            total_floats=self._floats_per_slot,
        )

    def reset_parameters(self) -> None:
        self._step_counts.fill(0)
        with self._commands.marker_group("bilateral_ppisp_reset_all"):
            self._dispatch_reset_slots(0, self._num_slots)
            self.zero_grad()

    def reset_scratch(self) -> None:
        self._step_counts[self._scratch_slot] = 0
        with self._commands.marker_group("bilateral_ppisp_reset_scratch"):
            self._dispatch_reset_slots(self._scratch_slot, 1)
            self.zero_grad()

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
        del lens_idx, principal_uv, step_number
        slot = self._resolve_slot(frame_idx, use_scratch)
        with self._commands.marker_group("bilateral_ppisp_forward"):
            self._commands.dispatch(
                self._k.forward,
                "bilateral_ppisp_forward",
                thread_count=[self.width, self.height, 1],
                raw_image=raw_image,
                adjusted_image=adjusted_image,
                grids=self.grids,
                frame_dim=self._frame_dim,
                grid_dim=self._grid_dim,
                slot_idx=slot,
                uv_rect=spy.float4(*(float(v) for v in uv_rect)),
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
        del lens_idx, principal_uv
        slot = self._resolve_slot(frame_idx, use_scratch)
        if self.loss_mask and target_image is None:
            raise ValueError("target_image must be provided when loss_mask=True")
        extra = {"target_image": target_image} if self.loss_mask else {}
        with self._commands.marker_group("bilateral_ppisp_backward"):
            self._commands.dispatch(
                self._k.backward,
                "bilateral_ppisp_backward",
                thread_count=[self.width, self.height, 1],
                raw_image=raw_image,
                image_gradient=image_gradient,
                grids=self.grids,
                grad_buf=self.active_grad,
                frame_dim=self._frame_dim,
                grid_dim=self._grid_dim,
                slot_idx=slot,
                uv_rect=spy.float4(*(float(v) for v in uv_rect)),
                **extra,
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
        del lens_idx, global_step, update_lens
        slot = self._resolve_slot(frame_idx, use_scratch)
        self._step_counts[slot] += 1
        step = int(self._step_counts[slot])
        bc1 = 1.0 - _ADAM_BETA1 ** float(step)
        bc2 = 1.0 - _ADAM_BETA2 ** float(step)
        inv_pixels = 1.0 / float(max(self.width * self.height, 1))

        with self._commands.marker_group("bilateral_ppisp_step"):
            self._commands.dispatch(
                self._k.step_grad,
                "bilateral_ppisp_step_grad",
                thread_count=[self._voxels_per_slot, 1, 1],
                grids=self.grids,
                grad_buf=self.active_grad,
                step_grad_buf=self.active_step_grad,
                grid_dim=self._grid_dim,
                slot_idx=slot,
                inv_pixels=inv_pixels,
                tv_weight=self.tv_weight,
                id_weight=self.id_weight,
            )
            self._commands.dispatch(
                self._k.step_adam,
                "bilateral_ppisp_step_adam",
                thread_count=[self._voxels_per_slot, 1, 1],
                grids=self.grids,
                adam_m=self.adam_m,
                adam_v=self.adam_v,
                step_grad_buf=self.active_step_grad,
                grid_dim=self._grid_dim,
                slot_idx=slot,
                lr=float(lr),
                bc1=float(bc1),
                bc2=float(bc2),
            )

    def maybe_anchor(self, global_step: int, visited_frames: Sequence[int] | None = None) -> None:
        del global_step, visited_frames
        return None

    def read_grids(self) -> np.ndarray:
        w, h, l = self.grid_shape
        raw = self.grids.to_numpy().view(np.float32)
        return raw.reshape(self._num_slots, l, h, w, _FLOATS_PER_VOXEL).copy()

    def write_grids(self, arr: np.ndarray) -> None:
        arr_f = np.ascontiguousarray(arr, dtype=np.float32)
        expected = (self._num_slots, self.grid_shape[2], self.grid_shape[1], self.grid_shape[0], _FLOATS_PER_VOXEL)
        if arr_f.shape != expected:
            raise ValueError(f"expected grids shape {expected}, got {arr_f.shape}")
        self.grids.copy_from_numpy(arr_f.reshape(-1))

    def read_active_grad(self) -> np.ndarray:
        w, h, l = self.grid_shape
        raw = self.active_grad.to_numpy().view(np.float32)
        return raw.reshape(l, h, w, _FLOATS_PER_VOXEL).copy()
