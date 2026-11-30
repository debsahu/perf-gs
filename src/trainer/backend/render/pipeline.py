# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The training pipeline: composes the GPU components and records one training step."""

from __future__ import annotations

import contextlib
from dataclasses import replace

import numpy as np
import slangpy as spy

from trainer.backend.compute.algorithms import PrefixScan, RadixSort
from trainer.backend.compute.device import SHADERS_DIR, create_slang_session, define_enabled
from trainer.backend.compute.execution import TILE_AREA, TILE_HEIGHT, TILE_WIDTH
from trainer.backend.compute.gpu import CommandRecorder, GpuRuntime, clear_binding_cache
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.densify.morton import MortonReorder
from trainer.backend.densify.opacity import OpacityReset
from trainer.backend.densify.simple_densifier import SimpleDensifier
from trainer.backend.densify.statistics import DensifyStatistics
from trainer.backend.densify.structure_densifier import StructureDensifier
from trainer.backend.memory import buffers
from trainer.backend.memory.budget import allocated_bytes
from trainer.backend.memory.arena import ArenaCommitter
from trainer.backend.memory.primitive_io import PrimitiveIO, gaussian_records
from trainer.backend.optimize.adam import AdamOptimizer
from trainer.backend.optimize.regularization import Regularizer
from trainer.backend.render.backward import RasterBackward
from trainer.backend.render.geometry import (
    GeometryForward,
    GeometryTerms,
    compiled_with_geometry,
    geometry_estimate_bytes,
)
from trainer.backend.render.losses import ImageLoss
from trainer.backend.render.mip_filter import MipFilter
from trainer.backend.render.photometric import PhotometricAppearance, photometric_estimate_bytes
from trainer.backend.render.rasterizer import Rasterizer
from trainer.backend.render.stbn_mask import StbnMask
from trainer.backend.render.targets import TargetImages
from trainer.common.sh import sh_degree_from_rest_floats, sh_rest_coeffs
from trainer.config.config import (
    AdamLRs,
    AppearanceConfig,
    GeometryConfig,
    IterationContextualVariables,
    LossConfig,
    PhotometricAppearanceConfig,
    PhotometricVariables,
    RasterConfig,
    RegularizationConfig,
    StbnConfig,
)
from trainer.config.config_types import DensificationMode
from trainer.data.dataset import Camera


def _module_for_reflection(device: spy.Device,
                           session: spy.SlangSession | None = None) -> spy.Module:
    """The shared-layout module whose struct types size the buffers (bf16 Adam changes them)."""
    session = device.slang_session if session is None else session
    return spy.Module(session.load_module(str(SHADERS_DIR / "common" / "types.slang")))


def default_sort_pairs(max_splats: int, viewer_only: bool = False, num_tiles: int = 0) -> int:
    """Sort-pair capacity for ``max_splats``; pairs past it are dropped (and counted). Never past what the raster
    checkpoints of a ``num_tiles`` frame can address."""
    if viewer_only:
        pairs = min(12_000_000, max(2_000_000, max_splats * 6))
    else:
        # A splat may overlap many tiles even when the population fits its growth budget.
        pairs = max(buffers.DEFAULT_MAX_SORT_PAIRS, max_splats * 6)
    return min(pairs, buffers.max_sort_pairs_in_storage_range(num_tiles))


def _num_tiles(width: int, height: int) -> int:
    return buffers.ceil_div(width, TILE_WIDTH) * buffers.ceil_div(height, TILE_HEIGHT)


def estimate_pipeline_bytes(module: spy.Module, *, max_splats: int, width: int,
                            height: int, sh_degree: int, structure_aware: bool = False,
                            viewer_only: bool = False, max_sort_pairs: int | None = None,
                            geometry_config: GeometryConfig | None = None,
                            photometric_config: PhotometricAppearanceConfig | None = None,
                            num_frames: int = 1, num_lenses: int = 1) -> int:
    """Base GPU bytes a pipeline of this shape allocates (no GPU work). ``geometry_config`` and
    ``photometric_config`` add their own buffers/textures (a viewer allocates neither)."""
    sizes = {"max_splats": max_splats, "width": width, "height": height,
             "max_sort_pairs": max_sort_pairs or default_sort_pairs(max_splats, viewer_only,
                                                                    _num_tiles(width, height)),
             "sh_rest_floats": sh_rest_coeffs(sh_degree) * 3}
    if not viewer_only:
        sizes["structure_aware"] = structure_aware
    geometry = 0 if viewer_only else geometry_estimate_bytes(geometry_config, capacity=max_splats,
                                                              width=width, height=height)
    photometric = 0 if viewer_only else photometric_estimate_bytes(
        photometric_config, width=width, height=height, num_frames=num_frames, num_lenses=num_lenses)
    return buffers.estimate_allocation_bytes(module, viewer_only=viewer_only, **sizes) + geometry + photometric


class TrainingPipeline:
    """Owns the GPU resources and components of one scene at one resolution.

    ``viewer_only`` builds just the forward path, for the live viewer. ``slang_session``
    carries the shader specialization (default: the device's own).
    """

    def __init__(
        self,
        device: spy.Device,
        width: int,
        height: int,
        max_splats: int = 500_000,
        max_sort_pairs: int | None = None,
        gpu_lock: contextlib.AbstractContextManager | None = None,
        raster_config: RasterConfig | None = None,
        loss_config: LossConfig | None = None,
        regularization_config: RegularizationConfig | None = None,
        appearance_config: AppearanceConfig | None = None,
        stbn_config: StbnConfig | None = None,
        geometry_config: GeometryConfig | None = None,
        photometric_config: PhotometricAppearanceConfig | None = None,
        num_frames: int = 1,
        num_lenses: int = 1,
        viewer_only: bool = False,
        initial_state: dict | None = None,
        use_persplat_backward: bool = True,
        use_flat_bucket_backward: bool = True,
        densify_mode: DensificationMode = DensificationMode.SIMPLE,
        slang_session: spy.SlangSession | None = None,
        checkpoint_chunk_buckets: int = buffers.CHECKPOINT_CHUNK_BUCKETS,
    ) -> None:
        self.device = device
        self.slang_session = device.slang_session if slang_session is None else slang_session
        self.width = width
        self.height = height
        self.max_sort_pairs = max_sort_pairs or default_sort_pairs(max_splats, viewer_only, _num_tiles(width, height))
        # Raster checkpoints past one 4 GiB buffer are split into chunks, a layout compiled into the raster
        # shaders: such a pipeline compiles in its own session with the chunk defines. One chunk (always the case for
        # the viewer, whose checkpoints are a stub) keeps the given session, so its shaders are unchanged.
        # ``checkpoint_chunk_buckets`` below the 4 GiB default forces small chunks (tests).
        self.checkpoint_chunk_buckets = int(checkpoint_chunk_buckets)
        chunk_defines = {} if viewer_only else buffers.checkpoint_defines(
            self.max_sort_pairs, _num_tiles(width, height), self.checkpoint_chunk_buckets)
        if chunk_defines:
            own = self.slang_session.desc.compiler_options.defines or {}
            self.slang_session = create_slang_session(device, {**own, **chunk_defines})
        self.gpu_lock = gpu_lock if gpu_lock is not None else contextlib.nullcontext()
        self.runtime = GpuRuntime(device, self.gpu_lock)
        self.commands = CommandRecorder(self.runtime)
        self.kernels = KernelLibrary(device, self.slang_session)
        # LOSS_MASK is compiled in (factory.shader_defines); the kernels that read the mask then
        # take the active target texture as an extra argument, so this must match the session.
        defines = self.slang_session.desc.compiler_options.defines or {}
        self.loss_mask = define_enabled(defines, "LOSS_MASK")
        # GEOM_PRIORS (depth/normal losses) changes the forward's and the backward's arguments too.
        self.geom_priors = compiled_with_geometry(self.slang_session)
        self.geometry_config = geometry_config or GeometryConfig()
        if self.geometry_config.image_terms and not self.geom_priors and not viewer_only:
            raise RuntimeError("depth/normal/depth-normal weights are set but the pipeline was compiled "
                               "without GEOM_PRIORS, so they would be ignored")
        if (self.geometry_config.image_terms and not viewer_only and stbn_config is not None
                and stbn_config.pixel_fraction < 1.0):
            raise RuntimeError("depth/normal losses are not supported with STBN (pixel fraction < 1): their seeds "
                               "carry no STBN unbiasing scale, and their gradient needs every pixel's neighbours")
        self.max_splats = max_splats
        self.viewer_only = viewer_only
        self.shared_data_module = _module_for_reflection(device, self.slang_session)

        if raster_config is None and initial_state and "mip_kernel_size" in initial_state:
            raster_config = RasterConfig(mip_enabled=True, kernel_size=initial_state["mip_kernel_size"])
        raster_config = raster_config or RasterConfig()
        if viewer_only and raster_config.cluster_cull:
            raster_config = replace(raster_config, cluster_cull=False)
        self.raster_config = raster_config
        self.loss_config = loss_config or LossConfig()
        self.regularization_config = regularization_config or RegularizationConfig()
        rest = (initial_state or {}).get("features_rest")
        if appearance_config is None and rest is not None and "active_sh_degree" in initial_state:
            appearance_config = AppearanceConfig(sh_degree=sh_degree_from_rest_floats(rest.shape[1]))
        self.appearance_config = appearance_config or AppearanceConfig()
        self.photometric_config = photometric_config or PhotometricAppearanceConfig()
        self.num_frames = max(1, int(num_frames))
        self.num_lenses = max(1, int(num_lenses))
        self.stbn_config = stbn_config or StbnConfig()
        self.use_persplat_backward = use_persplat_backward
        self.use_flat_bucket_backward = use_flat_bucket_backward
        self._sh_rest_floats = sh_rest_coeffs(self.appearance_config.sh_degree) * 3
        self._structure_aware = densify_mode == DensificationMode.STRUCTURE_AWARE

        self.stbn = (StbnMask.disabled(device) if viewer_only
                     else StbnMask.for_config(device, self.stbn_config))
        self.buffers = self._allocate()
        self._build_components()

        # Render state of the last training step; renders outside one inherit it.
        self.active_sh_degree = 0
        self.extinction_hardness = 1.0

        if initial_state is not None:
            self.load_snapshot(**initial_state)
            if not self.viewer_only:
                self.optimizer.zero_grad()
                self.densify_stats.clear()
        if self.structure_densifier is not None:
            self.structure_densifier.clear_scores()

    def _allocation_sizes(self) -> dict:
        sizes = dict(max_splats=self.max_splats, width=self.width, height=self.height,
                     max_sort_pairs=self.max_sort_pairs, sh_rest_floats=self._sh_rest_floats)
        if not self.viewer_only:
            sizes["structure_aware"] = self._structure_aware
            sizes["chunk_buckets"] = self.checkpoint_chunk_buckets
        return sizes

    def _allocate(self) -> buffers.GaussianBuffers:
        sizes = self._allocation_sizes()
        planned = buffers.estimate_allocation_bytes(
            self.shared_data_module, viewer_only=self.viewer_only, **sizes)
        role = "viewer" if self.viewer_only else "trainer"
        print(f"[memory] {role} base GPU resources: {planned / 1024**3:.2f} GiB "
              "(sampler resources and driver overhead excluded)")
        allocate = buffers.allocate_viewer if self.viewer_only else buffers.allocate
        return allocate(device=self.device, shared_data_module=self.shared_data_module, **sizes)

    def _build_components(self) -> None:
        b, commands, kernels = self.buffers, self.commands, self.kernels
        capacity = self.max_splats
        self.scan = PrefixScan(commands, kernels, b.scan)
        self.sort = RadixSort(commands, kernels, b.sort)
        self.primitives = PrimitiveIO(commands, kernels, b.primitive, capacity, b.sh)
        # A viewer compiled with GEOM_PRIORS binds a one-element stub: it never reads the composite.
        self.geometry_forward = (GeometryForward(
            self.device, kernels, width=self.width, height=self.height, capacity=capacity,
            plane_depth=self.geometry_config.depth_source == "plane", stub=self.viewer_only)
            if self.geom_priors else None)
        self.rasterizer = Rasterizer(
            self.device, commands, kernels, primitive=b.primitive, raster=b.raster,
            sh=b.sh, scan=self.scan, sort=self.sort, config=self.raster_config,
            width=self.width, height=self.height, num_tiles_x=b.num_tiles_x,
            num_tiles_y=b.num_tiles_y, capacity=capacity, geometry=self.geometry_forward)
        self.rasterizer.write_checkpoints = not self.viewer_only   # the viewer's checkpoints are a stub
        self.geometry = None
        self.photometric = None
        self.targets = self.loss = self.backward = self._regularizer = None
        self.optimizer = self.densify_stats = self.mip_filter = self.opacity_reset = None
        self.simple_densifier = self.structure_densifier = self.morton = None
        if self.viewer_only:
            return

        visible = b.raster.cluster_visible
        if self.geom_priors or self.geometry_config.flatten_weight > 0.0:
            self.geometry = GeometryTerms(
                self.device, commands, kernels, config=self.geometry_config,
                forward=self.geometry_forward, width=self.width, height=self.height,
                capacity=capacity, loss_mask=self.loss_mask)
        if self.photometric_config.enabled:
            self.photometric = PhotometricAppearance(
                self.device, commands, kernels,
                width=self.width, height=self.height,
                num_frames=self.num_frames, num_lenses=self.num_lenses,
                config=self.photometric_config, loss_mask=self.loss_mask)
        self.targets = TargetImages(self.device, commands, b.loss.target_image,
                                    self.width, self.height)
        self.loss = ImageLoss(commands, kernels, resources=b.loss, width=self.width,
                              height=self.height, config=self.loss_config)
        self.backward = RasterBackward(
            commands, kernels, rasterizer=self.rasterizer, primitive=b.primitive,
            raster=b.raster, backward=b.backward, gradients=b.gradients,
            image_gradient=b.loss.image_gradient, tracking=b.densification, sh=b.sh,
            scan=self.scan, capacity=capacity, max_sort_pairs=self.max_sort_pairs,
            per_splat=self.use_persplat_backward, per_bucket=self.use_flat_bucket_backward,
            stbn_compacted=self.stbn_config.backward_compacted, geometry=self.geometry)
        self.optimizer = AdamOptimizer(
            commands, kernels, primitive=b.primitive, adam=b.adam, gradients=b.gradients,
            sh=b.sh, cluster_visible=visible, capacity=capacity,
            width=self.width, height=self.height,
            regularization=self.regularization_config)
        if self.geometry is not None and self.geometry.image_terms:
            self.optimizer.extra_gradients = tuple(self.geometry.seeds.values())
        self.densify_stats = DensifyStatistics(
            commands, kernels, primitive=b.primitive, resources=b.densification,
            gradients=b.gradients, cluster_visible=visible, capacity=capacity,
            width=self.width, height=self.height)
        self.mip_filter = MipFilter(self.device, commands, kernels, primitive=b.primitive,
                                    resources=b.mip, capacity=capacity)
        self.opacity_reset = OpacityReset(commands, kernels, primitive=b.primitive,
                                          adam=b.adam, capacity=capacity)
        arena = ArenaCommitter(commands, kernels, b.densification.scratch_arena, capacity)
        self.simple_densifier = SimpleDensifier(
            commands, kernels, primitive=b.primitive, adam=b.adam,
            resources=b.densification, eta=b.eta, sh=b.sh, scan=self.scan, arena=arena,
            width=self.width, height=self.height, max_primitives=capacity)
        if b.eta is not None:
            self.structure_densifier = StructureDensifier(
                commands, kernels, primitive=b.primitive, adam=b.adam,
                resources=b.densification, eta=b.eta, split=b.structure,
                gradients=b.gradients, raster=b.raster, sh=b.sh, scan=self.scan,
                arena=arena, opacity=self.opacity_reset, width=self.width,
                height=self.height, capacity=capacity)
        self.morton = MortonReorder(
            commands, kernels, primitive=b.primitive, adam=b.adam, eta=b.eta, sh=b.sh,
            sort=self.sort, scan=self.scan, arena=arena, capacity=capacity)

    @property
    def regularizer(self) -> Regularizer | None:
        """Lazily built standalone gradient-buffer regularizer (retained for unit tests; training uses FP32 adamStep)."""
        if self.viewer_only:
            return None
        if self._regularizer is None:
            b = self.buffers
            self._regularizer = Regularizer(
                self.commands, self.kernels, primitive=b.primitive, gradients=b.gradients,
                cluster_visible=b.raster.cluster_visible, config=self.regularization_config,
                capacity=self.max_splats)
        return self._regularizer

    @property
    def last_submit_id(self) -> int:
        return self.commands.last_submit_id

    @property
    def iteration(self) -> int:
        """Adam step count; densification uses it as a decorrelation seed."""
        return self.optimizer.step_count if self.optimizer is not None else 0

    @property
    def stbn_slices(self) -> int:
        """Temporal period of the mask; per-camera visit counters wrap at it."""
        return self.stbn.slices

    def set_active_sh_degree(self, degree: int) -> None:
        self.active_sh_degree = max(0, min(int(degree), self.appearance_config.sh_degree))

    def set_extinction_hardness(self, hardness: float) -> None:
        self.extinction_hardness = float(hardness)

    def _current_render_state(self) -> IterationContextualVariables:
        return IterationContextualVariables(hardness_value=self.extinction_hardness,
                                            sh_degree=self.active_sh_degree)

    def _stbn_kwargs(self, contextual: IterationContextualVariables | None) -> dict:
        return self.stbn.step_kwargs(contextual.contextual_stbn if contextual is not None else None)

    def load_snapshot(self, means: np.ndarray, log_scales: np.ndarray,
                      rot_quats: np.ndarray, opacities: np.ndarray,
                      color_logits: np.ndarray, features_rest: np.ndarray | None = None,
                      natural_vignetting: float = 0.0, filter_3d: np.ndarray | None = None,
                      mip_kernel_size: float | None = None, active_sh_degree: int | None = None,
                      opacity_logits: np.ndarray | None = None, *, reset_optimizer: bool = True) -> None:
        """Replace all primitives. Offline rendering can skip resetting unused optimizer buffers."""
        self.rasterizer.natural_vignetting = natural_vignetting
        if filter_3d is not None:
            self.buffers.primitive.filter_3d.storage.copy_from_numpy(np.ascontiguousarray(filter_3d))
        if active_sh_degree is not None:
            self.set_active_sh_degree(active_sh_degree)
        self.set_gaussians(means, log_scales, rot_quats, opacities, color_logits, opacity_logits)
        if not self.viewer_only and reset_optimizer:
            self.optimizer.clear_state()
            self.optimizer.reset()
        if self.buffers.sh_enabled:
            if (not self.viewer_only and reset_optimizer) or features_rest is None:
                self.primitives.clear_features_rest()
            self.primitives.write_features_rest(features_rest)

    def set_gaussians(self, means: np.ndarray, log_scales: np.ndarray,
                      rot_quats: np.ndarray, opacities: np.ndarray,
                      color_logits: np.ndarray, opacity_logits: np.ndarray | None = None) -> None:
        """Upload primitives without touching optimizer state (valid on the viewer)."""
        records = gaussian_records(
            self.primitives.dtype, means=means, log_scales=log_scales,
            rot_quats=rot_quats, opacities=opacities, color_logits=color_logits)
        if opacity_logits is not None:
            records["opacity"] = opacity_logits
        self.primitives.write(records)

    def allocated_bytes(self) -> dict[str, int]:
        """Device bytes by field: GaussianBuffers plus the geometry and photometric terms' own buffers and textures."""
        sizes = allocated_bytes(self.buffers)
        for prefix, owner in (
            ("geometry_forward", self.geometry_forward),
            ("geometry", self.geometry),
            ("photometric", self.photometric),
        ):
            if owner is not None:
                sizes.update({f"{prefix}.{name}": size for name, size in owner.resource_bytes().items()})
        return sizes

    def resize(self, max_splats: int, max_sort_pairs: int | None = None) -> None:
        """Re-allocate a render-only pipeline for ``max_splats``; contents are lost."""
        assert self.viewer_only, "resizing a training pipeline would drop its state"
        self.max_splats = max_splats
        self.max_sort_pairs = max_sort_pairs or default_sort_pairs(max_splats, viewer_only=True,
                                                                   num_tiles=_num_tiles(self.width, self.height))
        # Release the old set first so both never coexist in VRAM.
        self.buffers = self.scan = self.sort = self.primitives = self.rasterizer = None
        self.geometry_forward = self.geometry = self.photometric = None
        self.buffers = buffers.allocate_viewer(
            device=self.device, shared_data_module=self.shared_data_module,
            **self._allocation_sizes())
        self._build_components()

    def on_hot_reload(self) -> None:
        """Refresh the reflection module and the dispatch binding cache after ``device.reload_all_programs()``."""
        clear_binding_cache()
        self.shared_data_module = _module_for_reflection(self.device, self.slang_session)

    def _photometric_vars(self, contextual: IterationContextualVariables | None) -> PhotometricVariables:
        if contextual is not None and contextual.photometric is not None:
            return contextual.photometric
        return PhotometricVariables()

    def record_forward(self, camera: Camera, contextual: IterationContextualVariables) -> None:
        self.rasterizer.record(camera, contextual)

    def record_loss(self, contextual: IterationContextualVariables) -> None:
        stbn = contextual.contextual_stbn if contextual is not None else None
        if (self.geometry is not None and self.geometry.image_terms and self.geometry.active
                and stbn is not None and 0 < stbn.pixels_per_tile < TILE_AREA):
            raise RuntimeError("an STBN-subsampled step with the depth/normal terms on: their seeds carry no STBN "
                               "unbiasing scale, and their gradient needs every pixel's neighbours")
        pv = self._photometric_vars(contextual)
        photometric_active = self.photometric is not None and self.photometric.is_active(pv.step_number)
        self.targets.flush()
        if photometric_active:
            with self.commands.marker_group("photometric_forward"):
                rendered = self.photometric.record_forward(
                    raw_image=self.buffers.raster.output_image,
                    frame_idx=pv.frame_idx,
                    lens_idx=pv.lens_idx,
                    uv_rect=pv.uv_rect,
                    principal_uv=pv.principal_uv,
                    step_number=pv.step_number,
                )
        else:
            rendered = self.buffers.raster.output_image
        self.loss.record(rendered=rendered,
                         target=self.targets.active,
                         stbn_kwargs=self._stbn_kwargs(contextual))
        if photometric_active:
            with self.commands.marker_group("photometric_backward"):
                self.photometric.record_backward(
                    raw_image=self.buffers.raster.output_image,
                    image_gradient=self.buffers.loss.image_gradient,
                    target_image=(self.targets.active if self.loss_mask else None),
                    frame_idx=pv.frame_idx,
                    lens_idx=pv.lens_idx,
                    uv_rect=pv.uv_rect,
                    principal_uv=pv.principal_uv,
                )
        if self.geometry is not None:
            self.geometry.record_loss(output_image=self.buffers.raster.output_image,
                                      camera=self.rasterizer.camera_buffer,
                                      loss_mask={"loss_mask": self.targets.active})

    def loss_mask_kwargs(self) -> dict:
        """The active target as ``loss_mask`` (its alpha is the keep mask) when masks are on."""
        return {"loss_mask": self.targets.active} if self.loss_mask else {}

    def record_backward(self, contextual: IterationContextualVariables) -> None:
        self.backward.record(contextual, self._stbn_kwargs(contextual), self.loss_mask_kwargs())
        variables = contextual.densification_variables
        if variables is not None and variables.structure_tensor_texture is not None:
            structure = variables.structure_tensor_texture
            if not isinstance(structure, spy.Texture):
                structure = self.targets.structure_texture(structure)
            kwargs = dict(variables.structure_kwargs or {})
            if kwargs.get("pass_idx") is None:
                kwargs["pass_idx"] = self.iteration
            with self.commands.marker_group("structure_accum"):
                self.structure_densifier.accumulate_scores(
                    structure, self.rasterizer.camera_buffer, **kwargs)
        if (variables is None or variables.track_screen_grad) and self.backward.tracks_screen_gradient(contextual):
            with self.commands.marker_group("accumulate_iter"):
                self.densify_stats.accumulate()

    def train_step(self, camera: Camera, *, lrs: AdamLRs,
                   contextual: IterationContextualVariables | None = None) -> None:
        """Forward, loss, backward, regularization and Adam in one submit."""
        if contextual is None:
            contextual = self._current_render_state()
        self.set_extinction_hardness(contextual.hardness_value)
        self.set_active_sh_degree(contextual.sh_degree)
        pv = self._photometric_vars(contextual)
        photometric_active = self.photometric is not None and self.photometric.is_active(pv.step_number)
        group = self.commands.marker_group
        with self.commands.recording("train_step"):
            with group("forward"):
                self.record_forward(camera, contextual)
            with group("loss"):
                self.record_loss(contextual)
            with group("backward"):
                self.record_backward(contextual)
            with group("adam"):
                self.optimizer.step(lrs, contextual.sh_degree)
            if photometric_active:
                with group("photometric_step"):
                    self.photometric.record_step(
                        frame_idx=pv.frame_idx,
                        lens_idx=pv.lens_idx,
                        global_step=pv.step_number,
                    )
                    self.photometric.maybe_anchor(pv.step_number)

    def rasterize(self, camera: Camera,
                  contextual: IterationContextualVariables | None = None) -> None:
        if contextual is None:
            contextual = self._current_render_state()
        self.record_forward(camera, contextual)

    def render(self, camera: Camera) -> None:
        with self.commands.recording("render"):
            self.rasterize(camera)
        self.runtime.wait_for_idle()

    def read_output_image(self) -> np.ndarray:
        with self.gpu_lock:
            return self.buffers.raster.output_image.to_numpy()

    def read_bin_debug(self) -> tuple[np.ndarray, np.ndarray, int, int]:
        b, r = self.buffers, self.buffers.raster
        with self.gpu_lock:
            starts = r.tile_start.to_numpy().view(np.uint32)
            ends = r.tile_end.to_numpy().view(np.uint32)
            overlap = r.gaussian_count_per_pixel.to_numpy().view(np.uint32)
        n = b.num_tiles
        tile_counts = np.clip(ends[:n].astype(np.int64) - starts[:n].astype(np.int64),
                              0, None).astype(np.uint32)
        return tile_counts, overlap.reshape(self.height, self.width), b.num_tiles_x, b.num_tiles_y
