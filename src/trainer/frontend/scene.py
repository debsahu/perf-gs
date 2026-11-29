# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The loaded scene of a run: COLMAP data, resolution, and the train/test split."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from trainer.backend.densify.morton import morton_bounds
from trainer.config.validation import ConfigError, parse_crop_scales
from trainer.data.colmap import ColmapDataset, ColmapImageEntry, load_colmap, require_some_mask
from trainer.data.dataset import Camera


@dataclass(frozen=True)
class CameraSet:
    """Named dataset poses under one label, as the viewer's camera picker lists them."""

    label: str
    cameras: tuple[tuple[str, Camera], ...]


def camera_principal_uv(camera: Camera) -> tuple[float, float]:
    """Normalized full-frame principal point ``(cx / W, cy / H)`` from ``camera.proj_matrix``."""
    p = camera.proj_matrix
    return (0.5 * (1.0 + float(p[0, 2])), 0.5 * (1.0 + float(p[1, 2])))


def compute_frame_lens_indices(images: Sequence[ColmapImageEntry]) -> tuple[int, tuple[int, ...]]:
    """Map unique COLMAP ``camera_id``s in sorted order to dense ``0..num_lenses-1`` indices."""
    unique_ids = sorted({int(getattr(img, "camera_id", 0)) for img in images})
    mapping = {cid: idx for idx, cid in enumerate(unique_ids)}
    indices = tuple(mapping[int(getattr(img, "camera_id", 0))] for img in images)
    return max(1, len(unique_ids)), indices


@dataclass(frozen=True)
class SceneContext:
    colmapScene: ColmapDataset
    width: int
    height: int
    camera_count: int
    initial_gaussian_count: int
    extent: float
    train_indices: list[int]
    test_indices: list[int]
    holdout_stride: int
    morton_min: np.ndarray
    morton_max: np.ndarray
    num_lenses: int = 0
    frame_lens_indices: tuple[int, ...] = ()
    frame_principal_uvs: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        images = getattr(self.colmapScene, "images", ())
        if not self.frame_lens_indices and images:
            num_lenses, lens_indices = compute_frame_lens_indices(images)
            object.__setattr__(self, "num_lenses", num_lenses)
            object.__setattr__(self, "frame_lens_indices", lens_indices)
        elif self.num_lenses <= 0:
            object.__setattr__(self, "num_lenses", 1)
        if not self.frame_principal_uvs and images:
            uvs = tuple(camera_principal_uv(img.camera) for img in images)
            object.__setattr__(self, "frame_principal_uvs", uvs)

    def camera_sets(self) -> tuple[CameraSet, CameraSet]:
        return split_camera_sets(self.colmapScene.images, self.test_indices, self.train_indices)


def split_camera_sets(images: Sequence[ColmapImageEntry], test_indices: Sequence[int],
                      train_indices: Sequence[int]) -> tuple[CameraSet, CameraSet]:
    """The held-out eval views, then the training views."""
    def named(indices: Sequence[int]) -> tuple[tuple[str, Camera], ...]:
        return tuple((images[i].image_name, images[i].camera) for i in indices)
    return CameraSet("eval", named(test_indices)), CameraSet("train", named(train_indices))


def holdout_split(camera_count: int, stride: int,
                  holdout: bool) -> tuple[list[int], list[int]]:
    """``(test, train)`` indices: every ``stride``-th camera is held out (3DGS
    llffhold); without holdout every camera is both trained and evaluated."""
    if not holdout:
        return list(range(camera_count)), list(range(camera_count))
    return ([i for i in range(camera_count) if i % stride == 0],
            [i for i in range(camera_count) if i % stride != 0])


def load_scene_context(args: argparse.Namespace, prepared: ColmapDataset | None = None,
                       validate: Callable[[int, list[int], list[int], int, int], None] | None = None) -> SceneContext:
    """Load the scene and split it. ``validate(camera_count, train, test, width, height)`` runs before stereo
    seeding, so a refused run costs no triangulation."""
    if prepared is None:
        colmap_scene = load_colmap(args.scene, width=args.width, height=args.height,
                                  downsample=args.downsample, init_opacity=args.init_opacity,
                                  init_ply=getattr(args, "init_ply", None))
    else:
        # Stereo appends by replacing arrays in this dictionary. Each run starts from the imported cloud.
        colmap_scene = replace(prepared, initial_points=prepared.initial_points.copy())
    camera_count = len(colmap_scene.images)
    initial_count = colmap_scene.initial_points["means"].shape[0]
    width, height = colmap_scene.images[0].camera.image_size
    print(f"loaded {camera_count} cameras, {initial_count} init points, "
          f"scene_extent={colmap_scene.scene_extent:.3f}")

    stride = max(args.eval_holdout_stride, 1)
    test_indices, train_indices = holdout_split(camera_count, stride, bool(args.eval_holdout))
    if validate is not None:
        validate(camera_count, train_indices, test_indices, width, height)
    has_fisheye = any(image.camera.is_fisheye for image in colmap_scene.images)
    if has_fisheye and max(parse_crop_scales(getattr(args, "crop_scales", "") or ""), default=1.0) > 1.0:
        raise ConfigError("--crop-scales > 1 is not supported on fisheye cameras.")
    if getattr(args, "stereo_init", False) and initial_count < args.max_splats:
        if has_fisheye:
            print("[stereo-init] skipped on fisheye cameras", flush=True)
        else:
            from trainer.data.stereo import DEFAULT_SEED_LIMIT, seed_from_stereo
            limit = min(DEFAULT_SEED_LIMIT, args.max_splats - initial_count)
            masks = getattr(args, "masks", None)
            if masks:
                # The target dataset refuses a mask directory that matches no image; refuse it before triangulating.
                require_some_mask(Path(masks), [image.image_name for image in colmap_scene.images])
            # Loss masks drop seeds on masked pixels; without them the call is unchanged.
            mask_kwargs = ({"masks_dir": Path(masks), "invert_masks": bool(getattr(args, "invert_masks", False))}
                           if masks else {})
            initial_count += seed_from_stereo(colmap_scene, train_indices, limit=limit, **mask_kwargs)
    if args.eval_holdout:
        print(f"[eval] holdout protocol ON (stride={stride}): "
              f"{len(train_indices)} train / {len(test_indices)} test cameras. "
              f"Training samples train views only; PSNR reported on test views "
              f"as mean-of-per-image dB (paper metric).")
    else:
        print(f"[eval] holdout protocol OFF: training on all {camera_count} cameras, "
              f"reporting over all cameras (internal metric).")
    morton_min, morton_max = morton_bounds(colmap_scene.initial_points["means"])
    print(f"schedule: densify [{args.densify_from}, {args.densify_to}] every {args.densify_every}")

    return SceneContext(
        colmapScene=colmap_scene,
        width=width,
        height=height,
        camera_count=camera_count,
        initial_gaussian_count=initial_count,
        extent=colmap_scene.scene_extent,
        train_indices=train_indices,
        test_indices=test_indices,
        holdout_stride=stride,
        morton_min=morton_min,
        morton_max=morton_max,
    )
