# Copyright (c) 2026 Debashish Sahu. BSD 3-Clause License, as the rest of this repository (see LICENSE).

"""Unit & GPU tests for in-loop geometric floater pruning."""

from __future__ import annotations

import numpy as np
import pytest

from _pipeline_testkit import TestPipeline
from trainer.backend.compute.device import create_device
from trainer.backend.densify.floater_prune import compute_floater_keep_mask, prune_floaters
from trainer.data.dataset import simple_camera

BACKENDS = ["vulkan", "d3d12"]


def _orbit_cameras():
    return [
        simple_camera(64, 64, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 3.0)),
        simple_camera(64, 64, eye=(0.6, 0.0, 0.2), target=(0.0, 0.0, 3.0)),
        simple_camera(64, 64, eye=(-0.6, 0.0, 0.2), target=(0.0, 0.0, 3.0)),
        simple_camera(64, 64, eye=(0.0, 0.5, 0.2), target=(0.0, 0.0, 3.0)),
    ]


def test_compute_floater_keep_mask_rules_and_safety_cap() -> None:
    cams = _orbit_cameras()
    # Splat 0: clean multi-view hero splat at target (0, 0, 3)
    # Splat 1: near-lens blob 0.10m from cam 0
    # Splat 2: behind cameras / low-visibility (vis < 3)
    # Splat 3: oversized translucent haze (s_max=0.20 at d=3.0 => ang=0.067 > 0.04, opa=0.20 < 0.35)
    # Splat 4: giant opaque blob (s_max=0.40 at d=3.0 => ang=0.133 > 0.10, opa=0.90)
    # Splat 5: sub-floor transparent dust (opa=0.01 < 0.03)
    xyz = np.array([
        [0.0, 0.0, 3.0],
        [0.0, 0.0, 0.10],
        [0.0, 0.0, -1.0],
        [0.1, 0.0, 3.0],
        [-0.1, 0.0, 3.0],
        [0.0, 0.1, 3.0],
    ], dtype=np.float32)
    log_scales = np.log(np.array([
        [0.02, 0.02, 0.02],
        [0.01, 0.01, 0.01],
        [0.02, 0.02, 0.02],
        [0.20, 0.02, 0.02],
        [0.40, 0.05, 0.05],
        [0.02, 0.02, 0.02],
    ], dtype=np.float32))
    opacities = np.array([0.85, 0.85, 0.85, 0.20, 0.90, 0.01], dtype=np.float32)
    opacity_logits = np.log(opacities / (1.0 - opacities)).astype(np.float32)

    keep, stats = compute_floater_keep_mask(
        xyz, log_scales, opacity_logits, cams,
        cam_clearance=0.25,
        min_views=3,
        haze_ang_scale=0.04,
        haze_opacity=0.35,
        max_ang_scale=0.10,
        min_opacity=0.03,
        max_drop_fraction=0.95,
    )
    assert keep.tolist() == [True, False, False, False, False, False]
    assert stats["dropped"] == 5
    assert stats["skipped_over_cap"] == 0

    # Safety cap aborts pruning if drop fraction exceeds max_drop_fraction.
    keep_safe, stats_safe = compute_floater_keep_mask(
        xyz, log_scales, opacity_logits, cams,
        cam_clearance=0.25,
        min_views=3,
        haze_ang_scale=0.04,
        max_ang_scale=0.10,
        min_opacity=0.03,
        max_drop_fraction=0.50,
    )
    assert np.all(keep_safe)
    assert stats_safe["dropped"] == 0
    assert stats_safe["skipped_over_cap"] == 1


@pytest.mark.parametrize("backend", BACKENDS)
def test_prune_floaters_gpu_compaction(backend: str) -> None:
    try:
        device = create_device(backend=backend)
    except Exception as exc:
        pytest.skip(f"backend {backend!r} unavailable: {exc}")

    cams = _orbit_cameras()
    p = TestPipeline(device=device, width=64, height=64, max_splats=16)
    p.set_primitive_from_numpy(
        means=np.array([
            [0.0, 0.0, 3.0],
            [0.0, 0.0, 0.10],  # near-lens floater
            [0.1, 0.0, 3.0],   # valid hero splat
        ], dtype=np.float32),
        log_scales=np.log(np.array([
            [0.03, 0.03, 0.03],
            [0.01, 0.01, 0.01],
            [0.03, 0.03, 0.03],
        ], dtype=np.float32)),
        rot_quats=np.tile(np.array([1, 0, 0, 0], np.float32), (3, 1)),
        opacities=np.array([0.8, 0.8, 0.8], dtype=np.float32),
        color_logits=np.zeros((3, 3), dtype=np.float32),
    )

    stats = prune_floaters(p, cams, cam_clearance=0.25, min_views=3)
    assert stats["pre_count"] == 3
    assert stats["final_count"] == 2
    assert stats["dropped"] == 1
    assert p.primitives.count() == 2
    remaining = p.buffers.primitive.values.to_numpy().view(np.float32).reshape(-1, 14)[:2, :3]
    np.testing.assert_allclose(remaining[:, 2], [3.0, 3.0], atol=1e-5)
