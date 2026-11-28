# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Opacity, scale, and needle regularization tests.

The first two tests cover the legacy int64 ``shaders/losses/regularization.slang`` path
retained for unit compatibility; the remaining tests cover the live FP32 ``adamStep``
regularization path (``opacity_weight``, ``scale_weight``, ``needle_weight``).
"""
from __future__ import annotations

import numpy as np
import pytest

from _pipeline_testkit import TestPipeline
from trainer.config.config import AdamLRs, LossConfig, RegularizationConfig
from trainer.backend.compute.device import create_device


BACKENDS = ["vulkan", "d3d12"]


def _scene():
    # Opacities span low..high so sigmoid(o)*(1-sigmoid(o)) varies per splat.
    means = np.array([[0.0, 0.0, 3.0], [0.2, 0.1, 2.5], [-0.15, -0.1, 2.0]],
                     dtype=np.float32)
    log_scales = np.log(np.array([[0.3, 0.3, 0.3], [0.2, 0.2, 0.2],
                                  [0.25, 0.25, 0.25]], dtype=np.float32))
    rot_quats = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], dtype=np.float32)
    opacities = np.array([0.05, 0.5, 0.9], dtype=np.float32)   # probabilities
    color_logits = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]], dtype=np.float32)
    return dict(means=means, log_scales=log_scales, rot_quats=rot_quats,
                opacities=opacities, color_logits=color_logits)


@pytest.mark.parametrize("backend", BACKENDS)
def test_opacity_reg_gradient(backend: str):
    try:
        device = create_device(backend=backend)
    except Exception as exc:
        pytest.skip(f"backend {backend!r} unavailable: {exc}")

    W_OPACITY = 0.03
    p = TestPipeline(
        device=device, width=16, height=16, max_splats=16,
        regularization_config=RegularizationConfig(
            opacity_weight=W_OPACITY, scale_weight=0.0),
        loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0),
    )
    scene = _scene()
    p.set_primitive_from_numpy(**scene)

    # Isolate the reg gradient: clear all grads, then run ONLY regularization.
    p.optimizer.zero_grad()
    p.regularize()
    device.wait_for_idle()

    grad_opacity = p.read_gradients()["opacity"]
    n = scene["opacities"].shape[0]

    # Expected: w * sigmoid(o)*(1-sigmoid(o)) / n. The GPU stores the pre-sigmoid
    # LOGIT; set_primitive_from_numpy took probabilities, so sigmoid(logit) == p.
    prob = scene["opacities"].astype(np.float64)
    expected = W_OPACITY * prob * (1.0 - prob) / n

    # Fixed-point (2^16) + float; generous abs floor for the tiny magnitudes.
    np.testing.assert_allclose(grad_opacity[:n], expected, rtol=1e-2, atol=1e-5)

    # Sign sanity: reg gradient is POSITIVE (pushes logit down -> opacity -> 0).
    assert np.all(grad_opacity[:n] > 0.0), "opacity reg gradient must be positive"


@pytest.mark.parametrize("backend", BACKENDS)
def test_opacity_reg_off_is_zero(backend: str):
    # With opacity_reg=0, _run_regularization early-outs -> no grad added.
    try:
        device = create_device(backend=backend)
    except Exception as exc:
        pytest.skip(f"backend {backend!r} unavailable: {exc}")
    p = TestPipeline(
        device=device, width=16, height=16, max_splats=16,
        regularization_config=RegularizationConfig(),
        loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0),
    )
    scene = _scene()
    p.set_primitive_from_numpy(**scene)
    p.optimizer.zero_grad()
    p.regularize()
    device.wait_for_idle()
    n = scene["opacities"].shape[0]
    assert np.all(p.read_gradients()["opacity"][:n] == 0.0)


def _read_gaussians(p: TestPipeline, n: int) -> np.ndarray:
    return np.frombuffer(
        p.buffers.primitive.values.to_numpy().tobytes(), dtype=np.float32
    ).reshape(-1, 14)[:n].astype(np.float64)


@pytest.mark.parametrize("backend", BACKENDS)
def test_fp32_adam_opacity_and_scale_reg_match_reference(backend: str):
    """FP32 regularization inside adamStep matches analytical Adam even for small weights
    that would truncate to zero in int64 fixed-point (e.g. w_opacity=1e-4)."""
    try:
        device = create_device(backend=backend)
    except Exception as exc:
        pytest.skip(f"backend {backend!r} unavailable: {exc}")

    w_opa, w_scale = 1e-4, 2e-2
    p = TestPipeline(
        device=device, width=64, height=64, max_splats=16,
        regularization_config=RegularizationConfig(
            opacity_weight=w_opa, scale_weight=w_scale),
        loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0),
    )
    scene = _scene()
    p.set_primitive_from_numpy(**scene)
    n = scene["opacities"].shape[0]
    before = _read_gaussians(p, n)
    p.optimizer.zero_grad()
    lrs = AdamLRs(opacity=0.05, scale=0.01)
    p.optimizer.step(lrs, sh_degree=0)
    device.wait_for_idle()
    after = _read_gaussians(p, n)

    # Analytical step-1 Adam from zero moments: -lr * sign(g) (with eps=1e-8 negligible).
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    bc1, bc2 = 1.0 - beta1, 1.0 - beta2
    probs = scene["opacities"].astype(np.float64)
    g_opa = w_opa * probs * (1.0 - probs) / n
    m_o, v_o = (1.0 - beta1) * g_opa, (1.0 - beta2) * g_opa * g_opa
    expected_opa = before[:, 10] - lrs.opacity * (m_o / bc1) / (np.sqrt(v_o / bc2) + eps)

    scales = np.exp(before[:, 3:6])
    g_sc = w_scale * scales / n
    m_s, v_s = (1.0 - beta1) * g_sc, (1.0 - beta2) * g_sc * g_sc
    expected_sc = before[:, 3:6] - lrs.scale * (m_s / bc1) / (np.sqrt(v_s / bc2) + eps)

    np.testing.assert_allclose(after[:, 10], expected_opa, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(after[:, 3:6], expected_sc, rtol=1e-4, atol=1e-5)
    assert np.all(after[:, 10] < before[:, 10])


@pytest.mark.parametrize("backend", BACKENDS)
def test_needle_reg_penalizes_1d_needle_and_spares_flat_surfel(backend: str):
    """Needle reg shrinks s_max and expands s_mid on 1D needles while leaving flat surfels unchanged."""
    try:
        device = create_device(backend=backend)
    except Exception as exc:
        pytest.skip(f"backend {backend!r} unavailable: {exc}")

    p = TestPipeline(
        device=device, width=32, height=32, max_splats=16,
        regularization_config=RegularizationConfig(
            needle_weight=1.0, needle_ratio=10.0),
        loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0),
    )
    means = np.array([[0.0, 0.0, 2.0], [0.5, 0.0, 2.0]], dtype=np.float32)
    log_scales = np.log(np.array([
        [1.0, 0.02, 0.02],   # 1D needle: s_max/s_mid = 50 > 10
        [1.0, 1.0, 0.01],    # flat surfel: s_max/s_mid = 1 <= 10
    ], dtype=np.float32))
    rot_quats = np.array([[1, 0, 0, 0], [1, 0, 0, 0]], dtype=np.float32)
    opacities = np.array([0.8, 0.8], dtype=np.float32)
    color_logits = np.zeros((2, 3), dtype=np.float32)
    p.set_primitive_from_numpy(means=means, log_scales=log_scales, rot_quats=rot_quats,
                               opacities=opacities, color_logits=color_logits)

    before = _read_gaussians(p, 2)
    p.optimizer.zero_grad()
    p.optimizer.step(AdamLRs(scale=0.01), sh_degree=0)
    device.wait_for_idle()
    after = _read_gaussians(p, 2)

    assert after[0, 3] < before[0, 3]       # s_max shrank
    assert after[0, 4] > before[0, 4]       # s_mid grew
    assert after[0, 5] == before[0, 5]      # s_min untouched
    np.testing.assert_array_equal(after[1, 3:6], before[1, 3:6])  # flat surfel untouched


@pytest.mark.parametrize("backend", BACKENDS)
def test_fp32_adam_reg_off_is_noop(backend: str):
    """Zero opacity/scale/needle reg inside adamStep leaves params unchanged with zero grads."""
    try:
        device = create_device(backend=backend)
    except Exception as exc:
        pytest.skip(f"backend {backend!r} unavailable: {exc}")

    p = TestPipeline(
        device=device, width=32, height=32, max_splats=16,
        regularization_config=RegularizationConfig(
            opacity_weight=0.0, scale_weight=0.0, needle_weight=0.0),
        loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0),
    )
    scene = _scene()
    p.set_primitive_from_numpy(**scene)
    n = scene["opacities"].shape[0]
    before = _read_gaussians(p, n)
    p.optimizer.zero_grad()
    p.optimizer.step(AdamLRs(opacity=0.05, scale=0.01), sh_degree=0)
    device.wait_for_idle()
    after = _read_gaussians(p, n)
    np.testing.assert_array_equal(after[:, 10], before[:, 10])
    np.testing.assert_array_equal(after[:, 3:6], before[:, 3:6])
    assert p._regularizer is None, "live training/step path must not eagerly instantiate Regularizer"


def test_per_pixel_backward_skips_densify_accumulate_when_untracked() -> None:
    """Even when use_persplat_backward=False, track_screen_grad=False must skip densify_stats.accumulate()."""
    from unittest.mock import MagicMock
    from trainer.backend.render.pipeline import TrainingPipeline
    from trainer.config.config import DensificationProperties, IterationContextualVariables

    fake = MagicMock(spec=TrainingPipeline)
    fake.backward = MagicMock()
    fake.backward.tracks_screen_gradient.return_value = True
    fake._stbn_kwargs.return_value = {}
    fake.loss_mask_kwargs.return_value = {}
    fake.densify_stats = MagicMock()
    fake.geometry = None
    contextual = IterationContextualVariables(
        hardness_value=1.0,
        sh_degree=0,
        densification_variables=DensificationProperties(track_screen_grad=False, track_blend_weight=False),
    )
    TrainingPipeline.record_backward(fake, contextual)
    fake.densify_stats.accumulate.assert_not_called()
