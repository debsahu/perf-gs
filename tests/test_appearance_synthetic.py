# Copyright (c) 2026 Debashish Sahu. BSD 3-Clause License, as the rest of this repository (see LICENSE).

"""End-to-end synthetic multi-view appearance compensation benchmark/regression test.

Builds a temporary 2-camera COLMAP scene with known 3D colored geometry, injects per-frame
exposure (+/-0.5 EV), per-frame white-balance gain shifts, and per-lens tint + radial
vignetting into the training views while keeping held-out reference views unperturbed,
and verifies sequentially via ``TrainingApplication`` that:
- ``none``, ``ppisp``, and ``bilateral_grid`` all complete with zero NaNs/Infs.
- Both ``ppisp`` and ``bilateral_grid`` outperform ``none`` cleanly on held-out PSNR/SSIM.
- Exported ``output.ply`` stays finite and neutral (reloading into a neutral pipeline
  matches ``run_report.json``'s neutral ``psnr_srgb`` without appearance contamination).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

from trainer.backend.compute.device import create_device
from trainer.backend.render.pipeline import TrainingPipeline
from trainer.common.color import srgb_to_linear
from trainer.common.metrics import psnr as psnr_image
from trainer.config.config import LossConfig
from trainer.data.colmap import load_colmap
from trainer.data.ply import load_ply
from trainer.frontend.app import TrainingApplication
from trainer.frontend.cli import parse_args

_SH_C0 = 0.28209479177387814


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c_pos = np.clip(c, 0.0, None)
    low = 12.92 * c_pos
    high = 1.055 * np.power(np.clip(c_pos, 0.0031308, None), 1.0 / 2.4) - 0.055
    return np.where(c_pos <= 0.0031308, low, high).astype(np.float32)


def _srgb_to_logits(srgb: np.ndarray) -> np.ndarray:
    return ((np.clip(srgb, 0.0, 1.0) - 0.5) / _SH_C0).astype(np.float32)


def _logits_to_srgb(logits: np.ndarray) -> np.ndarray:
    return (0.5 + _SH_C0 * logits).astype(np.float32)


def _build_synthetic_scene(scene_dir: Path, *, width: int = 128, height: int = 128, n_views: int = 20):
    """Create a 2-lens COLMAP scene with perturbed training images & neutral held-out views."""
    sparse = scene_dir / "sparse" / "0"
    images_dir = scene_dir / "images"
    sparse.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    # 2 distinct COLMAP camera_ids with slightly different intrinsics.
    cam_specs = {
        1: (110.0, 110.0, width * 0.5, height * 0.5),
        2: (116.0, 116.0, width * 0.5 - 2.0, height * 0.5 + 2.0),
    }
    cam_lines = ["# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"]
    for cid, (fx, fy, cx, cy) in cam_specs.items():
        cam_lines.append(f"{cid} PINHOLE {width} {height} {fx} {fy} {cx} {cy}\n")
    (sparse / "cameras.txt").write_text("".join(cam_lines))

    # Colored 3D grid wall + foreground colored splats spanning the full FOV.
    xs = np.linspace(-1.7, 1.7, 13, dtype=np.float32)
    ys = np.linspace(-1.7, 1.7, 13, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    gx_flat = gx.ravel()
    gy_flat = gy.ravel()
    gz_flat = 0.22 * np.sin(1.7 * gx_flat) * np.cos(1.7 * gy_flat)
    wall_means = np.stack([gx_flat, gy_flat, gz_flat], axis=-1).astype(np.float32)

    u_norm = (gx_flat + 1.7) / 3.4
    v_norm = (gy_flat + 1.7) / 3.4
    wall_srgb = np.stack([
        0.24 + 0.54 * (0.5 + 0.5 * np.sin(3.2 * u_norm)),
        0.24 + 0.54 * (0.5 + 0.5 * np.cos(3.2 * v_norm)),
        0.24 + 0.54 * (0.5 + 0.5 * np.sin(2.5 * (u_norm - v_norm))),
    ], axis=-1).astype(np.float32)

    fg_rng = np.random.default_rng(7)
    fg_means = np.stack([
        fg_rng.uniform(-0.9, 0.9, size=32),
        fg_rng.uniform(-0.9, 0.9, size=32),
        fg_rng.uniform(0.35, 0.75, size=32),
    ], axis=-1).astype(np.float32)
    fg_srgb = fg_rng.uniform(0.25, 0.80, size=(32, 3)).astype(np.float32)

    means = np.concatenate([wall_means, fg_means], axis=0)
    gt_srgb = np.concatenate([wall_srgb, fg_srgb], axis=0)
    n_pts = len(means)
    log_scales = np.log(np.full((n_pts, 3), 0.16, dtype=np.float32))
    rot_quats = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_pts, 1))
    opacities = np.full((n_pts,), 0.96, dtype=np.float32)
    color_logits = _srgb_to_logits(gt_srgb)

    # 20 right-handed COLMAP views on a +z arc, interleaved between cam1 and cam2.
    img_lines = ["# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"]
    for idx in range(n_views):
        az = np.deg2rad(-26.0 + 52.0 * (idx / max(1, n_views - 1)))
        el = np.deg2rad(12.0 * np.sin(2.0 * np.pi * idx / n_views))
        r = 2.85
        eye_v = np.array([
            r * np.sin(az) * np.cos(el),
            r * np.sin(el),
            r * np.cos(az) * np.cos(el),
        ], dtype=np.float64)
        forward = -eye_v / np.linalg.norm(eye_v)
        right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        R = np.stack([right, down, forward], axis=0)
        t = -R @ eye_v
        q_xyzw = Rotation.from_matrix(R).as_quat()
        qw, qx, qy, qz = float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])
        cam_id = 1 if (idx % 2 == 0) else 2
        name = f"view_{idx:02d}.png"
        img_lines.append(
            f"{idx + 1} {qw:.8f} {qx:.8f} {qy:.8f} {qz:.8f} "
            f"{float(t[0]):.8f} {float(t[1]):.8f} {float(t[2]):.8f} {cam_id} {name}\n"
            "0 0 -1\n"
        )
        Image.new("RGB", (width, height), color=(128, 128, 128)).save(images_dir / name)
    (sparse / "images.txt").write_text("".join(img_lines))

    # Initialize points3D with neutral mid-gray colors so training must recover scene colors.
    pt_lines = ["# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]\n"]
    for i, (x, y, z) in enumerate(means, start=1):
        pt_lines.append(f"{i} {float(x):.6f} {float(y):.6f} {float(z):.6f} 128 128 128 0.1\n")
    (sparse / "points3D.txt").write_text("".join(pt_lines))

    # Render exact ground-truth neutral images via TrainingPipeline.
    ds = load_colmap(scene_dir, downsample=1)
    try:
        device = create_device(backend="vulkan")
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"vulkan unavailable: {exc}")

    clean_views: list[np.ndarray] = []
    try:
        ref_pipe = TrainingPipeline(
            device,
            width=width,
            height=height,
            max_splats=max(256, n_pts * 2),
            max_sort_pairs=65_536,
            loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0),
        )
        ref_pipe.set_gaussians(
            means=means,
            log_scales=log_scales,
            rot_quats=rot_quats,
            opacities=opacities,
            color_logits=color_logits,
        )
        for entry in ds.images:
            ref_pipe.render(entry.camera)
            clean_views.append(np.clip(ref_pipe.read_output_image()[..., :3], 0.0, 1.0).copy())
        ref_pipe.runtime.wait_for_idle()
    finally:
        device.close()

    # Holdout stride = 5 -> indices 0, 5, 10, 15 (both cam1 and cam2) remain unperturbed.
    test_indices = [i for i in range(n_views) if i % 5 == 0]
    train_indices = [i for i in range(n_views) if i % 5 != 0]

    rng = np.random.default_rng(1234)
    ev_shifts = rng.uniform(-0.5, 0.5, size=len(train_indices))
    ev_shifts -= ev_shifts.mean()
    wb_logs = rng.uniform(-0.18, 0.18, size=(len(train_indices), 3))
    wb_logs -= wb_logs.mean(axis=0, keepdims=True)

    # Zero-mean per-lens log-tint + radial vignetting.
    lens_tints = {
        1: np.array([1.07, 0.98, 0.95], dtype=np.float32),
        2: 1.0 / np.array([1.07, 0.98, 0.95], dtype=np.float32),
    }
    lens_vig = {1: 0.22, 2: 0.14}

    yy, xx = np.meshgrid(
        (np.arange(height, dtype=np.float32) + 0.5) / height,
        (np.arange(width, dtype=np.float32) + 0.5) / width,
        indexing="ij",
    )

    train_pos = {idx: k for k, idx in enumerate(train_indices)}
    for idx, entry in enumerate(ds.images):
        clean = clean_views[idx]
        if idx in test_indices:
            out_srgb = clean
        else:
            k = train_pos[idx]
            lin = srgb_to_linear(clean)
            exp_scale = np.float32(2.0 ** ev_shifts[k])
            wb_gain = np.exp(wb_logs[k]).astype(np.float32)
            cid = entry.camera_id
            _, _, cx, cy = cam_specs[cid]
            r2 = ((xx - cx / width) ** 2 + (yy - cy / height) ** 2) / 0.5
            vig = np.clip(1.0 - lens_vig[cid] * r2, 0.1, 1.0).astype(np.float32)
            out_lin = lin * exp_scale * wb_gain[None, None, :] * lens_tints[cid][None, None, :] * vig[..., None]
            out_srgb = np.clip(_linear_to_srgb(out_lin), 0.0, 1.0)
        u8 = np.clip(np.rint(out_srgb * 255.0), 0.0, 255.0).astype(np.uint8)
        Image.fromarray(u8, mode="RGB").save(images_dir / entry.image_name)

    return {
        "clean_views": clean_views,
        "test_indices": test_indices,
    }


def _run_mode(scene_dir: Path, mode: str, run_name: str) -> dict:
    argv = [
        "--scene", str(scene_dir),
        "--run-name", run_name,
        "--width", "128",
        "--height", "128",
        "--iters", "550",
        "--densify-to", "350",
        "--max-splats", "2048",
        "--no-viewer",
        "--no-auto-lens",
        "--no-stereo-init",
        "--evaluation",
        "--eval", "1",
        "--eval-holdout-stride", "5",
        "--run-report",
        "--save-ply",
        "--appearance-mode", mode,
        "--appearance-start-iter", "100",
        "--seed", "0",
    ]
    if mode != "none":
        argv.extend(["--appearance-lr", "0.01", "--eval-fit-appearance", "--eval-fit-iters", "60"])

    app = TrainingApplication(parse_args(argv))
    app.start_training()

    run_dir = app.paths.root
    report = json.loads((run_dir / "run_report.json").read_text())
    ply = load_ply(run_dir / "output.ply")
    for key in ("means", "log_scales", "rot_quats", "opacities", "color_logits", "features_rest"):
        arr = ply[key]
        if arr is not None:
            assert np.all(np.isfinite(arr)), f"{mode}: non-finite PLY field {key}"
    return {"report": report, "ply": ply, "ply_path": run_dir / "output.ply"}


def _neutral_ply_test_psnr(scene_dir: Path, ply: dict, test_indices: list[int], clean_views: list[np.ndarray]) -> float:
    """Render an exported PLY in a neutral pipeline (no photometric module) and score test PSNR."""
    ds = load_colmap(scene_dir, downsample=1)
    device = create_device(backend="vulkan")
    try:
        n = len(ply["means"])
        pipe = TrainingPipeline(
            device,
            width=128,
            height=128,
            max_splats=max(256, n),
            max_sort_pairs=65_536,
            loss_config=LossConfig(ssim_weight=0.0, alpha_weight=0.0),
            initial_state=ply,
        )
        scores = []
        for idx in test_indices:
            pipe.render(ds.images[idx].camera)
            rendered = np.clip(pipe.read_output_image()[..., :3], 0.0, 1.0)
            assert np.all(np.isfinite(rendered))
            scores.append(psnr_image(rendered, clean_views[idx]))
        pipe.runtime.wait_for_idle()
        return float(np.mean(scores))
    finally:
        device.close()


def test_synthetic_appearance_compensation_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PPISP and bilateral_grid both outperform none on held-out PSNR with clean neutral PLY export."""
    monkeypatch.chdir(tmp_path)
    scene_dir = tmp_path / "scene"
    gt = _build_synthetic_scene(scene_dir)

    results = {}
    for mode in ("none", "ppisp", "bilateral_grid"):
        results[mode] = _run_mode(scene_dir, mode, f"synth_{mode}")

    q_none = results["none"]["report"]["quality"]
    q_ppisp = results["ppisp"]["report"]["quality"]
    q_bilat = results["bilateral_grid"]["report"]["quality"]

    psnr_none = q_none["psnr_srgb"]
    psnr_ppisp_fit = q_ppisp["psnr_srgb_appearance_fitted"]
    psnr_bilat_fit = q_bilat["psnr_srgb_appearance_fitted"]

    for val in (
        psnr_none,
        q_ppisp["psnr_srgb"],
        q_bilat["psnr_srgb"],
        psnr_ppisp_fit,
        psnr_bilat_fit,
        q_none["ssim_srgb"],
        q_ppisp["ssim_srgb"],
        q_bilat["ssim_srgb"],
        q_ppisp["ssim_srgb_appearance_fitted"],
        q_bilat["ssim_srgb_appearance_fitted"],
    ):
        assert np.isfinite(val)

    # Both appearance modes must cleanly outperform `none` on held-out PSNR and SSIM.
    assert psnr_ppisp_fit > psnr_none + 2.0, (
        f"ppisp fitted ({psnr_ppisp_fit:.2f} dB) did not cleanly outperform none ({psnr_none:.2f} dB)"
    )
    assert psnr_bilat_fit > psnr_none + 2.0, (
        f"bilateral_grid fitted ({psnr_bilat_fit:.2f} dB) did not cleanly outperform none ({psnr_none:.2f} dB)"
    )
    assert q_ppisp["ssim_srgb_appearance_fitted"] > q_none["ssim_srgb"]
    assert q_bilat["ssim_srgb_appearance_fitted"] > q_none["ssim_srgb"]

    # Exported PLY stays finite, neutral, and uncontaminated by photometric modules.
    none_mean_rgb = _logits_to_srgb(results["none"]["ply"]["color_logits"]).mean(axis=0)
    for mode in ("ppisp", "bilateral_grid"):
        ply = results[mode]["ply"]
        assert len(ply["means"]) >= 100
        ply_mean_rgb = _logits_to_srgb(ply["color_logits"]).mean(axis=0)
        assert np.max(np.abs(ply_mean_rgb - none_mean_rgb)) < 0.05, (
            f"{mode} PLY mean RGB {ply_mean_rgb} drifted from neutral baseline {none_mean_rgb}"
        )
        # Re-rendering the exported PLY in a neutral pipeline matches the run's raw psnr_srgb.
        ply_psnr = _neutral_ply_test_psnr(scene_dir, ply, gt["test_indices"], gt["clean_views"])
        assert ply_psnr == pytest.approx(results[mode]["report"]["quality"]["psnr_srgb"], abs=0.15)
