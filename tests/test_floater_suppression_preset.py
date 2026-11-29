# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Tests for --floater-suppression {none,med,strong} CLI preset resolution."""

from __future__ import annotations

import pytest

from trainer.config.validation import validate_training_config
from trainer.frontend.cli import (
    FLOATER_SUPPRESSION_NORMAL_PRIORS,
    FLOATER_SUPPRESSION_PRESETS,
    build_parser,
)
from tests.test_cli_defaults import EXPECTED_DEFAULTS


def test_floater_suppression_none_matches_defaults() -> None:
    args_default = build_parser().parse_args([])
    args_none = build_parser().parse_args(["--floater-suppression", "none"])
    assert vars(args_default) == EXPECTED_DEFAULTS
    assert vars(args_none) == EXPECTED_DEFAULTS


@pytest.mark.parametrize("preset", ["ultrafast", "balanced", "quality", "quality+"])
def test_floater_suppression_med_across_presets(preset: str) -> None:
    args = build_parser().parse_args(["--preset", preset, "--floater-suppression", "med"])
    assert args.floater_suppression == "med"
    for key, expected in FLOATER_SUPPRESSION_PRESETS["med"].items():
        assert getattr(args, key) == expected, f"{key}: {getattr(args, key)} != {expected}"
    assert args.normal_loss_weight == 0.0
    assert args.depth_normal_weight == 0.0
    validate_training_config(args, n_cams=16, n_train=14, n_test=2)


def test_floater_suppression_med_with_normal_dir() -> None:
    args = build_parser().parse_args(
        ["--floater-suppression", "med", "--normal-dir", "normals/"]
    )
    for key, expected in FLOATER_SUPPRESSION_PRESETS["med"].items():
        assert getattr(args, key) == expected
    for key, expected in FLOATER_SUPPRESSION_NORMAL_PRIORS["med"].items():
        assert getattr(args, key) == expected
    validate_training_config(args, n_cams=16, n_train=14, n_test=2)


def test_floater_suppression_strong_with_and_without_normals() -> None:
    args_no_norm = build_parser().parse_args(["--floater-suppression", "strong"])
    for key, expected in FLOATER_SUPPRESSION_PRESETS["strong"].items():
        assert getattr(args_no_norm, key) == expected
    assert args_no_norm.normal_loss_weight == 0.0
    assert args_no_norm.depth_normal_weight == 0.0
    validate_training_config(args_no_norm, n_cams=16, n_train=14, n_test=2)

    args_norm = build_parser().parse_args(
        ["--floater-suppression", "strong", "--normal-dir", "normals/"]
    )
    for key, expected in FLOATER_SUPPRESSION_PRESETS["strong"].items():
        assert getattr(args_norm, key) == expected
    for key, expected in FLOATER_SUPPRESSION_NORMAL_PRIORS["strong"].items():
        assert getattr(args_norm, key) == expected
    validate_training_config(args_norm, n_cams=16, n_train=14, n_test=2)


def test_floater_suppression_explicit_overrides_win() -> None:
    args = build_parser().parse_args([
        "--floater-suppression", "med",
        "--opacity-reg", "0.02",
        "--prune-blend-weight", "0.5",
        "--flatten-loss-weight", "0.0",
        "--normal-dir", "normals/",
        "--normal-loss-weight", "0.1",
    ])
    assert args.opacity_reg == 0.02
    assert args.prune_blend_weight == 0.5
    assert args.flatten_loss_weight == 0.0
    assert args.normal_loss_weight == 0.1
    # Unspecified knobs from med still apply.
    assert args.scale_reg == FLOATER_SUPPRESSION_PRESETS["med"]["scale_reg"]
    assert args.depth_normal_weight == FLOATER_SUPPRESSION_NORMAL_PRIORS["med"]["depth_normal_weight"]
    validate_training_config(args, n_cams=16, n_train=14, n_test=2)


def test_floater_suppression_invalid_choice_rejected() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--floater-suppression", "invalid"])
