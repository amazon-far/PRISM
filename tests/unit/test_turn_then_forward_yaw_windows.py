from __future__ import annotations

import numpy as np
import pytest

from scripts import export_heading_path_commands as commands


MINIMUM_FORWARD_STEPS = 5


def _l_shaped_clip(first_leg_frames: int, second_leg_frames: int = 80) -> tuple[np.ndarray, np.ndarray]:
    """Root faces +x, walks +y for the first leg and then +x, 1 cm per frame."""

    steps = np.concatenate(
        [
            np.tile([0.0, 0.01], (first_leg_frames, 1)),
            np.tile([0.01, 0.0], (second_leg_frames, 1)),
        ]
    )
    root_xy = np.concatenate([np.zeros((1, 2)), np.cumsum(steps, axis=0)])
    root_pos = np.concatenate([root_xy, np.full((root_xy.shape[0], 1), 0.8)], axis=1)
    root_quat = np.tile([1.0, 0.0, 0.0, 0.0], (root_xy.shape[0], 1))
    return root_pos, root_quat


def _compute(first_leg_frames: int) -> dict:
    root_pos, root_quat = _l_shaped_clip(first_leg_frames)
    return commands.compute_turn_then_forward_commands(
        root_pos,
        root_quat,
        carry_start=0,
        carry_end=root_pos.shape[0],
        smoothing_steps=1,
        minimum_forward_steps_between_turns=MINIMUM_FORWARD_STEPS,
    )


def test_first_corner_yaw_window_clears_initial_alignment() -> None:
    result = _compute(first_leg_frames=25)

    assert result["vertex_frames"].tolist() == [0, 25, 105]
    initial, corner = result["turn_windows"]
    assert (initial["kind"], corner["kind"]) == ("initial_alignment", "path_corner")
    assert initial["turn_angle_deg"] == pytest.approx(90.0)
    assert corner["turn_angle_deg"] == pytest.approx(-90.0)

    # Every recorded window holds exactly the yaw command it reports.
    for record in (initial, corner):
        rows = slice(record["window_start"], record["window_end"])
        np.testing.assert_allclose(result["command"][rows, 2], record["turn_angle_rad"])
        assert np.all(result["phase"][rows] == 2)

    # The two turns are separated by the configured forward-only steps.
    between = slice(initial["window_end"], corner["window_start"])
    assert corner["window_start"] - initial["window_end"] >= MINIMUM_FORWARD_STEPS
    assert np.all(result["phase"][between] == 1)
    assert np.all(result["command"][between, 0] > 0.0)


def test_first_corner_without_room_after_initial_alignment_is_rejected() -> None:
    with pytest.raises(ValueError, match="No non-overlapping yaw window is available for path_corner"):
        _compute(first_leg_frames=20)


def test_long_first_leg_keeps_full_requested_windows() -> None:
    result = _compute(first_leg_frames=60)

    initial, corner = result["turn_windows"]
    assert (initial["window_start"], initial["window_end"]) == (0, 15)
    assert (corner["window_start"], corner["window_end"]) == (45, 60)
    assert corner["window_steps"] == corner["requested_window_steps"] == 15
