"""Synthetic flyrock trajectory generation for ground-truth-based unit testing."""

from tests.synthetic.flyrock_generator import (
    DEFAULT_FPS,
    DEFAULT_GSD_M_PER_PX,
    FlyrockGroundTruth,
    FlyrockSimulator,
    SyntheticTrack,
    make_ballistic_track,
    make_id_switch_track,
    make_random_walk_track,
)

__all__ = [
    "DEFAULT_FPS",
    "DEFAULT_GSD_M_PER_PX",
    "FlyrockGroundTruth",
    "FlyrockSimulator",
    "SyntheticTrack",
    "make_ballistic_track",
    "make_id_switch_track",
    "make_random_walk_track",
]
