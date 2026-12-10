r"""
ballistic_confusion.py
----------------------
Turn a track's smoothed ballistic state into confusion-matrix cells that frame
arithmetic cannot fill: false negatives of truncation, and identity switches
from multi-arc segmentation.

Roadmap 4.12 asks M2 to stop being only a per-track false-positive detector and
start predicting *where detections should have been*. Two of its bullets are
implemented here.

**Truncation false negatives.** Back-integrate the smoothed state from the first
detection to the blast pivot, forward-integrate from the last detection until the
fragment leaves frame. Frames in which the predicted fragment was in flight, in
frame and unoccluded but no track existed are misses of truncation. This is what
makes roadmap 4.11h -- "median track start 2.1 s, 1 of 64 in the first second"
-- a counted cell rather than a remark. Reported per track as an interval,
because the back-extrapolation covariance grows fast on 5-7 point tracks.

**Identity switches.** A real fragment flies one ballistic arc. A localised
spike in the smoothed NIS with a heading or speed jump across it is a candidate
identity switch, detected independently of the tracker's own RANSAC (roadmap
4.11o).

Not implemented here: intra-track gap visibility with terrain-relief occlusion
(needs georeferencing the camera to the DEM), and never-tracked-object counting
(capture-recapture, out of M2's reach on its own).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional, Union

import numpy as np

from blast_mot.core.trajectory_parser import Track
from blast_mot.models.augmented_dynamics import AugmentedDynamicsConfig
from blast_mot.models.ballistic_3d import (
    _MAX_FLYROCK_AIRBORNE_S,
    Ballistic3DFit,
    GeorefContext,
    ImpactArc,
    MonteCarlo3DImpact,
    fit_ballistic_3d,
    impact_arc_from,
    integrate_to_impact,
    mc_integrate_to_impact,
)
from blast_mot.models.ballistic_3d_anchored import fit_ballistic_3d_anchored, launch_arc
from blast_mot.models.ballistic_extrapolation import ExtrapolatedArc, extrapolate_arc
from blast_mot.models.measurement_models import MeasurementModel
from blast_mot.models.rts_smoother import SmootherResult
from blast_mot.models.sigma_points import SigmaPointRule
from blast_mot.models.visibility import DustCone

_ForwardArc = Union[ExtrapolatedArc, ImpactArc]

DEFAULT_MAX_HORIZON_S = 1.5
DEFAULT_PROB_HI = 0.9
DEFAULT_PROB_LO = 0.1
DEFAULT_HEADING_JUMP_DEG = 25.0
DEFAULT_SPEED_JUMP_MS = 8.0
_ARC_WINDOW = 3
_MIN_SEGMENTABLE_EPOCHS = 6


@dataclass(frozen=True)
class TrackTruncation:
    """
    Truncation false-negative estimate for one track.

    Parameters
    ----------
    track_id : int
        Track identifier.
    start_fn_frames : tuple of int
        ``(low, high)`` interval of missed frames between the blast pivot and the
        first detection.
    end_fn_frames : tuple of int
        ``(low, high)`` interval of missed frames between the last detection and
        the fragment leaving frame (or the horizon).
    start_exit_reason, end_exit_reason : str
        Why the count stopped: ``reached_pivot``, ``left_frame``, ``horizon``,
        ``impact`` (the 3-D arc met the terrain), ``on_terrain`` (the fitted
        fragment is already on/under the DEM at its last detection -- it moves
        along the ground, not through the air) or ``uncertainty`` (the arc
        diverged / the 3-D fit was ill-conditioned).
    start_occluded_frames, end_occluded_frames : int
        Frames excluded from the low estimate because the dust front covered the
        predicted position.
    pivot_miss_m : float or None
        Distance between the back-extrapolated position at the pivot frame and
        the back-projected pivot pixel. A sanity check on the whole exercise;
        ``None`` when there was no start truncation or no pivot pixel supplied.
    backward_arc : ExtrapolatedArc or None
        The propagated backward trajectory, retained for inspection and plotting.
    forward_arc : ExtrapolatedArc or ImpactArc or None
        The forward trajectory -- a 2-D horizon-capped arc, or, when a
        :class:`~blast_mot.models.ballistic_3d.GeorefContext` was supplied, a
        3-D arc that ends at the DEM impact.
    forward_fit : Ballistic3DFit or None
        The 3-D fit behind ``forward_arc`` (georef path only).
    forward_mc : MonteCarlo3DImpact or None
        Monte Carlo landing scatter (georef path with ``impact_mc_samples > 0``).
    backward_arc_3d : ImpactArc or None
        The anchored 3-D trajectory from the first detection back to the pivot
        (``georef.origin_mode == "anchored"`` and the launch constraint held).
        When present, ``start_fn_frames`` counts along it and the 2-D count moves
        to ``start_fn_frames_2d``.
    start_fn_frames_2d : tuple of int or None
        The unanchored 2-D start count, kept beside the anchored one.
    """

    track_id: int
    start_fn_frames: tuple[int, int]
    end_fn_frames: tuple[int, int]
    start_exit_reason: str
    end_exit_reason: str
    start_occluded_frames: int
    end_occluded_frames: int
    pivot_miss_m: Optional[float]
    backward_arc: Optional[ExtrapolatedArc]
    forward_arc: Optional[_ForwardArc]
    forward_fit: Optional[Ballistic3DFit] = None
    forward_mc: Optional[MonteCarlo3DImpact] = None
    backward_arc_3d: Optional[ImpactArc] = None
    start_fn_frames_2d: Optional[tuple[int, int]] = None

    @property
    def origin_consistent(self) -> Optional[bool]:
        """Launch-constraint verdict of the anchored fit, ``None`` otherwise."""
        return getattr(self.forward_fit, "origin_consistent", None)

    @property
    def launch_offset_m(self) -> Optional[float]:
        return getattr(self.forward_fit, "launch_offset_m", None)

    @property
    def total_fn_frames(self) -> tuple[int, int]:
        """Combined start and end interval, ``(low, high)``."""
        return (
            self.start_fn_frames[0] + self.end_fn_frames[0],
            self.start_fn_frames[1] + self.end_fn_frames[1],
        )


@dataclass(frozen=True)
class TrackArcSegmentation:
    """
    Multi-arc identity-switch screen for one track.

    Parameters
    ----------
    track_id : int
        Track identifier.
    n_arcs : int
        1 for a single ballistic arc, 2 when a break is suspected.
    idsw_suspect : bool
        True when a localised NIS spike coincides with a kinematic jump.
    max_localized_nis : float
        Largest smoothed NIS on the track.
    heading_jump_deg : float
        Angle between the mean velocity before and after the break epoch.
    speed_jump_ms : float
        Absolute mean-speed change across the break epoch.
    breakpoint_frame : int or None
        Frame of the suspected switch, ``None`` when none is suspected.
    """

    track_id: int
    n_arcs: int
    idsw_suspect: bool
    max_localized_nis: float
    heading_jump_deg: float
    speed_jump_ms: float
    breakpoint_frame: Optional[int]


def _count_arc(
    arc: _ForwardArc,
    dust_cone: Optional[DustCone],
    prob_hi: float,
    prob_lo: float,
    fps: float,
    *,
    terminal_reason: Optional[str] = None,
) -> tuple[int, int, int, str]:
    """
    Walk an arc away from the anchor, counting observable frames.

    Returns ``(low, high, occluded, exit_reason)``. Index 0 is the anchor and is
    never counted. The walk stops at the first frame whose in-frame probability
    drops below ``prob_lo``.

    ``terminal_reason`` overrides the reason used when the arc runs to its end
    without leaving frame -- the 3-D impact arc already carries the right one
    (``impact`` / ``horizon`` / ``uncertainty``), whereas the 2-D backward arc
    defaults to ``reached_pivot``.
    """
    n = len(arc)
    default_reason = (
        terminal_reason
        if terminal_reason is not None
        else ("uncertainty" if arc.diverged else "reached_pivot")
    )
    if n <= 1:
        return 0, 0, 0, default_reason

    occluded = (
        dust_cone.occludes(arc.pixels, arc.frame_ids / fps)
        if dust_cone is not None
        else np.zeros(n, dtype=bool)
    )

    low = high = occ = 0
    exit_reason = default_reason
    for k in range(1, n):
        if arc.in_frame_prob[k] < prob_lo:
            exit_reason = "left_frame"
            break
        high += 1
        if occluded[k]:
            occ += 1
        elif arc.in_frame_prob[k] >= prob_hi:
            low += 1

    return low, high, occ, exit_reason


def _pivot_miss(
    backward_arc: ExtrapolatedArc,
    measurement_model: MeasurementModel,
    pivot_frame: int,
    pivot_px: Optional[tuple[float, float]],
) -> Optional[float]:
    """Distance between the arc's endpoint and the back-projected pivot pixel."""
    if pivot_px is None:
        return None
    if not np.isclose(backward_arc.frame_ids[-1], pivot_frame):
        return None

    end_position_m = backward_arc.states[-1, :2]
    backproject = getattr(measurement_model, "backproject", None)
    if backproject is not None:
        pivot_ground = np.asarray(backproject(np.asarray(pivot_px, dtype=float)))
    else:
        gsd = getattr(measurement_model, "gsd_m_per_px", None)
        if gsd is None:
            return None
        pivot_ground = np.asarray(pivot_px, dtype=float) * float(gsd)
    return float(np.linalg.norm(end_position_m - pivot_ground))


def analyze_truncation(
    track_id: int,
    track: Track,
    smoothed: SmootherResult,
    *,
    pivot_frame: int,
    fps: float,
    dynamics_config: AugmentedDynamicsConfig,
    measurement_model: MeasurementModel,
    image_size_px: tuple[float, float],
    pivot_px: Optional[tuple[float, float]] = None,
    dust_cone: Optional[DustCone] = None,
    max_horizon_s: float = DEFAULT_MAX_HORIZON_S,
    prob_hi: float = DEFAULT_PROB_HI,
    prob_lo: float = DEFAULT_PROB_LO,
    accel_psd: Optional[float] = None,
    beta_psd: Optional[float] = None,
    sigma_rule: Optional[SigmaPointRule] = None,
    georef: Optional[GeorefContext] = None,
    impact_max_time_s: float = 12.0,
    impact_mc_samples: int = 0,
    rng: Optional[np.random.Generator] = None,
) -> TrackTruncation:
    """
    Estimate the truncation false negatives of a single track.

    Parameters
    ----------
    track_id : int
        Track identifier.
    track : Track
        The detections, used only for their frame numbers.
    smoothed : SmootherResult
        RTS output for this track, from
        :meth:`~blast_mot.modules.m2_nis.NISEvaluator.evaluate_track`.
    pivot_frame : int
        Blast frame; the backward extrapolation stops here.
    fps : float
        Frame rate.
    dynamics_config, measurement_model, image_size_px : ...
        The same objects the filter used, so gravity, scale and frame bounds
        match.
    pivot_px : tuple of float, optional
        Detonation pixel, used only for the ``pivot_miss_m`` sanity check.
    dust_cone : DustCone, optional
        Image-space occluder. When given, occluded frames drop out of the low
        estimate.
    max_horizon_s : float
        How far past the last detection to extrapolate forward.
    prob_hi, prob_lo : float
        In-frame probability thresholds bounding the interval.
    accel_psd, beta_psd : float, optional
        Process-noise densities; passed through to widen the envelope.
    sigma_rule : SigmaPointRule, optional
        Propagation rule; defaults to the filter's.
    georef : GeorefContext, optional
        When given, the *forward* arc is a 3-D ballistic trajectory fitted to the
        track and integrated under real gravity + drag until it meets the DEM
        surface (roadmap 4.12). ``end_fn_frames`` then bounds the airborne
        in-frame frames between the last detection and the landing, and
        ``end_exit_reason`` can be ``impact``. The backward arc is unchanged.
    impact_max_time_s : float
        Horizon for the 3-D forward integration.
    impact_mc_samples : int
        When > 0 and ``georef`` is given, draw this many Monte Carlo landings
        into ``TrackTruncation.forward_mc``.
    rng : np.random.Generator, optional
        Seeds the Monte Carlo pass.

    Returns
    -------
    TrackTruncation
    """
    frame_ids = np.array([d.frame_id for d in track], dtype=int)
    first_frame, last_frame = int(frame_ids.min()), int(frame_ids.max())

    common = dict(
        fps=fps,
        dynamics_config=dynamics_config,
        measurement_model=measurement_model,
        image_size_px=image_size_px,
        sigma_rule=sigma_rule,
        accel_psd=accel_psd,
        beta_psd=beta_psd,
    )

    # ---- backward: pivot -> first detection --------------------------------
    n_back = first_frame - pivot_frame
    backward_arc = None
    start_low = start_high = start_occ = 0
    start_reason = "reached_pivot"
    pivot_miss_m: Optional[float] = None
    if n_back > 0:
        backward_arc = extrapolate_arc(
            smoothed.states[0],
            smoothed.covariances[0],
            anchor_frame=first_frame,
            anchor_time_s=0.0,
            direction=-1,
            n_steps=n_back,
            **common,
        )
        start_low, start_high, start_occ, start_reason = _count_arc(
            backward_arc, dust_cone, prob_hi, prob_lo, fps
        )
        pivot_miss_m = _pivot_miss(
            backward_arc, measurement_model, pivot_frame, pivot_px
        )

    # ---- forward: last detection -> out of frame / DEM impact -------------
    forward_arc: Optional[_ForwardArc] = None
    forward_fit: Optional[Ballistic3DFit] = None
    forward_mc: Optional[MonteCarlo3DImpact] = None
    end_low = end_high = end_occ = 0
    end_reason = "horizon"

    if georef is None:
        n_fwd = max(0, int(np.ceil(max_horizon_s * fps)))
        if n_fwd > 0:
            forward_arc = extrapolate_arc(
                smoothed.states[-1],
                smoothed.covariances[-1],
                anchor_frame=last_frame,
                anchor_time_s=float(smoothed.times_s[-1]),
                direction=1,
                n_steps=n_fwd,
                **common,
            )
            end_low, end_high, end_occ, end_reason = _count_arc(
                forward_arc, dust_cone, prob_hi, prob_lo, fps
            )
            if end_reason == "reached_pivot":
                end_reason = "horizon"
    elif len(track) < 3:
        end_reason = "uncertainty"
    else:
        anchor_time_s = float(smoothed.times_s[-1])
        beta0 = float(smoothed.beta(dynamics_config)[-1])
        det_pixels = np.array([d.bbox.centroid for d in track], dtype=float)
        fit_fn = (
            fit_ballistic_3d_anchored
            if georef.origin_mode == "anchored"
            else fit_ballistic_3d
        )
        forward_fit = fit_fn(
            frame_ids.astype(float),
            det_pixels,
            georef,
            fps=fps,
            pivot_frame=pivot_frame,
            beta0=beta0,
            anchor_time_s=anchor_time_s,
        )
        impact = integrate_to_impact(
            forward_fit.state_world_m,
            cfg=georef.config_3d,
            dem=georef.dem,
            fps=fps,
            anchor_frame=last_frame,
            anchor_time_s=anchor_time_s,
            max_time_s=impact_max_time_s,
            drag=forward_fit.extrapolate_with_drag,
        )
        forward_arc = impact_arc_from(
            impact, georef.camera, image_size_px, georef.noise_std_px
        )
        # free fit: a total airborne time (blast -> landing) beyond what flyrock
        # does, or a non-landing within the horizon, means the single-camera fit
        # is on the wrong branch of the depth ambiguity -- unreliable, not
        # "impact". The anchored fit has no such branch (the launch pins the
        # depth), and the cap is not a physical bound anyway: 10 of the 50
        # pseudo-GT fragments of the reference blast are still airborne 8 s after
        # it. There only a poorly conditioned fit is unreliable.
        airborne_s = (last_frame - pivot_frame) / fps + (impact.time_s or 1e9)
        unreliable = forward_fit.ill_conditioned or (
            not forward_fit.extrapolate_with_drag
            and airborne_s > _MAX_FLYROCK_AIRBORNE_S
        )
        if unreliable:
            forward_arc = replace(forward_arc, exit_reason="uncertainty")
        end_low, end_high, end_occ, end_reason = _count_arc(
            forward_arc, dust_cone, prob_hi, prob_lo, fps,
            terminal_reason=forward_arc.exit_reason,
        )
        if unreliable:
            end_reason = "uncertainty"
        if impact_mc_samples > 0 and not unreliable:
            forward_mc = mc_integrate_to_impact(
                forward_fit, georef, fps=fps,
                n_samples=int(impact_mc_samples), rng=rng,
                max_time_s=impact_max_time_s,
                drag=forward_fit.extrapolate_with_drag,
            )

    # ---- anchored fit: the backward arc is its own launch trajectory -------
    backward_arc_3d: Optional[ImpactArc] = None
    start_fn_frames_2d: Optional[tuple[int, int]] = None
    if forward_fit is not None and n_back > 0:
        backward_arc_3d = launch_arc(
            forward_fit, georef, fps=fps, first_frame=first_frame,
            pivot_frame=pivot_frame, image_size_px=image_size_px,
        )
        if backward_arc_3d is not None:
            start_fn_frames_2d = (start_low, start_high)
            start_low, start_high, start_occ, start_reason = _count_arc(
                backward_arc_3d, dust_cone, prob_hi, prob_lo, fps,
                terminal_reason="reached_pivot",
            )

    return TrackTruncation(
        track_id=track_id,
        start_fn_frames=(start_low, start_high),
        end_fn_frames=(end_low, end_high),
        start_exit_reason=start_reason,
        end_exit_reason=end_reason,
        start_occluded_frames=start_occ,
        end_occluded_frames=end_occ,
        pivot_miss_m=pivot_miss_m,
        backward_arc=backward_arc,
        forward_arc=forward_arc,
        forward_fit=forward_fit,
        forward_mc=forward_mc,
        backward_arc_3d=backward_arc_3d,
        start_fn_frames_2d=start_fn_frames_2d,
    )


def _mean_direction(velocities: np.ndarray) -> tuple[np.ndarray, float]:
    """Mean velocity vector of a window and its speed."""
    mean_v = velocities.mean(axis=0)
    return mean_v, float(np.hypot(mean_v[0], mean_v[1]))


def segment_arcs(
    track_id: int,
    frame_ids: np.ndarray,
    smoothed: SmootherResult,
    nis_values: np.ndarray,
    chi2_threshold: float,
    *,
    heading_jump_thresh_deg: float = DEFAULT_HEADING_JUMP_DEG,
    speed_jump_thresh_ms: float = DEFAULT_SPEED_JUMP_MS,
) -> TrackArcSegmentation:
    """
    Screen a track for an identity switch by looking for a broken arc.

    A single ballistic arc keeps a smoothed NIS near its degrees of freedom and
    a slowly turning velocity. A localised NIS spike above the chi-squared
    critical value, coinciding with a heading or speed jump, is flagged.

    This is a screen, not a fit: it reports one candidate break, the largest,
    and does not attempt to re-segment the track into clean arcs.

    Parameters
    ----------
    track_id : int
        Track identifier.
    frame_ids : np.ndarray
        Absolute frame numbers of the smoothed epochs, shape ``(N,)``.
    smoothed : SmootherResult
        RTS output; only the smoothed velocities are read.
    nis_values : np.ndarray
        Smoothed NIS per epoch, shape ``(N,)``.
    chi2_threshold : float
        Critical value above which an epoch's statistic is a spike.
    heading_jump_thresh_deg : float
        Minimum turn across the break to call it kinematic.
    speed_jump_thresh_ms : float
        Minimum mean-speed change across the break to call it kinematic.

    Returns
    -------
    TrackArcSegmentation
    """
    frames = np.asarray(frame_ids, dtype=int)
    nis = np.asarray(nis_values, dtype=float)
    velocities = smoothed.velocities_m_s
    n = len(nis)

    if n < _MIN_SEGMENTABLE_EPOCHS or velocities.shape[0] != n:
        return TrackArcSegmentation(
            track_id, 1, False, float(nis.max()) if nis.size else 0.0, 0.0, 0.0, None
        )

    # Candidate break: the interior epoch with the largest smoothed NIS.
    interior = np.arange(_ARC_WINDOW, n - _ARC_WINDOW)
    if interior.size == 0:
        return TrackArcSegmentation(
            track_id, 1, False, float(nis.max()), 0.0, 0.0, None
        )
    i = int(interior[np.argmax(nis[interior])])
    max_nis = float(nis[i])

    before, speed_before = _mean_direction(velocities[i - _ARC_WINDOW:i])
    after, speed_after = _mean_direction(velocities[i + 1:i + 1 + _ARC_WINDOW])

    cos_angle = float(
        np.clip(
            before @ after / (np.linalg.norm(before) * np.linalg.norm(after) + 1e-12),
            -1.0,
            1.0,
        )
    )
    heading_jump_deg = float(np.degrees(np.arccos(cos_angle)))
    speed_jump_ms = abs(speed_after - speed_before)

    kinematic_jump = (
        heading_jump_deg > heading_jump_thresh_deg
        or speed_jump_ms > speed_jump_thresh_ms
    )
    idsw_suspect = bool(max_nis > chi2_threshold and kinematic_jump)

    return TrackArcSegmentation(
        track_id=track_id,
        n_arcs=2 if idsw_suspect else 1,
        idsw_suspect=idsw_suspect,
        max_localized_nis=max_nis,
        heading_jump_deg=heading_jump_deg,
        speed_jump_ms=speed_jump_ms,
        breakpoint_frame=int(frames[i]) if idsw_suspect else None,
    )
