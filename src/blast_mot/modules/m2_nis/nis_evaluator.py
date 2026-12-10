r"""
nis_evaluator.py
----------------
Module 2 entry point: ground-truth-free physical validation of MOT tracks.

Each track is audited offline in four stages.

1. **Robust initialisation.** A Theil-Sen median-of-slopes fit over the first
   :math:`W_{init}` detections recovers the launch kinematics without being
   dragged by the gross centroid outliers that the explosive gas burst injects
   into the leading frames.
2. **Forward filtering.** A sigma-point Kalman filter propagates a
   five-dimensional state in which the aerodynamic drag coefficient is
   estimated rather than assumed, with RK4 integration across the true
   inter-detection interval so that occlusion gaps are represented honestly.
3. **Backward smoothing.** A Rauch-Tung-Striebel pass redistributes every later
   observation onto every earlier estimate, removing the covariance growth that
   left the causal test blunted and miscalibrated across smoke occlusions.
4. **Chi-squared testing.** The smoothed residual is tested against its own
   covariance, yielding a statistic that is genuinely chi-squared distributed
   and therefore a threshold that means what it claims.

The sliding-window and fading-memory NIS smoothers of the previous design are
gone. They smoothed the statistic to suppress transients, at the cost of a
window length and a decay factor that had neither a physical interpretation nor
a calibrated threshold. Smoothing the estimate instead fixes the distribution of
the statistic itself, so the chi-squared critical value can be used as written.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from blast_mot.core.trajectory_parser import Track, TrackDict
from blast_mot.models.adaptive_noise import ASNCConfig, AdaptiveStateNoiseCompensator
from blast_mot.models.augmented_dynamics import (
    AugmentedDynamicsConfig,
    build_initial_state,
    decode_beta,
)
from blast_mot.models.measurement_models import (
    ConstantGSDMeasurement,
    MeasurementModel,
    ObliqueProjectionMeasurement,
)
from blast_mot.models.nonlinear_filters import (
    FilterDivergenceError,
    SigmaPointKalmanFilter,
)
from blast_mot.models.robust_init import (
    RobustInitialization,
    TempsacInitializer,
    TheilSenInitializer,
)
from blast_mot.models.rts_smoother import SmootherResult, rts_smooth
from blast_mot.modules.m2_nis.motion_test import stationary_p_value
from blast_mot.modules.m2_nis.null_calibration import (
    NullViolationTable,
    binomial_p_value,
    load_null_table,
)
from blast_mot.modules.m2_nis.smoothed_nis import (
    SmoothedNISResult,
    chi2_threshold,
    compute_smoothed_nis,
)
from blast_mot.utils.dem import (
    DEMProjectionMeasurement,
    FlatDEM,
    ShiftedDEM,
    load_geotiff_dem,
)
from blast_mot.utils.camera_geometry import (
    gravity_in_image_plane,
    off_nadir_angle_deg,
)
from blast_mot.models.ballistic_3d import Ballistic3DConfig, GeorefContext
from blast_mot.utils.georef_camera import GeoreferencedCamera

MIN_EVALUABLE_FRAMES = 5
NOISE_SCORE = 0.5


# Null table built by scripts/analysis/calibrate_smoothed_nis.py, shipped with
# the default configuration.
DEFAULT_NULL_TABLE_PATH = (
    Path(__file__).resolve().parents[2] / "config" / "nis_null_table.json"
)


@dataclass
class TrackNISResult:
    """
    Physical-validity audit of a single track.

    Parameters
    ----------
    track_id : int
        Identifier of the audited track.
    n_frames : int
        Number of detections in the track.
    nis_values : np.ndarray
        Smoothed NIS at every epoch, shape ``(N,)``.
    filtered_nis_values : np.ndarray
        Causal NIS from the forward pass, retained for diagnostics and for the
        filtered-versus-smoothed comparison.
    violation_mask : np.ndarray
        Boolean mask, True where the smoothed statistic exceeds the threshold.
    violation_rate : float
        Fraction of epochs violating the chi-squared bound.
    phys_score : float
        Physical plausibility in ``[0, 1]``; ``1 - violation_rate``, or zero
        when the launch velocity is physically impossible.
    velocity_bound_ok : bool
        True when the robust launch speed is within the configured limit.
    initial_velocity_m_s : np.ndarray
        Robust launch velocity estimate, shape ``(2,)``.
    initial_outlier_rate : float
        Fraction of the initialisation window rejected as burst artefacts.
    estimated_beta : float
        Median smoothed ballistic coefficient in 1/m.
    mean_nis : float
        Mean smoothed statistic; equals 2.0 for a consistent track.
    n_regularized : int
        Epochs whose residual covariance required eigenvalue repair.
    detail : str
        Human-readable verdict.
    violation_count : int
        Epochs violating the chi-squared bound.
    violation_p_value : float
        ``P(count >= violation_count | H0)`` for this track length, from the
        empirical null table when one is loaded and the binomial otherwise.
        Unlike ``violation_rate``, it has the same meaning at every length.
    consistent : bool
        The verdict: ballistic under the configured ``violation_test`` *and*
        not stationary.
    stationary_p_value : float
        P-value of the stationary-object model (``motion_test.py``); high means
        the track shows no resolvable motion.
    is_stationary : bool
        ``stationary_p_value`` exceeds ``stationary_alpha``: a glint or an object
        at rest, not a fragment in flight, however ballistic its residuals look.
    """

    track_id: int
    n_frames: int
    nis_values: np.ndarray
    filtered_nis_values: np.ndarray
    violation_mask: np.ndarray
    violation_rate: float
    phys_score: float
    velocity_bound_ok: bool
    initial_velocity_m_s: np.ndarray = field(
        default_factory=lambda: np.zeros(2)
    )
    initial_outlier_rate: float = 0.0
    estimated_beta: float = 0.0
    mean_nis: float = 0.0
    n_regularized: int = 0
    detail: str = ""
    violation_count: int = 0
    violation_p_value: float = 1.0
    consistent: bool = True
    stationary_p_value: float = 0.0
    is_stationary: bool = False

    @property
    def initial_speed_m_s(self) -> float:
        """Magnitude of the robust launch velocity."""
        return float(np.linalg.norm(self.initial_velocity_m_s))


def physical_class(result: TrackNISResult, noise_score: float = NOISE_SCORE) -> str:
    """
    Three-way physical class of an audited track, shared by every report.

    ``valid`` is the evaluator's own verdict (``result.consistent``), so the
    configured ``violation_test`` is the single source of truth. ``static``
    tracks show no resolvable motion (``motion_test.py``). Among the rest,
    ``noise`` marks tracks whose epochs mostly violate the bound (or whose filter
    diverged) and ``ambiguous`` the remainder. ``unscored`` tracks were too short
    to audit.
    """
    if result.nis_values.size == 0 and result.violation_rate == 0.0:
        return "unscored"
    if result.is_stationary:
        return "static"
    if result.consistent:
        return "valid"
    if result.phys_score <= noise_score:
        return "noise"
    return "ambiguous"


@dataclass
class NISResult:
    """
    Aggregate physical-validity report over every evaluated track.

    Parameters
    ----------
    phys_score : float
        Mean physical score across tracks, in ``[0, 1]``.
    n_tracks : int
        Number of tracks submitted.
    n_valid : int
        Tracks whose score clears the violation-rate threshold.
    n_violations : int
        Tracks that failed.
    chi2_threshold : float
        Critical value applied to the smoothed statistic.
    filter_type : str
        Sigma-point rule used, ``'ukf'`` or ``'ckf'``.
    residual_covariance_mode : str
        Residual covariance convention used by the chi-squared test.
    track_results : dict
        Per-track detail keyed by track identifier.
    """

    phys_score: float
    n_tracks: int
    n_valid: int
    n_violations: int
    chi2_threshold: float
    filter_type: str
    residual_covariance_mode: str
    track_results: Dict[int, TrackNISResult]


class NISEvaluator:
    """
    Sigma-point, smoothed-NIS physical validator for MOT trajectories.

    Parameters
    ----------
    config : dict
        Configuration holding the ``module2_nis``, ``camera``, ``blast`` and
        optional ``dem`` sections. Missing keys fall back to defaults tuned for
        60 fps nadir footage of open-pit blasts.
    """

    def __init__(self, config: dict) -> None:
        m2 = config.get("module2_nis", {})
        camera = config.get("camera", {})
        blast = config.get("blast", {})
        dem_cfg = config.get("dem", {})
        georef_cfg = config.get("georef", {})

        self.confidence_level = float(m2.get("confidence_level", 0.95))
        self.violation_rate_threshold = float(
            m2.get("violation_rate_threshold", 0.15)
        )
        self.filter_type = str(m2.get("filter_type", "ukf")).lower()
        if self.filter_type not in ("ukf", "ckf"):
            raise ValueError(
                f"filter_type must be 'ukf' or 'ckf', got {self.filter_type!r}"
            )
        self.residual_covariance_mode = str(
            m2.get("residual_covariance_mode", "exact")
        )
        self.min_track_length = int(
            m2.get("min_track_length", MIN_EVALUABLE_FRAMES)
        )
        # "count_pvalue" (default): the violation count's p-value under the
        # length-aware null must exceed violation_alpha, so the false-alarm rate
        # is the same at every track length (see null_calibration.py).
        # "fraction": the legacy rule, violation_rate <= violation_rate_threshold,
        # whose false-alarm rate ranges from ~0 to 30 % with length (roadmap 4.13).
        self.violation_test = str(m2.get("violation_test", "count_pvalue")).lower()
        if self.violation_test not in ("fraction", "count_pvalue"):
            raise ValueError(
                "violation_test must be 'fraction' or 'count_pvalue', got "
                f"{self.violation_test!r}"
            )
        self.violation_alpha = float(m2.get("violation_alpha", 0.05))
        # A track a stationary point explains is not a fragment in flight,
        # whatever its ballistic residuals say (motion_test.py).
        self.stationary_test = bool(m2.get("stationary_test", True))
        self.stationary_alpha = float(m2.get("stationary_alpha", 0.05))

        self.fps = float(camera.get("fps", 60.0))
        if self.fps <= 0:
            raise ValueError(f"camera.fps must be > 0, got {self.fps}")
        self.dt = 1.0 / self.fps
        self.gsd = float(camera.get("gsd_m_per_px", 0.032))

        self.max_initial_velocity_ms = float(
            blast.get("max_initial_velocity_ms", 150.0)
        )

        self.dynamics_config = AugmentedDynamicsConfig(
            beta_parameterization=m2.get("beta_parameterization", "log"),
            min_beta=float(m2.get("min_beta", 1e-8)),
            max_beta=float(m2.get("max_beta", 1.0)),
            gravity_plane_m_s2=self._gravity_plane(camera),
        )
        self.beta_prior = float(m2.get("beta_prior", self._nominal_beta(blast)))
        self.beta_prior_var = float(m2.get("beta_prior_var", 1.0))
        self.accel_psd = float(m2.get("accel_psd", 2.0))
        self.beta_psd = float(m2.get("beta_psd", 1e-4))
        self.measurement_noise_std_px = float(
            m2.get("measurement_noise_std_px", 2.0)
        )
        self.ukf_params = dict(m2.get("ukf", {}))

        self.initializer = self._build_initializer(m2)
        self.noise_adapter_config = self._build_asnc_config(m2)
        self.measurement_model = self._build_measurement_model(camera, dem_cfg)
        self.chi2_threshold = chi2_threshold(
            self.confidence_level, df=self.measurement_model.dim
        )
        self.null_table = self._load_null_table(m2)
        self.georef_context = self._build_georef(georef_cfg, camera)

    def evaluate(self, tracks: TrackDict) -> NISResult:
        """
        Audit every track and aggregate the physical scores.

        Parameters
        ----------
        tracks : TrackDict
            Tracks keyed by identifier, as produced by the trajectory parser.

        Returns
        -------
        NISResult
            Aggregate report with per-track detail.
        """
        track_results: Dict[int, TrackNISResult] = {}
        scores = []
        n_valid = 0

        for track_id, track in tracks.items():
            result = self._evaluate_track(track_id, track)
            track_results[track_id] = result
            scores.append(result.phys_score)
            if result.consistent:
                n_valid += 1

        return NISResult(
            phys_score=float(np.mean(scores)) if scores else 1.0,
            n_tracks=len(tracks),
            n_valid=n_valid,
            n_violations=len(tracks) - n_valid,
            chi2_threshold=self.chi2_threshold,
            filter_type=self.filter_type,
            residual_covariance_mode=self.residual_covariance_mode,
            track_results=track_results,
        )

    def evaluate_all_with_smoothed(
        self, tracks: TrackDict
    ) -> tuple[NISResult, Dict[int, Optional[SmootherResult]]]:
        """
        Audit every track and keep the smoothed trajectories.

        :meth:`evaluate` discards the RTS output once each score is computed.
        The confusion-matrix work (roadmap 4.12) needs it: the smoothed state at
        the first and last epoch is the anchor for the truncation
        extrapolation. This runs the same per-track pipeline and returns both
        the aggregate report and the smoothed result keyed by track identifier
        (``None`` where the track was skipped or the filter diverged).

        Parameters
        ----------
        tracks : TrackDict
            Tracks keyed by identifier.

        Returns
        -------
        tuple
            The :class:`NISResult` and a dict of
            :class:`~blast_mot.models.rts_smoother.SmootherResult` per track.
        """
        track_results: Dict[int, TrackNISResult] = {}
        smoothed_by_track: Dict[int, Optional[SmootherResult]] = {}
        scores = []
        n_valid = 0

        for track_id, track in tracks.items():
            result, smoothed = self._evaluate_track(
                track_id, track, return_smoothed=True
            )
            track_results[track_id] = result
            smoothed_by_track[track_id] = smoothed
            scores.append(result.phys_score)
            if result.consistent:
                n_valid += 1

        aggregate = NISResult(
            phys_score=float(np.mean(scores)) if scores else 1.0,
            n_tracks=len(tracks),
            n_valid=n_valid,
            n_violations=len(tracks) - n_valid,
            chi2_threshold=self.chi2_threshold,
            filter_type=self.filter_type,
            residual_covariance_mode=self.residual_covariance_mode,
            track_results=track_results,
        )
        return aggregate, smoothed_by_track

    def evaluate_track(
        self, track_id: int, track: Track
    ) -> tuple[TrackNISResult, Optional[SmootherResult]]:
        """
        Audit one track and return the smoothed trajectory alongside its verdict.

        The aggregate :meth:`evaluate` discards the smoothed state once the score
        is computed. Offline auditing tools need it: the smoothed position,
        velocity and drag coefficient at every epoch are what a human inspects
        when deciding whether a flagged track is a genuine false positive.

        Parameters
        ----------
        track_id : int
            Identifier of the track.
        track : Track
            Detections forming the track.

        Returns
        -------
        tuple
            The :class:`TrackNISResult` verdict and the
            :class:`~blast_mot.models.rts_smoother.SmootherResult`, which is
            ``None`` when the track was skipped or the filter diverged.
        """
        return self._evaluate_track(track_id, track, return_smoothed=True)

    def _evaluate_track(
        self, track_id: int, track: Track, return_smoothed: bool = False
    ) -> TrackNISResult | tuple[TrackNISResult, Optional[SmootherResult]]:
        def finish(
            result: TrackNISResult, smoothed: Optional[SmootherResult] = None
        ):
            return (result, smoothed) if return_smoothed else result

        n_frames = len(track)
        if n_frames < max(self.min_track_length, 3):
            return finish(
                self._skipped_result(
                    track_id, n_frames, f"Skipped (track length {n_frames} below minimum)"
                )
            )

        frame_ids = np.array([det.frame_id for det in track], dtype=float)
        times_s = (frame_ids - frame_ids[0]) * self.dt
        centroids_px = np.array([det.bbox.centroid for det in track], dtype=float)
        centroids_m = self._to_metric(centroids_px)

        init = self.initializer.estimate(times_s, centroids_m)
        velocity_ok = init.speed_m_s <= self.max_initial_velocity_ms

        try:
            smoothed_nis = self._run_pipeline(times_s, centroids_px, init)
        except (FilterDivergenceError, np.linalg.LinAlgError) as error:
            return finish(self._diverged_result(track_id, n_frames, init, str(error)))

        violation_rate = smoothed_nis.result.violation_rate
        phys_score = 0.0 if not velocity_ok else max(0.0, 1.0 - violation_rate)
        n_scored = int(smoothed_nis.result.nis.size)
        violation_count = int(smoothed_nis.result.violation_mask.sum())
        p_value = self._violation_p_value(n_scored, violation_count)
        p_static = stationary_p_value(centroids_px, self.measurement_noise_std_px)
        is_static = self.stationary_test and p_static > self.stationary_alpha
        consistent = self._is_consistent(velocity_ok, phys_score, p_value) and not is_static

        return finish(
            TrackNISResult(
                track_id=track_id,
                n_frames=n_frames,
                nis_values=smoothed_nis.result.nis,
                filtered_nis_values=smoothed_nis.filtered_nis,
                violation_mask=smoothed_nis.result.violation_mask,
                violation_rate=violation_rate,
                phys_score=phys_score,
                velocity_bound_ok=velocity_ok,
                initial_velocity_m_s=init.velocity_m_s,
                initial_outlier_rate=init.outlier_rate,
                estimated_beta=smoothed_nis.estimated_beta,
                mean_nis=smoothed_nis.result.mean_nis,
                n_regularized=smoothed_nis.result.n_regularized,
                detail=self._describe(
                    velocity_ok, init.speed_m_s, violation_rate, consistent, p_value,
                    is_static, p_static,
                ),
                violation_count=violation_count,
                violation_p_value=p_value,
                consistent=consistent,
                stationary_p_value=p_static,
                is_stationary=is_static,
            ),
            smoothed_nis.smoothed,
        )

    def _run_pipeline(
        self,
        times_s: np.ndarray,
        centroids_px: np.ndarray,
        init: RobustInitialization,
    ) -> "_PipelineOutput":
        adapter = (
            AdaptiveStateNoiseCompensator(self.noise_adapter_config)
            if self.noise_adapter_config is not None
            else None
        )
        constructor = (
            SigmaPointKalmanFilter.unscented
            if self.filter_type == "ukf"
            else SigmaPointKalmanFilter.cubature
        )
        kwargs = dict(
            dynamics_config=self.dynamics_config,
            accel_psd=self.accel_psd,
            beta_psd=self.beta_psd,
            noise_adapter=adapter,
            max_substep_s=self.dt,
        )
        if self.filter_type == "ukf":
            kwargs.update(
                alpha=float(self.ukf_params.get("alpha", 1e-3)),
                beta_ut=float(self.ukf_params.get("beta", 2.0)),
                kappa=float(self.ukf_params.get("kappa", 0.0)),
            )
        kalman = constructor(self.measurement_model, **kwargs)

        x0 = build_initial_state(
            init.position_m, init.velocity_m_s, self.beta_prior, self.dynamics_config
        )
        P0 = init.initial_covariance(
            n_states=5, beta_var=self.beta_prior_var
        )
        history = kalman.filter(times_s, centroids_px, x0, P0)
        smoothed = rts_smooth(history)
        result = compute_smoothed_nis(
            centroids_px,
            smoothed,
            self.measurement_model,
            self.confidence_level,
            self.residual_covariance_mode,
        )
        return _PipelineOutput(
            result=result,
            filtered_nis=history.filtered_nis,
            estimated_beta=float(np.median(smoothed.beta(self.dynamics_config))),
            smoothed=smoothed,
        )

    def _diverged_result(
        self,
        track_id: int,
        n_frames: int,
        init: RobustInitialization,
        reason: str,
    ) -> TrackNISResult:
        """
        Score a track whose filter diverged as a maximal physical violation.

        Divergence means no admissible drag coefficient reconciles the observed
        motion with ballistic dynamics, which is the strongest possible evidence
        against the track. Returning a neutral score here would let the most
        obviously broken trajectories pass the audit.
        """
        empty = np.array([], dtype=float)
        return TrackNISResult(
            track_id=track_id,
            n_frames=n_frames,
            nis_values=empty,
            filtered_nis_values=empty,
            violation_mask=np.array([], dtype=bool),
            violation_rate=1.0,
            phys_score=0.0,
            velocity_bound_ok=init.speed_m_s <= self.max_initial_velocity_ms,
            initial_velocity_m_s=init.velocity_m_s,
            initial_outlier_rate=init.outlier_rate,
            detail=f"Filter diverged, no ballistic solution exists ({reason})",
            violation_p_value=0.0,
            consistent=False,
        )

    def _skipped_result(
        self, track_id: int, n_frames: int, detail: str
    ) -> TrackNISResult:
        empty = np.array([], dtype=float)
        return TrackNISResult(
            track_id=track_id,
            n_frames=n_frames,
            nis_values=empty,
            filtered_nis_values=empty,
            violation_mask=np.array([], dtype=bool),
            violation_rate=0.0,
            phys_score=1.0,
            velocity_bound_ok=True,
            detail=detail,
        )

    def _describe(
        self,
        velocity_ok: bool,
        speed: float,
        violation_rate: float,
        consistent: bool,
        p_value: float,
        is_static: bool = False,
        p_static: float = 0.0,
    ) -> str:
        if is_static:
            return f"Static: no resolvable motion (p_stationary={p_static:.3g})"
        if not velocity_ok:
            return (
                f"Velocity limit exceeded (v0={speed:.1f} m/s > "
                f"max {self.max_initial_velocity_ms:.1f} m/s)"
            )
        stats = f"smoothed violation_rate={violation_rate:.3f}, p={p_value:.3g}"
        if consistent:
            return f"Valid ({stats})"
        return f"Excessive smoothed NIS violations ({stats})"

    def _load_null_table(self, m2: dict) -> Optional[NullViolationTable]:
        """
        The length-aware null table, if configured and built for this confidence.

        ``module2_nis.null_table_json`` overrides the table shipped next to the
        default configuration; ``null`` disables it (binomial p-values only). A
        table built at another per-epoch confidence level describes a different
        count and is ignored.
        """
        path = m2.get("null_table_json", DEFAULT_NULL_TABLE_PATH)
        table = load_null_table(path)
        if table is None:
            return None
        if abs(table.confidence_level - self.confidence_level) > 1e-9:
            return None
        return table

    def _violation_p_value(self, n_scored: int, count: int) -> float:
        if self.null_table is not None:
            return self.null_table.p_value(n_scored, count)
        return binomial_p_value(n_scored, count, 1.0 - self.confidence_level)

    def _is_consistent(
        self, velocity_ok: bool, phys_score: float, p_value: float
    ) -> bool:
        if not velocity_ok:
            return False
        if self.violation_test == "count_pvalue":
            return p_value > self.violation_alpha
        return phys_score > (1.0 - self.violation_rate_threshold)

    def _build_initializer(self, m2: dict):
        window = int(m2.get("init_window", 10))
        kind = str(m2.get("init_estimator", "theil_sen")).lower()
        if kind in ("theil_sen", "theilsen"):
            return TheilSenInitializer(
                window=window,
                outlier_rejection_sigma=float(m2.get("init_outlier_sigma", 3.0)),
            )
        if kind == "tempsac":
            return TempsacInitializer(
                window=window,
                residual_threshold_m=float(
                    m2.get("init_residual_threshold_m", 0.5)
                ),
                n_iterations=int(m2.get("init_iterations", 64)),
            )
        raise ValueError(
            f"init_estimator must be 'theil_sen' or 'tempsac', got {kind!r}"
        )

    def _build_asnc_config(self, m2: dict) -> Optional[ASNCConfig]:
        asnc = m2.get("adaptive_noise", {})
        if not asnc.get("enabled", True):
            return None
        return ASNCConfig(
            initial_beta_psd=float(asnc.get("initial_beta_psd", self.beta_psd)),
            min_beta_psd=float(asnc.get("min_beta_psd", 1e-8)),
            max_beta_psd=float(asnc.get("max_beta_psd", 1e-1)),
            window=int(asnc.get("window", 15)),
            adaptation_rate=float(asnc.get("adaptation_rate", 0.10)),
            prior_pull=float(asnc.get("prior_pull", 0.05)),
            warmup=int(asnc.get("warmup", 5)),
        )

    def _build_measurement_model(
        self, camera: dict, dem_cfg: dict
    ) -> MeasurementModel:
        if not dem_cfg.get("enabled", False):
            if self._use_oblique(camera):
                return ObliqueProjectionMeasurement(
                    altitude_agl_m=float(camera["altitude_agl_m"]),
                    off_nadir_deg=off_nadir_angle_deg(camera["gimbal_pitch_deg"]),
                    focal_length_px=float(camera["focal_length_px"]),
                    focal_length_y_px=camera.get("focal_length_y_px"),
                    principal_point_px=tuple(
                        camera.get("principal_point_px", (0.0, 0.0))
                    ),
                    noise_std_px=self.measurement_noise_std_px,
                )
            return ConstantGSDMeasurement(
                gsd_m_per_px=self.gsd,
                noise_std_px=self.measurement_noise_std_px,
            )

        geotiff_path = dem_cfg.get("geotiff_path")
        dem = (
            load_geotiff_dem(geotiff_path)
            if geotiff_path
            else FlatDEM(float(dem_cfg.get("flat_elevation_m", 0.0)))
        )
        return DEMProjectionMeasurement(
            dem=dem,
            flight_altitude_m=float(camera.get("altitude_agl_m", 120.0)),
            focal_length_mm=float(camera.get("focal_length_mm", 24.0)),
            pixel_pitch_um=float(camera.get("pixel_pitch_um", 6.4)),
            focal_length_px=(
                float(camera["focal_length_px"])
                if camera.get("focal_length_px")
                else None
            ),
            noise_std_px=self.measurement_noise_std_px,
            object_height_m=float(dem_cfg.get("object_height_m", 0.0)),
        )

    def _build_georef(self, georef_cfg: dict, camera: dict):
        """
        Assemble the :class:`GeorefContext` for the 3-D forward extrapolation.

        Returns ``None`` unless ``config['georef']['enabled']`` is true. The pose,
        intrinsics, DEM path and blast point come from a ``georef_json`` written
        by ``scripts/build_georef.py`` (preferred), or from inline keys.
        """
        import json
        from pathlib import Path

        if not georef_cfg.get("enabled", False):
            return None

        src = dict(georef_cfg)
        gj = georef_cfg.get("georef_json")
        if gj:
            doc = json.loads(Path(gj).read_text())
            cam = doc["camera"]
            src.setdefault("camera_matrix", cam["camera_matrix"])
            src.setdefault("rotation_world_from_cam", cam["rotation_world_from_cam"])
            src.setdefault("camera_position_m", cam["position_m"])
            src.setdefault("image_size_px", cam.get("image_size_px"))
            src.setdefault("dem_geotiff_path", doc["source"].get("dem"))
            src.setdefault("blast_point_m", doc.get("blast_point_m"))
            src.setdefault("delta_m", doc.get("datum", {}).get("delta_m", 0.0))

        image_size = src.get("image_size_px") or (
            float(camera.get("image_width_px", 3840)),
            float(camera.get("image_height_px", 2160)),
        )
        K = np.asarray(
            src.get("camera_matrix")
            or [
                [float(camera["focal_length_px"]), 0.0,
                 float(camera.get("principal_point_px", (0.0, 0.0))[0])],
                [0.0, float(camera.get("focal_length_y_px", camera["focal_length_px"])),
                 float(camera.get("principal_point_px", (0.0, 0.0))[1])],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        cam_obj = GeoreferencedCamera(
            K=K,
            rotation_world_from_cam=np.asarray(
                src["rotation_world_from_cam"], dtype=float
            ),
            position_world_m=np.asarray(src["camera_position_m"], dtype=float),
            image_size_px=tuple(image_size),
        )

        dem_path = src.get("dem_geotiff_path")
        world_dem = (
            load_geotiff_dem(dem_path)
            if dem_path
            else FlatDEM(float(src.get("flat_elevation_m", 0.0)))
        )
        delta = float(src.get("delta_m", 0.0))
        if delta:
            world_dem = ShiftedDEM(world_dem, delta)

        blast_point = src.get("blast_point_m")
        if blast_point is None:
            raise ValueError(
                "georef needs blast_point_m (build it with scripts/build_georef.py)"
            )

        cfg3d = Ballistic3DConfig(
            gravity_m_s2=float(src.get("gravity_m_s2", 9.80665)),
            gravity_dir_world=tuple(src.get("gravity_dir_world", (0.0, 0.0, -1.0))),
        )

        # launch-region prior of the anchored fit: a calibrated file's pooled
        # prior ("all"), inline keys, or the module defaults
        origin_mode = str(src.get("origin_mode", "free"))
        origin_prior = None
        if origin_mode == "anchored":
            from blast_mot.models.ballistic_3d_anchored import OriginPrior

            priors_json = src.get("origin_priors_json")
            if priors_json:
                pdoc = json.loads(Path(priors_json).read_text())
                origin_prior = OriginPrior.from_dict(pdoc["all"]["prior"])
            elif src.get("origin_prior"):
                origin_prior = OriginPrior.from_dict(src["origin_prior"])

        return GeorefContext(
            camera=cam_obj,
            dem=world_dem,
            blast_point_world_m=np.asarray(blast_point, dtype=float),
            config_3d=cfg3d,
            beta_prior=self.beta_prior,
            beta_prior_log_var=float(src.get("beta_prior_log_var", 1.0)),
            noise_std_px=self.measurement_noise_std_px,
            sigma_blast_m=float(src.get("sigma_blast_m", 5.0)),
            delta_m=delta,
            origin_mode=origin_mode,
            origin_prior=origin_prior,
        )

    @staticmethod
    def _use_oblique(camera: dict) -> bool:
        """
        Decide whether the projection needs the oblique model.

        ``camera.projection_model`` selects it explicitly; the default ``auto``
        derives the answer from this video's own gimbal attitude, so footage
        shot at a different angle is handled correctly without reconfiguration.
        A nadir camera keeps the constant-GSD model, which the oblique one
        reduces to exactly at zero tilt anyway.
        """
        mode = str(camera.get("projection_model", "auto")).lower()
        if mode not in ("auto", "constant", "oblique"):
            raise ValueError(
                "camera.projection_model must be auto, constant or oblique; "
                f"got {mode!r}"
            )
        if mode == "constant":
            return False

        pitch = camera.get("gimbal_pitch_deg")
        if pitch is None:
            if mode == "oblique":
                raise ValueError(
                    "projection_model 'oblique' needs camera.gimbal_pitch_deg"
                )
            return False
        if camera.get("altitude_agl_m") is None or camera.get("focal_length_px") is None:
            if mode == "oblique":
                raise ValueError(
                    "projection_model 'oblique' needs camera.altitude_agl_m and "
                    "camera.focal_length_px"
                )
            return False
        if mode == "oblique":
            return True
        return abs(off_nadir_angle_deg(pitch)) > float(
            camera.get("nadir_tolerance_deg", 2.0)
        )

    def _to_metric(self, centroids_px: np.ndarray) -> np.ndarray:
        """
        Convert pixel centroids to the metric frame the dynamics live in.

        Scaling by a single GSD is the nadir special case. Under obliquity the
        map is projective, so the measurement model is asked to invert itself
        when it knows how; doing the multiplication here regardless would
        reintroduce the flat-nadir assumption behind the model's back.
        """
        backproject = getattr(self.measurement_model, "backproject", None)
        if backproject is not None:
            return backproject(centroids_px)
        return centroids_px * self.gsd

    @staticmethod
    def _gravity_plane(camera: dict) -> Tuple[float, float]:
        """
        In-plane gravity for this video, in m/s^2.

        Taken verbatim from ``camera.gravity_plane_m_s2`` when given, otherwise
        derived from ``camera.gimbal_pitch_deg``. Absent both, it falls back to
        ``(0.0, 0.0)``: the nadir assumption, exact only for footage shot
        straight down. See ``blast_mot.utils.camera_geometry``.
        """
        explicit = camera.get("gravity_plane_m_s2")
        if explicit is not None:
            g_u, g_v = explicit
            return (float(g_u), float(g_v))

        pitch = camera.get("gimbal_pitch_deg")
        if pitch is None:
            return (0.0, 0.0)
        return gravity_in_image_plane(
            float(pitch), camera.get("gravity_direction_deg")
        )

    @staticmethod
    def _nominal_beta(blast: dict) -> float:
        area = float(blast.get("fragment_area_m2", 0.01))
        mass = float(blast.get("fragment_mass_kg", 0.5))
        return (
            0.5
            * float(blast.get("air_density_kg_m3", 1.225))
            * float(blast.get("drag_coefficient", 0.47))
            * area
            / max(mass, 1e-9)
        )


@dataclass(frozen=True)
class _PipelineOutput:
    """Internal bundle carrying the three pipeline products of one track."""

    result: SmoothedNISResult
    filtered_nis: np.ndarray
    estimated_beta: float
    smoothed: SmootherResult
