"""
blast_mot.models
----------------
Physical and statistical models backing the Module 2 physical validation.

Estimation stack
----------------
``robust_init``          Theil-Sen and TEMPSAC launch-state estimators
``augmented_dynamics``   Five-dimensional dynamics with estimated drag, RK4
``sigma_points``         Unscented and spherical-radial cubature rules
``measurement_models``   Constant-GSD projection onto the image plane
``nonlinear_filters``    UKF and CKF over the augmented state
``adaptive_noise``       Covariance matching on the drag process noise
``rts_smoother``         Non-causal Rauch-Tung-Striebel backward pass

``ballistic_model`` and ``kalman_ballistic`` hold the legacy four-dimensional
constant-drag EKF, retained for the filtered-versus-smoothed comparison and for
backward compatibility of the public facade.
"""

from blast_mot.models.adaptive_noise import (
    ASNCConfig,
    AdaptiveStateNoiseCompensator,
)
from blast_mot.models.augmented_dynamics import (
    STATE_DIM,
    AugmentedDynamicsConfig,
    augmented_derivatives,
    augmented_jacobian_continuous,
    augmented_jacobian_discrete,
    build_initial_state,
    decode_beta,
    encode_beta,
    process_noise_covariance,
    rk4_step,
)
from blast_mot.models.measurement_models import (
    ConstantGSDMeasurement,
    MeasurementModel,
)
from blast_mot.models.nonlinear_filters import (
    FilterDivergenceError,
    FilterEpoch,
    FilterHistory,
    SigmaPointKalmanFilter,
)
from blast_mot.models.robust_init import (
    RobustInitialization,
    TempsacInitializer,
    TheilSenInitializer,
    theil_sen_velocity,
)
from blast_mot.models.rts_smoother import SmootherResult, rts_smooth
from blast_mot.models.sigma_points import (
    MerweScaledSigmaPoints,
    SphericalRadialCubaturePoints,
    matrix_square_root,
)

__all__ = [
    "STATE_DIM",
    "AugmentedDynamicsConfig",
    "augmented_derivatives",
    "augmented_jacobian_continuous",
    "augmented_jacobian_discrete",
    "build_initial_state",
    "decode_beta",
    "encode_beta",
    "process_noise_covariance",
    "rk4_step",
    "RobustInitialization",
    "TheilSenInitializer",
    "TempsacInitializer",
    "theil_sen_velocity",
    "MerweScaledSigmaPoints",
    "SphericalRadialCubaturePoints",
    "matrix_square_root",
    "MeasurementModel",
    "ConstantGSDMeasurement",
    "SigmaPointKalmanFilter",
    "FilterEpoch",
    "FilterHistory",
    "FilterDivergenceError",
    "ASNCConfig",
    "AdaptiveStateNoiseCompensator",
    "SmootherResult",
    "rts_smooth",
]
