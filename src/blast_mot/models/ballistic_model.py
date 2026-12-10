from __future__ import annotations

import numpy as np
from dataclasses import dataclass

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BallisticConfig:
    """
    Configuration parameters for the 2D flyrock ballistic model.
    """
    drag_coefficient: float = 0.47    # Cd
    fragment_area_m2: float = 0.01    # A (frontal area)
    fragment_mass_kg: float = 0.5     # m
    air_density_kg_m3: float = 1.225  # rho_air
    gravity_ms2: float = 9.81         # g (not used in 2D nadir but stored)
    max_initial_velocity_ms: float = 150.0  # upper bound on v0

    @property
    def am_ratio(self) -> float:
        """Area-to-mass ratio A/m in m²/kg."""
        return self.fragment_area_m2 / self.fragment_mass_kg

    @property  
    def drag_factor(self) -> float:
        """Pre-computed (1/2) * rho * Cd * (A/m)."""
        return 0.5 * self.air_density_kg_m3 * self.drag_coefficient * self.am_ratio

# ─────────────────────────────────────────────────────────────────────────────
# CORE BALLISTIC FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def ballistic_derivatives(state: np.ndarray, config: BallisticConfig) -> np.ndarray:
    """
    Compute dx/dt for the ballistic model. 
    
    Parameters
    ----------
    state : np.ndarray
        The current state vector [px, py, vx, vy].
    config : BallisticConfig
        The configuration for the ballistic model.
        
    Returns
    -------
    np.ndarray
        The derivative of the state vector [vx, vy, ax, ay].
    """
    vx = state[2]
    vy = state[3]
    speed = np.sqrt(vx**2 + vy**2)
    
    drag = config.drag_factor
    ax = -drag * speed * vx
    ay = -drag * speed * vy
    
    return np.array([vx, vy, ax, ay], dtype=float)

def ballistic_transition(state: np.ndarray, dt: float, config: BallisticConfig) -> np.ndarray:
    """
    Propagate state forward by dt using 4th-order Runge-Kutta (RK4).
    
    Parameters
    ----------
    state : np.ndarray
        The initial state vector [px, py, vx, vy].
    dt : float
        The time step in seconds.
    config : BallisticConfig
        The configuration for the ballistic model.
        
    Returns
    -------
    np.ndarray
        The new state vector after time dt.
    """
    k1 = ballistic_derivatives(state, config)
    k2 = ballistic_derivatives(state + 0.5 * dt * k1, config)
    k3 = ballistic_derivatives(state + 0.5 * dt * k2, config)
    k4 = ballistic_derivatives(state + dt * k3, config)
    
    return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

def ballistic_jacobian(state: np.ndarray, dt: float, config: BallisticConfig) -> np.ndarray:
    """
    Compute the 4x4 Jacobian F = df/dx for EKF linearization.
    
    Use finite differences for robustness:
    F[i,j] = (f(x + eps*e_j, dt) - f(x - eps*e_j, dt)) / (2*eps)
    where eps = 1e-7
    
    Parameters
    ----------
    state : np.ndarray
        The current state vector [px, py, vx, vy].
    dt : float
        The time step in seconds.
    config : BallisticConfig
        The configuration for the ballistic model.
        
    Returns
    -------
    np.ndarray
        The 4x4 Jacobian matrix.
    """
    eps = 1e-7
    n_states = len(state)
    F = np.zeros((n_states, n_states), dtype=float)
    
    for j in range(n_states):
        e_j = np.zeros(n_states)
        e_j[j] = 1.0
        
        state_plus = state + eps * e_j
        state_minus = state - eps * e_j
        
        f_plus = ballistic_transition(state_plus, dt, config)
        f_minus = ballistic_transition(state_minus, dt, config)
        
        F[:, j] = (f_plus - f_minus) / (2 * eps)
        
    return F

# ─────────────────────────────────────────────────────────────────────────────
# UTILITY FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def estimate_initial_velocity(positions_m: np.ndarray, dt: float, n_frames: int = 3) -> np.ndarray:
    """
    Estimate initial velocity [vx, vy] from the first n_frames positions.
    Uses simple finite differences on the first few positions.
    
    Parameters
    ----------
    positions_m : np.ndarray
        Array of positions with shape (N, 2).
    dt : float
        The time step in seconds between frames.
    n_frames : int, optional
        The number of frames to use for estimation. Default is 3.
        
    Returns
    -------
    np.ndarray
        The estimated initial velocity [vx, vy].
    """
    N = len(positions_m)
    limit = min(n_frames, N)
    if limit < 2:
        return np.zeros(2, dtype=float)
        
    velocities = []
    for i in range(1, limit):
        v = (positions_m[i] - positions_m[i-1]) / dt
        velocities.append(v)
        
    return np.mean(velocities, axis=0)

def check_velocity_bound(velocity_ms: np.ndarray, max_velocity_ms: float) -> bool:
    """
    Return True if ||velocity|| <= max_velocity. False = violation.
    
    Parameters
    ----------
    velocity_ms : np.ndarray
        The velocity vector [vx, vy].
    max_velocity_ms : float
        The maximum allowed velocity magnitude.
        
    Returns
    -------
    bool
        True if the velocity magnitude is within bounds, False otherwise.
    """
    speed = np.sqrt(np.sum(velocity_ms**2))
    return bool(speed <= max_velocity_ms)
