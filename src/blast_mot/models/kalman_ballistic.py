from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Optional

from blast_mot.models.ballistic_model import (
    BallisticConfig,
    ballistic_transition,
    ballistic_jacobian,
    estimate_initial_velocity
)

# ─────────────────────────────────────────────────────────────────────────────
# EKF STATE
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EKFState:
    """
    Represents the state of the Extended Kalman Filter.
    """
    x: np.ndarray          # State [px, py, vx, vy] (4,)
    P: np.ndarray          # Covariance (4, 4)
    nis: float = 0.0       # Most recent NIS value
    innovation: Optional[np.ndarray] = None  # Most recent innovation vector (2,)

# ─────────────────────────────────────────────────────────────────────────────
# BALLISTIC EKF
# ─────────────────────────────────────────────────────────────────────────────

class BallisticEKF:
    """
    Extended Kalman Filter for validating ballistic trajectories.
    """
    
    def __init__(self, config: BallisticConfig, process_noise_q: float = 0.1,
                 measurement_noise_r: float = 0.5, dt: float = 1/60):
        """
        Initialize EKF with ballistic model and noise parameters.
        
        Parameters
        ----------
        config : BallisticConfig
            The physical parameters of the ballistic model.
        process_noise_q : float, optional
            Variance scalar for the process noise Q.
        measurement_noise_r : float, optional
            Variance scalar for the measurement noise R.
        dt : float, optional
            Time step between updates.
        """
        self.config = config
        self.dt = dt
        self.Q = np.eye(4) * process_noise_q
        self.R = np.eye(2) * measurement_noise_r
        self.H = np.array([[1.0, 0.0, 0.0, 0.0],
                           [0.0, 1.0, 0.0, 0.0]], dtype=float)
        self.state: Optional[EKFState] = None
    
    def initialize(self, position_m: np.ndarray, velocity_m_s: np.ndarray) -> None:
        """
        Set initial state from first observation + estimated velocity.
        
        Parameters
        ----------
        position_m : np.ndarray
            Initial position [px, py].
        velocity_m_s : np.ndarray
            Initial estimated velocity [vx, vy].
        """
        x0 = np.array([position_m[0], position_m[1], velocity_m_s[0], velocity_m_s[1]], dtype=float)
        P0 = np.eye(4) * 10.0
        self.state = EKFState(x=x0, P=P0)
    
    def predict(self) -> None:
        """
        EKF predict step using ballistic model.
        """
        if self.state is None:
            raise RuntimeError("EKF is not initialized.")
            
        x_prior = ballistic_transition(self.state.x, self.dt, self.config)
        F = ballistic_jacobian(self.state.x, self.dt, self.config)
        
        P_prior = F @ self.state.P @ F.T + self.Q
        
        self.state.x = x_prior
        self.state.P = P_prior
    
    def update(self, observation_m: np.ndarray) -> float:
        """
        EKF update step. Returns NIS value.
        
        Parameters
        ----------
        observation_m : np.ndarray
            The measured position [px, py].
            
        Returns
        -------
        float
            The Normalized Innovation Squared (NIS).
        """
        if self.state is None:
            raise RuntimeError("EKF is not initialized.")
            
        innovation = observation_m - (self.H @ self.state.x)
        S = self.H @ self.state.P @ self.H.T + self.R
        
        # Use solve for K = P @ H^T @ S^-1 => K = (P @ H.T) @ S^-1 => S^T @ K^T = (P @ H^T)^T
        K = self.state.P @ self.H.T @ np.linalg.solve(S, np.eye(S.shape[0]))
        
        x_post = self.state.x + K @ innovation
        I = np.eye(self.state.P.shape[0])
        P_post = (I - K @ self.H) @ self.state.P
        
        nis = float(innovation.T @ np.linalg.solve(S, innovation))
        
        self.state.x = x_post
        self.state.P = P_post
        self.state.nis = nis
        self.state.innovation = innovation
        
        return nis
    
    def predict_and_update(self, observation_m: np.ndarray) -> float:
        """
        Convenience: predict then update, return NIS.
        
        Parameters
        ----------
        observation_m : np.ndarray
            The measured position [px, py].
            
        Returns
        -------
        float
            The Normalized Innovation Squared (NIS).
        """
        self.predict()
        return self.update(observation_m)
    
    def process_trajectory(self, positions_m: np.ndarray) -> np.ndarray:
        """
        Process a full trajectory. Returns array of NIS values (length N-1).
        
        1. Initialize from first 2-3 positions
        2. For each subsequent position, predict_and_update
        3. Return NIS array
        
        Parameters
        ----------
        positions_m : np.ndarray
            Array of shape (N, 2) containing position measurements.
            
        Returns
        -------
        np.ndarray
            Array of NIS values computed at each step.
        """
        N = len(positions_m)
        if N < 2:
            return np.array([], dtype=float)
            
        # Initialize
        v0 = estimate_initial_velocity(positions_m, self.dt, n_frames=3)
        self.initialize(positions_m[0], v0)
        
        nis_values = []
        for i in range(1, N):
            nis = self.predict_and_update(positions_m[i])
            nis_values.append(nis)
            
        return np.array(nis_values, dtype=float)
