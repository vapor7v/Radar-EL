"""
2D CA-CFAR Detector Module
Implements Cell-Averaging Constant False Alarm Rate detection for radar systems.
"""

import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class CFARParams:
    """Parameters for CFAR detector configuration."""
    guard_cells: Tuple[int, int] = (2, 2)  # (range, doppler)
    training_cells: Tuple[int, int] = (4, 4)  # (range, doppler)
    pfa: float = 1e-4  # Probability of false alarm
    threshold_factor: Optional[float] = None  # If None, calculated from pfa


class CFARDetector2D:
    """
    Two-Dimensional Cell-Averaging CFAR Detector.
    
    The CA-CFAR algorithm estimates the noise level from training cells
    surrounding the cell under test (CUT) and sets an adaptive threshold
    to maintain a constant false alarm rate.
    
    Window Structure:
    ┌─────────────────────────────────────┐
    │         Training Cells              │
    │  ┌───────────────────────────────┐  │
    │  │         Guard Cells           │  │
    │  │  ┌───────────────────────┐    │  │
    │  │  │   Cell Under Test     │    │  │
    │  │  └───────────────────────┘    │  │
    │  └───────────────────────────────┘  │
    └─────────────────────────────────────┘
    """
    
    def __init__(self, params: Optional[CFARParams] = None):
        """
        Initialize CFAR detector.
        
        Parameters
        ----------
        params : CFARParams, optional
            CFAR configuration parameters
        """
        self.params = params or CFARParams()
        
        # Calculate threshold factor if not provided
        if self.params.threshold_factor is None:
            self.params.threshold_factor = self._calculate_threshold_factor()
    
    def _calculate_threshold_factor(self) -> float:
        """
        Calculate threshold factor (alpha) from desired Pfa.
        
        For CA-CFAR with N training cells and desired Pfa:
        alpha = N * (Pfa^(-1/N) - 1)
        
        Returns
        -------
        float
            Threshold multiplier alpha
        """
        N = self._get_num_training_cells()
        pfa = self.params.pfa
        
        # Handle edge cases
        if N <= 0:
            return 10.0
        
        alpha = N * (pfa ** (-1/N) - 1)
        return alpha
    
    def _get_num_training_cells(self) -> int:
        """Calculate number of training cells in the window."""
        guard_r, guard_d = self.params.guard_cells
        train_r, train_d = self.params.training_cells
        
        # Total window size
        total_r = 2 * (guard_r + train_r) + 1
        total_d = 2 * (guard_d + train_d) + 1
        
        # Guard window size (including CUT)
        guard_window_r = 2 * guard_r + 1
        guard_window_d = 2 * guard_d + 1
        
        # Number of training cells
        n_training = (total_r * total_d) - (guard_window_r * guard_window_d)
        
        return n_training
    
    def _create_cfar_mask(self) -> np.ndarray:
        """
        Create a binary mask for the CFAR window.
        
        Returns
        -------
        np.ndarray
            2D mask where 1 = training cell, 0 = guard/CUT
        """
        guard_r, guard_d = self.params.guard_cells
        train_r, train_d = self.params.training_cells
        
        # Total window dimensions
        window_r = 2 * (guard_r + train_r) + 1
        window_d = 2 * (guard_d + train_d) + 1
        
        # Initialize mask with ones (all training cells)
        mask = np.ones((window_r, window_d))
        
        # Set guard cells and CUT to zero
        center_r = guard_r + train_r
        center_d = guard_d + train_d
        
        mask[center_r - guard_r:center_r + guard_r + 1,
             center_d - guard_d:center_d + guard_d + 1] = 0
        
        return mask
    
    def estimate_noise_level(self, data: np.ndarray) -> np.ndarray:
        """
        Estimate noise level for each cell using training cells.
        
        Uses 2D convolution with the CFAR mask to efficiently
        compute the average of training cells.
        
        Parameters
        ----------
        data : np.ndarray
            Input Range-Doppler map (power values)
            
        Returns
        -------
        np.ndarray
            Estimated noise level for each cell
        """
        from scipy.ndimage import convolve
        
        mask = self._create_cfar_mask()
        n_training = np.sum(mask)
        
        # Normalize mask for averaging
        mask_normalized = mask / n_training
        
        # Convolve to get noise estimate
        noise_estimate = convolve(data, mask_normalized, mode='constant', cval=0)
        
        return noise_estimate
    
    def compute_threshold(self, noise_estimate: np.ndarray) -> np.ndarray:
        """
        Compute adaptive threshold from noise estimate.
        
        Parameters
        ----------
        noise_estimate : np.ndarray
            Estimated noise level for each cell
            
        Returns
        -------
        np.ndarray
            Adaptive threshold for each cell
        """
        return self.params.threshold_factor * noise_estimate
    
    def detect(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Perform CFAR detection on the input data.
        
        Parameters
        ----------
        data : np.ndarray
            Input Range-Doppler map (power values)
            
        Returns
        -------
        tuple
            (detection_map, threshold_map, noise_estimate)
            - detection_map: Binary array of detections
            - threshold_map: Adaptive threshold values
            - noise_estimate: Estimated noise levels
        """
        # Estimate noise level
        noise_estimate = self.estimate_noise_level(data)
        
        # Compute threshold
        threshold = self.compute_threshold(noise_estimate)
        
        # Compare data to threshold
        detection_map = data > threshold
        
        # Handle edge effects - don't detect at edges where window doesn't fit
        guard_r, guard_d = self.params.guard_cells
        train_r, train_d = self.params.training_cells
        edge_r = guard_r + train_r
        edge_d = guard_d + train_d
        
        detection_map[:edge_r, :] = False
        detection_map[-edge_r:, :] = False
        detection_map[:, :edge_d] = False
        detection_map[:, -edge_d:] = False
        
        return detection_map, threshold, noise_estimate
    
    def get_detection_coordinates(self, detection_map: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get coordinates of all detections.
        
        Parameters
        ----------
        detection_map : np.ndarray
            Binary detection map
            
        Returns
        -------
        tuple
            (range_indices, doppler_indices)
        """
        return np.where(detection_map)
    
    def cluster_detections(self, detection_map: np.ndarray, 
                           min_distance: int = 3) -> list:
        """
        Cluster nearby detections into single targets.
        
        Parameters
        ----------
        detection_map : np.ndarray
            Binary detection map
        min_distance : int
            Minimum distance to consider detections as separate targets
            
        Returns
        -------
        list
            List of (range_bin, doppler_bin) for each clustered target
        """
        from scipy.ndimage import label, center_of_mass
        
        # Label connected components
        labeled, num_features = label(detection_map)
        
        # Get centroid of each cluster
        if num_features > 0:
            centroids = center_of_mass(detection_map, labeled, 
                                       range(1, num_features + 1))
            return [(int(c[0]), int(c[1])) for c in centroids]
        
        return []


class CFARDetectorGOCA(CFARDetector2D):
    """
    Greatest-Of Cell-Averaging CFAR Detector.
    
    Uses the maximum of leading and lagging window averages.
    More robust in clutter edge environments.
    """
    
    def estimate_noise_level(self, data: np.ndarray) -> np.ndarray:
        """
        Estimate noise using GO-CFAR (greatest of leading/lagging).
        """
        from scipy.ndimage import convolve
        
        guard_r, guard_d = self.params.guard_cells
        train_r, train_d = self.params.training_cells
        
        # Create leading and lagging masks
        full_mask = self._create_cfar_mask()
        center_r = guard_r + train_r
        center_d = guard_d + train_d
        
        # Leading cells (before CUT in range)
        lead_mask = np.zeros_like(full_mask)
        lead_mask[:center_r - guard_r, :] = full_mask[:center_r - guard_r, :]
        
        # Lagging cells (after CUT in range)
        lag_mask = np.zeros_like(full_mask)
        lag_mask[center_r + guard_r + 1:, :] = full_mask[center_r + guard_r + 1:, :]
        
        # Normalize masks
        n_lead = np.sum(lead_mask)
        n_lag = np.sum(lag_mask)
        
        if n_lead > 0:
            lead_mask = lead_mask / n_lead
        if n_lag > 0:
            lag_mask = lag_mask / n_lag
        
        # Compute leading and lagging estimates
        lead_estimate = convolve(data, lead_mask, mode='constant', cval=0)
        lag_estimate = convolve(data, lag_mask, mode='constant', cval=0)
        
        # Take maximum (GO-CFAR)
        return np.maximum(lead_estimate, lag_estimate)


class CFARDetectorSOCA(CFARDetector2D):
    """
    Smallest-Of Cell-Averaging CFAR Detector.
    
    Uses the minimum of leading and lagging window averages.
    Better detection at clutter edges but higher false alarms.
    """
    
    def estimate_noise_level(self, data: np.ndarray) -> np.ndarray:
        """
        Estimate noise using SO-CFAR (smallest of leading/lagging).
        """
        from scipy.ndimage import convolve
        
        guard_r, guard_d = self.params.guard_cells
        train_r, train_d = self.params.training_cells
        
        # Create leading and lagging masks
        full_mask = self._create_cfar_mask()
        center_r = guard_r + train_r
        center_d = guard_d + train_d
        
        # Leading cells
        lead_mask = np.zeros_like(full_mask)
        lead_mask[:center_r - guard_r, :] = full_mask[:center_r - guard_r, :]
        
        # Lagging cells
        lag_mask = np.zeros_like(full_mask)
        lag_mask[center_r + guard_r + 1:, :] = full_mask[center_r + guard_r + 1:, :]
        
        # Normalize
        n_lead = np.sum(lead_mask)
        n_lag = np.sum(lag_mask)
        
        if n_lead > 0:
            lead_mask = lead_mask / n_lead
        if n_lag > 0:
            lag_mask = lag_mask / n_lag
        
        lead_estimate = convolve(data, lead_mask, mode='constant', cval=0)
        lag_estimate = convolve(data, lag_mask, mode='constant', cval=0)
        
        # Take minimum (SO-CFAR)
        # Add small value to avoid division issues
        return np.minimum(lead_estimate + 1e-10, lag_estimate + 1e-10)


def calculate_detection_stats(detection_map: np.ndarray,
                              true_targets: list,
                              tolerance: int = 3) -> dict:
    """
    Calculate detection statistics.
    
    Parameters
    ----------
    detection_map : np.ndarray
        Binary detection map
    true_targets : list
        List of true target positions as dicts with 'range_bin' and 'doppler_bin'
    tolerance : int
        Distance tolerance for matching detections to targets
        
    Returns
    -------
    dict
        Detection statistics including Pd, num_detections, num_false_alarms
    """
    detected_coords = np.argwhere(detection_map)
    
    # Count true detections
    targets_detected = 0
    for target in true_targets:
        r, d = target['range_bin'], target['doppler_bin']
        
        # Check if any detection is within tolerance
        for det in detected_coords:
            distance = np.sqrt((det[0] - r)**2 + (det[1] - d)**2)
            if distance <= tolerance:
                targets_detected += 1
                break
    
    # Calculate statistics
    n_targets = len(true_targets)
    n_detections = len(detected_coords)
    
    pd = targets_detected / n_targets if n_targets > 0 else 0
    n_false_alarms = max(0, n_detections - targets_detected)
    
    # Estimate Pfa (false alarms per cell)
    n_cells = detection_map.size
    pfa_measured = n_false_alarms / n_cells if n_cells > 0 else 0
    
    return {
        'probability_of_detection': pd,
        'targets_detected': targets_detected,
        'total_targets': n_targets,
        'total_detections': n_detections,
        'false_alarms': n_false_alarms,
        'measured_pfa': pfa_measured
    }
