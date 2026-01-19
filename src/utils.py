"""
Utility Functions for Radar CFAR Detection
"""

import numpy as np
from typing import Tuple


def db_to_linear(value_db: float) -> float:
    """Convert dB to linear scale."""
    return 10 ** (value_db / 10)


def linear_to_db(value_linear: float) -> float:
    """Convert linear to dB scale."""
    return 10 * np.log10(value_linear + 1e-10)


def calculate_alpha_from_pfa(pfa: float, n_training: int) -> float:
    """Calculate threshold factor from desired Pfa."""
    return n_training * (pfa ** (-1 / n_training) - 1)


def generate_target_list(n_targets: int, range_bins: int, doppler_bins: int,
                         snr_range: Tuple[float, float] = (8, 20)) -> list:
    """Generate random targets with minimum separation."""
    targets = []
    margin = 15
    min_sep = 10
    
    for _ in range(n_targets * 10):
        if len(targets) >= n_targets:
            break
        r = np.random.randint(margin, range_bins - margin)
        d = np.random.randint(margin, doppler_bins - margin)
        
        too_close = any(np.sqrt((r - t['range_bin'])**2 + 
                       (d - t['doppler_bin'])**2) < min_sep for t in targets)
        
        if not too_close:
            targets.append({
                'range_bin': r,
                'doppler_bin': d,
                'snr_db': np.random.uniform(*snr_range)
            })
    return targets
