"""
Radar Signal Generation Module
Generates synthetic radar data including Range-Doppler maps with targets and noise.
"""

import numpy as np
from typing import Tuple, List, Optional


def generate_noise(shape: Tuple[int, int], 
                   noise_type: str = 'rayleigh',
                   scale: float = 1.0) -> np.ndarray:
    """
    Generate background noise for radar simulation.
    
    Parameters
    ----------
    shape : tuple
        Shape of the output array (n_range_bins, n_doppler_bins)
    noise_type : str
        Type of noise: 'gaussian', 'rayleigh', or 'exponential'
    scale : float
        Scale parameter for the noise distribution
        
    Returns
    -------
    np.ndarray
        2D array of noise values (power)
    """
    n_range, n_doppler = shape
    
    if noise_type == 'gaussian':
        # Complex Gaussian noise -> power follows exponential distribution
        real = np.random.normal(0, scale, shape)
        imag = np.random.normal(0, scale, shape)
        noise = real**2 + imag**2
    elif noise_type == 'rayleigh':
        # Rayleigh envelope -> power follows exponential distribution
        noise = np.random.rayleigh(scale, shape)**2
    elif noise_type == 'exponential':
        # Direct exponential noise (power domain)
        noise = np.random.exponential(scale**2, shape)
    else:
        raise ValueError(f"Unknown noise type: {noise_type}")
    
    return noise


def add_target(data: np.ndarray,
               range_bin: int,
               doppler_bin: int,
               snr_db: float,
               noise_power: float,
               spread: Tuple[int, int] = (1, 1)) -> np.ndarray:
    """
    Add a point target to the Range-Doppler map.
    
    Parameters
    ----------
    data : np.ndarray
        Input Range-Doppler map
    range_bin : int
        Range bin index of the target
    doppler_bin : int
        Doppler bin index of the target
    snr_db : float
        Signal-to-noise ratio in dB
    noise_power : float
        Average noise power level
    spread : tuple
        Target spread in (range, doppler) bins for extended targets
        
    Returns
    -------
    np.ndarray
        Range-Doppler map with target added
    """
    result = data.copy()
    
    # Convert SNR from dB to linear
    snr_linear = 10 ** (snr_db / 10)
    target_power = snr_linear * noise_power
    
    # Get array dimensions
    n_range, n_doppler = data.shape
    
    # Add target with optional spread (for extended targets)
    range_spread, doppler_spread = spread
    
    for dr in range(-range_spread//2, range_spread//2 + 1):
        for dd in range(-doppler_spread//2, doppler_spread//2 + 1):
            r_idx = range_bin + dr
            d_idx = doppler_bin + dd
            
            # Check bounds
            if 0 <= r_idx < n_range and 0 <= d_idx < n_doppler:
                # Gaussian-shaped target response
                distance = np.sqrt(dr**2 + dd**2)
                attenuation = np.exp(-distance**2 / 2)
                result[r_idx, d_idx] += target_power * attenuation
    
    return result


def add_clutter(data: np.ndarray,
                clutter_power_db: float,
                noise_power: float,
                clutter_type: str = 'uniform') -> np.ndarray:
    """
    Add clutter to the Range-Doppler map.
    
    Parameters
    ----------
    data : np.ndarray
        Input Range-Doppler map
    clutter_power_db : float
        Clutter-to-noise ratio in dB
    noise_power : float
        Average noise power
    clutter_type : str
        Type of clutter: 'uniform', 'range_dependent', 'patch'
        
    Returns
    -------
    np.ndarray
        Range-Doppler map with clutter added
    """
    result = data.copy()
    n_range, n_doppler = data.shape
    
    cnr_linear = 10 ** (clutter_power_db / 10)
    clutter_power = cnr_linear * noise_power
    
    if clutter_type == 'uniform':
        # Uniform clutter across the map
        clutter = np.random.exponential(clutter_power, data.shape)
        result += clutter
        
    elif clutter_type == 'range_dependent':
        # Clutter decreases with range (ground clutter model)
        range_factor = np.linspace(1, 0.1, n_range).reshape(-1, 1)
        clutter = np.random.exponential(clutter_power, data.shape) * range_factor
        result += clutter
        
    elif clutter_type == 'patch':
        # Localized clutter patches
        n_patches = 3
        for _ in range(n_patches):
            center_r = np.random.randint(0, n_range)
            center_d = np.random.randint(0, n_doppler)
            patch_size = np.random.randint(5, 15)
            
            for r in range(max(0, center_r - patch_size), 
                          min(n_range, center_r + patch_size)):
                for d in range(max(0, center_d - patch_size),
                              min(n_doppler, center_d + patch_size)):
                    distance = np.sqrt((r - center_r)**2 + (d - center_d)**2)
                    if distance < patch_size:
                        result[r, d] += clutter_power * np.exp(-distance**2 / (2 * (patch_size/2)**2))
    
    return result


def generate_range_doppler_map(n_range_bins: int = 128,
                                n_doppler_bins: int = 128,
                                targets: Optional[List[dict]] = None,
                                noise_power: float = 1.0,
                                noise_type: str = 'rayleigh',
                                add_clutter_flag: bool = False,
                                clutter_cnr_db: float = 5.0) -> Tuple[np.ndarray, List[dict]]:
    """
    Generate a complete Range-Doppler map with targets and noise.
    
    Parameters
    ----------
    n_range_bins : int
        Number of range bins
    n_doppler_bins : int
        Number of Doppler bins
    targets : list of dict, optional
        List of target specifications. Each dict should contain:
        - 'range_bin': int
        - 'doppler_bin': int  
        - 'snr_db': float
        - 'spread': tuple (optional)
    noise_power : float
        Average noise power
    noise_type : str
        Type of background noise
    add_clutter_flag : bool
        Whether to add clutter
    clutter_cnr_db : float
        Clutter-to-noise ratio in dB
        
    Returns
    -------
    tuple
        (Range-Doppler map, list of target positions)
    """
    shape = (n_range_bins, n_doppler_bins)
    
    # Generate background noise
    data = generate_noise(shape, noise_type, np.sqrt(noise_power))
    
    # Default targets if none specified
    if targets is None:
        targets = [
            {'range_bin': 30, 'doppler_bin': 40, 'snr_db': 15},
            {'range_bin': 60, 'doppler_bin': 80, 'snr_db': 12},
            {'range_bin': 90, 'doppler_bin': 30, 'snr_db': 18},
            {'range_bin': 50, 'doppler_bin': 100, 'snr_db': 10},
            {'range_bin': 100, 'doppler_bin': 60, 'snr_db': 20},
        ]
    
    # Add targets
    target_positions = []
    for target in targets:
        spread = target.get('spread', (1, 1))
        data = add_target(data, 
                         target['range_bin'],
                         target['doppler_bin'],
                         target['snr_db'],
                         noise_power,
                         spread)
        target_positions.append({
            'range_bin': target['range_bin'],
            'doppler_bin': target['doppler_bin'],
            'snr_db': target['snr_db']
        })
    
    # Add clutter if requested
    if add_clutter_flag:
        data = add_clutter(data, clutter_cnr_db, noise_power, 'range_dependent')
    
    return data, target_positions


def convert_to_db(data: np.ndarray, ref: Optional[float] = None) -> np.ndarray:
    """
    Convert power data to dB scale.
    
    Parameters
    ----------
    data : np.ndarray
        Power values
    ref : float, optional
        Reference power for normalization
        
    Returns
    -------
    np.ndarray
        Power in dB
    """
    if ref is None:
        ref = np.mean(data)
    
    # Avoid log(0) by adding small value
    return 10 * np.log10(data / ref + 1e-10)
