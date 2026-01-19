"""
2D CA-CFAR Radar Detector - Main Simulation Script

This script demonstrates the design and simulation of a Two-Dimensional
Cell-Averaging Constant False Alarm Rate (CA-CFAR) detector for radar
target detection.
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.radar_signal import generate_range_doppler_map, convert_to_db
from src.cfar_detector import CFARDetector2D, CFARParams, calculate_detection_stats
from src.visualization import (
    create_comparison_plot, plot_cfar_window, 
    plot_detection_statistics, plot_3d_surface
)


def main():
    """Main simulation function."""
    print("=" * 60)
    print("2D CA-CFAR RADAR DETECTOR SIMULATION")
    print("=" * 60)
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # =========================================================================
    # SIMULATION PARAMETERS
    # =========================================================================
    
    # Range-Doppler map dimensions
    N_RANGE_BINS = 128
    N_DOPPLER_BINS = 128
    
    # Noise parameters
    NOISE_POWER = 1.0
    NOISE_TYPE = 'rayleigh'
    
    # Target configuration
    targets = [
        {'range_bin': 25, 'doppler_bin': 35, 'snr_db': 18},
        {'range_bin': 55, 'doppler_bin': 75, 'snr_db': 14},
        {'range_bin': 85, 'doppler_bin': 25, 'snr_db': 20},
        {'range_bin': 45, 'doppler_bin': 95, 'snr_db': 12},
        {'range_bin': 100, 'doppler_bin': 55, 'snr_db': 16},
    ]
    
    # CFAR parameters
    GUARD_CELLS = (3, 3)      # Guard cells (range, doppler)
    TRAINING_CELLS = (5, 5)   # Training cells (range, doppler)
    PFA = 1e-4                # Probability of false alarm
    
    # =========================================================================
    # GENERATE RADAR DATA
    # =========================================================================
    
    print("\n[1] Generating Range-Doppler Map...")
    print(f"    - Size: {N_RANGE_BINS} x {N_DOPPLER_BINS}")
    print(f"    - Number of targets: {len(targets)}")
    print(f"    - Noise type: {NOISE_TYPE}")
    
    rd_map, target_info = generate_range_doppler_map(
        n_range_bins=N_RANGE_BINS,
        n_doppler_bins=N_DOPPLER_BINS,
        targets=targets,
        noise_power=NOISE_POWER,
        noise_type=NOISE_TYPE,
        add_clutter_flag=False
    )
    
    print(f"    - Data range: {rd_map.min():.2f} to {rd_map.max():.2f}")
    print(f"    - Mean power: {rd_map.mean():.2f}")
    
    # =========================================================================
    # CONFIGURE AND RUN CFAR DETECTOR
    # =========================================================================
    
    print("\n[2] Configuring CFAR Detector...")
    print(f"    - Guard cells: {GUARD_CELLS}")
    print(f"    - Training cells: {TRAINING_CELLS}")
    print(f"    - Desired Pfa: {PFA:.2e}")
    
    cfar_params = CFARParams(
        guard_cells=GUARD_CELLS,
        training_cells=TRAINING_CELLS,
        pfa=PFA
    )
    
    detector = CFARDetector2D(cfar_params)
    
    print(f"    - Threshold factor (α): {detector.params.threshold_factor:.2f}")
    print(f"    - Number of training cells: {detector._get_num_training_cells()}")
    
    print("\n[3] Running CFAR Detection...")
    detection_map, threshold, noise_estimate = detector.detect(rd_map)
    
    n_detections = np.sum(detection_map)
    print(f"    - Total detections: {n_detections}")
    
    # =========================================================================
    # CALCULATE DETECTION STATISTICS
    # =========================================================================
    
    print("\n[4] Calculating Detection Statistics...")
    stats = calculate_detection_stats(detection_map, target_info, tolerance=5)
    
    print(f"    - Targets detected: {stats['targets_detected']}/{stats['total_targets']}")
    print(f"    - Probability of detection: {stats['probability_of_detection']*100:.1f}%")
    print(f"    - False alarms: {stats['false_alarms']}")
    print(f"    - Measured Pfa: {stats['measured_pfa']:.2e}")
    
    # =========================================================================
    # VISUALIZATION
    # =========================================================================
    
    print("\n[5] Generating Visualizations...")
    
    # Plot 1: CFAR Window Structure
    fig_window = plot_cfar_window(GUARD_CELLS, TRAINING_CELLS)
    
    # Plot 2: Comprehensive comparison
    fig_compare = create_comparison_plot(
        rd_map, threshold, detection_map, target_info,
        suptitle="2D CA-CFAR Radar Detection Results"
    )
    
    # Plot 3: Detection Statistics
    fig_stats = plot_detection_statistics(stats)
    
    # Plot 4: 3D Surface
    fig_3d = plot_3d_surface(rd_map, "Range-Doppler Map (3D)", threshold)
    
    print("    - Generated 4 visualization figures")
    
    # =========================================================================
    # SUMMARY
    # =========================================================================
    
    print("\n" + "=" * 60)
    print("SIMULATION COMPLETE")
    print("=" * 60)
    print(f"\nTarget Locations:")
    for i, t in enumerate(target_info):
        print(f"  Target {i+1}: Range={t['range_bin']}, "
              f"Doppler={t['doppler_bin']}, SNR={t['snr_db']} dB")
    
    print(f"\nPerformance Summary:")
    print(f"  - Detection Probability: {stats['probability_of_detection']*100:.1f}%")
    print(f"  - False Alarm Rate: {stats['measured_pfa']:.2e}")
    
    # Show all plots
    plt.show()
    
    return stats


if __name__ == "__main__":
    stats = main()
