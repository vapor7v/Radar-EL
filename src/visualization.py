"""
Visualization Module for Radar CFAR Detection
Provides comprehensive plotting utilities for Range-Doppler maps and detection results.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from typing import Optional, List, Tuple
import matplotlib.patches as mpatches


# Custom colormap for radar displays
def create_radar_colormap():
    """Create a custom colormap suitable for radar displays."""
    colors = ['#000033', '#000066', '#003366', '#006699', 
              '#00cc99', '#66ff66', '#ffff00', '#ff6600', '#ff0000']
    return LinearSegmentedColormap.from_list('radar', colors, N=256)


def plot_range_doppler_map(data: np.ndarray,
                           title: str = "Range-Doppler Map",
                           ax: Optional[plt.Axes] = None,
                           show_colorbar: bool = True,
                           db_scale: bool = True,
                           vmin: Optional[float] = None,
                           vmax: Optional[float] = None) -> plt.Axes:
    """
    Plot a Range-Doppler map.
    
    Parameters
    ----------
    data : np.ndarray
        2D Range-Doppler map data
    title : str
        Plot title
    ax : plt.Axes, optional
        Existing axes to plot on
    show_colorbar : bool
        Whether to show colorbar
    db_scale : bool
        Convert to dB scale
    vmin, vmax : float, optional
        Colorbar limits
        
    Returns
    -------
    plt.Axes
        The axes object
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))
    
    plot_data = data.copy()
    
    if db_scale:
        # Convert to dB, handling zeros
        plot_data = 10 * np.log10(plot_data + 1e-10)
        label = 'Power (dB)'
    else:
        label = 'Power (linear)'
    
    # Use custom radar colormap
    cmap = create_radar_colormap()
    
    im = ax.imshow(plot_data, aspect='auto', origin='lower', 
                   cmap=cmap, vmin=vmin, vmax=vmax)
    
    ax.set_xlabel('Doppler Bin', fontsize=12)
    ax.set_ylabel('Range Bin', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    if show_colorbar:
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label(label, fontsize=10)
    
    return ax


def plot_cfar_threshold(threshold: np.ndarray,
                        title: str = "CFAR Adaptive Threshold",
                        ax: Optional[plt.Axes] = None,
                        db_scale: bool = True) -> plt.Axes:
    """
    Plot the CFAR threshold surface.
    
    Parameters
    ----------
    threshold : np.ndarray
        2D threshold values
    title : str
        Plot title
    ax : plt.Axes, optional
        Existing axes to plot on
    db_scale : bool
        Convert to dB scale
        
    Returns
    -------
    plt.Axes
        The axes object
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))
    
    plot_data = threshold.copy()
    
    if db_scale:
        plot_data = 10 * np.log10(plot_data + 1e-10)
        label = 'Threshold (dB)'
    else:
        label = 'Threshold (linear)'
    
    im = ax.imshow(plot_data, aspect='auto', origin='lower', cmap='viridis')
    
    ax.set_xlabel('Doppler Bin', fontsize=12)
    ax.set_ylabel('Range Bin', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label(label, fontsize=10)
    
    return ax


def plot_detections(data: np.ndarray,
                    detection_map: np.ndarray,
                    true_targets: Optional[List[dict]] = None,
                    title: str = "Detection Results",
                    ax: Optional[plt.Axes] = None,
                    db_scale: bool = True) -> plt.Axes:
    """
    Plot detection results overlaid on Range-Doppler map.
    
    Parameters
    ----------
    data : np.ndarray
        Original Range-Doppler map
    detection_map : np.ndarray
        Binary detection map
    true_targets : list, optional
        List of true target positions
    title : str
        Plot title
    ax : plt.Axes, optional
        Existing axes to plot on
    db_scale : bool
        Convert to dB scale
        
    Returns
    -------
    plt.Axes
        The axes object
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))
    
    # Plot the Range-Doppler map
    plot_data = data.copy()
    if db_scale:
        plot_data = 10 * np.log10(plot_data + 1e-10)
    
    cmap = create_radar_colormap()
    im = ax.imshow(plot_data, aspect='auto', origin='lower', cmap=cmap)
    
    # Overlay detections
    det_coords = np.argwhere(detection_map)
    if len(det_coords) > 0:
        ax.scatter(det_coords[:, 1], det_coords[:, 0], 
                   c='white', marker='o', s=100, linewidths=2,
                   edgecolors='black', label='Detections', zorder=5)
    
    # Mark true targets if provided
    if true_targets is not None:
        for target in true_targets:
            r, d = target['range_bin'], target['doppler_bin']
            ax.scatter(d, r, c='lime', marker='x', s=200, linewidths=3,
                       label='True Target', zorder=6)
    
    ax.set_xlabel('Doppler Bin', fontsize=12)
    ax.set_ylabel('Range Bin', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Create legend without duplicates
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='upper right')
    
    plt.colorbar(im, ax=ax, shrink=0.8, label='Power (dB)')
    
    return ax


def create_comparison_plot(data: np.ndarray,
                           threshold: np.ndarray,
                           detection_map: np.ndarray,
                           true_targets: Optional[List[dict]] = None,
                           suptitle: str = "2D CA-CFAR Detection Results") -> plt.Figure:
    """
    Create a comprehensive comparison plot.
    
    Parameters
    ----------
    data : np.ndarray
        Original Range-Doppler map
    threshold : np.ndarray
        CFAR threshold surface
    detection_map : np.ndarray
        Binary detection map
    true_targets : list, optional
        List of true target positions
    suptitle : str
        Overall figure title
        
    Returns
    -------
    plt.Figure
        The figure object
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle(suptitle, fontsize=16, fontweight='bold')
    
    # 1. Original Range-Doppler Map
    plot_range_doppler_map(data, "Input Range-Doppler Map", axes[0, 0])
    
    # 2. CFAR Threshold
    plot_cfar_threshold(threshold, "Adaptive CFAR Threshold", axes[0, 1])
    
    # 3. Detection Map (binary)
    axes[1, 0].imshow(detection_map.astype(float), aspect='auto', 
                      origin='lower', cmap='gray')
    axes[1, 0].set_xlabel('Doppler Bin', fontsize=12)
    axes[1, 0].set_ylabel('Range Bin', fontsize=12)
    axes[1, 0].set_title('Detection Map (Binary)', fontsize=14, fontweight='bold')
    
    # 4. Detections overlaid
    plot_detections(data, detection_map, true_targets, 
                   "Detections Overlaid on RD Map", axes[1, 1])
    
    plt.tight_layout()
    return fig


def plot_3d_surface(data: np.ndarray,
                    title: str = "3D Range-Doppler Surface",
                    threshold: Optional[np.ndarray] = None,
                    db_scale: bool = True) -> plt.Figure:
    """
    Create a 3D surface plot of the Range-Doppler map.
    
    Parameters
    ----------
    data : np.ndarray
        2D Range-Doppler map data
    title : str
        Plot title
    threshold : np.ndarray, optional
        Threshold surface to overlay
    db_scale : bool
        Convert to dB scale
        
    Returns
    -------
    plt.Figure
        The figure object
    """
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    
    n_range, n_doppler = data.shape
    
    # Downsample for performance if needed
    step = max(1, min(n_range, n_doppler) // 64)
    
    X = np.arange(0, n_doppler, step)
    Y = np.arange(0, n_range, step)
    X, Y = np.meshgrid(X, Y)
    
    plot_data = data[::step, ::step]
    
    if db_scale:
        plot_data = 10 * np.log10(plot_data + 1e-10)
        z_label = 'Power (dB)'
    else:
        z_label = 'Power (linear)'
    
    # Plot data surface
    surf = ax.plot_surface(X, Y, plot_data, cmap=create_radar_colormap(),
                           alpha=0.8, linewidth=0, antialiased=True)
    
    # Plot threshold surface if provided
    if threshold is not None:
        thresh_data = threshold[::step, ::step]
        if db_scale:
            thresh_data = 10 * np.log10(thresh_data + 1e-10)
        ax.plot_surface(X, Y, thresh_data, color='red', alpha=0.3,
                        linewidth=0, antialiased=True)
    
    ax.set_xlabel('Doppler Bin', fontsize=10)
    ax.set_ylabel('Range Bin', fontsize=10)
    ax.set_zlabel(z_label, fontsize=10)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label=z_label)
    
    return fig


def plot_cfar_window(guard_cells: Tuple[int, int],
                     training_cells: Tuple[int, int],
                     title: str = "CFAR Window Structure") -> plt.Figure:
    """
    Visualize the CFAR window structure.
    
    Parameters
    ----------
    guard_cells : tuple
        Guard cell dimensions (range, doppler)
    training_cells : tuple
        Training cell dimensions (range, doppler)
    title : str
        Plot title
        
    Returns
    -------
    plt.Figure
        The figure object
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    
    guard_r, guard_d = guard_cells
    train_r, train_d = training_cells
    
    # Window dimensions
    total_r = 2 * (guard_r + train_r) + 1
    total_d = 2 * (guard_d + train_d) + 1
    
    center_r = guard_r + train_r
    center_d = guard_d + train_d
    
    # Create grid showing cell types
    grid = np.zeros((total_r, total_d))
    
    # Training cells = 1
    grid[:, :] = 1
    
    # Guard cells = 2
    grid[center_r - guard_r:center_r + guard_r + 1,
         center_d - guard_d:center_d + guard_d + 1] = 2
    
    # CUT = 3
    grid[center_r, center_d] = 3
    
    # Custom colormap
    colors = ['white', '#2196F3', '#FFC107', '#F44336']  # Training, Guard, CUT
    cmap = LinearSegmentedColormap.from_list('cfar_window', colors, N=4)
    
    ax.imshow(grid, cmap=cmap, origin='lower', vmin=0, vmax=3)
    
    # Add grid lines
    ax.set_xticks(np.arange(-0.5, total_d, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, total_r, 1), minor=True)
    ax.grid(which='minor', color='black', linewidth=0.5)
    ax.tick_params(which='minor', size=0)
    
    ax.set_xlabel('Doppler Cells', fontsize=12)
    ax.set_ylabel('Range Cells', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Legend
    legend_elements = [
        mpatches.Patch(facecolor='#2196F3', edgecolor='black', label='Training Cells'),
        mpatches.Patch(facecolor='#FFC107', edgecolor='black', label='Guard Cells'),
        mpatches.Patch(facecolor='#F44336', edgecolor='black', label='Cell Under Test')
    ]
    ax.legend(handles=legend_elements, loc='upper right')
    
    return fig


def plot_detection_statistics(stats: dict,
                              title: str = "Detection Statistics") -> plt.Figure:
    """
    Plot detection statistics as a bar chart.
    
    Parameters
    ----------
    stats : dict
        Detection statistics dictionary
    title : str
        Plot title
        
    Returns
    -------
    plt.Figure
        The figure object
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Bar chart of counts
    labels = ['Targets\nDetected', 'Total\nTargets', 'Total\nDetections', 'False\nAlarms']
    values = [stats['targets_detected'], stats['total_targets'],
              stats['total_detections'], stats['false_alarms']]
    colors = ['#4CAF50', '#2196F3', '#FF9800', '#F44336']
    
    axes[0].bar(labels, values, color=colors, edgecolor='black', linewidth=1.5)
    axes[0].set_ylabel('Count', fontsize=12)
    axes[0].set_title('Detection Counts', fontsize=14, fontweight='bold')
    
    for i, v in enumerate(values):
        axes[0].text(i, v + 0.1, str(v), ha='center', fontsize=12, fontweight='bold')
    
    # Probability metrics
    pd = stats['probability_of_detection'] * 100
    pfa = stats['measured_pfa'] * 1e6  # Convert to per million
    
    metric_labels = ['Detection\nProbability (%)', 'False Alarm Rate\n(per million cells)']
    metric_values = [pd, pfa]
    metric_colors = ['#4CAF50', '#F44336']
    
    bars = axes[1].bar(metric_labels, metric_values, color=metric_colors, 
                       edgecolor='black', linewidth=1.5)
    axes[1].set_ylabel('Value', fontsize=12)
    axes[1].set_title('Performance Metrics', fontsize=14, fontweight='bold')
    
    for i, v in enumerate(metric_values):
        axes[1].text(i, v + 0.5, f'{v:.2f}', ha='center', fontsize=12, fontweight='bold')
    
    fig.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    return fig
