"""
2D CA-CFAR Radar Detector - Streamlit Application
Interactive web interface for radar target detection simulation.
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.radar_signal import generate_range_doppler_map
from src.cfar_detector import CFARDetector2D, CFARParams, calculate_detection_stats

# Page configuration
st.set_page_config(
    page_title="2D CA-CFAR Radar Detector",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #00d4ff, #0099ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #1e3a5f 0%, #0d1b2a 100%);
        padding: 1rem;
        border-radius: 10px;
        border: 1px solid #00d4ff;
    }
    .stMetric {
        background: rgba(0, 212, 255, 0.1);
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #00d4ff;
    }
</style>
""", unsafe_allow_html=True)


def create_range_doppler_heatmap(data, title, colorscale='Viridis'):
    """Create a plotly heatmap for Range-Doppler data."""
    data_db = 10 * np.log10(data + 1e-10)
    
    fig = go.Figure(data=go.Heatmap(
        z=data_db,
        colorscale=colorscale,
        colorbar=dict(title='Power (dB)')
    ))
    
    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis_title='Doppler Bin',
        yaxis_title='Range Bin',
        height=400,
        margin=dict(l=60, r=20, t=50, b=60)
    )
    
    return fig


def create_detection_plot(data, detection_map, targets):
    """Create detection overlay plot."""
    data_db = 10 * np.log10(data + 1e-10)
    
    fig = go.Figure()
    
    # Base heatmap
    fig.add_trace(go.Heatmap(
        z=data_db,
        colorscale='Viridis',
        showscale=True,
        colorbar=dict(title='Power (dB)', x=1.02)
    ))
    
    # Detection markers
    det_coords = np.argwhere(detection_map)
    if len(det_coords) > 0:
        fig.add_trace(go.Scatter(
            x=det_coords[:, 1],
            y=det_coords[:, 0],
            mode='markers',
            marker=dict(size=12, color='white', symbol='circle',
                       line=dict(width=2, color='black')),
            name='Detections'
        ))
    
    # True targets
    for i, t in enumerate(targets):
        fig.add_trace(go.Scatter(
            x=[t['doppler_bin']],
            y=[t['range_bin']],
            mode='markers',
            marker=dict(size=16, color='lime', symbol='x',
                       line=dict(width=3)),
            name=f'Target {i+1}' if i == 0 else None,
            showlegend=(i == 0)
        ))
    
    fig.update_layout(
        title='Detection Results with Target Overlay',
        xaxis_title='Doppler Bin',
        yaxis_title='Range Bin',
        height=500,
        legend=dict(x=1.1, y=1)
    )
    
    return fig


def create_3d_surface(data, threshold=None):
    """Create 3D surface plot."""
    data_db = 10 * np.log10(data + 1e-10)
    
    # Downsample for performance
    step = max(1, min(data.shape) // 50)
    data_ds = data_db[::step, ::step]
    
    fig = go.Figure()
    
    fig.add_trace(go.Surface(
        z=data_ds,
        colorscale='Viridis',
        name='Signal',
        showscale=True
    ))
    
    if threshold is not None:
        thresh_db = 10 * np.log10(threshold + 1e-10)
        thresh_ds = thresh_db[::step, ::step]
        fig.add_trace(go.Surface(
            z=thresh_ds,
            colorscale='Reds',
            opacity=0.5,
            name='Threshold',
            showscale=False
        ))
    
    fig.update_layout(
        title='3D Range-Doppler Surface',
        scene=dict(
            xaxis_title='Doppler',
            yaxis_title='Range',
            zaxis_title='Power (dB)'
        ),
        height=500
    )
    
    return fig


def main():
    # Header
    st.markdown('<h1 class="main-header">📡 2D CA-CFAR Radar Detector</h1>', 
                unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar - Parameters
    with st.sidebar:
        st.header("⚙️ Simulation Parameters")
        
        st.subheader("📊 Range-Doppler Map")
        n_range = st.slider("Range Bins", 64, 256, 128, 16)
        n_doppler = st.slider("Doppler Bins", 64, 256, 128, 16)
        noise_type = st.selectbox("Noise Type", ['rayleigh', 'gaussian', 'exponential'])
        
        st.subheader("🎯 CFAR Parameters")
        guard_r = st.slider("Guard Cells (Range)", 1, 8, 3)
        guard_d = st.slider("Guard Cells (Doppler)", 1, 8, 3)
        train_r = st.slider("Training Cells (Range)", 2, 12, 5)
        train_d = st.slider("Training Cells (Doppler)", 2, 12, 5)
        pfa_exp = st.slider("Pfa (10^x)", -6, -2, -4)
        pfa = 10 ** pfa_exp
        
        st.subheader("🚀 Targets")
        n_targets = st.slider("Number of Targets", 1, 10, 5)
        snr_min = st.slider("Min SNR (dB)", 5, 15, 10)
        snr_max = st.slider("Max SNR (dB)", 15, 30, 20)
        
        add_clutter = st.checkbox("Add Clutter", False)
        
        run_sim = st.button("🔄 Run Simulation", type="primary", use_container_width=True)
    
    # Generate random targets
    if 'targets' not in st.session_state or run_sim:
        np.random.seed(None)
        targets = []
        margin = 15
        for _ in range(n_targets * 10):
            if len(targets) >= n_targets:
                break
            r = np.random.randint(margin, n_range - margin)
            d = np.random.randint(margin, n_doppler - margin)
            too_close = any(np.sqrt((r - t['range_bin'])**2 + 
                           (d - t['doppler_bin'])**2) < 10 for t in targets)
            if not too_close:
                targets.append({
                    'range_bin': r,
                    'doppler_bin': d,
                    'snr_db': np.random.uniform(snr_min, snr_max)
                })
        st.session_state.targets = targets
    
    targets = st.session_state.targets
    
    # Generate data
    rd_map, target_info = generate_range_doppler_map(
        n_range_bins=n_range,
        n_doppler_bins=n_doppler,
        targets=targets,
        noise_power=1.0,
        noise_type=noise_type,
        add_clutter_flag=add_clutter,
        clutter_cnr_db=5.0
    )
    
    # Run CFAR
    cfar_params = CFARParams(
        guard_cells=(guard_r, guard_d),
        training_cells=(train_r, train_d),
        pfa=pfa
    )
    detector = CFARDetector2D(cfar_params)
    detection_map, threshold, noise_est = detector.detect(rd_map)
    stats = calculate_detection_stats(detection_map, target_info, tolerance=5)
    
    # Statistics row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("🎯 Detection Rate", f"{stats['probability_of_detection']*100:.1f}%")
    with col2:
        st.metric("✅ Targets Detected", f"{stats['targets_detected']}/{stats['total_targets']}")
    with col3:
        st.metric("❌ False Alarms", stats['false_alarms'])
    with col4:
        st.metric("📈 Threshold Factor", f"{detector.params.threshold_factor:.2f}")
    
    st.markdown("---")
    
    # Visualization tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Detection", "🌡️ Heatmaps", "📐 3D View", "📋 Details"])
    
    with tab1:
        fig = create_detection_plot(rd_map, detection_map, target_info)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            fig1 = create_range_doppler_heatmap(rd_map, "Input Range-Doppler Map")
            st.plotly_chart(fig1, use_container_width=True)
        with col2:
            fig2 = create_range_doppler_heatmap(threshold, "CFAR Threshold", 'Reds')
            st.plotly_chart(fig2, use_container_width=True)
    
    with tab3:
        show_thresh = st.checkbox("Show Threshold Surface", True)
        fig3d = create_3d_surface(rd_map, threshold if show_thresh else None)
        st.plotly_chart(fig3d, use_container_width=True)
    
    with tab4:
        st.subheader("Target Information")
        target_data = []
        for i, t in enumerate(target_info):
            target_data.append({
                "Target": i + 1,
                "Range Bin": t['range_bin'],
                "Doppler Bin": t['doppler_bin'],
                "SNR (dB)": f"{t['snr_db']:.1f}"
            })
        st.table(target_data)
        
        st.subheader("CFAR Configuration")
        st.json({
            "Guard Cells": f"({guard_r}, {guard_d})",
            "Training Cells": f"({train_r}, {train_d})",
            "Pfa": f"{pfa:.2e}",
            "Threshold Factor (α)": f"{detector.params.threshold_factor:.4f}",
            "Training Cell Count": detector._get_num_training_cells()
        })


if __name__ == "__main__":
    main()
