"""
RVCE 5G Campus Digital Twin Web Application (app.py)
Interactive Streamlit Dashboard with Plotly OpenStreetMap, Literature-Backed ITU-R / 3GPP 5G Models,
Adaptive Cooperative GNN Inference, and Multi-Mode Live Trajectory Tracking.
"""

import os
import math
import time
import json
import zipfile
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import torch

from channel_models_5g import (
    RVCE_LAT, RVCE_LON,
    meters_to_latlon, latlon_to_meters,
    get_rvce_campus_features,
    get_itur_weather_attenuation,
    simulate_campus_network_frame,
    TemporalMotionAwareTracker
)
from train_campus_gnn import AdaptiveCampusGNN

# Plotly Map Trace compatibility across Plotly 5, 6, and 7
ScatterMapTrace = getattr(go, 'Scattermap', getattr(go, 'Scattermapbox', None))
MAP_KWARG = 'map' if hasattr(go, 'Scattermap') else 'mapbox'

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="RVCE 5G Campus Digital Twin | Cooperative GNN Localization",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .reportview-container { background: #0e1117; }
    .main-header { font-size: 2.2rem; font-weight: 700; color: #f39c12; margin-bottom: 0px; }
    .sub-header { font-size: 1.1rem; color: #bdc3c7; margin-bottom: 20px; }
    .metric-card {
        background-color: #1e222d;
        border-radius: 8px;
        padding: 15px;
        border-left: 5px solid #f39c12;
        margin-bottom: 10px;
    }
    .metric-val { font-size: 1.8rem; font-weight: bold; color: #ffffff; }
    .metric-lbl { font-size: 0.85rem; color: #95a5a6; text-transform: uppercase; }
</style>
""", unsafe_allow_html=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "outputs", "models")
DATA_DIR = os.path.join(BASE_DIR, "outputs", "data")
PLOTS_DIR = os.path.join(BASE_DIR, "outputs", "plots")

@st.cache_resource
def load_gnn_model():
    model = AdaptiveCampusGNN().to(DEVICE)
    weights_path = os.path.join(MODELS_DIR, "best_campus_gnn.pt")
    if not os.path.exists(weights_path):
        weights_path = os.path.join(MODELS_DIR, "best_gnn_model.pt")
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
        model.eval()
    return model

# -------------------------------------------------------------
# Sidebar: Interactive Telecommunication & Simulation Controls
# -------------------------------------------------------------
st.sidebar.image("https://img.icons8.com/color/96/000000/5g.png", width=64)
st.sidebar.title("5G Campus Digital Twin")
st.sidebar.caption("Dept. of Electronics & Telecommunication Engineering, RVCE")

st.sidebar.header("1. Deployment & Frequency")
arena_option = st.sidebar.selectbox(
    "Arena Scale",
    [
        "500m x 500m (RVCE Campus)",
        "100m x 100m (Urban Microcell)",
        "250m x 250m (Academic Park)",
        "1000m x 1000m (Mysore Road Corridor)"
    ],
    index=0
)
scale_map = {
    "100m x 100m (Urban Microcell)": 100.0,
    "250m x 250m (Academic Park)": 250.0,
    "500m x 500m (RVCE Campus)": 500.0,
    "1000m x 1000m (Mysore Road Corridor)": 1000.0
}
area_size = scale_map[arena_option]

carrier_band = st.sidebar.radio(
    "5G Carrier Frequency",
    ["28 GHz (mmWave Band n257/n258)", "3.5 GHz (Sub-6 GHz Band n78)"],
    index=0
)
carrier_freq_ghz = 28.0 if "28 GHz" in carrier_band else 3.5

st.sidebar.header("2. ITU-R Weather & Atmospheric")
weather_choice = st.sidebar.selectbox(
    "Precipitation Regime",
    [
        "Clear Sky (0 mm/h)",
        "Light Rain / Fog (5 mm/h)",
        "Heavy Rain (25 mm/h)",
        "Bengaluru Monsoon (80 mm/h)"
    ],
    index=2
)
rain_map = {
    "Clear Sky (0 mm/h)": 0.0,
    "Light Rain / Fog (5 mm/h)": 5.0,
    "Heavy Rain (25 mm/h)": 25.0,
    "Bengaluru Monsoon (80 mm/h)": 80.0
}
rain_rate = rain_map[weather_choice]

st.sidebar.header("3. Physical-Layer Impairments")
enable_bldg = st.sidebar.checkbox("Concrete Building Penetration & NLoS Bias (ITU-R P.2109)", value=True)
enable_foliage = st.sidebar.checkbox("Campus Tree Foliage Attenuation (ITU-R P.833)", value=True)
enable_jitter = st.sidebar.checkbox("gNodeB Clock Synchronization Jitter (3GPP DL-PRS)", value=True)
enable_clutter = st.sidebar.checkbox("Multipath False-Alarm Clutter Blips", value=True)
enable_dropout = st.sidebar.checkbox("Simulate Sensor Dropout / Jamming at Frame 30", value=False)

st.sidebar.header("4. Network Topology & Mobile Target")
num_sensors = st.sidebar.slider("Number of 5G gNodeBs (N)", min_value=4, max_value=20, value=12, step=2)
topo_choice = st.sidebar.radio(
    "Graph Topology Architecture (Zou et al., 2024)",
    ["Distributed (k-NN Mesh)", "Centralized (Fully Connected)"],
    index=0
)
topology_type = "knn" if "Distributed" in topo_choice else "centralized"
k_conn = st.sidebar.slider("Graph Connectivity (k-Neighbors)", min_value=1, max_value=min(11, num_sensors - 1), value=min(4, num_sensors - 1))

traj_preset = st.sidebar.selectbox(
    "Target Trajectory Landmark Route",
    [
        "RVCE Campus Loop (Admin → Library Loop)",
        "Main Gate → ECE Dept Path",
        "Mysore Road Pass",
        "Custom Start / End Coordinates"
    ],
    index=0
)

custom_start_x, custom_start_y, custom_end_x, custom_end_y = 0.2, 0.2, 0.8, 0.8
if traj_preset == "Custom Start / End Coordinates":
    col_c1, col_c2 = st.sidebar.columns(2)
    custom_start_x = col_c1.slider("Start X (%)", 0.1, 0.9, 0.2)
    custom_start_y = col_c2.slider("Start Y (%)", 0.1, 0.9, 0.25)
    custom_end_x = col_c1.slider("End X (%)", 0.1, 0.9, 0.8)
    custom_end_y = col_c2.slider("End Y (%)", 0.1, 0.9, 0.75)

st.sidebar.header("5. Visualization & Inspection Mode")
view_mode = st.sidebar.radio(
    "Display Mode",
    [
        "Mode 1: Continuous Live Tracking (Smooth Auto-Play)",
        "Mode 2: Frame-by-Frame Inspector (Step & Scrub)",
        "Mode 3: Full Trajectory Overview (Static Map)"
    ],
    index=1
)

# -------------------------------------------------------------
# Main Dashboard Layout
# -------------------------------------------------------------
st.markdown("<div class='main-header'>📡 5G Cooperative Localization: RVCE Campus Digital Twin</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='sub-header'>RV College of Engineering (RVCE), Bengaluru (12.9237° N, 77.4987° E) | Graph Neural Network vs. Classical 5G Baselines</div>",
    unsafe_allow_html=True
)

gnn_model = load_gnn_model()

# Generate Sensors & Trajectory
np.random.seed(42)
sensor_rel = np.array([
    [0.15, 0.20], [0.25, 0.75], [0.18, 0.50], [0.45, 0.85],
    [0.50, 0.15], [0.75, 0.25], [0.82, 0.70], [0.60, 0.55],
    [0.35, 0.35], [0.70, 0.85], [0.85, 0.45], [0.40, 0.65],
    [0.12, 0.35], [0.88, 0.15], [0.30, 0.90], [0.55, 0.30],
    [0.22, 0.10], [0.78, 0.60], [0.65, 0.75], [0.48, 0.45]
], dtype=np.float32)[:num_sensors]
sensor_pos = sensor_rel * area_size

TOTAL_FRAMES = 60
t_steps = np.linspace(0, 1, TOTAL_FRAMES)
true_traj = np.zeros((TOTAL_FRAMES, 2), dtype=np.float32)

if "RVCE Campus Loop" in traj_preset:
    true_traj[:, 0] = area_size * (0.50 + 0.30 * np.cos(2 * np.pi * t_steps))
    true_traj[:, 1] = area_size * (0.50 + 0.32 * np.sin(2 * np.pi * t_steps))
elif "Main Gate" in traj_preset:
    true_traj[:, 0] = area_size * (0.20 + 0.40 * t_steps + 0.05 * np.sin(np.pi * t_steps))
    true_traj[:, 1] = area_size * (0.85 - 0.55 * t_steps + 0.08 * np.sin(2 * np.pi * t_steps))
elif "Mysore Road" in traj_preset:
    true_traj[:, 0] = area_size * (0.10 + 0.80 * t_steps)
    true_traj[:, 1] = area_size * (0.85 + 0.04 * np.sin(4 * np.pi * t_steps))
else:
    true_traj[:, 0] = area_size * (custom_start_x + (custom_end_x - custom_start_x) * t_steps)
    true_traj[:, 1] = area_size * (custom_start_y + (custom_end_y - custom_start_y) * t_steps)

# Run Simulation over Trajectory with Temporal Motion-Aware GNN Tracking Head
traj_results = []
pred_single_all = []
pred_simple_all = []
pred_snr_all = []
pred_wls_all = []
pred_crlb_all = []
pred_gnn_all = []

tracker = TemporalMotionAwareTracker(alpha_v=0.45, beta_p=0.75, max_speed_m_s=35.0, max_jump_m=45.0)

for frame_idx in range(TOTAL_FRAMES):
    target_pt = true_traj[frame_idx]
    dropped = [0, 1, 2] if (enable_dropout and frame_idx >= 30) else None

    frame_data = simulate_campus_network_frame(
        sensor_pos=sensor_pos,
        target_pos=target_pt,
        area_size=area_size,
        carrier_freq_ghz=carrier_freq_ghz,
        rain_rate_mm_h=rain_rate,
        enable_building_nlos=enable_bldg,
        enable_foliage=enable_foliage,
        enable_clock_jitter=enable_jitter,
        enable_clutter=enable_clutter,
        dropped_sensor_indices=dropped,
        k_neighbors=k_conn,
        topology_type=topology_type,
        sigma0=0.9
    )

    with torch.no_grad():
        x = torch.from_numpy(frame_data["node_features"]).unsqueeze(0).to(DEVICE)
        e = torch.from_numpy(frame_data["edge_features"]).unsqueeze(0).to(DEVICE)
        a = torch.from_numpy(frame_data["adj_matrix"]).unsqueeze(0).to(DEVICE)
        snr_avg = torch.from_numpy(frame_data["snr_weighted_est"]).unsqueeze(0).to(DEVICE)
        p_raw = gnn_model(x, e, a, snr_avg, area_size=area_size).cpu().numpy()[0]

    p_tracked = tracker.update(p_raw)

    pred_single_all.append(frame_data["single_sensor_est"])
    pred_simple_all.append(frame_data["simple_avg_est"])
    pred_snr_all.append(frame_data["snr_weighted_est"])
    pred_wls_all.append(frame_data["wls_inv_var_est"])
    pred_crlb_all.append(frame_data["analytical_crlb"])
    pred_gnn_all.append(p_tracked)
    frame_data["gnn_est"] = p_tracked
    traj_results.append(frame_data)

pred_single_all = np.array(pred_single_all)
pred_simple_all = np.array(pred_simple_all)
pred_snr_all = np.array(pred_snr_all)
pred_wls_all = np.array(pred_wls_all)
pred_crlb_all = np.array(pred_crlb_all)
pred_gnn_all = np.array(pred_gnn_all)

# Compute Metrics
err_single = np.linalg.norm(pred_single_all - true_traj, axis=1)
err_simple = np.linalg.norm(pred_simple_all - true_traj, axis=1)
err_snr = np.linalg.norm(pred_snr_all - true_traj, axis=1)
err_wls = np.linalg.norm(pred_wls_all - true_traj, axis=1)
err_gnn = np.linalg.norm(pred_gnn_all - true_traj, axis=1)

rmse_single = float(np.sqrt(np.mean(err_single ** 2)))
rmse_simple = float(np.sqrt(np.mean(err_simple ** 2)))
rmse_snr = float(np.sqrt(np.mean(err_snr ** 2)))
rmse_wls = float(np.sqrt(np.mean(err_wls ** 2)))
rmse_gnn = float(np.sqrt(np.mean(err_gnn ** 2)))
crlb_mean = float(np.mean(pred_crlb_all))
gain_vs_simple = ((rmse_simple - rmse_gnn) / rmse_simple) * 100.0
gain_vs_wls = ((rmse_wls - rmse_gnn) / rmse_wls) * 100.0

# -------------------------------------------------------------
# Live KPI Metrics Cards
# -------------------------------------------------------------
kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
with kpi1:
    st.markdown("<div class='metric-card'><div class='metric-lbl'>Proposed GNN RMSE</div><div class='metric-val' style='color:#e74c3c;'>{:.2f} m</div><div>MAE: {:.2f}m</div></div>".format(rmse_gnn, np.mean(err_gnn)), unsafe_allow_html=True)
with kpi2:
    st.markdown("<div class='metric-card'><div class='metric-lbl'>Inv-Variance WLS RMSE</div><div class='metric-val' style='color:#f39c12;'>{:.2f} m</div><div>MAE: {:.2f}m</div></div>".format(rmse_wls, np.mean(err_wls)), unsafe_allow_html=True)
with kpi3:
    st.markdown("<div class='metric-card'><div class='metric-lbl'>Simple Avg RMSE</div><div class='metric-val' style='color:#9b59b6;'>{:.2f} m</div><div>MAE: {:.2f}m</div></div>".format(rmse_simple, np.mean(err_simple)), unsafe_allow_html=True)
with kpi4:
    color_gain = "#2ecc71" if gain_vs_simple >= 50.0 else "#f39c12"
    st.markdown("<div class='metric-card'><div class='metric-lbl'>Gain vs. Baselines</div><div class='metric-val' style='color:{};'>+{:.1f} %</div><div>vs WLS: +{:.1f}%</div></div>".format(color_gain, gain_vs_simple, gain_vs_wls), unsafe_allow_html=True)
with kpi5:
    gamma_tot, _, _ = get_itur_weather_attenuation(rain_rate, carrier_freq_ghz)
    st.markdown("<div class='metric-card'><div class='metric-lbl'>CRLB Physics Limit</div><div class='metric-val' style='color:#3498db;'>{:.2f} m</div><div>ITU-R Loss: {:.2f} dB/km</div></div>".format(crlb_mean, gamma_tot), unsafe_allow_html=True)

# -------------------------------------------------------------
# Coordinate Conversions for Map
# -------------------------------------------------------------
sensor_lats, sensor_lons = [], []
for sp in sensor_pos:
    lat, lon = meters_to_latlon(sp[0], sp[1], area_size=area_size)
    sensor_lats.append(lat)
    sensor_lons.append(lon)

true_lats, true_lons = [], []
wls_lats, wls_lons = [], []
simple_lats, simple_lons = [], []
gnn_lats, gnn_lons = [], []
for pt in true_traj:
    la, lo = meters_to_latlon(pt[0], pt[1], area_size=area_size)
    true_lats.append(la)
    true_lons.append(lo)
for pt in pred_wls_all:
    la, lo = meters_to_latlon(pt[0], pt[1], area_size=area_size)
    wls_lats.append(la)
    wls_lons.append(lo)
for pt in pred_simple_all:
    la, lo = meters_to_latlon(pt[0], pt[1], area_size=area_size)
    simple_lats.append(la)
    simple_lons.append(lo)
for pt in pred_gnn_all:
    la, lo = meters_to_latlon(pt[0], pt[1], area_size=area_size)
    gnn_lats.append(la)
    gnn_lons.append(lo)

zoom_map = {100.0: 17.5, 250.0: 16.8, 500.0: 15.8, 1000.0: 14.8}
map_settings = dict(
    style="open-street-map",
    center=dict(lat=RVCE_LAT, lon=RVCE_LON),
    zoom=zoom_map.get(area_size, 15.8)
)

buildings, foliage_zones = get_rvce_campus_features(area_size)

# Helper function to add campus polygons (showlegend=False strictly)
def add_campus_footprints(fig):
    for b in buildings:
        xmin, xmax, ymin, ymax = b["bbox"]
        p_corners = [[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax], [xmin, ymin]]
        b_lats, b_lons = [], []
        for c in p_corners:
            la, lo = meters_to_latlon(c[0], c[1], area_size=area_size)
            b_lats.append(la)
            b_lons.append(lo)
        fig.add_trace(ScatterMapTrace(
            lat=b_lats, lon=b_lons, mode='lines',
            fill='toself', fillcolor='rgba(231, 76, 60, 0.22)',
            line=dict(color='#e74c3c', width=1.5),
            hoverinfo='text', text=b["name"], showlegend=False
        ))
    for f in foliage_zones:
        xmin, xmax, ymin, ymax = f["bbox"]
        p_corners = [[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax], [xmin, ymin]]
        f_lats, f_lons = [], []
        for c in p_corners:
            la, lo = meters_to_latlon(c[0], c[1], area_size=area_size)
            f_lats.append(la)
            f_lons.append(lo)
        fig.add_trace(ScatterMapTrace(
            lat=f_lats, lon=f_lons, mode='lines',
            fill='toself', fillcolor='rgba(46, 204, 113, 0.22)',
            line=dict(color='#2ecc71', width=1.5),
            hoverinfo='text', text=f["name"], showlegend=False
        ))

# -------------------------------------------------------------
# Mode Selection & Rendering (Strict 5-Item Legend)
# -------------------------------------------------------------
st.subheader("🗺️ RVCE Campus 5G Digital Twin Map (OpenStreetMap Tiles)")

if "Mode 1" in view_mode:
    # -------------------------------------------------------------
    # MODE 1: Continuous Live Tracking (Smooth Auto-Play via Plotly Frames)
    # -------------------------------------------------------------
    st.info("▶ **Continuous Live Tracking Mode**: Click 'Play' below the map to trigger smooth 50ms animation across the RVCE campus trajectory.")
    
    fig_anim = go.Figure()
    add_campus_footprints(fig_anim)

    # 1. Towers (Legend Item 1)
    fig_anim.add_trace(ScatterMapTrace(
        lat=sensor_lats, lon=sensor_lons, mode='markers',
        marker=dict(size=12, color='#27ae60'),
        name='5G Towers (Active LoS / Blocked NLoS)',
        hoverinfo='text', text=[f"gNodeB #{i+1}" for i in range(num_sensors)]
    ))

    # 2. Mesh Links (Legend Item 2)
    adj_init = traj_results[0]["adj_matrix"]
    edge_lats_0, edge_lons_0 = [], []
    for i in range(num_sensors):
        for j in range(i + 1, num_sensors):
            if adj_init[i, j] > 0.5:
                edge_lats_0.extend([sensor_lats[i], sensor_lats[j], None])
                edge_lons_0.extend([sensor_lons[i], sensor_lons[j], None])
    fig_anim.add_trace(ScatterMapTrace(
        lat=edge_lats_0, lon=edge_lons_0, mode='lines',
        line=dict(color='rgba(160, 160, 160, 0.45)', width=1.5),
        name='5G Mesh Links', hoverinfo='none'
    ))

    # 3. True Target Path (Legend Item 3)
    fig_anim.add_trace(ScatterMapTrace(
        lat=[true_lats[0]], lon=[true_lons[0]], mode='lines',
        line=dict(color='#2ecc71', width=3.5), name='True Target Path'
    ))

    # 4. WLS Inv-Variance Path (Legend Item 4)
    fig_anim.add_trace(ScatterMapTrace(
        lat=[wls_lats[0]], lon=[wls_lons[0]], mode='lines',
        line=dict(color='#f39c12', width=2.5), name='Inv-Variance WLS Path (Baseline)'
    ))

    # 5. Proposed GNN Path (Legend Item 5)
    fig_anim.add_trace(ScatterMapTrace(
        lat=[gnn_lats[0]], lon=[gnn_lons[0]], mode='lines',
        line=dict(color='#e74c3c', width=3.5), name='Proposed GNN Path (Our Model)'
    ))

    # Active step dots (showlegend=False)
    fig_anim.add_trace(ScatterMapTrace(
        lat=[true_lats[0]], lon=[true_lons[0]], mode='markers',
        marker=dict(size=16, color='#2ecc71'), hoverinfo='text', text=['Target (Ground Truth)'],
        showlegend=False
    ))
    fig_anim.add_trace(ScatterMapTrace(
        lat=[gnn_lats[0]], lon=[gnn_lons[0]], mode='markers',
        marker=dict(size=14, color='#e74c3c'), hoverinfo='text', text=['Proposed GNN Estimate'],
        showlegend=False
    ))
    fig_anim.add_trace(ScatterMapTrace(
        lat=[wls_lats[0]], lon=[wls_lons[0]], mode='markers',
        marker=dict(size=10, color='#f39c12'), hoverinfo='text', text=['Inv-Variance WLS Baseline'],
        showlegend=False
    ))

    # Build animated frames
    frames = []
    num_static_traces = len(fig_anim.data) - 6 # 6 dynamic traces
    for k in range(TOTAL_FRAMES):
        f_traces = [
            ScatterMapTrace(lat=true_lats[:k+1], lon=true_lons[:k+1]),
            ScatterMapTrace(lat=wls_lats[:k+1], lon=wls_lons[:k+1]),
            ScatterMapTrace(lat=gnn_lats[:k+1], lon=gnn_lons[:k+1]),
            ScatterMapTrace(lat=[true_lats[k]], lon=[true_lons[k]]),
            ScatterMapTrace(lat=[gnn_lats[k]], lon=[gnn_lons[k]]),
            ScatterMapTrace(lat=[wls_lats[k]], lon=[wls_lons[k]])
        ]
        frames.append(go.Frame(data=f_traces, traces=list(range(num_static_traces, num_static_traces + 6)), name=f"fr{k}"))

    fig_anim.frames = frames

    updatemenus = [
        dict(
            type="buttons",
            direction="left",
            showactive=True,
            x=0.01, y=0.08,
            xanchor="left", yanchor="bottom",
            bgcolor="#1e222d", font=dict(color="white"),
            buttons=[
                dict(
                    label="▶ Play",
                    method="animate",
                    args=[None, dict(frame=dict(duration=50, redraw=True), fromcurrent=True, mode="immediate")]
                ),
                dict(
                    label="⏸ Pause",
                    method="animate",
                    args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]
                )
            ]
        )
    ]

    fig_anim.update_layout(
        **{MAP_KWARG: map_settings},
        updatemenus=updatemenus,
        margin=dict(l=0, r=0, t=0, b=0),
        height=580,
        legend=dict(x=0.01, y=0.99, bgcolor='rgba(14, 17, 23, 0.88)', font=dict(color='white', size=11))
    )
    st.plotly_chart(fig_anim, use_container_width=True)

elif "Mode 2" in view_mode:
    # -------------------------------------------------------------
    # MODE 2: Frame-by-Frame Inspector (Step & Scrub with Prev/Next buttons)
    # -------------------------------------------------------------
    if "step_idx" not in st.session_state:
        st.session_state["step_idx"] = TOTAL_FRAMES // 2

    c_prev, c_slide, c_next = st.columns([1, 4, 1])
    with c_prev:
        if st.button("◀ Prev Step", use_container_width=True):
            st.session_state["step_idx"] = max(0, st.session_state["step_idx"] - 1)
    with c_next:
        if st.button("Next Step ▶", use_container_width=True):
            st.session_state["step_idx"] = min(TOTAL_FRAMES - 1, st.session_state["step_idx"] + 1)
    with c_slide:
        sel_step = st.slider("Step Scrub", min_value=1, max_value=TOTAL_FRAMES, value=st.session_state["step_idx"] + 1, label_visibility="collapsed") - 1
        st.session_state["step_idx"] = sel_step

    cur_idx = st.session_state["step_idx"]
    cur_f_data = traj_results[cur_idx]

    col_map_2, col_readout = st.columns([4, 1])

    with col_readout:
        st.markdown(f"### 📍 Frame {cur_idx + 1} / {TOTAL_FRAMES}")
        st.markdown(f"""
        - **Proposed GNN Error:** `{err_gnn[cur_idx]:.2f} m`
        - **Inv-Variance WLS Error:** `{err_wls[cur_idx]:.2f} m`
        - **Simple Avg Error:** `{err_simple[cur_idx]:.2f} m`
        - **CRLB Bound:** `{pred_crlb_all[cur_idx]:.2f} m`
        - **LoS Towers:** `{np.sum(~cur_f_data['is_nlos'])} / {num_sensors}`
        - **Blocked (NLoS):** `{np.sum(cur_f_data['is_nlos'])} / {num_sensors}`
        - **Clutter Detections:** `{len(cur_f_data['clutter_blips'])}`
        """)

    with col_map_2:
        fig_fbf = go.Figure()
        add_campus_footprints(fig_fbf)

        # 1. Towers colored by LoS / NLoS (Legend Item 1)
        sensor_colors = []
        for idx_s, nlos_s in enumerate(cur_f_data["is_nlos"]):
            if not cur_f_data["active_mask"][idx_s]:
                sensor_colors.append('#7f8c8d') # Gray dropped
            elif nlos_s:
                sensor_colors.append('#f39c12') # Orange NLoS
            else:
                sensor_colors.append('#27ae60') # Green LoS

        fig_fbf.add_trace(ScatterMapTrace(
            lat=sensor_lats, lon=sensor_lons, mode='markers',
            marker=dict(size=14, color=sensor_colors),
            name='5G Towers (Active LoS / Blocked NLoS)',
            hoverinfo='text',
            text=[f"Tower #{i+1} | {'NLoS Obstructed' if cur_f_data['is_nlos'][i] else 'LoS Clean'} | SNR: {cur_f_data['snr_db'][i]:.1f} dB" for i in range(num_sensors)]
        ))

        # 2. 5G Mesh Links for Current Frame (Legend Item 2)
        adj_c = cur_f_data["adj_matrix"]
        edge_lats_c, edge_lons_c = [], []
        for i in range(num_sensors):
            for j in range(i + 1, num_sensors):
                if adj_c[i, j] > 0.5:
                    edge_lats_c.extend([sensor_lats[i], sensor_lats[j], None])
                    edge_lons_c.extend([sensor_lons[i], sensor_lons[j], None])

        fig_fbf.add_trace(ScatterMapTrace(
            lat=edge_lats_c, lon=edge_lons_c, mode='lines',
            line=dict(color='rgba(160, 160, 160, 0.45)', width=1.5),
            name='5G Mesh Links', hoverinfo='none'
        ))

        # 3. True Target Path up to current step (Legend Item 3)
        fig_fbf.add_trace(ScatterMapTrace(
            lat=true_lats[:cur_idx+1], lon=true_lons[:cur_idx+1], mode='lines',
            line=dict(color='#2ecc71', width=3.5), name='True Target Path'
        ))

        # 4. WLS Inv-Variance Path up to current step (Legend Item 4)
        fig_fbf.add_trace(ScatterMapTrace(
            lat=wls_lats[:cur_idx+1], lon=wls_lons[:cur_idx+1], mode='lines',
            line=dict(color='#f39c12', width=2.5), name='Inv-Variance WLS Path (Baseline)'
        ))

        # 5. Proposed GNN Path up to current step (Legend Item 5)
        fig_fbf.add_trace(ScatterMapTrace(
            lat=gnn_lats[:cur_idx+1], lon=gnn_lons[:cur_idx+1], mode='lines',
            line=dict(color='#e74c3c', width=3.5), name='Proposed GNN Path (Our Model)'
        ))

        # Raw Clutter Blips (showlegend=False, opacity=0.25)
        c_blips = cur_f_data["clutter_blips"]
        if len(c_blips) > 0:
            c_lats, c_lons = [], []
            for cb in c_blips:
                la, lo = meters_to_latlon(cb[0], cb[1], area_size=area_size)
                c_lats.append(la)
                c_lons.append(lo)
            fig_fbf.add_trace(ScatterMapTrace(
                lat=c_lats, lon=c_lons, mode='markers',
                marker=dict(size=7, color='#e74c3c', opacity=0.25),
                hoverinfo='text', text=['False-Alarm Clutter Detection (Gated Out)'],
                showlegend=False
            ))

        # Current frame target markers (showlegend=False)
        fig_fbf.add_trace(ScatterMapTrace(
            lat=[true_lats[cur_idx]], lon=[true_lons[cur_idx]], mode='markers',
            marker=dict(size=18, color='#2ecc71'), hoverinfo='text', text=[f"Ground Truth: ({true_traj[cur_idx,0]:.1f}m, {true_traj[cur_idx,1]:.1f}m)"],
            showlegend=False
        ))
        fig_fbf.add_trace(ScatterMapTrace(
            lat=[gnn_lats[cur_idx]], lon=[gnn_lons[cur_idx]], mode='markers',
            marker=dict(size=15, color='#e74c3c'), hoverinfo='text', text=[f"GNN Estimate: Error = {err_gnn[cur_idx]:.2f}m"],
            showlegend=False
        ))
        fig_fbf.add_trace(ScatterMapTrace(
            lat=[wls_lats[cur_idx]], lon=[wls_lons[cur_idx]], mode='markers',
            marker=dict(size=11, color='#f39c12'), hoverinfo='text', text=[f"WLS Baseline: Error = {err_wls[cur_idx]:.2f}m"],
            showlegend=False
        ))

        fig_fbf.update_layout(
            **{MAP_KWARG: map_settings},
            margin=dict(l=0, r=0, t=0, b=0),
            height=580,
            legend=dict(x=0.01, y=0.99, bgcolor='rgba(14, 17, 23, 0.88)', font=dict(color='white', size=11))
        )
        st.plotly_chart(fig_fbf, use_container_width=True)

else:
    # -------------------------------------------------------------
    # MODE 3: Full Trajectory Overview (Static Map)
    # -------------------------------------------------------------
    st.info("🗺️ **Full Trajectory Overview Mode**: Displaying the complete 60-step localization trails across the RVCE campus.")

    fig_full = go.Figure()
    add_campus_footprints(fig_full)

    # 1. 5G Towers (Legend Item 1)
    fig_full.add_trace(ScatterMapTrace(
        lat=sensor_lats, lon=sensor_lons, mode='markers',
        marker=dict(size=14, color='#27ae60'),
        name='5G Towers (Active LoS / Blocked NLoS)',
        hoverinfo='text', text=[f"gNodeB #{i+1}" for i in range(num_sensors)]
    ))

    # 2. 5G Mesh Links (Legend Item 2)
    adj_f = traj_results[TOTAL_FRAMES // 2]["adj_matrix"]
    edge_lats_all, edge_lons_all = [], []
    for i in range(num_sensors):
        for j in range(i + 1, num_sensors):
            if adj_f[i, j] > 0.5:
                edge_lats_all.extend([sensor_lats[i], sensor_lats[j], None])
                edge_lons_all.extend([sensor_lons[i], sensor_lons[j], None])

    fig_full.add_trace(ScatterMapTrace(
        lat=edge_lats_all, lon=edge_lons_all, mode='lines',
        line=dict(color='rgba(160, 160, 160, 0.45)', width=1.5),
        name='5G Mesh Links', hoverinfo='none'
    ))

    # 3. True Target Path (Legend Item 3)
    fig_full.add_trace(ScatterMapTrace(
        lat=true_lats, lon=true_lons, mode='lines',
        line=dict(color='#2ecc71', width=4), name='True Target Path'
    ))

    # 4. WLS Inv-Variance Path (Legend Item 4)
    fig_full.add_trace(ScatterMapTrace(
        lat=wls_lats, lon=wls_lons, mode='lines',
        line=dict(color='#f39c12', width=2.5), name='Inv-Variance WLS Path (Baseline)'
    ))

    # 5. Proposed GNN Path (Legend Item 5)
    fig_full.add_trace(ScatterMapTrace(
        lat=gnn_lats, lon=gnn_lons, mode='lines',
        line=dict(color='#e74c3c', width=4), name='Proposed GNN Path (Our Model)'
    ))

    fig_full.update_layout(
        **{MAP_KWARG: map_settings},
        margin=dict(l=0, r=0, t=0, b=0),
        height=580,
        legend=dict(x=0.01, y=0.99, bgcolor='rgba(14, 17, 23, 0.88)', font=dict(color='white', size=11))
    )
    st.plotly_chart(fig_full, use_container_width=True)

# -------------------------------------------------------------
# Live Actual vs. Predicted (X, Y) Coordinates Comparison Chart
# -------------------------------------------------------------
st.subheader("📊 Live Actual vs. Predicted (X, Y) Trajectory Tracking")
col_xy1, col_xy2 = st.columns(2)

frames_arr = np.arange(1, TOTAL_FRAMES + 1)
with col_xy1:
    fig_x = go.Figure()
    fig_x.add_trace(go.Scatter(x=frames_arr, y=true_traj[:, 0], mode='lines', name='Actual X (True)', line=dict(color='#2ecc71', width=3)))
    fig_x.add_trace(go.Scatter(x=frames_arr, y=pred_gnn_all[:, 0], mode='lines', name='Predicted X (GNN)', line=dict(color='#e74c3c', width=2.5)))
    fig_x.add_trace(go.Scatter(x=frames_arr, y=pred_wls_all[:, 0], mode='lines', name='Predicted X (WLS)', line=dict(color='#f39c12', width=1.5, dash='dot')))
    fig_x.update_layout(
        title="X-Coordinate Tracking: Actual vs. Predicted",
        xaxis_title="Simulation Step / Frame",
        yaxis_title="X Position (meters)",
        template="plotly_dark",
        margin=dict(l=40, r=20, t=40, b=30),
        height=300,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_x, use_container_width=True)

with col_xy2:
    fig_y = go.Figure()
    fig_y.add_trace(go.Scatter(x=frames_arr, y=true_traj[:, 1], mode='lines', name='Actual Y (True)', line=dict(color='#2ecc71', width=3)))
    fig_y.add_trace(go.Scatter(x=frames_arr, y=pred_gnn_all[:, 1], mode='lines', name='Predicted Y (GNN)', line=dict(color='#e74c3c', width=2.5)))
    fig_y.add_trace(go.Scatter(x=frames_arr, y=pred_wls_all[:, 1], mode='lines', name='Predicted Y (WLS)', line=dict(color='#f39c12', width=1.5, dash='dot')))
    fig_y.update_layout(
        title="Y-Coordinate Tracking: Actual vs. Predicted",
        xaxis_title="Simulation Step / Frame",
        yaxis_title="Y Position (meters)",
        template="plotly_dark",
        margin=dict(l=40, r=20, t=40, b=30),
        height=300,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_y, use_container_width=True)

# -------------------------------------------------------------
# Analytical Performance Charts (Error & CDF)
# -------------------------------------------------------------
col_chart1, col_chart2 = st.columns(2)

with col_chart1:
    st.subheader("📈 Real-Time Tracking Error (m) vs. Frame")
    df_err = pd.DataFrame({
        "Frame": frames_arr,
        "Proposed GNN": err_gnn,
        "Inv-Variance WLS": err_wls,
        "SNR-Weighted Avg": err_snr,
        "Simple Averaging": err_simple,
        "Analytical CRLB": pred_crlb_all
    })
    fig_err = px.line(
        df_err, x="Frame",
        y=["Proposed GNN", "Inv-Variance WLS", "SNR-Weighted Avg", "Simple Averaging", "Analytical CRLB"],
        color_discrete_map={
            "Proposed GNN": "#e74c3c",
            "Inv-Variance WLS": "#f39c12",
            "SNR-Weighted Avg": "#1abc9c",
            "Simple Averaging": "#9b59b6",
            "Analytical CRLB": "#3498db"
        }
    )
    fig_err.update_layout(
        yaxis_title="Error (meters)",
        template="plotly_dark",
        margin=dict(l=40, r=20, t=20, b=30),
        height=320,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_err, use_container_width=True)

with col_chart2:
    st.subheader("📊 Empirical Error CDF (Cumulative Distribution)")
    sorted_gnn = np.sort(err_gnn)
    sorted_wls = np.sort(err_wls)
    sorted_simple = np.sort(err_simple)
    sorted_snr = np.sort(err_snr)
    p_cdf = np.linspace(0, 1, len(sorted_gnn))

    fig_cdf = go.Figure()
    fig_cdf.add_trace(go.Scatter(x=sorted_gnn, y=p_cdf, mode='lines', name='Proposed GNN', line=dict(color='#e74c3c', width=3)))
    fig_cdf.add_trace(go.Scatter(x=sorted_wls, y=p_cdf, mode='lines', name='Inv-Variance WLS', line=dict(color='#f39c12', width=2.5)))
    fig_cdf.add_trace(go.Scatter(x=sorted_snr, y=p_cdf, mode='lines', name='SNR-Weighted Avg', line=dict(color='#1abc9c', width=2)))
    fig_cdf.add_trace(go.Scatter(x=sorted_simple, y=p_cdf, mode='lines', name='Simple Averaging', line=dict(color='#9b59b6', width=2)))
    fig_cdf.add_vline(x=4.0, line_dash="dash", line_color="#f39c12", annotation_text="Target (<4.0m)", annotation_position="top left")
    fig_cdf.update_layout(
        xaxis_title="Localization Error (meters)",
        yaxis_title="Probability P(Error ≤ x)",
        template="plotly_dark",
        margin=dict(l=40, r=20, t=20, b=30),
        height=320,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig_cdf, use_container_width=True)

# -------------------------------------------------------------
# Detailed Telecommunication Data Export
# -------------------------------------------------------------
st.subheader("📥 Export Digital Twin Simulation Telemetry")
df_summary = pd.DataFrame({
    "Step": frames_arr,
    "True_X_m": true_traj[:, 0],
    "True_Y_m": true_traj[:, 1],
    "GNN_X_m": pred_gnn_all[:, 0],
    "GNN_Y_m": pred_gnn_all[:, 1],
    "WLS_X_m": pred_wls_all[:, 0],
    "WLS_Y_m": pred_wls_all[:, 1],
    "SimpleAvg_X_m": pred_simple_all[:, 0],
    "SimpleAvg_Y_m": pred_simple_all[:, 1],
    "GNN_Error_m": err_gnn,
    "WLS_Error_m": err_wls,
    "SimpleAvg_Error_m": err_simple,
    "CRLB_Bound_m": pred_crlb_all
})

csv_bytes = df_summary.to_csv(index=False).encode('utf-8')
st.download_button(
    label="Download 60-Step Trajectory Benchmark CSV",
    data=csv_bytes,
    file_name="rvce_5g_trajectory_run.csv",
    mime="text/csv"
)

st.markdown("---")
st.caption("RV College of Engineering (RVCE) | Cooperative Target Localization Using Graph Neural Networks in 5G Networks")
