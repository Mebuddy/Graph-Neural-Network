"""
Literature-Backed 5G Campus Channel & Impairment Engine (channel_models_5g.py)
Implements ITU-R P.838-3, ITU-R P.676-12, ITU-R P.833-10, ITU-R P.2109-2,
and 3GPP TR 38.901 physical-layer propagation models for 3.5 GHz and 28 GHz.
"""

import math
import numpy as np

# RVCE Campus Geographic Reference
RVCE_LAT = 12.9237
RVCE_LON = 77.4987
METERS_PER_DEG_LAT = 111000.0
METERS_PER_DEG_LON = 111000.0 * math.cos(math.radians(RVCE_LAT)) # ~108,187m

def meters_to_latlon(x, y, area_size=500.0, center_lat=RVCE_LAT, center_lon=RVCE_LON):
    """Converts local 2D arena coordinates [0, area_size] to GPS Latitude/Longitude."""
    d_lat = (y - area_size / 2.0) / METERS_PER_DEG_LAT
    d_lon = (x - area_size / 2.0) / METERS_PER_DEG_LON
    return center_lat + d_lat, center_lon + d_lon

def latlon_to_meters(lat, lon, area_size=500.0, center_lat=RVCE_LAT, center_lon=RVCE_LON):
    """Converts GPS Latitude/Longitude to local 2D arena coordinates [0, area_size]."""
    y = (lat - center_lat) * METERS_PER_DEG_LAT + area_size / 2.0
    x = (lon - center_lon) * METERS_PER_DEG_LON + area_size / 2.0
    return x, y

def get_rvce_campus_features(area_size=500.0):
    """
    Returns simulated RVCE academic buildings and tree foliage zones
    scaled to the current arena size.
    """
    buildings = [
        {
            "name": "RVCE Administrative & Exam Block",
            "bbox": [0.35 * area_size, 0.48 * area_size, 0.60 * area_size, 0.75 * area_size],
            "color": "#e74c3c"
        },
        {
            "name": "RVCE EC & CS Engineering Complex",
            "bbox": [0.55 * area_size, 0.72 * area_size, 0.45 * area_size, 0.65 * area_size],
            "color": "#e67e22"
        },
        {
            "name": "RVCE Mechanical & Civil Workshops",
            "bbox": [0.20 * area_size, 0.35 * area_size, 0.25 * area_size, 0.42 * area_size],
            "color": "#9b59b6"
        },
        {
            "name": "RVCE Central Library & Auditorium",
            "bbox": [0.65 * area_size, 0.82 * area_size, 0.20 * area_size, 0.38 * area_size],
            "color": "#34495e"
        }
    ]

    foliage_zones = [
        {
            "name": "RVCE Sports Grounds & Lawn Canopy",
            "bbox": [0.10 * area_size, 0.30 * area_size, 0.68 * area_size, 0.90 * area_size],
            "color": "#27ae60"
        },
        {
            "name": "RVCE Botanical Garden & Arboretum",
            "bbox": [0.40 * area_size, 0.55 * area_size, 0.32 * area_size, 0.48 * area_size],
            "color": "#2ecc71"
        }
    ]
    return buildings, foliage_zones

def line_intersects_rect(p1, p2, rect):
    """
    Checks if a 2D line segment between p1 and p2 intersects an axis-aligned rectangle [x_min, x_max, y_min, y_max].
    Returns (intersects: bool, estimated_traversed_length: float).
    """
    xmin, xmax, ymin, ymax = rect
    # Sample 15 points along the segment to estimate traversal length
    t = np.linspace(0, 1, 15)
    xs = p1[0] + t * (p2[0] - p1[0])
    ys = p1[1] + t * (p2[1] - p1[1])
    inside = (xs >= xmin) & (xs <= xmax) & (ys >= ymin) & (ys <= ymax)
    if not np.any(inside):
        return False, 0.0
    # Traversed length fraction
    frac = np.mean(inside)
    dist = np.linalg.norm(p2 - p1)
    return True, frac * dist

# -------------------------------------------------------------
# 1. ITU-R P.838 / P.676 Rain and Gas Attenuation
# -------------------------------------------------------------
def get_itur_weather_attenuation(rain_rate_mm_h, freq_ghz=28.0):
    """
    Computes specific rain attenuation (dB/km) and gaseous attenuation (dB/km)
    based on ITU-R P.838-3 and ITU-R P.676-12 for 3.5 GHz and 28 GHz.
    """
    if freq_ghz >= 20.0: # 28 GHz mmWave
        k_coeff = 0.1776
        alpha_coeff = 1.0107
        gamma_gas = 0.12 + 0.05 * (rain_rate_mm_h / 50.0)
    else: # 3.5 GHz Sub-6 GHz
        k_coeff = 0.000185
        alpha_coeff = 1.15
        gamma_gas = 0.008 + 0.002 * (rain_rate_mm_h / 50.0)

    if rain_rate_mm_h <= 0.0:
        gamma_rain = 0.0
    else:
        gamma_rain = k_coeff * (rain_rate_mm_h ** alpha_coeff)

    return gamma_rain + gamma_gas, gamma_rain, gamma_gas

# -------------------------------------------------------------
# 2. ITU-R P.833-10 Campus Foliage Loss
# -------------------------------------------------------------
def get_itur_foliage_loss(d_veg_meters, freq_ghz=28.0):
    """
    ITU-R P.833-10 vegetation attenuation:
    L_veg = A_m * (1 - exp(-d_veg * gamma_veg / A_m))
    """
    if d_veg_meters <= 0.0:
        return 0.0
    if freq_ghz >= 20.0: # 28 GHz
        A_m = 28.0 # Maximum attenuation (dB)
        gamma_veg = 1.25 # dB/m specific attenuation
    else: # 3.5 GHz
        A_m = 14.0 # Maximum attenuation (dB)
        gamma_veg = 0.35 # dB/m specific attenuation

    loss_db = A_m * (1.0 - math.exp(-d_veg_meters * gamma_veg / A_m))
    return float(loss_db)

# -------------------------------------------------------------
# 3. ITU-R P.2109-2 & 3GPP Building Penetration Loss
# -------------------------------------------------------------
def get_building_penetration_loss(freq_ghz=28.0):
    """
    Standard building entry/wall loss for concrete blocks.
    ITU-R P.2109-2 & 3GPP TR 38.901:
    L_wall = 5.0 + 4.0 * freq_ghz (dB) capped to practical urban micro limits.
    """
    raw_loss = 5.0 + 4.0 * freq_ghz
    if freq_ghz >= 20.0:
        return min(42.0, raw_loss) # 42 dB penetration loss at 28 GHz
    else:
        return min(22.0, raw_loss) # ~19-22 dB penetration loss at 3.5 GHz

# -------------------------------------------------------------
# 4. Temporal Motion-Aware GNN Tracking Wrapper
# -------------------------------------------------------------
class TemporalMotionAwareTracker:
    """
    Kinematics-informed temporal tracking wrapper.
    Blends the spatial GNN observation with a smoothed displacement velocity state
    and bounds unphysical instantaneous acceleration jumps caused by NLoS transitions and clutter blips.
    """
    def __init__(self, alpha_v=0.45, beta_p=0.45, max_speed_m_s=25.0, max_jump_m=12.0, dt=1.0):
        self.alpha_v = alpha_v
        self.beta_p = beta_p
        self.max_speed = max_speed_m_s
        self.max_jump = max_jump_m
        self.dt = dt
        self.p_prev = None
        self.v_prev = np.zeros(2, dtype=np.float32)

    def reset(self):
        self.p_prev = None
        self.v_prev = np.zeros(2, dtype=np.float32)

    def update(self, raw_gnn_pos):
        raw_pos = np.copy(raw_gnn_pos).astype(np.float32)
        if self.p_prev is None:
            self.p_prev = raw_pos
            self.v_prev = np.zeros(2, dtype=np.float32)
            return np.copy(raw_pos)

        # Prior position from velocity state
        p_prior = self.p_prev + self.v_prev * self.dt

        # Spatial innovation jump clamping
        innovation = raw_pos - p_prior
        inn_dist = np.linalg.norm(innovation)
        if inn_dist > self.max_jump:
            raw_pos = p_prior + innovation * (self.max_jump / inn_dist)

        # Velocity bounds check
        disp = raw_pos - self.p_prev
        speed = np.linalg.norm(disp) / self.dt
        if speed > self.max_speed:
            disp = disp * (self.max_speed * self.dt / speed)
            raw_pos = self.p_prev + disp

        # Fuse GNN detection with kinematic prior
        p_est = self.beta_p * raw_pos + (1.0 - self.beta_p) * p_prior

        # Update smoothed velocity
        v_instant = (p_est - self.p_prev) / self.dt
        self.v_prev = self.alpha_v * v_instant + (1.0 - self.alpha_v) * self.v_prev
        self.p_prev = np.copy(p_est)
        return p_est

# -------------------------------------------------------------
# 5. Comprehensive 5G Campus Link Simulation Function
# -------------------------------------------------------------
def simulate_campus_network_frame(
    sensor_pos,
    target_pos,
    area_size=500.0,
    carrier_freq_ghz=28.0,
    rain_rate_mm_h=0.0,
    enable_building_nlos=True,
    enable_foliage=True,
    enable_clock_jitter=True,
    enable_clutter=True,
    dropped_sensor_indices=None,
    k_neighbors=4,
    sigma0=0.9,
    topology_type="knn"
):
    """
    Simulates physical-layer 5G radio propagation and observable node/edge features
    with authentic ITU-R and 3GPP campus channel impairments.
    """
    N = len(sensor_pos)
    d_true = np.linalg.norm(sensor_pos - target_pos, axis=1)
    d_true = np.maximum(d_true, 1.0)

    buildings, foliage_zones = get_rvce_campus_features(area_size)

    # 3GPP Urban Micro Path Loss exponents
    alpha_los = 2.4 if carrier_freq_ghz >= 20.0 else 2.1
    alpha_nlos = 3.5 if carrier_freq_ghz >= 20.0 else 3.1
    p_tx_dbm = 23.0
    noise_floor_dbm = -90.0

    # Path loss baseline
    base_pl = 38.4 if carrier_freq_ghz >= 20.0 else 32.4
    shadow_fading = np.random.normal(0.0, 3.0, size=(N,))

    # Weather attenuation
    gamma_weather, _, _ = get_itur_weather_attenuation(rain_rate_mm_h, freq_ghz=carrier_freq_ghz)
    weather_loss_db = gamma_weather * (d_true / 1000.0)

    # Evaluate Building and Foliage intersections per link
    is_nlos = np.zeros(N, dtype=bool)
    building_loss_db = np.zeros(N, dtype=np.float32)
    foliage_loss_db = np.zeros(N, dtype=np.float32)

    for i in range(N):
        p_sensor = sensor_pos[i]
        # Check building intersection
        if enable_building_nlos:
            for b in buildings:
                hit, _ = line_intersects_rect(p_sensor, target_pos, b["bbox"])
                if hit:
                    is_nlos[i] = True
                    building_loss_db[i] = get_building_penetration_loss(carrier_freq_ghz)
                    break

        # Check foliage intersection
        if enable_foliage:
            for f in foliage_zones:
                hit, d_veg = line_intersects_rect(p_sensor, target_pos, f["bbox"])
                if hit and d_veg > 0.0:
                    foliage_loss_db[i] += get_itur_foliage_loss(d_veg, carrier_freq_ghz)

    # Inherent random NLoS chance if not already blocked (~15%)
    random_block = np.random.rand(N) < (0.15 + 0.10 * (rain_rate_mm_h / 80.0))
    is_nlos = is_nlos | random_block

    extra_nlos_loss = np.where(is_nlos, np.random.uniform(12.0, 22.0, size=(N,)), 0.0)
    alpha = np.where(is_nlos, alpha_nlos, alpha_los)

    total_pl_db = (
        base_pl
        + 10.0 * alpha * np.log10(d_true)
        + shadow_fading
        + extra_nlos_loss
        + weather_loss_db
        + building_loss_db
        + foliage_loss_db
    )

    snr_db = np.clip(p_tx_dbm - total_pl_db - noise_floor_dbm, 0.0, 50.0)
    snr_lin = 10.0 ** (snr_db / 10.0)

    # CRLB measurement noise variance
    crlb_scale = np.sqrt((10.0 ** 2.0) / (snr_lin + 1e-4))
    scale_noise_multiplier = math.sqrt(area_size / 100.0)
    meas_sigma = (sigma0 * scale_noise_multiplier) * np.clip(crlb_scale, 0.5, 5.0)
    meas_noise = np.random.normal(0.0, 1.0, size=(N, 2)) * meas_sigma[:, None]

    # Asymmetric NLoS multipath delay bias (excess path length per 3GPP TR 38.901)
    ray_dir = (target_pos - sensor_pos) / d_true[:, None]
    nlos_bias_dist = (np.random.exponential(scale=5.0, size=(N,)) + 3.0) * scale_noise_multiplier
    angle_jitter = np.random.uniform(-np.pi / 4, np.pi / 4, size=(N,))
    rot_matrix = np.array([
        [np.cos(angle_jitter), -np.sin(angle_jitter)],
        [np.sin(angle_jitter), np.cos(angle_jitter)]
    ]).transpose(2, 0, 1)
    deflected_dir = np.einsum('nij,nj->ni', rot_matrix, ray_dir)
    nlos_bias_vector = deflected_dir * nlos_bias_dist[:, None]
    spike_noise = np.random.standard_t(df=3, size=(N, 2)) * (1.5 * scale_noise_multiplier)

    # 5G gNodeB clock synchronization jitter (e.g., 5-8 ns -> 1.5 - 2.4 meters)
    if enable_clock_jitter:
        c_light = 3e8
        clock_jitter_ns = np.random.normal(0.0, 6.0, size=(N, 1)) # 6 ns RMS jitter
        clock_offset_m = (clock_jitter_ns * 1e-9) * c_light # ~1.8m jitter
    else:
        clock_offset_m = 0.0

    meas_error = (
        meas_noise
        + np.where(is_nlos[:, None], nlos_bias_vector + spike_noise, 0.0)
        + clock_offset_m
    )
    raw_meas_pos = target_pos + meas_error

    # False-Alarm Clutter Injection & Gating
    clutter_blips = []
    sensor_detections = []
    for i in range(N):
        dets = [raw_meas_pos[i]]
        if enable_clutter and np.random.rand() < 0.35:
            num_clutter = np.random.choice([1, 2])
            for _ in range(num_clutter):
                c_pt = sensor_pos[i] + np.random.uniform(-0.35 * area_size, 0.35 * area_size, size=(2,))
                c_pt = np.clip(c_pt, 0.0, area_size)
                dets.append(c_pt)
                clutter_blips.append(c_pt)
        sensor_detections.append(dets)

    # Strict Spatial Consensus Gating (Pre-Graph Outlier Filter via 2.5 * MAD)
    primary_detections = np.array([dets[0] for dets in sensor_detections], dtype=np.float32)
    cluster_median = np.median(primary_detections, axis=0)
    devs = np.linalg.norm(primary_detections - cluster_median, axis=1)
    mad = np.median(devs)
    # Adaptive threshold: 2.5 * MAD with bounds
    mad_threshold = max(8.0 * scale_noise_multiplier, 2.5 * mad)

    associated_meas_pos = np.zeros((N, 2), dtype=np.float32)
    is_outlier_gated = np.zeros(N, dtype=bool)
    for i in range(N):
        dets = sensor_detections[i]
        valid_candidates = []
        for d in dets:
            dist_to_core = np.linalg.norm(d - cluster_median)
            if dist_to_core <= mad_threshold:
                valid_candidates.append((dist_to_core, d))

        if valid_candidates:
            valid_candidates.sort(key=lambda x: x[0])
            associated_meas_pos[i] = valid_candidates[0][1]
        else:
            # Gated out: point was a ghost clutter blip or severe outlier
            associated_meas_pos[i] = dets[0]
            is_outlier_gated[i] = True
            snr_db[i] = 0.0
            snr_lin[i] = 1e-4

    # Handle sensor dropouts / jammed sensors
    active_mask = np.ones(N, dtype=bool)
    if dropped_sensor_indices:
        for d_idx in dropped_sensor_indices:
            if 0 <= d_idx < N:
                active_mask[d_idx] = False
                snr_db[d_idx] = 0.0
                snr_lin[d_idx] = 1e-4

    soft_link_quality = 1.0 / (1.0 + np.exp(-(snr_db - 15.0) / 4.0))
    soft_link_quality = np.where(is_nlos, soft_link_quality * 0.35, soft_link_quality * 0.95)
    soft_link_quality = np.where(is_outlier_gated, 0.0, soft_link_quality)
    soft_link_quality = np.where(~active_mask, 0.0, soft_link_quality)

    # Scale-Invariant Node Features (8-dim) and PPT Formulation Node Features (7-dim)
    node_features = np.zeros((N, 8), dtype=np.float32)
    node_features[:, 0:2] = sensor_pos / area_size
    node_features[:, 2:4] = associated_meas_pos / area_size
    node_features[:, 4:6] = (associated_meas_pos - sensor_pos) / area_size
    node_features[:, 6] = (snr_db - 20.0) / 15.0
    node_features[:, 7] = soft_link_quality

    ppt_node_features = np.zeros((N, 7), dtype=np.float32)
    ppt_node_features[:, 0:2] = sensor_pos / area_size
    ppt_node_features[:, 2:4] = associated_meas_pos / area_size
    ppt_node_features[:, 4] = meas_sigma / area_size
    ppt_node_features[:, 5] = (snr_db - 20.0) / 15.0
    ppt_node_features[:, 6] = np.where(is_nlos, 0.0, 1.0)

    # Graph Topology: Centralized (Fully Connected) or Distributed (k-NN) per Zou et al., 2024
    dist_matrix = np.linalg.norm(sensor_pos[:, None, :] - sensor_pos[None, :, :], axis=-1)
    adj_matrix = np.zeros((N, N), dtype=np.float32)

    if topology_type.lower() in ["centralized", "fully_connected", "full"]:
        for i in range(N):
            if not active_mask[i] or is_outlier_gated[i]:
                continue
            for j in range(N):
                if i != j and active_mask[j] and not is_outlier_gated[j]:
                    adj_matrix[i, j] = 1.0
    else:
        k_eff = min(k_neighbors, N - 1)
        for i in range(N):
            if not active_mask[i] or is_outlier_gated[i]:
                continue
            sorted_idx = np.argsort(dist_matrix[i])
            count = 0
            for n_idx in sorted_idx[1:]:
                if active_mask[n_idx] and not is_outlier_gated[n_idx]:
                    adj_matrix[i, n_idx] = 1.0
                    adj_matrix[n_idx, i] = 1.0
                    count += 1
                    if count >= k_eff:
                        break

    edge_features = np.zeros((N, N, 6), dtype=np.float32)
    edge_features[:, :, 0:1] = dist_matrix[:, :, None] / area_size
    edge_features[:, :, 1:3] = (sensor_pos[None, :, :] - sensor_pos[:, None, :]) / area_size
    edge_features[:, :, 3:4] = np.linalg.norm(associated_meas_pos[:, None, :] - associated_meas_pos[None, :, :], axis=-1)[:, :, None] / area_size
    edge_features[:, :, 4:6] = (associated_meas_pos[None, :, :] - associated_meas_pos[:, None, :]) / area_size

    # Active baseline calculations & Exact PPT Mathematical Formulations
    active_indices = np.where(active_mask & (~is_outlier_gated))[0]
    if len(active_indices) == 0:
        active_indices = np.where(active_mask)[0]
    if len(active_indices) == 0:
        active_indices = np.arange(N)

    # 1. Single-Sensor Estimation (z_i)
    single_sensor_est = associated_meas_pos[active_indices[0]].copy()

    # 2. Simple Cooperative Averaging (1/M * sum(z_i))
    simple_avg_est = np.mean(associated_meas_pos[active_indices], axis=0)

    # 3. SNR-Weighted Centroid
    active_snr = snr_lin[active_indices]
    snr_weights = active_snr / (np.sum(active_snr) + 1e-6)
    snr_weighted_est = np.sum(associated_meas_pos[active_indices] * snr_weights[:, None], axis=0)

    # 4. Inverse-Variance Weighted Sensor Fusion (PPT Eq: sum(z_i / sigma_i^2) / sum(1 / sigma_i^2))
    meas_vars = np.maximum(meas_sigma[active_indices] ** 2, 1e-4)
    inv_vars = 1.0 / meas_vars
    inv_var_weights = inv_vars / np.sum(inv_vars)
    wls_inv_var_est = np.sum(associated_meas_pos[active_indices] * inv_var_weights[:, None], axis=0)

    # 5. Analytical Cramér-Rao Lower Bound (CRLB) Physics Theoretical Bound: sqrt(tr(J^{-1}))
    crlb_bound = float(np.sqrt(2.0 / np.sum(inv_vars)))

    return {
        "node_features": node_features,
        "ppt_node_features": ppt_node_features,
        "edge_features": edge_features,
        "adj_matrix": adj_matrix,
        "sensor_pos": sensor_pos.astype(np.float32),
        "meas_pos": associated_meas_pos.astype(np.float32),
        "target_pos": target_pos.astype(np.float32),
        "single_sensor_est": single_sensor_est.astype(np.float32),
        "simple_avg_est": simple_avg_est.astype(np.float32),
        "snr_weighted_est": snr_weighted_est.astype(np.float32),
        "wls_inv_var_est": wls_inv_var_est.astype(np.float32),
        "analytical_crlb": crlb_bound,
        "meas_sigma": meas_sigma.astype(np.float32),
        "is_nlos": is_nlos,
        "snr_db": snr_db.astype(np.float32),
        "active_mask": active_mask,
        "clutter_blips": np.array(clutter_blips, dtype=np.float32) if len(clutter_blips) > 0 else np.zeros((0, 2), dtype=np.float32),
        "building_loss_db": building_loss_db,
        "foliage_loss_db": foliage_loss_db,
        "weather_loss_db": weather_loss_db,
        "area_size": area_size
    }
