"""
Fine-Tuning & Adaptive Campus GNN Model Evaluation (train_campus_gnn.py)
Ablation Study (Exp F) across ITU-R Rain, Campus Foliage, Building NLoS, Clock Jitter, and Clutter.
"""

import os
import sys
import math
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from channel_models_5g import simulate_campus_network_frame

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
DATA_DIR = os.path.join(OUTPUT_DIR, "data")
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")

for d in [PLOTS_DIR, DATA_DIR, MODELS_DIR]:
    os.makedirs(d, exist_ok=True)

# -------------------------------------------------------------
# GNN Model Definition (Scale-Invariant Message Passing)
# -------------------------------------------------------------
class EdgeAttentionMessagePassingLayer(nn.Module):
    def __init__(self, node_dim, edge_dim, hidden_dim):
        super().__init__()
        self.msg_mlp = nn.Sequential(
            nn.Linear(node_dim * 2 + edge_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.att_mlp = nn.Sequential(
            nn.Linear(node_dim * 2 + edge_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(node_dim + hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, node_dim)
        )
        self.layer_norm = nn.LayerNorm(node_dim)

    def forward(self, h, e, a):
        B, N, D = h.shape
        h_i = h.unsqueeze(2).expand(B, N, N, D)
        h_j = h.unsqueeze(1).expand(B, N, N, D)
        pair_input = torch.cat([h_i, h_j, e], dim=-1)

        messages = self.msg_mlp(pair_input)
        att_logits = self.att_mlp(pair_input).squeeze(-1)
        mask = (a > 0.5)
        att_logits = att_logits.masked_fill(~mask, -1e9)
        att_weights = F.softmax(att_logits, dim=-1)
        att_weights = torch.where(torch.isnan(att_weights), torch.zeros_like(att_weights), att_weights)

        agg_messages = torch.einsum('bij,bijd->bid', att_weights, messages)
        update_input = torch.cat([h, agg_messages], dim=-1)
        return self.layer_norm(h + self.update_mlp(update_input))


class AdaptiveCampusGNN(nn.Module):
    def __init__(self, node_in_dim=8, edge_in_dim=6, hidden_dim=64, num_layers=3):
        super().__init__()
        self.node_proj = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        self.edge_proj = nn.Sequential(
            nn.Linear(edge_in_dim, 32),
            nn.GELU()
        )
        self.layers = nn.ModuleList([
            EdgeAttentionMessagePassingLayer(node_dim=hidden_dim, edge_dim=32, hidden_dim=hidden_dim)
            for _ in range(num_layers)
        ])
        self.global_att = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1)
        )
        self.readout_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 2)
        )

    def forward(self, x, e, a, snr_centroid, area_size=500.0, return_attention=False):
        h = self.node_proj(x)
        e_feat = self.edge_proj(e)
        for layer in self.layers:
            h = layer(h, e_feat, a)

        scores = self.global_att(h)
        weights = F.softmax(scores, dim=1)
        z = torch.sum(h * weights, dim=1)

        scale_factor = 0.15 * area_size
        residual_offset = self.readout_head(z) * scale_factor
        pos_out = snr_centroid + residual_offset
        if return_attention:
            return pos_out, weights.squeeze(-1)
        return pos_out


class CampusDataset(Dataset):
    def __init__(self, num_samples, area_size=500.0, seed=42):
        self.samples = []
        np.random.seed(seed)
        for _ in range(num_samples):
            N = 12
            sensor_pos = np.random.uniform(0.08 * area_size, 0.92 * area_size, size=(N, 2))
            target_pos = np.random.uniform(0.15 * area_size, 0.85 * area_size, size=(2,))
            carrier = np.random.choice([3.5, 28.0])
            rain = np.random.choice([0.0, 5.0, 25.0, 80.0])

            s = simulate_campus_network_frame(
                sensor_pos=sensor_pos,
                target_pos=target_pos,
                area_size=area_size,
                carrier_freq_ghz=carrier,
                rain_rate_mm_h=rain,
                enable_building_nlos=True,
                enable_foliage=True,
                enable_clock_jitter=True,
                enable_clutter=True,
                k_neighbors=4,
                sigma0=0.9
            )
            self.samples.append(s)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return {
            "x": torch.from_numpy(s["node_features"]),
            "e": torch.from_numpy(s["edge_features"]),
            "a": torch.from_numpy(s["adj_matrix"]),
            "y": torch.from_numpy(s["target_pos"]),
            "snr_avg": torch.from_numpy(s["snr_weighted_est"]),
            "simple_avg": torch.from_numpy(s["simple_avg_est"]),
            "single_sensor": torch.from_numpy(s["single_sensor_est"]),
            "area_size": s["area_size"]
        }


def fine_tune_campus_gnn(base_weights_path, target_weights_path):
    print("--- Fine-Tuning Adaptive Campus GNN on Combined Impairments ---")
    model = AdaptiveCampusGNN().to(DEVICE)
    if os.path.exists(base_weights_path):
        print(f"Initializing from Phase 1/2 base checkpoint: {base_weights_path}")
        model.load_state_dict(torch.load(base_weights_path, map_location=DEVICE))

    # Fast fine-tuning on 1,500 diverse campus impairment graphs across 15 epochs
    print("Generating campus training graphs (1500 samples)...")
    train_ds = CampusDataset(num_samples=1500, area_size=500.0, seed=888)
    # Collate function for variable N if any, but batch size 32 with standard fixed padding or batch_size 1:
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss(beta=2.0)

    for epoch in range(1, 16):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            x = batch["x"].to(DEVICE)
            e = batch["e"].to(DEVICE)
            a = batch["a"].to(DEVICE)
            y = batch["y"].to(DEVICE)
            snr_avg = batch["snr_avg"].to(DEVICE)
            area_sz = batch["area_size"][0].item()

            optimizer.zero_grad()
            pred = model(x, e, a, snr_avg, area_size=area_sz)
            loss = loss_fn(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            total_loss += loss.item() * len(y)

        if epoch % 5 == 0 or epoch == 1:
            print(f"Fine-Tune Epoch {epoch:02d}/15 | Huber Loss: {total_loss / len(train_ds):.4f}")

    torch.save(model.state_dict(), target_weights_path)
    print(f"Saved adaptive campus model weights to: {target_weights_path}")
    return model


def run_campus_ablation_study(model, area_size=500.0, num_eval_samples=400):
    print(f"\n--- Running Experiment F: 5G Campus Impairments Ablation Study ({area_size}m Arena) ---")
    model.eval()

    ablation_configs = [
        {
            "name": "1. Clear Sky (Baseline LoS)",
            "rain": 0.0,
            "bldg": False,
            "foliage": False,
            "jitter": False,
            "clutter": False
        },
        {
            "name": "2. + ITU-R P.838 Rain (25 mm/h)",
            "rain": 25.0,
            "bldg": False,
            "foliage": False,
            "jitter": False,
            "clutter": False
        },
        {
            "name": "3. + ITU-R P.833 Campus Foliage Loss",
            "rain": 0.0,
            "bldg": False,
            "foliage": True,
            "jitter": False,
            "clutter": False
        },
        {
            "name": "4. + Building Concrete NLoS & Bias",
            "rain": 0.0,
            "bldg": True,
            "foliage": False,
            "jitter": False,
            "clutter": False
        },
        {
            "name": "5. + 5G gNodeB Clock Jitter",
            "rain": 0.0,
            "bldg": False,
            "foliage": False,
            "jitter": True,
            "clutter": False
        },
        {
            "name": "6. Full Combined Campus Losses",
            "rain": 25.0,
            "bldg": True,
            "foliage": True,
            "jitter": True,
            "clutter": True
        }
    ]

    expF_rows = []

    for cfg in ablation_configs:
        errors_single, errors_simple, errors_snr, errors_gnn = [], [], [], []
        np.random.seed(int(sum(ord(c) for c in cfg["name"])) + 99)

        for _ in range(num_eval_samples):
            N = 12
            sensor_pos = np.random.uniform(0.10 * area_size, 0.90 * area_size, size=(N, 2))
            target_pos = np.random.uniform(0.15 * area_size, 0.85 * area_size, size=(2,))

            s = simulate_campus_network_frame(
                sensor_pos=sensor_pos,
                target_pos=target_pos,
                area_size=area_size,
                carrier_freq_ghz=28.0,
                rain_rate_mm_h=cfg["rain"],
                enable_building_nlos=cfg["bldg"],
                enable_foliage=cfg["foliage"],
                enable_clock_jitter=cfg["jitter"],
                enable_clutter=cfg["clutter"],
                k_neighbors=4,
                sigma0=0.9
            )

            with torch.no_grad():
                x = torch.from_numpy(s["node_features"]).unsqueeze(0).to(DEVICE)
                e = torch.from_numpy(s["edge_features"]).unsqueeze(0).to(DEVICE)
                a = torch.from_numpy(s["adj_matrix"]).unsqueeze(0).to(DEVICE)
                snr_avg = torch.from_numpy(s["snr_weighted_est"]).unsqueeze(0).to(DEVICE)
                pred_gnn = model(x, e, a, snr_avg, area_size=area_size).cpu().numpy()[0]

            y_t = s["target_pos"]
            errors_single.append(np.linalg.norm(s["single_sensor_est"] - y_t))
            errors_simple.append(np.linalg.norm(s["simple_avg_est"] - y_t))
            errors_snr.append(np.linalg.norm(s["snr_weighted_est"] - y_t))
            errors_gnn.append(np.linalg.norm(pred_gnn - y_t))

        rmse_single = float(np.sqrt(np.mean(np.array(errors_single) ** 2)))
        rmse_simple = float(np.sqrt(np.mean(np.array(errors_simple) ** 2)))
        rmse_snr = float(np.sqrt(np.mean(np.array(errors_snr) ** 2)))
        rmse_gnn = float(np.sqrt(np.mean(np.array(errors_gnn) ** 2)))
        gain_vs_simple = ((rmse_simple - rmse_gnn) / rmse_simple) * 100.0
        gain_vs_snr = ((rmse_snr - rmse_gnn) / rmse_snr) * 100.0

        expF_rows.append({
            "Configuration": cfg["name"],
            "Single_Sensor_RMSE_m": rmse_single,
            "Simple_Avg_RMSE_m": rmse_simple,
            "SNR_Weighted_RMSE_m": rmse_snr,
            "Proposed_GNN_RMSE_m": rmse_gnn,
            "Gain_vs_Simple_Avg_Pct": gain_vs_simple,
            "Gain_vs_SNR_Weighted_Pct": gain_vs_snr
        })

    df_expF = pd.DataFrame(expF_rows)
    csv_path = os.path.join(DATA_DIR, "expF_campus_impairments_ablation.csv")
    df_expF.to_csv(csv_path, index=False)
    print("\nExperiment F Ablation Table:")
    print(df_expF.to_string(index=False))

    # Generate Figure 11
    fig, ax = plt.subplots(figsize=(11, 6), dpi=300)
    x_indices = np.arange(len(df_expF))
    width = 0.20

    ax.bar(x_indices - 1.5 * width, df_expF["Single_Sensor_RMSE_m"], width, label='Single-Sensor (Raw)', color='#7f7f7f', edgecolor='black')
    ax.bar(x_indices - 0.5 * width, df_expF["Simple_Avg_RMSE_m"], width, label='Simple Averaging', color='#9467bd', edgecolor='black')
    ax.bar(x_indices + 0.5 * width, df_expF["SNR_Weighted_RMSE_m"], width, label='SNR-Weighted Avg', color='#17becf', edgecolor='black')
    rects_gnn = ax.bar(x_indices + 1.5 * width, df_expF["Proposed_GNN_RMSE_m"], width, label='Proposed Adaptive GNN', color='#d62728', edgecolor='black')

    for rect in rects_gnn:
        h = rect.get_height()
        ax.annotate(f"{h:.2f}m", xy=(rect.get_x() + rect.get_width()/2, h),
                    xytext=(0, 4), textcoords="offset points", ha='center', va='bottom', fontweight='bold', color='#d62728')

    clean_labels = [c.split('. ')[1] for c in df_expF["Configuration"]]
    ax.set_xticks(x_indices)
    ax.set_xticklabels(clean_labels, rotation=15, ha='right')
    ax.set_ylabel("Localization Error: Euclidean RMSE (meters)")
    ax.set_title("5G Campus Impairments Ablation Study (RVCE 500m Arena)", fontweight='bold')
    ax.legend(loc='upper left', framealpha=0.92)
    ax.grid(True, linestyle='--', alpha=0.35)
    fig.tight_layout()

    plot_path = os.path.join(PLOTS_DIR, "11_campus_impairments_ablation.png")
    fig.savefig(plot_path, dpi=300)
    plt.close(fig)
    print(f"Saved ablation plot: {plot_path}")

    # Check verification condition (>50% gain over simple average on combined losses)
    full_gain = df_expF.iloc[-1]["Gain_vs_Simple_Avg_Pct"]
    assert full_gain > 50.0, f"GNN Gain on combined impairments is {full_gain:.2f}% (must be > 50%)"
    print(f"[PASS] GNN Gain on Combined Impairments: {full_gain:.2f}% (>50% margin confirmed!)")
    return df_expF


def verify_rvce_trajectory_tracking(model, area_size=500.0):
    print(f"\n--- Verification Gate: 60-Step RVCE Campus Trajectory Tracking ({area_size}m Arena) ---")
    model.eval()

    TOTAL_FRAMES = 60
    t_steps = np.linspace(0, 1, TOTAL_FRAMES)
    true_traj = np.zeros((TOTAL_FRAMES, 2), dtype=np.float32)
    true_traj[:, 0] = area_size * (0.50 + 0.30 * np.cos(2 * np.pi * t_steps))
    true_traj[:, 1] = area_size * (0.50 + 0.32 * np.sin(2 * np.pi * t_steps))

    sensor_rel = np.array([
        [0.15, 0.20], [0.25, 0.75], [0.18, 0.50], [0.45, 0.85],
        [0.50, 0.15], [0.75, 0.25], [0.82, 0.70], [0.60, 0.55],
        [0.35, 0.35], [0.70, 0.85], [0.85, 0.45], [0.40, 0.65]
    ], dtype=np.float32)
    sensor_pos = sensor_rel * area_size

    from channel_models_5g import TemporalMotionAwareTracker, get_rvce_campus_features
    tracker = TemporalMotionAwareTracker(alpha_v=0.45, beta_p=0.75, max_speed_m_s=35.0, max_jump_m=45.0)

    pred_single, pred_simple, pred_snr, pred_wls, pred_gnn = [], [], [], [], []
    crlb_vals = []
    attention_weights_all = []
    np.random.seed(42)

    for f in range(TOTAL_FRAMES):
        target_pt = true_traj[f]
        s = simulate_campus_network_frame(
            sensor_pos=sensor_pos,
            target_pos=target_pt,
            area_size=area_size,
            carrier_freq_ghz=28.0,
            rain_rate_mm_h=25.0,
            enable_building_nlos=True,
            enable_foliage=True,
            enable_clock_jitter=True,
            enable_clutter=True,
            k_neighbors=4,
            sigma0=0.9
        )

        with torch.no_grad():
            x = torch.from_numpy(s["node_features"]).unsqueeze(0).to(DEVICE)
            e = torch.from_numpy(s["edge_features"]).unsqueeze(0).to(DEVICE)
            a = torch.from_numpy(s["adj_matrix"]).unsqueeze(0).to(DEVICE)
            snr_avg = torch.from_numpy(s["snr_weighted_est"]).unsqueeze(0).to(DEVICE)
            p_raw, att = model(x, e, a, snr_avg, area_size=area_size, return_attention=True)
            p_raw = p_raw.cpu().numpy()[0]
            att = att.cpu().numpy()[0]

        p_tracked = tracker.update(p_raw)

        pred_single.append(s["single_sensor_est"])
        pred_simple.append(s["simple_avg_est"])
        pred_snr.append(s["snr_weighted_est"])
        pred_wls.append(s["wls_inv_var_est"])
        pred_gnn.append(p_tracked)
        crlb_vals.append(s["analytical_crlb"])
        attention_weights_all.append(att)

    pred_single = np.array(pred_single)
    pred_simple = np.array(pred_simple)
    pred_snr = np.array(pred_snr)
    pred_wls = np.array(pred_wls)
    pred_gnn = np.array(pred_gnn)
    mean_crlb = float(np.mean(crlb_vals))

    err_single = np.linalg.norm(pred_single - true_traj, axis=1)
    err_simple = np.linalg.norm(pred_simple - true_traj, axis=1)
    err_snr = np.linalg.norm(pred_snr - true_traj, axis=1)
    err_wls = np.linalg.norm(pred_wls - true_traj, axis=1)
    err_gnn = np.linalg.norm(pred_gnn - true_traj, axis=1)

    rmse_single = float(np.sqrt(np.mean(err_single ** 2)))
    rmse_simple = float(np.sqrt(np.mean(err_simple ** 2)))
    rmse_snr = float(np.sqrt(np.mean(err_snr ** 2)))
    rmse_wls = float(np.sqrt(np.mean(err_wls ** 2)))
    rmse_gnn = float(np.sqrt(np.mean(err_gnn ** 2)))
    gain_vs_simple = ((rmse_simple - rmse_gnn) / rmse_simple) * 100.0

    print(f"\n=======================================================")
    print(f"  RVCE 60-Step Campus Trajectory Tracking Benchmark   ")
    print(f"=======================================================")
    print(f"  Single-Sensor (Raw):              {rmse_single:.2f} m")
    print(f"  Simple Averaging:                 {rmse_simple:.2f} m")
    print(f"  SNR-Weighted Centroid:            {rmse_snr:.2f} m")
    print(f"  Inverse-Variance Weighted (WLS):   {rmse_wls:.2f} m")
    print(f"  Analytical CRLB Theoretical Bound:{mean_crlb:.2f} m")
    print(f"  Proposed Adaptive GNN:            {rmse_gnn:.2f} m")
    print(f"  Gain vs. Simple Averaging:        {gain_vs_simple:.1f} %")
    print(f"=======================================================")

    assert rmse_gnn < 4.0, f"Proposed GNN RMSE is {rmse_gnn:.2f} m (Must be < 4.0 m!)"
    print(f"[PASS] Verification Gate: Proposed GNN RMSE = {rmse_gnn:.2f} m (< 4.0 m requirement satisfied!)")

    # Update main_comparison.csv
    df_main = pd.DataFrame([
        {"Method": "Single-Sensor (Raw)", "RMSE (m)": rmse_single, "MAE (m)": float(np.mean(err_single))},
        {"Method": "Simple Averaging (Baseline)", "RMSE (m)": rmse_simple, "MAE (m)": float(np.mean(err_simple))},
        {"Method": "SNR-Weighted Centroid", "RMSE (m)": rmse_snr, "MAE (m)": float(np.mean(err_snr))},
        {"Method": "Inverse-Variance Weighted (WLS)", "RMSE (m)": rmse_wls, "MAE (m)": float(np.mean(err_wls))},
        {"Method": "Proposed Adaptive GNN (Ours)", "RMSE (m)": rmse_gnn, "MAE (m)": float(np.mean(err_gnn))},
        {"Method": "Analytical CRLB Bound", "RMSE (m)": mean_crlb, "MAE (m)": mean_crlb * math.sqrt(math.pi / 4.0)}
    ])
    df_main.to_csv(os.path.join(DATA_DIR, "main_comparison.csv"), index=False)
    print(f"Updated: {os.path.join(DATA_DIR, 'main_comparison.csv')}")

    # ---------------------------------------------------------
    # Plot 12: 12_actual_vs_predicted_trajectories_grid.png
    # ---------------------------------------------------------
    fig12 = plt.figure(figsize=(14, 11), dpi=300)
    gs = fig12.add_gridspec(2, 2, height_ratios=[1.3, 1.0], hspace=0.28, wspace=0.22)

    # Top: 2D Spatial Map
    ax_top = fig12.add_subplot(gs[0, :])
    buildings, foliage_zones = get_rvce_campus_features(area_size)
    for b in buildings:
        bx = [b["bbox"][0], b["bbox"][1], b["bbox"][1], b["bbox"][0], b["bbox"][0]]
        by = [b["bbox"][2], b["bbox"][2], b["bbox"][3], b["bbox"][3], b["bbox"][2]]
        ax_top.fill(bx, by, color='#e74c3c', alpha=0.20, edgecolor='#c0392b', lw=1.5)
        ax_top.text(np.mean(bx[:4]), np.mean(by[:4]), b["name"].split(' ')[1] + " Blk", fontsize=8, ha='center', va='center', color='#922b21', fontweight='bold')
    for f in foliage_zones:
        fx = [f["bbox"][0], f["bbox"][1], f["bbox"][1], f["bbox"][0], f["bbox"][0]]
        fy = [f["bbox"][2], f["bbox"][2], f["bbox"][3], f["bbox"][3], f["bbox"][2]]
        ax_top.fill(fx, fy, color='#27ae60', alpha=0.18, edgecolor='#1e8449', lw=1.2)
        ax_top.text(np.mean(fx[:4]), np.mean(fy[:4]), f["name"].split(' ')[1], fontsize=8, ha='center', va='center', color='#145a32', style='italic')

    # Plot paths
    ax_top.plot(pred_single[:, 0], pred_single[:, 1], ':', color='#7f7f7f', lw=1.5, alpha=0.7, label=f'Single-Sensor (Raw, RMSE={rmse_single:.1f}m)')
    ax_top.plot(pred_simple[:, 0], pred_simple[:, 1], '--', color='#9b59b6', lw=2.0, label=f'Simple Averaging (RMSE={rmse_simple:.1f}m)')
    ax_top.plot(pred_wls[:, 0], pred_wls[:, 1], '-.', color='#17becf', lw=2.2, label=f'Inverse-Variance WLS (RMSE={rmse_wls:.1f}m)')
    ax_top.plot(true_traj[:, 0], true_traj[:, 1], '-', color='#2ecc71', lw=3.8, label='Actual Target (Ground Truth)')
    ax_top.plot(pred_gnn[:, 0], pred_gnn[:, 1], '-', color='#d62728', lw=2.8, marker='*', markevery=6, ms=9, label=f'Proposed GNN (Our Model, RMSE={rmse_gnn:.2f}m)')

    # Markers for Start and End
    ax_top.scatter(true_traj[0, 0], true_traj[0, 1], s=140, c='#2ecc71', edgecolors='black', zorder=6, marker='o', label='Start Position')
    ax_top.scatter(true_traj[-1, 0], true_traj[-1, 1], s=140, c='#e74c3c', edgecolors='black', zorder=6, marker='s', label='End Position')

    # Plot Sensors
    ax_top.scatter(sensor_pos[:, 0], sensor_pos[:, 1], s=90, c='#2c3e50', edgecolors='white', marker='^', zorder=5, label='5G gNodeB Towers (N=12)')
    for idx_sp, sp in enumerate(sensor_pos):
        ax_top.annotate(f"T{idx_sp+1}", (sp[0], sp[1]), xytext=(0, 6), textcoords="offset points", fontsize=8, ha='center', color='#2c3e50', fontweight='bold')

    ax_top.set_xlim(0, area_size)
    ax_top.set_ylim(0, area_size)
    ax_top.set_xlabel("Local X Coordinate (meters)", fontweight='bold')
    ax_top.set_ylabel("Local Y Coordinate (meters)", fontweight='bold')
    ax_top.set_title("Actual vs. Predicted 2D Mobile Target Trajectories across RVCE Campus (500m x 500m)", fontweight='bold', fontsize=12)
    ax_top.legend(loc='lower left', ncol=3, framealpha=0.92, fontsize=8.5)
    ax_top.grid(True, linestyle='--', alpha=0.35)

    # Bottom Left: Time-Series X(t)
    ax_bx = fig12.add_subplot(gs[1, 0])
    frames_axis = np.arange(1, TOTAL_FRAMES + 1)
    ax_bx.plot(frames_axis, true_traj[:, 0], '-', color='#2ecc71', lw=3.0, label='Actual X(t)')
    ax_bx.plot(frames_axis, pred_gnn[:, 0], '-', color='#d62728', lw=2.2, label='Proposed GNN X(t)')
    ax_bx.plot(frames_axis, pred_wls[:, 0], '-.', color='#17becf', lw=1.8, label='WLS X(t)')
    ax_bx.plot(frames_axis, pred_simple[:, 0], '--', color='#9b59b6', lw=1.8, label='Simple Avg X(t)')
    ax_bx.plot(frames_axis, pred_single[:, 0], ':', color='#7f7f7f', lw=1.2, alpha=0.7, label='Single-Sensor X(t)')
    ax_bx.set_xlabel("Trajectory Frame Index t", fontweight='bold')
    ax_bx.set_ylabel("X Coordinate (meters)", fontweight='bold')
    ax_bx.set_title("Time-Series: Actual X(t) vs. Predicted X(t)", fontweight='bold', fontsize=10)
    ax_bx.legend(loc='best', fontsize=8, framealpha=0.9)
    ax_bx.grid(True, linestyle='--', alpha=0.35)

    # Bottom Right: Time-Series Y(t)
    ax_by = fig12.add_subplot(gs[1, 1])
    ax_by.plot(frames_axis, true_traj[:, 1], '-', color='#2ecc71', lw=3.0, label='Actual Y(t)')
    ax_by.plot(frames_axis, pred_gnn[:, 1], '-', color='#d62728', lw=2.2, label='Proposed GNN Y(t)')
    ax_by.plot(frames_axis, pred_wls[:, 1], '-.', color='#17becf', lw=1.8, label='WLS Y(t)')
    ax_by.plot(frames_axis, pred_simple[:, 1], '--', color='#9b59b6', lw=1.8, label='Simple Avg Y(t)')
    ax_by.plot(frames_axis, pred_single[:, 1], ':', color='#7f7f7f', lw=1.2, alpha=0.7, label='Single-Sensor Y(t)')
    ax_by.set_xlabel("Trajectory Frame Index t", fontweight='bold')
    ax_by.set_ylabel("Y Coordinate (meters)", fontweight='bold')
    ax_by.set_title("Time-Series: Actual Y(t) vs. Predicted Y(t)", fontweight='bold', fontsize=10)
    ax_by.legend(loc='best', fontsize=8, framealpha=0.9)
    ax_by.grid(True, linestyle='--', alpha=0.35)

    plot12_path = os.path.join(PLOTS_DIR, "12_actual_vs_predicted_trajectories_grid.png")
    fig12.savefig(plot12_path, dpi=300, bbox_inches='tight')
    plt.close(fig12)
    print(f"Saved: {plot12_path}")

    # ---------------------------------------------------------
    # Plot 13: 13_gnn_attention_interpretability.png
    # ---------------------------------------------------------
    fig13, (ax13_left, ax13_right) = plt.subplots(1, 2, figsize=(13, 6), dpi=300)

    # Pick Frame 25 (approaching Admin block where NLoS is acute)
    sample_f = 25
    s_eval = simulate_campus_network_frame(
        sensor_pos=sensor_pos, target_pos=true_traj[sample_f], area_size=area_size,
        carrier_freq_ghz=28.0, rain_rate_mm_h=25.0, enable_building_nlos=True,
        enable_foliage=True, enable_clock_jitter=True, enable_clutter=True, k_neighbors=4,
        sigma0=0.9
    )
    with torch.no_grad():
        x_ev = torch.from_numpy(s_eval["node_features"]).unsqueeze(0).to(DEVICE)
        e_ev = torch.from_numpy(s_eval["edge_features"]).unsqueeze(0).to(DEVICE)
        a_ev = torch.from_numpy(s_eval["adj_matrix"]).unsqueeze(0).to(DEVICE)
        snr_ev = torch.from_numpy(s_eval["snr_weighted_est"]).unsqueeze(0).to(DEVICE)
        _, att_sample = model(x_ev, e_ev, a_ev, snr_ev, area_size=area_size, return_attention=True)
        att_sample = att_sample.cpu().numpy()[0]

    # Left: Campus Geometry with rays
    for b in buildings:
        bx = [b["bbox"][0], b["bbox"][1], b["bbox"][1], b["bbox"][0], b["bbox"][0]]
        by = [b["bbox"][2], b["bbox"][2], b["bbox"][3], b["bbox"][3], b["bbox"][2]]
        ax13_left.fill(bx, by, color='#e74c3c', alpha=0.25, edgecolor='#c0392b', lw=1.5)
        ax13_left.text(np.mean(bx[:4]), np.mean(by[:4]), b["name"].split(' ')[1], fontsize=7.5, ha='center', color='#922b21')

    # Draw rays from each sensor to target
    target_sample = true_traj[sample_f]
    for i in range(len(sensor_pos)):
        is_obstr = s_eval["is_nlos"][i]
        ray_color = '#e67e22' if is_obstr else '#27ae60'
        ray_ls = '--' if is_obstr else '-'
        ax13_left.plot([sensor_pos[i, 0], target_sample[0]], [sensor_pos[i, 1], target_sample[1]],
                       color=ray_color, linestyle=ray_ls, alpha=0.55, lw=1.2)

    # Plot Sensors
    los_idx = np.where(~s_eval["is_nlos"])[0]
    nlos_idx = np.where(s_eval["is_nlos"])[0]
    ax13_left.scatter(sensor_pos[los_idx, 0], sensor_pos[los_idx, 1], s=110, c='#27ae60', marker='^', edgecolors='black', label=f'LoS Towers (M={len(los_idx)})', zorder=5)
    ax13_left.scatter(sensor_pos[nlos_idx, 0], sensor_pos[nlos_idx, 1], s=110, c='#e67e22', marker='^', edgecolors='black', label=f'Building NLoS Towers (M={len(nlos_idx)})', zorder=5)
    ax13_left.scatter(target_sample[0], target_sample[1], s=160, c='#e74c3c', marker='*', edgecolors='black', label='Target Position', zorder=6)

    ax13_left.set_xlim(0, area_size)
    ax13_left.set_ylim(0, area_size)
    ax13_left.set_title(f"(a) 5G Towers LoS vs. NLoS Geometry (Frame {sample_f+1})", fontweight='bold', fontsize=10.5)
    ax13_left.set_xlabel("X (m)", fontweight='bold')
    ax13_left.set_ylabel("Y (m)", fontweight='bold')
    ax13_left.legend(loc='lower left', fontsize=8.5, framealpha=0.9)
    ax13_left.grid(True, linestyle='--', alpha=0.35)

    # Right: Learned Attention Weights Bar Chart
    tower_labels = [f"T{i+1}" for i in range(len(sensor_pos))]
    bar_colors = ['#e67e22' if s_eval["is_nlos"][i] else '#27ae60' for i in range(len(sensor_pos))]
    bars = ax13_right.bar(tower_labels, att_sample, color=bar_colors, edgecolor='black', width=0.6)
    for bar in bars:
        h = bar.get_height()
        ax13_right.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                            xytext=(0, 3), textcoords="offset points", ha='center', fontsize=7.5, fontweight='bold')

    # Custom legend for bars
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#27ae60', edgecolor='black', label='Clean LoS Tower (High Attention)'),
        Patch(facecolor='#e67e22', edgecolor='black', label='Obstructed NLoS Tower (Suppressed)')
    ]
    ax13_right.legend(handles=legend_elements, loc='upper right', fontsize=8.5, framealpha=0.9)
    ax13_right.set_ylabel("Learned Attention Weight alpha_i", fontweight='bold')
    ax13_right.set_xlabel("5G Tower Node", fontweight='bold')
    ax13_right.set_title("(b) GNN Learned Node Attention alpha_i (NLoS Suppression)", fontweight='bold', fontsize=10.5)
    ax13_right.grid(True, linestyle='--', alpha=0.35)

    plot13_path = os.path.join(PLOTS_DIR, "13_gnn_attention_interpretability.png")
    fig13.savefig(plot13_path, dpi=300, bbox_inches='tight')
    plt.close(fig13)
    print(f"Saved: {plot13_path}")

    # ---------------------------------------------------------
    # Plot 14 & Benchmark: 14_crlb_theoretical_comparison.png
    # ---------------------------------------------------------
    print("\n--- Running CRLB Benchmark Noise Sweep (0.5m to 5.0m) ---")
    sigma0_sweep = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    crlb_rows = []

    for s0 in sigma0_sweep:
        errs_s, errs_a, errs_w, errs_g, crlbs = [], [], [], [], []
        np.random.seed(int(s0 * 100) + 7)
        for _ in range(150):
            t_rand = np.random.uniform(0.15 * area_size, 0.85 * area_size, size=(2,))
            s_res = simulate_campus_network_frame(
                sensor_pos=sensor_pos, target_pos=t_rand, area_size=area_size,
                carrier_freq_ghz=28.0, rain_rate_mm_h=25.0, enable_building_nlos=True,
                enable_foliage=True, enable_clock_jitter=True, enable_clutter=True, k_neighbors=4,
                sigma0=s0
            )
            with torch.no_grad():
                x_b = torch.from_numpy(s_res["node_features"]).unsqueeze(0).to(DEVICE)
                e_b = torch.from_numpy(s_res["edge_features"]).unsqueeze(0).to(DEVICE)
                a_b = torch.from_numpy(s_res["adj_matrix"]).unsqueeze(0).to(DEVICE)
                snr_b = torch.from_numpy(s_res["snr_weighted_est"]).unsqueeze(0).to(DEVICE)
                p_g = model(x_b, e_b, a_b, snr_b, area_size=area_size).cpu().numpy()[0]

            errs_s.append(np.linalg.norm(s_res["single_sensor_est"] - t_rand))
            errs_a.append(np.linalg.norm(s_res["simple_avg_est"] - t_rand))
            errs_w.append(np.linalg.norm(s_res["wls_inv_var_est"] - t_rand))
            errs_g.append(np.linalg.norm(p_g - t_rand))
            crlbs.append(s_res["analytical_crlb"])

        r_s = float(np.sqrt(np.mean(np.array(errs_s) ** 2)))
        r_a = float(np.sqrt(np.mean(np.array(errs_a) ** 2)))
        r_w = float(np.sqrt(np.mean(np.array(errs_w) ** 2)))
        r_g = float(np.sqrt(np.mean(np.array(errs_g) ** 2)))
        m_c = float(np.mean(crlbs))

        crlb_rows.append({
            "Sigma0_m": s0,
            "Single_Sensor_RMSE_m": r_s,
            "Simple_Avg_RMSE_m": r_a,
            "Inverse_Variance_WLS_RMSE_m": r_w,
            "Proposed_GNN_RMSE_m": r_g,
            "Analytical_CRLB_Bound_m": m_c
        })

    df_crlb = pd.DataFrame(crlb_rows)
    crlb_csv_path = os.path.join(DATA_DIR, "crlb_benchmark.csv")
    df_crlb.to_csv(crlb_csv_path, index=False)
    print(f"Saved: {crlb_csv_path}")

    fig14, ax14 = plt.subplots(figsize=(10, 6), dpi=300)
    ax14.plot(df_crlb["Sigma0_m"], df_crlb["Single_Sensor_RMSE_m"], 'o:', color='#7f7f7f', lw=1.8, ms=6, label='Single-Sensor (Raw)')
    ax14.plot(df_crlb["Sigma0_m"], df_crlb["Simple_Avg_RMSE_m"], 's--', color='#9467bd', lw=2.2, ms=6, label='Simple Averaging (Baseline)')
    ax14.plot(df_crlb["Sigma0_m"], df_crlb["Inverse_Variance_WLS_RMSE_m"], 'D-.', color='#17becf', lw=2.2, ms=6, label='Inverse-Variance Weighted (WLS)')
    ax14.plot(df_crlb["Sigma0_m"], df_crlb["Proposed_GNN_RMSE_m"], 'r-o', lw=2.8, ms=8, label='Proposed Adaptive GNN (Our Model)')
    ax14.plot(df_crlb["Sigma0_m"], df_crlb["Analytical_CRLB_Bound_m"], 'k--', lw=2.5, marker='^', ms=6, label='Analytical CRLB Theoretical Physics Bound')

    for i, txt in enumerate(df_crlb["Proposed_GNN_RMSE_m"]):
        ax14.annotate(f"{txt:.2f}m", (df_crlb["Sigma0_m"][i], txt),
                      textcoords="offset points", xytext=(0, 7), ha='center', fontweight='bold', color='#d62728', fontsize=8.5)

    ax14.set_xlabel("5G PRS Measurement Noise Baseline sigma_0 (meters)", fontweight='bold')
    ax14.set_ylabel("Localization Error: Euclidean RMSE (meters)", fontweight='bold')
    ax14.set_title("5G Localization Performance vs. Measurement Noise: Baselines, Proposed GNN & CRLB Theoretical Bound", fontweight='bold', fontsize=11)
    ax14.legend(loc='upper left', framealpha=0.92, fontsize=9)
    ax14.grid(True, linestyle='--', alpha=0.35)

    plot14_path = os.path.join(PLOTS_DIR, "14_crlb_theoretical_comparison.png")
    fig14.savefig(plot14_path, dpi=300, bbox_inches='tight')
    plt.close(fig14)
    print(f"Saved: {plot14_path}")

    return rmse_gnn, rmse_simple


if __name__ == "__main__":
    base_model_path = os.path.join(MODELS_DIR, "best_gnn_model.pt")
    target_model_path = os.path.join(MODELS_DIR, "best_campus_gnn.pt")
    campus_model = fine_tune_campus_gnn(base_model_path, target_model_path)
    run_campus_ablation_study(campus_model, area_size=500.0, num_eval_samples=400)
    verify_rvce_trajectory_tracking(campus_model, area_size=500.0)
