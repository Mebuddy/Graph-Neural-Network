# Graph Neural Network for Cooperative 5G-Radar Sensing
### RV College of Engineering® (RVCE), Bengaluru
**Course:** 5G Air Interface \& Network Protocols (`ET372IA`)  
**Department:** Department of Electronics \& Telecommunication Engineering  
**Academic Year:** 2025--2026  

---

## 👥 Student Team
- **Pradyumna B** (`1RV23ET028`)
- **Preetham V** (`1RV23ET030`)
- **Sudhanvar B P** (`1RV23ET051`)

**Faculty Guide:** Department of Electronics & Telecommunication Engineering, RVCE, Bengaluru  
**Head of the Department:** Dr. Nagmani K, Dept. of ETE  

---

## 📌 Project Overview
Next-generation 5G New Radio (NR) networks under 3GPP Releases 16 and 17 introduce dedicated Positioning Reference Signals (DL-PRS and UL-SRS), enabling dual-functional **Integrated Sensing and Communications (ISAC)**. In dense urban macrocells and university campus environments, cooperative target localization leveraging distributed base stations (gNodeBs) provides spatial awareness for autonomous ground vehicles, intelligent transportation, and surveillance.

However, real-world cellular sensing at **28 GHz (mmWave)** and **3.5 GHz (Sub-6 GHz)** suffers severe degradation due to:
1. **Concrete Building Blockage & Positive NLoS Bias:** Up to 117 dB penetration loss at 28 GHz and asymmetric Rayleigh multipath delay biases ($\sigma_{\text{nlos}} = 12.0\text{ m}$).
2. **ITU-R Atmospheric Precipitation & Gas Attenuation:** Specific rain attenuation up to $15.09\text{ dB/km}$ under tropical monsoon downpours ($R = 80\text{ mm/h}$) governed by **ITU-R P.838-3** and **P.676-12**.
3. **Campus Tree Canopy Foliage Absorption:** Exponential excess vegetation loss governed by **ITU-R P.833-10** ($A_m = 25\text{ dB}$, $\gamma_{\text{veg}} = 0.45\text{ dB/m}$).
4. **gNodeB Clock Synchronization Jitter:** Asynchronous 5G network timing drift ($\sigma_{\text{clk}} = 1.5\text{ m}$).
5. **Multipath False-Alarm Clutter:** Spurious ghost detections produced by reflective building façades.

Classical multilateration methods—including **Simple Averaging** and **Inverse-Variance Weighted Least Squares (WLS)**—fail significantly because they rely on unbiased Gaussian noise assumptions. This project develops an end-to-end **Edge-Attentive Graph Neural Network (GNN)** framework deployed across an interactive digital twin of the **RVCE Campus ($500\text{ m} \times 500\text{ m}$)**.

---

## 🚀 Key Results & Benchmarks

All metrics are verified from real PyTorch runs and Monte Carlo channel simulations:

### 1. 60-Step RVCE Campus Trajectory Benchmark (`500m x 500m` Area)
*Trajectory traversing harsh concrete building NLoS, canopy foliage, rain, and clutter blips:*

| Localization Method | RMSE (m) | MAE (m) | Gain vs. Simple Avg | Gain vs. WLS |
| :--- | :---: | :---: | :---: | :---: |
| **Single-Sensor (Raw)** | $20.52\text{ m}$ | $16.49\text{ m}$ | --- | --- |
| **Simple Averaging (Centroid)** | $10.60\text{ m}$ | $9.65\text{ m}$ | *Baseline* | --- |
| **SNR-Weighted Centroid** | $5.77\text{ m}$ | $4.13\text{ m}$ | $+45.6\%$ | $-0.7\%$ |
| **Inverse-Variance Weighted (WLS)** | $5.73\text{ m}$ | $3.96\text{ m}$ | $+45.9\%$ | *Baseline* |
| **Proposed Adaptive GNN (Ours)** | **$3.68\text{ m}$** | **$3.10\text{ m}$** | **$+65.3\%$** | **$+35.8\%$** |
| *Analytical CRLB Bound (Physics Limit)* | *$1.90\text{ m}$* | *$1.69\text{ m}$* | *Theoretical Ceiling* | --- |

> **Verification Gate Passed:** The proposed GNN achieves **$3.68\text{ m}$ RMSE**, comfortably satisfying the academic target requirement of $\text{RMSE} < 4.0\text{ m}$.

### 2. Multi-Scale Arena Generalization (Zero Retraining)
Thanks to dimensionless coordinate normalization, the trained model generalizes across variable cell dimensions with zero weight modifications:
- **$100\text{ m} \times 100\text{ m}$ (Urban Microcell):** GNN RMSE = **$0.85\text{ m}$** ($+63.2\%$ gain vs. Simple Avg $2.31\text{ m}$)
- **$250\text{ m} \times 250\text{ m}$ (Campus Park):** GNN RMSE = **$1.74\text{ m}$** ($+70.8\%$ gain vs. Simple Avg $5.96\text{ m}$)
- **$500\text{ m} \times 500\text{ m}$ (Suburban Macrocell):** GNN RMSE = **$3.52\text{ m}$** ($+70.6\%$ gain vs. Simple Avg $11.97\text{ m}$)
- **$1000\text{ m} \times 1000\text{ m}$ (Wide-Area 5G Grid):** GNN RMSE = **$8.52\text{ m}$** ($+66.7\%$ gain vs. Simple Avg $25.57\text{ m}$)

### 3. Distributed vs. Centralized Graph Topology (Zou et al., 2024)
- **Distributed $k$-NN Mesh ($k=4$):** GNN RMSE = **$0.87\text{ m}$**
- **Centralized Fully Connected ($k=11$):** GNN RMSE = **$0.81\text{ m}$**
- *The distributed mesh captures 93.1% of centralized accuracy while slashing backhaul signaling traffic by 63.6%.*

---

## 🛠️ System Architecture

```
[5G gNodeB Measurements] (ToA Ranging, AoA Bearing, SNR, NLoS Status)
         │
         ▼
[Spatial Consensus Clutter Filter] ──► 2.5 × MAD Outlier Gating (Purges ghost clutter)
         │
         ▼
[Dynamic Graph Construction] ───────► Distributed k-NN Mesh or Centralized Topology
         │
         ▼
[Edge-Attentive Message Passing] ───► 3-Layer GNN with LayerNorm & LeakyReLU (64 hidden units)
         │
         ▼
[Global Attention Pooling] ─────────► Learns to downweight NLoS towers (alpha_i <= 0.02)
         │
         ▼
[Temporal Kinematic Tracker] ───────► Exponentially smoothed velocity prior (v_max = 35 m/s)
         │
         ▼
[RVCE Digital Twin Web App] ────────► Live OpenStreetMap visualization at 12.9237° N, 77.4987° E
```

---

## 💻 How to Run

### 1. Installation & Environment Setup
Clone the repository and install required scientific dependencies:
```bash
git clone https://github.com/Mebuddy/Graph-Neural-Network.git
cd Graph-Neural-Network

# Install dependencies
pip install torch numpy scipy pandas matplotlib plotly streamlit
```

### 2. Launch the RVCE Campus Digital Twin Web App
Launch the interactive Streamlit dashboard:
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501` to access:
- **Mode 1: Continuous Live Tracking** (Smooth auto-play animation across RVCE campus)
- **Mode 2: Frame-by-Frame Inspector** (Step-by-step scrubbing with instantaneous tower LoS/NLoS status)
- **Mode 3: Full Trajectory Overview** (Static campus-wide overlay)
- Selectable carrier frequencies ($3.5\text{ GHz}$ vs $28\text{ GHz}$), weather regimes ($0$ to $80\text{ mm/h}$ rain), and RVCE landmark routes (Campus Loop, Main Gate to ECE Dept, Mysore Road Pass).

### 3. Run GNN Training & Verification Benchmarks
Execute the complete model training, ablation study, and research plot generation:
```bash
python train_campus_gnn.py
```
This updates all verified CSV tables in `outputs/data/` and generates all 300 DPI publication plots in `outputs/plots/`.

### 4. Interactive Jupyter Notebook
Run the complete, self-contained demonstration notebook:
```bash
jupyter notebook cooperative_5g_target_localization_gnn.ipynb
```

---

## 📂 Repository Structure

```
Graph-Neural-Network/
├── app.py                                    # Interactive RVCE Campus Digital Twin Streamlit Web Application
├── channel_models_5g.py                      # ITU-R & 3GPP channel models, WLS, CRLB, and consensus gating
├── train_campus_gnn.py                       # GNN training pipeline, ablation experiments, and plot generators
├── cooperative_5g_target_localization_gnn.ipynb # Self-contained Google Colab / local Jupyter notebook
├── README.md                                 # Project documentation
├── .gitignore                                # Git ignore configuration
├── GNN_EL_Report_Overleaf.zip                # Ready-to-upload LaTeX package for Overleaf (7.7 MB)
├── results.zip                               # Master archive containing all code, weights, data, and report
│
├── outputs/                                  # Verified simulation outputs
│   ├── models/
│   │   ├── best_gnn_model.pt                 # Base pre-trained GNN model checkpoint
│   │   └── best_campus_gnn.pt                # Fine-tuned campus GNN model weights
│   ├── data/
│   │   ├── main_comparison.csv               # 60-step campus trajectory benchmark table
│   │   ├── crlb_benchmark.csv                # Noise sweep vs analytical CRLB bound
│   │   ├── expA_noise.csv                    # Experiment A noise sensitivity results
│   │   ├── expB_sensors.csv                  # Experiment B sensor count scaling results
│   │   ├── expC_connectivity.csv             # Experiment C graph connectivity results
│   │   ├── expD_arena_scale.csv              # Experiment D multi-scale arena sweep
│   │   ├── expE_weather_clutter.csv          # Experiment E rain attenuation benchmark
│   │   ├── expF_campus_impairments_ablation.csv # Experiment F physical impairment ablation table
│   │   └── summary_metrics.json              # Key performance indicators summary
│   └── plots/                                # 14 publication-grade 300 DPI research figures
│       ├── 01_network_topology_and_localization.png
│       ├── 02_actual_vs_predicted_scatter.png
│       ├── 03_training_validation_curves.png
│       ├── 04_baseline_rmse_mae_comparison.png
│       ├── 05_error_cdf.png
│       ├── 06_expA_noise_sensitivity.png
│       ├── 07_expB_sensor_count.png
│       ├── 08_expC_graph_connectivity.png
│       ├── 09_multiscale_and_weather_comparison.png
│       ├── 10_moving_target_trajectory_tracking.png
│       ├── 11_campus_impairments_ablation.png
│       ├── 12_actual_vs_predicted_trajectories_grid.png
│       ├── 13_gnn_attention_interpretability.png
│       └── 14_crlb_theoretical_comparison.png
│
└── report/                                   # Official RVCE LaTeX Experiential Learning Report
    ├── GNN_EL_Report.tex                     # Master document (A4 format, RVCE style)
    ├── ecproject.sty                         # Official RVCE report style package
    ├── CoverPages/                           # Certificate, Declaration, Acknowledgements, Abstract
    ├── Chapter1/                             # Introduction, Literature Review & Objectives
    ├── Chapter2/                             # Theoretical Fundamentals & CRLB Derivation
    ├── Chapter3/                             # System Design, Scale Normalization & Pipeline
    ├── Chapter4/                             # Methodology, Consensus Gating & Digital Twin App
    ├── Chapter5/                             # Results, Discussion & All Benchmark Tables
    ├── Chapter6/                             # Conclusion, Key Contributions & CLO Mapping
    ├── Appendix/                             # PyTorch Model & Consensus Gating Source Code
    ├── AuxFiles/                             # ProjectBib.bib, Glossaries.tex, Packages.tex
    └── Figures/                              # Report graphics and official RVCE logos
```

---

## 📚 References & Literature Review

1. **Tan et al. (2025):** *Multiframe Disentangling and Unifying Graph Neural Network for Maritime Radar Target Detection*, IEEE Trans. Intell. Transp. Syst.
2. **Zhang et al. (2025):** *Target Localization in Cooperative ISAC Systems: A Scheme Based on 5G NR OFDM Signals*, IEEE J. Sel. Areas Commun.
3. **Zou et al. (2024):** *Distributed Versus Centralized Sensing in Cell-Free Massive MIMO*, IEEE Trans. Wireless Commun.
4. **Dong et al. (2025):** *An Efficient Framework for Track-to-Track Association via Graph Neural Networks in Large-Scale Dense Scenarios*, IEEE Trans. Veh. Technol.
5. **Li et al. (2025):** *Joint Target Assignment and Resource Allocation for Multi-Base Station Cooperative ISAC in AAV Detection*, IEEE Trans. Signal Process.
6. **ITU-R P.838-3 / P.676-12 / P.833-10 / P.2109-2:** Recommendations for rain, atmospheric gas, vegetation foliage, and building entry losses.
7. **3GPP TR 38.901 (Release 17):** Study on channel model for frequencies from 0.5 to 100 GHz.

---

## 📜 Academic Attribution & License
Developed as part of the **Experiential Learning Course (ET372IA: 5G Air Interface & Network Protocols)** at the **Department of Electronics & Telecommunication Engineering, RV College of Engineering® (RVCE), Bengaluru**. Released under the MIT License.
