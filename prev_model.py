"""
src/model.py (Future work for better novelty in thesis needs to imporve ekf implementation and add more physics-based loss terms)
-------------
This module contains the core model architectures (CNN-GRU and Pure RNN) and the training engine for SOC estimation.
It also handles data loading, preprocessing, and saving of trained models and results.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import time
import joblib
import os

# =========================================================
# 1. RESEARCH ENVIRONMENT CONFIGURATION
# =========================================================
MODE = "NOISY_LOW_DATA"

configs = {
    "IDEAL":    {"data_ratio": 1.0, "v_noise": 0.00, "i_noise": 0.0},
    "NOISY":    {"data_ratio": 1.0, "v_noise": 0.05, "i_noise": 0.5},
    "LOW_DATA": {"data_ratio": 0.05, "v_noise": 0.01, "i_noise": 0.1},
    "NOISY_LOW_DATA": {"data_ratio": 0.05, "v_noise": 0.05, "i_noise": 0.5}
}

cfg = configs[MODE]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--> [System] Mode: {MODE} | Device: {device.type.upper()}")

WINDOW_SIZE = 15
BATCH_SIZE = 128
EPOCHS = 120
LEARNING_RATE = 1e-3
CAPACITY_AH = 100
Q_TOTAL = CAPACITY_AH * 3600 
DT = 1.0

# =========================================================
# 2. PHYSICS: EKF
# =========================================================
def run_ekf(v, curr, y_init):
    print(f"--> [Physics] Computing EKF Prior...", end=" ", flush=True)
    def ocv(s): return 44.2 + 5.8*s + 0.7*np.exp(-12*(1-s)) - 0.4*np.exp(-12*s)
    def d_ocv(s): return 5.8 + 8.4*np.exp(-12*(1-s)) - 4.8*np.exp(-12*s)
    
    soc_list, s, p = [], y_init, 0.05
    q_k, r_k = 1e-7, 0.02 
    for i in range(len(v)):
        s_p = s - (curr[i] * DT) / Q_TOTAL
        p_p = p + q_k
        h = d_ocv(s_p)
        k = (p_p * h) / (h * p_p * h + r_k)
        s = s_p + k * (v[i] - ocv(s_p))
        p = (1 - k * h) * p_p
        soc_list.append(np.clip(s, 0.0, 1.0))
    print("Done.")
    return np.array(soc_list)

# =========================================================
# 3. DATA PRE-PROCESSING
# =========================================================
print(f"--> [Data] Loading Dataset...", end=" ", flush=True)
df = pd.read_csv("../dataSets/battery_dataset_filtered.csv")
v_raw = df["voltage"].values + np.random.normal(0, cfg["v_noise"], len(df))
i_raw = df["current"].values + np.random.normal(0, cfg["i_noise"], len(df))
t_raw = df["temperature"].values
y_true = df["soc"].values / 100.0

soc_ekf = run_ekf(v_raw, i_raw, y_true[0])

scaler = StandardScaler()
X_features = scaler.fit_transform(np.column_stack([v_raw, i_raw, t_raw]))

# Keep raw current for violation checks later
raw_current_data = i_raw 

def get_sequences(data, target, ekf, current, window):
    x, y, e, c = [], [], [], []
    for i in range(len(data) - window):
        x.append(data[i:i+window])
        y.append(target[i+window])
        e.append(ekf[i+window])
        c.append(current[i+window])
    return map(np.array, (x, y, e, c))

X_s, Y_s, E_s, C_s = get_sequences(X_features, y_true, soc_ekf, raw_current_data, WINDOW_SIZE)

# Subsampling for LOW_DATA mode
if cfg["data_ratio"] < 1.0:
    indices = np.arange(len(X_s))
    np.random.shuffle(indices)
    subset = indices[:int(len(X_s) * cfg["data_ratio"])]
    X_s, Y_s, E_s, C_s = X_s[subset], Y_s[subset], E_s[subset], C_s[subset]

split = int(len(X_s) * 0.8)
def to_device(arr): return torch.tensor(arr, dtype=torch.float32).to(device)

train_loader = DataLoader(
    TensorDataset(to_device(X_s[:split]), to_device(Y_s[:split]), to_device(E_s[:split])), 
    batch_size=BATCH_SIZE, shuffle=True
)
print(f"Loaded {len(X_s)} sequences.")

# =========================================================
# 4. MODELS
# =========================================================
class PureGRU(nn.Module):
    def __init__(self, input_dim=3, hidden=64):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, batch_first=True, num_layers=2)
        self.out = nn.Linear(hidden, 1)
    def forward(self, x):
        _, h = self.gru(x); return self.out(h[-1])

class PEANet(nn.Module):
    def __init__(self, input_dim=3, hidden=64):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, batch_first=True, num_layers=2)
        self.query = nn.Linear(hidden, 32)
        self.key = nn.Linear(1, 32) 
        self.output_head = nn.Sequential(
            nn.Linear(hidden + 1, 32),
            nn.Mish(),
            nn.Linear(32, 1)
        )

    def forward(self, x, ekf_prior):
        _, h = self.gru(x)
        h_last = h[-1]
        q = self.query(h_last)
        k = self.key(ekf_prior.view(-1, 1))
        attn_weights = torch.sigmoid(torch.sum(q * k, dim=1, keepdim=True))
        combined = torch.cat([h_last, ekf_prior.view(-1, 1)], dim=1)
        return self.output_head(combined) * attn_weights + (ekf_prior.view(-1, 1) * (1 - attn_weights))

# =========================================================
# 5. TRAINING ENGINE
# =========================================================
def train_engine(model, name, is_pinn=True):
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)
    criterion = nn.MSELoss()
    
    print(f"\n--- Training {name} ---")
    start = time.time()
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        for bx, by, be in train_loader:
            optimizer.zero_grad()
            pred = model(bx, be) if is_pinn else model(bx)
            loss_data = criterion(pred, by.view(-1, 1))
            currents = bx[:, -1, 1] 
            delta_soc = pred - be.view(-1, 1) 
            physics_violation = torch.mean(torch.relu(currents * delta_soc.flatten()))
            loss = loss_data + (0.01 * physics_violation if is_pinn else 0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
        
        avg_l = epoch_loss / len(train_loader)
        scheduler.step(avg_l)
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1:03d} | Loss: {avg_l:.6f} | Time: {time.time()-start:.1f}s")
    return model

pure_gru = train_engine(PureGRU(), "Pure GRU", is_pinn=False)
pean_net = train_engine(PEANet(), "PEANet (Proposed)", is_pinn=True)

# =========================================================
# 6. EVALUATION & SAVING
# =========================================================

# 1. Create directory structure (relative to project root if script is in src)
# Change paths to "../folder" if you want them outside the src folder
output_dirs = ["trained_models", "utility", "results"]
for folder in output_dirs:
    os.makedirs(folder, exist_ok=True)

print("\n--> [Step 3] Saving Research Artifacts...")

# 2. Save Model Weights
if not os.path.exists(f"trained_models/{MODE}"):
    os.makedirs(f"trained_models/{MODE}")
torch.save(pure_gru.state_dict(), os.path.join(f"trained_models/{MODE}", f"PureGRU_{MODE}.pth"))
torch.save(
    {'model_state_dict': pean_net.state_dict(), 'mode': MODE}, 
    os.path.join(f"trained_models/{MODE}", f"PEANet_{MODE}.pth")
)

# 3. Save Scaler
if not os.path.exists(f"utility/{MODE}"):
    os.makedirs(f"utility/{MODE}")
joblib.dump(scaler, os.path.join(f"utility/{MODE}", "feature_scaler.pkl"))

# --- Run Final Evaluation ---
pure_gru.eval(); pean_net.eval()
with torch.no_grad():
    x_test_t, e_test_t = to_device(X_s[split:]), to_device(E_s[split:])
    pred_pure = pure_gru(x_test_t).cpu().numpy().flatten()
    pred_pinn = pean_net(x_test_t, e_test_t).cpu().numpy().flatten()
    y_test_actual = Y_s[split:]
    current_test = C_s[split:]

# Calculate Metrics
rmse_pinn = np.sqrt(mean_squared_error(y_test_actual, pred_pinn))
rmse_gru = np.sqrt(mean_squared_error(y_test_actual, pred_pure))
mae_pinn = mean_absolute_error(y_test_actual, pred_pinn)
mae_gru = mean_absolute_error(y_test_actual, pred_pure)

def count_violations(pred, curr):
    delta = np.diff(pred)
    v = np.sum((curr[1:] > 0.5) & (delta > 0.0001))
    return (v / len(delta)) * 100

gru_v = count_violations(pred_pure, current_test)
pinn_v = count_violations(pred_pinn, current_test)

# 4. Save Numerical Metrics to Text File
if not os.path.exists(f"results/{MODE}"):
    os.makedirs(f"results/{MODE}")
metrics_path = os.path.join(f"results/{MODE}", f"metrics_{MODE}.txt")
with open(metrics_path, "w") as f:
    f.write(f"EXPERIMENT MODE: {MODE}\n" + "="*40 + "\n")
    f.write(f"PEANet RMSE: {rmse_pinn:.6f}\n")
    f.write(f"PEANet MAE:  {mae_pinn:.6f}\n")
    f.write(f"PEANet Violations: {pinn_v:.2f}%\n\n")
    f.write(f"Pure GRU RMSE: {rmse_gru:.6f}\n")
    f.write(f"Pure GRU MAE:  {mae_gru:.6f}\n")
    f.write(f"Pure GRU Violations: {gru_v:.2f}%\n")

# 5. Save Raw Predictions to CSV (Essential for Thesis Plotting)
results_df = pd.DataFrame({
    "True_SOC": y_test_actual,
    "PEANet_Pred": pred_pinn,
    "PureGRU_Pred": pred_pure,
    "Current": current_test
})
results_df.to_csv(os.path.join(f"results/{MODE}", f"predictions_{MODE}.csv"), index=False)

print(f"\n" + "="*40 + f"\nFINAL METRICS: {MODE}\n" + "="*40)
print(f"PEANet RMSE: {rmse_pinn:.5f} | Violations: {pinn_v:.2f}%")
print(f"Pure GRU RMSE: {rmse_gru:.5f} | Violations: {gru_v:.2f}%")
print(f"✅ All artifacts and test results saved to 'trained_models/', 'utility/', and 'results/'.")

# Plotting
plt.figure(figsize=(10, 5), dpi=120)
plt.plot(y_test_actual[:400], 'k', label='Ground Truth', linewidth=2)
plt.plot(pred_pinn[:400], 'r', label='PEANet (Proposed)', alpha=0.8)
plt.plot(pred_pure[:400], 'b--', label='Pure GRU', alpha=0.6)
plt.title(f"SOC Stress Test: {MODE}")
plt.ylabel("SOC (0-1)")
plt.legend()
plt.savefig(os.path.join(f"results/{MODE}", f"plot_{MODE}.png")) # Save the plot too!
plt.show()