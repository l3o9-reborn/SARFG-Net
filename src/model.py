"""
src/model.py
-------------
This module contains the core model architectures (CNN-GRU and Pure RNN) and the training engine for SOC estimation.
It also handles data loading, preprocessing, and saving of trained models and results.
"""
import os
import shutil
import joblib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, TensorDataset
from dotenv import load_dotenv


# Load environment variables
load_dotenv()

# =========================================================
# 1. CORE CONFIG & DIRECTORY SETUP
# =========================================================
SEED = int(os.getenv("SEED", 42))
np.random.seed(SEED)
torch.manual_seed(SEED)

MODE = os.getenv("MODE", "NOISY")
configs = {
    "IDEAL": {"v_noise": 0, "i_noise": 0, "t_noise": 0, "ratio": 1.0},
    "NOISY": {"v_noise": 0.3, "i_noise": 0.5, "t_noise": 5.0, "ratio": 1.0},
    "LOW_DATA": {"v_noise": 0, "i_noise": 0, "t_noise": 0, "ratio": 0.05},
    "NOISY_LOW_DATA": {"v_noise": 0.3, "i_noise": 0.5, "t_noise": 5.0, "ratio": 0.05}, 
}
cfg = configs[MODE]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--> [System] Mode: {MODE} | Device: {device.type.upper()}")

# Hyperparameters from .env
WINDOW_SIZE = int(os.getenv("WINDOW_SIZE", 20))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", 16))
EPOCHS = int(os.getenv("EPOCHS", 200))
LR = float(os.getenv("LEARNING_RATE", 5e-4))
DROPOUT = float(os.getenv("DROPOUT", 0.15))

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR.parent / "dataSets" / "battery_dataset_filtered.csv"

# Create Directory Structure
output_dirs = [f"trained_models/{MODE}", f"utility/{MODE}", f"results/{MODE}"]
for folder in output_dirs:
    os.makedirs(folder, exist_ok=True)

# =========================================================
# 2. DATA PIPELINE
# =========================================================
def load_and_preprocess():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Data not found at {DATA_PATH}")
    
    df = pd.read_csv(DATA_PATH)
    v = df["voltage"].values + np.random.normal(0, cfg["v_noise"], len(df))
    i = df["current"].values + np.random.normal(0, cfg["i_noise"], len(df))
    t = df["temperature"].values + np.random.normal(0, cfg["t_noise"], len(df))
    y = df["soc"].values / 100.0
    
    features = np.column_stack([v, i, t])
    train_end = int(len(df) * 0.7)
    val_end = int(len(df) * 0.85)
    
    scaler = MinMaxScaler().fit(features[:train_end])
    X_scaled = scaler.transform(features)
    
    def create_windows(data, target, start, end):
        x, y_win = [], []
        for idx in range(start, end):
            if idx < WINDOW_SIZE: continue
            x.append(data[idx-WINDOW_SIZE:idx])
            y_win.append(target[idx])
        return np.array(x, dtype=np.float32), np.array(y_win, dtype=np.float32)

    x_tr, y_tr = create_windows(X_scaled, y, 0, train_end)
    x_vl, y_vl = create_windows(X_scaled, y, train_end, val_end)
    x_ts, y_ts = create_windows(X_scaled, y, val_end, len(df))

    if cfg["ratio"] < 1.0:
        indices = np.linspace(0, len(x_tr)-1, int(len(x_tr)*cfg["ratio"]), dtype=int)
        x_tr, y_tr = x_tr[indices], y_tr[indices]
        
    # Replace the old current_test line (around line 96) with this:
    current_test = df["current"].values[val_end:len(df)]
    # Ensure current_test has the exact same length as Y_ts
    current_test = current_test[len(current_test) - len(y_ts):]
    return x_tr, y_tr, x_vl, y_vl, x_ts, y_ts, scaler, current_test

X_tr, Y_tr, X_vl, Y_vl, X_ts, Y_ts, scaler, current_test = load_and_preprocess()

# =========================================================
# 3. ARCHITECTURES
# =========================================================
def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        m.bias.data.fill_(0.01)
    elif isinstance(m, (nn.GRU, nn.LSTM)):
        for name, param in m.named_parameters():
            if 'weight' in name: nn.init.orthogonal_(param)

class CNN_GRU(nn.Module):
    def __init__(self, in_dim=3, hidden=64):
        super().__init__()
        self.feature_gate = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.Mish(),
            nn.Linear(32, in_dim),
            nn.Sigmoid()
        )
        self.cnn = nn.Sequential(
            nn.Conv1d(in_dim, 32, kernel_size=5, padding=2),
            nn.Mish(),
            nn.Dropout(DROPOUT)
        )
        self.gru = nn.GRU(32, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x): 
        x = x.transpose(1, 2) 
        x = self.cnn(x).transpose(1, 2)
        _, h = self.gru(x)
        return torch.clamp(self.fc(h[-1]), 0.0, 1.0)

class CNN_LSTM(nn.Module):
    def __init__(self, in_dim=3, hidden=64):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(in_dim, 32, kernel_size=5, padding=2),
            nn.Mish(),
            nn.Dropout(DROPOUT)
        )
        self.lstm = nn.LSTM(32, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)
    
    def forward(self, x):
        x = x.transpose(1, 2) 
        x = self.cnn(x).transpose(1, 2)
        _, (h, c) = self.lstm(x)
        return torch.clamp(self.fc(h[-1]), 0.0, 1.0)
    

class SARFG_CNN_GRU(nn.Module):
    def __init__(self, in_dim=3, hidden=64):
        super().__init__()
        self.feature_gate = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.Mish(),
            nn.Linear(32, in_dim),
            nn.Sigmoid()
        )
        self.cnn = nn.Sequential(
            nn.Conv1d(in_dim, 32, kernel_size=5, padding=2),
            nn.Mish(),
            nn.Dropout(DROPOUT)
        )
        self.gru = nn.GRU(32, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)
    
    def forward(self, x):
        gate = self.feature_gate(x[:, -1]) 
        x = x * (1 + gate.unsqueeze(1)) 
        x = x.transpose(1, 2) 
        x = self.cnn(x).transpose(1, 2)
        _, h = self.gru(x)
        return torch.clamp(self.fc(h[-1]), 0.0, 1.0)

class SARFG_CNN_LSTM(nn.Module):
    def __init__(self, in_dim=3, hidden=64):
        super().__init__()
        self.feature_gate = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.Mish(),
            nn.Linear(32, in_dim),
            nn.Sigmoid()
        )
        self.cnn = nn.Sequential(
            nn.Conv1d(in_dim, 32, kernel_size=5, padding=2),
            nn.Mish(),
            nn.Dropout(DROPOUT)
        )
        self.lstm = nn.LSTM(32, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)
    
    def forward(self, x):
        gate = self.feature_gate(x[:, -1]) 
        x = x * (1 + gate.unsqueeze(1)) 
        x = x.transpose(1, 2) 
        x = self.cnn(x).transpose(1, 2)
        _, (h, c) = self.lstm(x)
        return torch.clamp(self.fc(h[-1]), 0.0, 1.0)

class Pure_RNN(nn.Module):
    def __init__(self, cell="GRU", in_dim=3, hidden=64):
        super().__init__()
        self.cell = cell
        rnn_layer = nn.GRU if cell == "GRU" else nn.LSTM
        self.rnn = rnn_layer(in_dim, hidden, num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden, 1)
        self.apply(init_weights)

    def forward(self, x):
        out, h = self.rnn(x)
        h_last = h[-1] if self.cell == "GRU" else h[0][-1]
        return torch.clamp(self.fc(h_last), 0.0, 1.0)

# =========================================================
# 4. TRAINING ENGINE
# =========================================================
def train_model(model, name):
    model.to(device)
    train_ds = TensorDataset(torch.tensor(X_tr), torch.tensor(Y_tr))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(X_vl), torch.tensor(Y_vl)), batch_size=BATCH_SIZE)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    criterion = nn.MSELoss()
    
    best_loss = float('inf')
    patience, trigger = 15, 0
    save_path = f"trained_models/{MODE}/{name}.pth"
    
    print(f"\n[Training] {name}...")
    for epoch in range(EPOCHS):
        model.train()
        for bx, by in train_loader:
            optimizer.zero_grad()
            output = model(bx.to(device))
            loss = criterion(output, by.to(device).view(-1, 1))
            loss.backward()

            # ANTI-CHEAT: Gradient Clipping
            # Prevents the model from "over-learning" from noisy spikes
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        
        model.eval()
        v_loss = 0
        with torch.no_grad():
            for vx, vy in val_loader:
                v_loss += criterion(model(vx.to(device)), vy.to(device).view(-1, 1)).item()
        v_loss /= len(val_loader)
        
        if v_loss < best_loss:
            best_loss = v_loss
            torch.save(model.state_dict(), save_path)
            trigger = 0
        else:
            trigger += 1
        
        if (epoch+1) % 20 == 0:
            print(f"Epoch {epoch+1:03d} | Val MSE: {v_loss:.6f}")
        if trigger >= patience: 
            print(f"Early stopping at epoch {epoch+1}")
            break
            
    model.load_state_dict(torch.load(save_path))
    return model

# Run Training
m_cnn_gru = train_model(CNN_GRU(), "CNN-GRU")
m_cnn_lstm = train_model(CNN_LSTM(), "CNN-LSTM")
m_gru = train_model(Pure_RNN("GRU"), "Pure_GRU")
m_lstm = train_model(Pure_RNN("LSTM"), "Pure_LSTM")
m_sarfg_cnn_gru = train_model(SARFG_CNN_GRU(), "SARFG-Net_GRU")
m_sarfg_cnn_lstm = train_model(SARFG_CNN_LSTM(), "SARFG-Net_LSTM")

# =========================================================
# 5. EVALUATION & SAVING
# =========================================================
print("\n--> [Step 3] Saving Research Artifacts...")

def count_violations(pred, curr):
    delta = np.diff(pred)
    # Physically impossible increase in SOC during high discharge
    v = np.sum((curr[1:] > 0.5) & (delta > 0.0001))
    return (v / len(delta)) * 100

def get_full_report(y_true, y_pred, current):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 0.01, 1.0))) * 100
    violations = count_violations(y_pred, current)
    return [rmse, mae, mape, r2, violations]

# Save Scaler
joblib.dump(scaler, f"utility/{MODE}/feature_scaler.pkl")

# Final Evaluation
m_gru.eval(); m_lstm.eval(); m_sarfg_cnn_gru.eval(); m_sarfg_cnn_lstm.eval()
with torch.no_grad():
    x_test_t = torch.tensor(X_ts).to(device)
    pred_gru = m_gru(x_test_t).cpu().numpy().flatten()
    pred_lstm = m_lstm(x_test_t).cpu().numpy().flatten()
    pred_cnn_gru = m_cnn_gru(x_test_t).cpu().numpy().flatten()
    pred_cnn_lstm = m_cnn_lstm(x_test_t).cpu().numpy().flatten()
    pred_sarfg_cnn_gru = m_sarfg_cnn_gru(x_test_t).cpu().numpy().flatten()
    pred_sarfg_cnn_lstm = m_sarfg_cnn_lstm(x_test_t).cpu().numpy().flatten()

# Generate Report
results = {
    "Pure_GRU": get_full_report(Y_ts, pred_gru, current_test),
    "Pure_LSTM": get_full_report(Y_ts, pred_lstm, current_test),
    "CNN-GRU": get_full_report(Y_ts, pred_cnn_gru, current_test),
    "CNN-LSTM": get_full_report(Y_ts, pred_cnn_lstm, current_test),
    "SARFG_CNN_GRU": get_full_report(Y_ts, pred_sarfg_cnn_gru, current_test),
    "SARFG_CNN_LSTM": get_full_report(Y_ts, pred_sarfg_cnn_lstm, current_test)
}

# Save Full Report Table
report_path = f"results/{MODE}/full_report_{MODE}.txt"
with open(report_path, "w") as f:
    f.write(f"--- SOC ESTIMATION RESEARCH REPORT ({MODE}) ---\n\n")
    f.write(f"{'Model':<15} | {'RMSE':<8} | {'MAE':<8} | {'MAPE%':<8} | {'R2':<8} | {'Violations'}\n")
    f.write("-" * 80 + "\n")
    for name, m in results.items():
        f.write(f"{name:<15} | {m[0]:.5f} | {m[1]:.5f} | {m[2]:.2f}% | {m[3]:.4f} | {m[4]:.2f}%\n")

# Save Predictions CSV
pd.DataFrame({
    "True_SOC": Y_ts, "Pure_GRU": pred_gru, "Pure_LSTM": pred_lstm, "CNN-GRU": pred_cnn_gru, "CNN-LSTM": pred_cnn_lstm,
    "SARFG_CNN_GRU": pred_sarfg_cnn_gru, "SARFG_CNN_LSTM": pred_sarfg_cnn_lstm, "Current": current_test
}).to_csv(f"results/{MODE}/predictions_{MODE}.csv", index=False)


# Plotting
plt.figure(figsize=(12, 6))
plt.plot(Y_ts[:5000], 'k', label='Actual', linewidth=2)
plt.plot(pred_gru[:5000], 'b--', label='Baseline (GRU)', alpha=0.6)
plt.plot(pred_lstm[:5000], 'g--', label='Baseline (LSTM)', alpha=0.6)
plt.plot(pred_cnn_gru[:5000], 'b--', label='Baseline (GRU)', alpha=0.6)
plt.plot(pred_cnn_lstm[:5000], 'g--', label='Baseline (LSTM)', alpha=0.6)
plt.plot(pred_sarfg_cnn_gru[:5000], 'r', label='SARFG-CNN-GRU', alpha=0.6)
plt.plot(pred_sarfg_cnn_lstm[:5000], 'm--', label='SARFG-CNN-LSTM', alpha=0.6)
plt.title(f"SOC Prediction Comparison ({MODE})")
plt.legend(); plt.grid(True)
plt.savefig(f"results/{MODE}/plot_{MODE}.png")
plt.show()
