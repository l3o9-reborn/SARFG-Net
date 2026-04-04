import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path

# --- Constants & Paths ---
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR.parent / "dataSets" / "battery_dataset_filtered.csv"
RESULTS_PATH = SCRIPT_DIR.parent / "results" / "iteration_results.txt"
os.makedirs(SCRIPT_DIR.parent / "results", exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--> [System] Device: {device.type.upper()}")

# =========================================================
# 1. CORE ARCHITECTURE
# =========================================================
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
            nn.Dropout(0.20)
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

# =========================================================
# 2. UTILITY FUNCTIONS
# =========================================================
def count_violations(pred, curr):
    delta = np.diff(pred)
    # Physically impossible increase in SOC during high discharge
    v = np.sum((curr[1:] > 0.5) & (delta > 0.0001))
    return (v / len(delta)) * 100 if len(delta) > 0 else 0

def create_windows(data, target, start, end, window_size):
    x, y_win = [], []
    for idx in range(start, end):
        if idx < window_size: continue
        x.append(data[idx-window_size:idx])
        y_win.append(target[idx])
    return np.array(x, dtype=np.float32), np.array(y_win, dtype=np.float32)

# =========================================================
# 3. THE ITERATION ENGINE
# =========================================================

def run_experiment(w_size, b_size, epochs):
    print(f"\n🚀 Running: Window={w_size}, Batch={b_size}, Epochs={epochs}")
    
    # --- Data Loading ---
    df = pd.read_csv(DATA_PATH)
    v = df["voltage"].values + np.random.normal(0, 0.5, len(df))
    i = df["current"].values + np.random.normal(0, 5, len(df))
    t = df["temperature"].values + np.random.normal(0, 5, len(df))
    y = df["soc"].values / 100.0

    features = np.column_stack([v, i, t])
    train_end = int(len(df) * 0.7)
    val_end = int(len(df) * 0.85)

    scaler = MinMaxScaler().fit(features[:train_end])
    X_scaled = scaler.transform(features)

    x_tr, y_tr = create_windows(X_scaled, y, 0, train_end, w_size)
    x_vl, y_vl = create_windows(X_scaled, y, train_end, val_end, w_size)
    x_ts, y_ts = create_windows(X_scaled, y, val_end, len(df), w_size)

    # Align current_test for violations check
    current_raw = df["current"].values[val_end:len(df)]
    current_test = current_raw[len(current_raw) - len(y_ts):]

    # --- Training ---
    model = SARFG_CNN_GRU().to(device)
    train_loader = DataLoader(TensorDataset(torch.tensor(x_tr), torch.tensor(y_tr)), batch_size=b_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(x_vl), torch.tensor(y_vl)), batch_size=b_size)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-5)
    criterion = nn.MSELoss()
    
    best_loss = float('inf')
    patience, trigger = 15, 0

    final_epoch = epochs
    for epoch in range(epochs):
        model.train()
        for bx, by in train_loader:
            optimizer.zero_grad()
            output = model(bx.to(device))
            loss = criterion(output, by.to(device).view(-1, 1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        
        # Validation
        model.eval()
        v_loss = 0
        with torch.no_grad():
            for vx, vy in val_loader:
                v_loss += criterion(model(vx.to(device)), vy.to(device).view(-1, 1)).item()
        v_loss /= len(val_loader)
        
        if v_loss < best_loss:
            best_loss = v_loss
            trigger = 0
        else:
            trigger += 1
        
        if (epoch+1) % 20 == 0:
            print(f"Epoch {epoch+1:03d} | Val MSE: {v_loss:.6f}")
        
        if trigger >= patience: 
            final_epoch = epoch + 1 # Capture the actual stop point
            print(f"Early stopping at epoch {final_epoch}")
            break

    # --- Evaluation ---
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(x_ts).to(device)).cpu().numpy().flatten()

    rmse = np.sqrt(mean_squared_error(y_ts, pred))
    mae = mean_absolute_error(y_ts, pred)
    r2 = r2_score(y_ts, pred)
    violations = count_violations(pred, current_test)

    # --- Logging Result ---
    log_entry = (f"W={w_size:2d} | B={b_size:3d} | E={final_epoch:3d} | "
                 f"RMSE: {rmse:.5f} | MAE: {mae:.5f} | R2: {r2:.4f} | Viol: {violations:.2f}%\n")
    
    with open(RESULTS_PATH, "a") as f:
        f.write(log_entry)
    
    return {"W": w_size, "B": b_size, "E": final_epoch, "RMSE": rmse, "MAE": mae, "R2": r2, "Violations": violations}

# =========================================================
# 4. EXECUTION LOOP (Grid Search)
# =========================================================

if __name__ == "__main__":
    # Define your testing grids
    WINDOWS = [20]
    BATCHES = [16, 32 , 64]
    EPOCH_LIST = [600]

    # Add header to the file if it's new
    if not RESULTS_PATH.exists():
        with open(RESULTS_PATH, "w") as f:
            f.write("=== RESEARCH ITERATION LOG ===\n")
            f.write("-" * 80 + "\n")

    all_results = []

    for w in WINDOWS:
        for b in BATCHES:
            for e in EPOCH_LIST:
                res = run_experiment(w, b, e)
                all_results.append(res)

    # Save a final CSV summary for easy plotting
    pd.DataFrame(all_results).to_csv(SCRIPT_DIR.parent / "results" / "iteration_summary.csv", index=False)
    print(f"\n✅ All iterations complete. Results saved to {RESULTS_PATH}")