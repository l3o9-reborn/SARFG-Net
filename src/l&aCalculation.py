import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path
from dotenv import load_dotenv

# =========================================================
# 1. CORE CONFIG & DIRECTORY SETUP
# =========================================================
load_dotenv()
SEED = int(os.getenv("SEED", 42))
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Scenario Selection from .env
MODE = os.getenv("MODE", "NOISY")
configs = {
    "IDEAL": {"v_noise": 0, "i_noise": 0, "t_noise": 0, "ratio": 1.0},
    "NOISY": {"v_noise": 0.3, "i_noise": 0.5, "t_noise": 5.0, "ratio": 1.0},
    "LOW_DATA": {"v_noise": 0, "i_noise": 0, "t_noise": 0, "ratio": 0.05},
    "NOISY_LOW_DATA": {"v_noise": 0.3, "i_noise": 0.5, "t_noise": 5.0, "ratio": 0.05}, 
}
cfg = configs.get(MODE, configs["NOISY"])

# Hyperparameters
WINDOW_SIZE = int(os.getenv("WINDOW_SIZE", 20))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", 16))
EPOCHS = 50
LR = float(os.getenv("LEARNING_RATE", 5e-4))
DROPOUT = float(os.getenv("DROPOUT", 0.15))

# Path Management
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR.parent / "dataSets" / "battery_dataset_filtered.csv"
SAVE_DIR = f"results/L&ACalculations_{MODE}"
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(f"trained_models/{MODE}", exist_ok=True)

# Global tracker for the final report
final_summary_data = []

# =========================================================
# 2. DATA PIPELINE (Anomaly Corrected)
# =========================================================
def load_and_preprocess():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Data not found at {DATA_PATH}")
    
    df = pd.read_csv(DATA_PATH)
    # Applying Physics-Guided Noise injection based on Scenario
    v = df["voltage"].values + np.random.normal(0, cfg["v_noise"], len(df))
    i = df["current"].values + np.random.normal(0, cfg["i_noise"], len(df))
    t = df["temperature"].values + np.random.normal(0, cfg["t_noise"], len(df))
    y = df["soc"].values / 100.0  # Normalize SoC to [0, 1]
    
    features = np.column_stack([v, i, t])
    train_end = int(len(df) * 0.7)
    val_end = int(len(df) * 0.85)
    
    # Correcting anomaly: Fitting scaler ONLY on training data to prevent leakage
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
        
    return x_tr, y_tr, x_vl, y_vl, x_ts, y_ts

# =========================================================
# 3. ARCHITECTURES: SARFG-NET
# =========================================================
def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        m.bias.data.fill_(0.01)
    elif isinstance(m, (nn.GRU, nn.LSTM)):
        for name, param in m.named_parameters():
            if 'weight' in name: nn.init.orthogonal_(param)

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
        self.apply(init_weights)
    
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
        self.apply(init_weights)
    
    def forward(self, x):
        gate = self.feature_gate(x[:, -1]) 
        x = x * (1 + gate.unsqueeze(1)) 
        x = x.transpose(1, 2) 
        x = self.cnn(x).transpose(1, 2)
        _, (h, c) = self.lstm(x)
        return torch.clamp(self.fc(h[-1]), 0.0, 1.0)

# =========================================================
# 4. TRAINING & EVALUATION ENGINE
# =========================================================
def train_and_evaluate(model, name, data):
    x_tr, y_tr, x_vl, y_vl, _, _ = data
    model.to(device)
    
    train_loader = DataLoader(TensorDataset(torch.tensor(x_tr), torch.tensor(y_tr)), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(x_vl), torch.tensor(y_vl)), batch_size=BATCH_SIZE)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    criterion = nn.MSELoss()
    
    history = {"epoch": [], "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_loss = float('inf')

    print(f"\n[Mission] Training {name} for Scenario: {MODE}")
    
    for epoch in range(EPOCHS):
        model.train()
        t_loss, t_mae = 0, 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device).view(-1, 1)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            t_loss += loss.item()
            t_mae += torch.abs(out - by).mean().item()

        model.eval()
        v_loss, v_mae = 0, 0
        with torch.no_grad():
            for vx, vy in val_loader:
                vx, vy = vx.to(device), vy.to(device).view(-1, 1)
                p = model(vx)
                v_loss += criterion(p, vy).item()
                v_mae += torch.abs(p - vy).mean().item()

        # Update History
        history["epoch"].append(epoch + 1)
        history["train_loss"].append(t_loss/len(train_loader))
        history["val_loss"].append(v_loss/len(val_loader))
        history["train_acc"].append(1 - (t_mae/len(train_loader)))
        history["val_acc"].append(1 - (v_mae/len(val_loader)))
        
        if history["val_loss"][-1] < best_loss:
            best_loss = history["val_loss"][-1]
            torch.save(model.state_dict(), f"trained_models/{MODE}/{name}.pth")

    # Save CSV Report & Visualizations
    pd.DataFrame(history).to_csv(os.path.join(SAVE_DIR, f"{name}_metrics.csv"), index=False)
    
    # Store Averages for Final Summary
    final_summary_data.append({
        "Model": name,
        "Avg_Train_Acc": np.mean(history["train_acc"]),
        "Avg_Val_Acc": np.mean(history["val_acc"])
    })

    # Plot Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))



    ax1.plot(history["epoch"], history["train_loss"], 'b-o', label='Train Loss', markersize=4)
    ax1.plot(history["epoch"], history["val_loss"], 'r-o', label='Validation Loss', markersize=4)
    ax1.set_title("Loss Curves")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True)

    
    ax2.plot(history["epoch"], history["train_acc"], 'b-s', label='Train Accuracy', markersize=4)
    ax2.plot(history["epoch"], history["val_acc"], 'r-s', label='Validation Accuracy', markersize=4)
    ax2.set_title("Accuracy Curves")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True)
    
    plt.savefig(os.path.join(SAVE_DIR, f"{name}_curves.png"))
    plt.close()

# =========================================================
# 5. EXECUTION
# =========================================================
if __name__ == "__main__":
    dataset = load_and_preprocess()
    
    # Targeted Thesis Models
    train_and_evaluate(SARFG_CNN_GRU(), "SARFG-CNN-GRU", dataset)
    train_and_evaluate(SARFG_CNN_LSTM(), "SARFG-CNN-LSTM", dataset)
    
    # Generate Final Report File
    summary_path = os.path.join(SAVE_DIR, "final_average_report.txt")
    with open(summary_path, "w") as f:
        f.write(f"--- THESIS SUMMARY REPORT: {MODE} SCENARIO ---\n")
        f.write(f"{'Model':<15} | {'Avg Train Acc':<15} | {'Avg Val Acc':<15}\n")
        f.write("-" * 50 + "\n")
        for entry in final_summary_data:
            f.write(f"{entry['Model']:<15} | {entry['Avg_Train_Acc']:.5f} | {entry['Avg_Val_Acc']:.5f}\n")
    
    print(f"\nMission Complete. All artifacts saved to {SAVE_DIR}")