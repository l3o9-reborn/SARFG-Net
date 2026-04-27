"""
src/model.py
-------------
Core architectures: SARFG-CNN-GRU and Pure RNN for Demand/SOC estimation.
Integrated with SplineTransformer for cyclical time features.
"""
import os
import joblib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, TensorDataset
from dotenv import load_dotenv

# =========================================================
# 1. CONFIG & DIRECTORY SETUP
# =========================================================
load_dotenv()
SEED = int(os.getenv("SEED", 42))
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WINDOW_SIZE = int(os.getenv("WINDOW_SIZE", 20))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", 32))
EPOCHS = int(os.getenv("EPOCHS", 200))
LR = float(os.getenv("LEARNING_RATE", 5e-4))
DROPOUT = float(os.getenv("DROPOUT", 0.15))

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR.parent / "dataSets" / "PGCB_Demand_Data_2021.csv"

output_dirs = ["pgcb_demand/trained_models", "pgcb_demand/utility", "pgcb_demand/results"]
for folder in output_dirs:
    os.makedirs(folder, exist_ok=True)

# =========================================================
# 2. DATA PIPELINE (SPLINE + LINEAR)
# =========================================================
def load_and_preprocess():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Data not found at {DATA_PATH}")
    
    df = pd.read_csv(DATA_PATH)
    
    # Define ColumnTransformer
    # Year: Linear (StandardScaler)
    # Month, Day, Hour: Cyclical (SplineTransformer)
    preprocessor = ColumnTransformer(
        transformers=[
            ("linear_year", StandardScaler(), ["year"]),
            ("periodic_time", SplineTransformer(n_knots=10, knots="uniform"), ["month", "day", "hour"])
        ]
    )

    train_end = int(len(df) * 0.7)
    val_end = int(len(df) * 0.85)

    # Fit on training data only
    feat_cols = ["year", "month", "day", "hour"]
    preprocessor.fit(df.iloc[:train_end][feat_cols])
    X_transformed = preprocessor.transform(df[feat_cols])
    
    # Handle Target (Demand)
    # We use a separate scaler for the target to help GRU convergence
    target_scaler = StandardScaler()
    y_raw = df["demand"].values.reshape(-1, 1)
    target_scaler.fit(y_raw[:train_end])
    y_scaled = target_scaler.transform(y_raw).flatten()

    def create_windows(data, target, start, end):
        x, y_win = [], []
        for idx in range(start, end):
            if idx < WINDOW_SIZE: continue
            x.append(data[idx-WINDOW_SIZE:idx])
            y_win.append(target[idx])
        return np.array(x, dtype=np.float32), np.array(y_win, dtype=np.float32)

    x_tr, y_tr = create_windows(X_transformed, y_scaled, 0, train_end)
    x_vl, y_vl = create_windows(X_transformed, y_scaled, train_end, val_end)
    x_ts, y_ts = create_windows(X_transformed, y_scaled, val_end, len(df))


    # in_dim will be 31 (1 + 10*3)
    in_dim = X_transformed.shape[1] 
    
    return x_tr, y_tr, x_vl, y_vl, x_ts, y_ts, preprocessor, target_scaler, in_dim

# Load Data once for global access
X_tr, Y_tr, X_vl, Y_vl, X_ts, Y_ts, feat_scaler, target_scaler, IN_DIM = load_and_preprocess()

# =========================================================
# 3. ARCHITECTURES
# =========================================================
def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
    elif isinstance(m, (nn.GRU, nn.LSTM)):
        for name, param in m.named_parameters():
            if 'weight' in name: nn.init.orthogonal_(param)

class SARFG_CNN_GRU(nn.Module):
    def __init__(self, in_dim, hidden=64):
        super().__init__()
        self.gate_in_dim = 20  # Fixed: Month(10) + Hour(10)
        
        self.feature_gate = nn.Sequential(
            nn.Linear(self.gate_in_dim, 32), # Changed from in_dim to gate_in_dim
            nn.Mish(),
            nn.Linear(32, self.gate_in_dim), # Changed from in_dim to gate_in_dim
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
        # 1. Extract the drivers: Month (1:11) and Hour (21:31)
        month_feats = x[:, :, 1:11]
        hour_feats = x[:, :, 21:31]
        selective_input = torch.cat([month_feats, hour_feats], dim=-1) # (B, W, 20)
        
        # 2. Generate gate weights (Now dimensions match: 20 -> 20)
        gate = self.feature_gate(selective_input) 
        
        # 3. Apply weights
        x_gated = x.clone()
        x_gated[:, :, 1:11] = x[:, :, 1:11] * (1 + gate[:, :, 0:10])
        x_gated[:, :, 21:31] = x[:, :, 21:31] * (1 + gate[:, :, 10:20])
        
        # 4. Process with CNN/GRU
        x_out = x_gated.transpose(1, 2) 
        _, h = self.gru(x_out)
        return self.fc(h[-1])
    
class SARFG_CNN_LSTM(nn.Module):
    def __init__(self, in_dim, hidden=64):
        super().__init__()
        self.gate_in_dim = 20
        self.feature_gate = nn.Sequential(
            nn.Linear(self.gate_in_dim, 32), # Changed from in_dim
            nn.Mish(),
            nn.Linear(32, self.gate_in_dim), # Changed from in_dim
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
        month_feats = x[:, :, 1:11]
        hour_feats = x[:, :, 21:31]
        selective_input = torch.cat([month_feats, hour_feats], dim=-1)
        
        gate = self.feature_gate(selective_input) 
        
        x_gated = x.clone()
        x_gated[:, :, 1:11] = x[:, :, 1:11] * (1 + gate[:, :, 0:10])
        x_gated[:, :, 21:31] = x[:, :, 21:31] * (1 + gate[:, :, 10:20])
        
        x_out = x_gated.transpose(1, 2) 
        _, (h, c) = self.lstm(x_out)
        return self.fc(h[-1])

class Pure_RNN(nn.Module):
    def __init__(self, cell="GRU", in_dim=31, hidden=64):
        super().__init__()
        self.cell = cell
        rnn_layer = nn.GRU if cell == "GRU" else nn.LSTM
        self.rnn = rnn_layer(in_dim, hidden, num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden, 1)
        self.apply(init_weights)

    def forward(self, x):
        out, h = self.rnn(x)
        h_last = h[-1] if self.cell == "GRU" else h[0][-1]
        return self.fc(h_last)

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
    patience, trigger = 25, 0
    save_path = f"pgcb_demand/trained_models/{name}.pth"
    
    print(f"\n--> Training {name}...")
    for epoch in range(EPOCHS):
        model.train()
        for bx, by in train_loader:
            optimizer.zero_grad()
            output = model(bx.to(device))
            loss = criterion(output, by.to(device).view(-1, 1))
            loss.backward()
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

# Train Models
m_gru = train_model(Pure_RNN("GRU", in_dim=IN_DIM), "Pure_GRU")
m_sarfg_cnn_gru = train_model(SARFG_CNN_GRU(in_dim=IN_DIM), "SARFG-Net_GRU")
m_lstm = train_model(Pure_RNN("LSTM", in_dim=IN_DIM), "Pure_LSTM")
m_sarfg_cnn_lstm = train_model(SARFG_CNN_LSTM(in_dim=IN_DIM), "SARFG-Net_LSTM")

# =========================================================
# 5. EVALUATION
# =========================================================
# Save Artifacts
joblib.dump(feat_scaler, "pgcb_demand/utility/feature_scaler.pkl")
joblib.dump(target_scaler, "pgcb_demand/utility/target_scaler.pkl")

m_gru.eval(); m_sarfg_cnn_gru.eval()
with torch.no_grad():
    x_ts_t = torch.tensor(X_ts).to(device)
    
    # Predict and Inverse Scale
    raw_pred_gru = m_gru(x_ts_t).cpu().numpy()
    pred_gru = target_scaler.inverse_transform(raw_pred_gru).flatten()

    raw_pred_lstm = m_lstm(x_ts_t).cpu().numpy()
    pred_lstm = target_scaler.inverse_transform(raw_pred_lstm).flatten()
    
    raw_pred_sarfg = m_sarfg_cnn_gru(x_ts_t).cpu().numpy()
    pred_sarfg = target_scaler.inverse_transform(raw_pred_sarfg).flatten()

    raw_pred_sarfg_lstm = m_sarfg_cnn_lstm(x_ts_t).cpu().numpy()
    pred_sarfg_lstm = target_scaler.inverse_transform(raw_pred_sarfg_lstm).flatten()
    
    # Actual Values (Inverse Scaled)
    Y_ts_actual = target_scaler.inverse_transform(Y_ts.reshape(-1, 1)).flatten()

# Generate Results Table
def get_report(y_true, y_pred):
    return [
        np.sqrt(mean_squared_error(y_true, y_pred)),
        mean_absolute_error(y_true, y_pred),
        r2_score(y_true, y_pred)
    ]

results = {
    "Pure_GRU": get_report(Y_ts_actual, pred_gru),
    "SARFG_GRU": get_report(Y_ts_actual, pred_sarfg),
    "Pure_LSTM": get_report(Y_ts_actual, pred_lstm),
    "SARFG_LSTM": get_report(Y_ts_actual, pred_sarfg_lstm)
}

report_path = f"pgcb_demand//results/full_report.txt"
with open(report_path, "w") as f:
    f.write(f"--- DEMAND ESTIMATION RESEARCH REPORT  ---\n\n")
    f.write(f"{'Model':<15} | {'RMSE':<8} | {'MAE':<8} | {'R2':<8} \n")
    f.write("-" * 80 + "\n")
    for name, m in results.items():
        f.write(f"{name:<15} | {m[0]:.5f} | {m[1]:.5f} | {m[2]:.2f} \n")


# Plotting
plt.figure(figsize=(12, 5))
plt.plot(Y_ts_actual[:300], 'k', label='Actual Demand')
plt.plot(pred_sarfg[:300], 'r', label='SARFG-CNN-GRU (Spline)')
plt.plot(pred_sarfg_lstm[:300], 'b', label='SARFG-CNN-LSTM (Spline)')
plt.plot(pred_lstm[:300], 'g', label='Pure-LSTM (Spline)')
plt.plot(pred_gru[:300], 'm', label='Pure-GRU (Spline)')
plt.legend()
plt.title("Demand Forecast: SplineTransformer + CNN-GRU")
plt.savefig("pgcb_demand/results/final_plot.png")
plt.show()