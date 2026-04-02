"""
src/socTerminal.py
----------------------
This module provides a simple console-based interface for real-time SOC estimation using the trained models.
Users can input voltage, current, and temperature readings, and the module will output the SOC predictions
from the CNN-GRU, GRU, and LSTM models side by side for easy comparison. It also includes a playback test
function that simulates real-time data feeding from the dataset, demonstrating how the models perform in a live scenario.
"""

import torch
import torch.nn as nn
import numpy as np
import joblib
import os
from collections import deque
from dotenv import load_dotenv

load_dotenv()

# Hyperparameters from .env
WINDOW_SIZE = int(os.getenv("WINDOW_SIZE", 20))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", 32))
EPOCHS = int(os.getenv("EPOCHS", 200))
LR = float(os.getenv("LEARNING_RATE", 5e-4))
DROPOUT = float(os.getenv("DROPOUT", 0.15))

# =========================================================
# 1. MODEL ARCHITECTURES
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
        _, (h,c) = self.lstm(x)
        return torch.clamp(self.fc(h[-1]), 0.0, 1.0)

class Pure_RNN(nn.Module):
    def __init__(self, cell="GRU", in_dim=3, hidden=64):
        super().__init__()
        self.cell = cell
        rnn_layer = nn.GRU if cell == "GRU" else nn.LSTM
        self.rnn = rnn_layer(in_dim, hidden, num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        out, h = self.rnn(x)
        h_last = h[-1] if self.cell == "GRU" else h[0][-1]
        return torch.clamp(self.fc(h_last), 0.0, 1.0)

# =========================================================
# 2. CONFIGURATION & PATHS
# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODE = os.getenv("MODE", "LOW_DATA")

PATH_SCALER = f"./utility/{MODE}/feature_scaler.pkl"
PATH_GRU    = f"./trained_models/{MODE}/Pure_GRU.pth"
PATH_LSTM   = f"./trained_models/{MODE}/Pure_LSTM.pth"
PATH_SARFG_CNN_GRU = f"./trained_models/{MODE}/SARFG-Net(GRU).pth"
PATH_SARFG_CNN_LSTM = f"./trained_models/{MODE}/SARFG-Net(LSTM).pth"

WINDOW_SIZE = int(os.getenv("WINDOW_SIZE", 20))
data_buffer = deque(maxlen=WINDOW_SIZE)

def load_all_models():
    scaler = joblib.load(PATH_SCALER)
    
    # Load Models
    
    m_gru = Pure_RNN(cell="GRU").to(device)
    m_lstm = Pure_RNN(cell="LSTM").to(device)
    m_sarfg_cnn_gru = SARFG_CNN_GRU().to(device)
    m_sarfg_cnn_lstm = SARFG_CNN_LSTM().to(device)


    # Load Weights (handling potential dictionary wrapper)
    for model, path in [(m_gru, PATH_GRU), (m_lstm, PATH_LSTM), (m_sarfg_cnn_gru, PATH_SARFG_CNN_GRU), (m_sarfg_cnn_lstm, PATH_SARFG_CNN_LSTM)]:
        ckpt = torch.load(path, map_location=device)
        state_dict = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
        model.load_state_dict(state_dict)
        model.eval()

    return scaler, m_gru, m_lstm, m_sarfg_cnn_gru, m_sarfg_cnn_lstm

def run_console_comparison():
    scaler, m_gru, m_lstm, m_sarfg_cnn_gru, m_sarfg_cnn_lstm = load_all_models()
    print(f"\n[TERMINAL] Mode: {MODE} | Models: CNN-GRU, GRU, LSTM, SARFG_CNN_GRU, SARFG_CNN_LSTM")

    while True:
        try:
            line = input(">> [V, I, T]: ")
            if line.lower() in ['exit', 'quit']: break
            v, i, t = map(float, line.replace(',', ' ').split())

            scaled = scaler.transform(np.array([[v, i, t]]))[0]
            data_buffer.append(scaled)
            if len(data_buffer) < WINDOW_SIZE: continue

            in_t = torch.tensor(np.array([list(data_buffer)]), dtype=torch.float32).to(device)
            with torch.no_grad():
                out_h = m_sarfg_cnn_gru(in_t).item()
                out_g = m_gru(in_t).item()
                out_l = m_lstm(in_t).item()
                out_p = m_sarfg_cnn_lstm(in_t).item()

            print(f" ├─  GRU: {out_g*100:6.3f}% | LSTM: {out_l*100:6.3f}% | SARFG_CNN_GRU: {out_h*100:6.3f}%   | SARFG_CNN_LSTM: {out_p*100:6.3f}%")
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    run_console_comparison()