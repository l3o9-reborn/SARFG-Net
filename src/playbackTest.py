"""
src/playbackTest.py
----------------------
This script simulates a real-time playback of battery data, feeding voltage, current,
and temperature readings into the trained SOC estimation models (CNN-GRU, GRU, LSTM)
and printing their predictions alongside the true SOC values. It serves as a demonstration
of how the models would perform in a live monitoring scenario.
"""

import pandas as pd
import torch
import numpy as np
import joblib
import time
import os
from socTerminal import (
    SARFG_CNN_GRU,
    SARFG_CNN_LSTM,
    Pure_RNN,
    device,
    PATH_SCALER,
    PATH_SARFG_CNN_LSTM,
    PATH_GRU, 
    PATH_LSTM,
    PATH_SARFG_CNN_GRU,
    WINDOW_SIZE,
    data_buffer,
    MODE
)

def run_playback(seconds=60):
    # 1. Initialization
    if not all(os.path.exists(p) for p in [PATH_SCALER, PATH_SARFG_CNN_LSTM, PATH_GRU, PATH_LSTM, PATH_SARFG_CNN_GRU]):
        print("Error: One or more model files/scaler missing. Check your 'trained_models' folder.")
        return

    scaler = joblib.load(PATH_SCALER)
    
    # Load all three models
    models = {}
    model_configs = [
        ('SARFG_CNN_GRU', SARFG_CNN_GRU(), PATH_SARFG_CNN_GRU),
        ('GRU', Pure_RNN(cell="GRU"), PATH_GRU),
        ('LSTM', Pure_RNN(cell="LSTM"), PATH_LSTM),
        ('SARFG_CNN_LSTM', SARFG_CNN_LSTM(), PATH_SARFG_CNN_LSTM)
    ]

    for name, model, path in model_configs:
        model.to(device)
        ckpt = torch.load(path, map_location=device)
        state_dict = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
        model.load_state_dict(state_dict)
        model.eval()
        models[name] = model

    # 2. Load Dataset
    data_path = "../dataSets/battery_dataset_filtered.csv"
    full_df = pd.read_csv(data_path)
    max_start = len(full_df) - seconds - 1
    start_idx = np.random.randint(0, max_start) if max_start > 0 else 0
    df = full_df.iloc[start_idx : start_idx + seconds].reset_index(drop=True)

    print(f"\n[PLAYBACK] Mode: {MODE} | Start Row: {start_idx}")
    print(f"{'Time':>5} | {'V':>6} | {'I':>5} | {'True':>7}  | {'GRU':>8} | {'LSTM':>8} | {'SARFG_CNN_GRU':>16} | {'SARFG_CNN_LSTM':>16}")
    print("-" * 80)

    data_buffer.clear()

    # 3. Playback Loop
    for idx, row in df.iterrows():
        v, i, t = row['voltage'], row['current'], row['temperature']
        true_soc = row['soc'] / 100.0

        scaled = scaler.transform(np.array([[v, i, t]]))[0]
        data_buffer.append(scaled)
        
        if len(data_buffer) < WINDOW_SIZE:
            print(f"Buffering... {len(data_buffer)}/{WINDOW_SIZE}", end='\r')
            continue

        in_t = torch.tensor(np.array([list(data_buffer)]), dtype=torch.float32).to(device)

        with torch.no_grad():
            res_h = models['SARFG_CNN_GRU'](in_t).item()
            res_g = models['GRU'](in_t).item()
            res_l = models['LSTM'](in_t).item()
            res_p = models['SARFG_CNN_LSTM'](in_t).item()

        print(f"{idx+1:>4}s | {v:>6.2f} | {i:>5.1f} | {true_soc*100:>6.1f}% | {res_g*100:>7.1f}% | {res_l*100:>7.1f}% | {res_h*100:>7.1f}% | {res_p*100:>7.1f}%")
        time.sleep(0.1)

if __name__ == "__main__":
    run_playback(seconds=100)