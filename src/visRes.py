import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

MODES = ["IDEAL", "NOISY", "LOW_DATA", "NOISY_LOW_DATA"]

plt.style.use("seaborn-v0_8-whitegrid")

# ---- Color palette ----
colors = {
    "True_SOC": "black",
    "Pure_GRU": "#1f77b4",
    "Pure_LSTM": "#ff7f0e",
    "CNN-GRU":"#02f9e8",
    "CNN-LSTM":"#5402f9",
    "SARFG_CNN_GRU": "#d62728",
    "SARFG_CNN_LSTM": "#2ca02c",
}

for MODE in MODES:
    df = pd.read_csv(f"./results/{MODE}/predictions_{MODE}.csv")
    time = df.index
    fig, ax = plt.subplots(figsize=(8,4))
    ax.tick_params(axis='both', direction='in', length=6, width=1, colors='black', grid_alpha=0.5)
    # ---- Main plot ----
    ax.plot(time, df["True_SOC"], label="True SOC", linewidth=2.8, color=colors["True_SOC"])
    ax.plot(time, df["Pure_GRU"], label="Pure GRU", linewidth=.8, color=colors["Pure_GRU"])
    ax.plot(time, df["Pure_LSTM"], label="Pure LSTM", linewidth=.8, color=colors["Pure_LSTM"])
    ax.plot(time, df["CNN-GRU"], label="CNN-GRU", linewidth=.8, color=colors["CNN-GRU"])
    ax.plot(time, df["CNN-LSTM"], label="CNN-LSTM", linewidth=.8, color=colors["CNN-LSTM"])
    ax.plot(time, df["SARFG_CNN_GRU"], label="SARFG-CNN-GRU", linewidth=.8, color=colors["SARFG_CNN_GRU"])
    ax.plot(time, df["SARFG_CNN_LSTM"], label="SARFG-CNN-LSTM", linewidth=.8, color=colors["SARFG_CNN_LSTM"])

    ax.set_xlabel("Time Step", fontsize=14)
    ax.set_ylabel("State of Charge (SOC)", fontsize=14)
    # ax.set_title(f"SOC Prediction Comparison ({MODE})", fontsize=14, weight="bold")

    ax.legend(
        loc="lower center", 
        bbox_to_anchor=(0.5, 1.02), 
        ncol=7, 
        fontsize=7, 
        frameon=True
    )
    ax.grid(True, linestyle="--", alpha=0.5)

    # ---- Inset (zoom) ----
    axins = inset_axes(ax, width="40%", height="35%", loc="center")

    for key in ["True_SOC", "Pure_GRU", "CNN-GRU", "CNN-LSTM", "Pure_LSTM", "SARFG_CNN_GRU", "SARFG_CNN_LSTM"]:
        axins.plot(time, df[key], color=colors[key], linewidth=1.2)
        axins.tick_params(axis='both', direction='in', length=6, width=1, colors='black', grid_alpha=0.5)

    # ---- Zoom region (adjust this!) ----
    x1, x2 = 900, 1200
    y1, y2 = 0.40, 0.72

    axins.set_xlim(x1, x2)
    axins.set_ylim(y1, y2)

    axins.grid(True, linestyle=":", alpha=0.6)

    # Draw zoom box
    mark_inset(ax, axins, loc1=2, loc2=4, fc="none", ec="gray", linewidth=1)


    # Save high-quality figure
    plt.savefig(f"./results/{MODE}/soc_plot_{MODE}.png", dpi=300, bbox_inches="tight")

    plt.close(fig)