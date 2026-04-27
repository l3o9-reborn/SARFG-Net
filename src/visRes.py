import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

MODE = "IDEAL"

df = pd.read_csv(f"./results/{MODE}/merged_{MODE}.csv")
time = df.index

plt.style.use("seaborn-v0_8-whitegrid")

fig, ax = plt.subplots(figsize=(10, 6))

# ---- Color palette ----
colors = {
    "True_SOC": "black",
    "Pure_GRU": "#1f77b4",
    "Pure_LSTM": "#ff7f0e",
    "CNN_GRU": "#2ca02c",
    "SARFG_CNN_GRU": "#d62728"
}

# ---- Main plot ----
ax.plot(time, df["True_SOC"], label="True SOC", linewidth=2.8, color=colors["True_SOC"])
ax.plot(time, df["Pure_GRU"], label="Pure GRU", linewidth=1.8, color=colors["Pure_GRU"])
ax.plot(time, df["Pure_LSTM"], label="Pure LSTM", linewidth=1.8, color=colors["Pure_LSTM"])
ax.plot(time, df["CNN_GRU"], label="CNN-GRU", linewidth=1.8, color=colors["CNN_GRU"])
ax.plot(time, df["SARFG_CNN_GRU"], label="SARFG-Net", linewidth=1.8, color=colors["SARFG_CNN_GRU"])

ax.set_xlabel("Time Step", fontsize=12)
ax.set_ylabel("State of Charge (SOC)", fontsize=12)
ax.set_title(f"SOC Prediction Comparison ({MODE})", fontsize=14, weight="bold")

ax.legend(frameon=True, fontsize=10)
ax.grid(True, linestyle="--", alpha=0.5)

# ---- Inset (zoom) ----
axins = inset_axes(ax, width="40%", height="35%", loc="upper right")

for key in ["True_SOC", "Pure_GRU", "Pure_LSTM", "CNN_GRU", "SARFG_CNN_GRU"]:
    axins.plot(time, df[key], color=colors[key], linewidth=1.2)

# ---- Zoom region (adjust this!) ----
x1, x2 = 900, 1100
y1, y2 = 0.50, 0.72

axins.set_xlim(x1, x2)
axins.set_ylim(y1, y2)

axins.grid(True, linestyle=":", alpha=0.6)

# Draw zoom box
mark_inset(ax, axins, loc1=2, loc2=4, fc="none", ec="gray", linewidth=1)

# Clean layout
plt.tight_layout()

# Save high-quality figure
plt.savefig(f"./results/{MODE}/soc_plot_{MODE}.png", dpi=300, bbox_inches="tight")

plt.show()