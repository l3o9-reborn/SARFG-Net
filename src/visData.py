"""
src/visualizeData.py
----------------------
This script loads the refined battery dataset and creates a comprehensive visualization of the key features: voltage,
current, temperature, and state of charge (SOC) over time. The plot uses multiple y-axes to clearly distinguish
between the different scales of these features, providing insights into their relationships and trends throughout the dataset.
"""

import matplotlib.pyplot as plt
import pandas as pd
import os
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

# Create directory
output_dir = "./results/DataPlot"
os.makedirs(output_dir, exist_ok=True)

df = pd.read_csv("../dataSets/refined_battery_dataset.csv")
x = df.index

# Configuration for features and specific zoom windows
features = {
    "voltage": {"label": "Voltage (V)", "color": "blue", "x1": 0, "x2": 2000, "y1": 41, "y2": 52},
    "soc": {"label": "State of Charge", "color": "green", "x1": 0, "x2": 2000, "y1": 0, "y2": 100},
    "current": {"label": "Current (A)", "color": "red", "x1": 0, "x2": 2000, "y1": -28, "y2": 52},
    "temperature": {"label": "Temperature (K)", "color": "orange", "x1": 0, "x2": 2000, "y1": 294.7, "y2": 298.5}
}

for column, settings in features.items():
    fig, ax = plt.subplots(figsize=(8, 4))
    
    # ---- Main Plot ----
    ax.plot(x, df[column], color=settings["color"], linewidth=1.5, label=settings["label"])
    ax.tick_params(axis='both', direction='in', length=6, width=1, colors='black', grid_alpha=0.5)
    ax.set_xlabel("Time Step", fontsize=12)
    ax.set_ylabel(settings["label"], fontsize=12)
    ax.grid(True, linestyle="--", alpha=0.5)

    # Place label at the top in a single line (similar to your previous request)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, fontsize=9, frameon=True)

    # ---- Inset (Zoom) ----
    # Create the inset axes
    axins = inset_axes(ax, width="35%", height="30%", loc="center")
    axins.plot(x, df[column], color=settings["color"], linewidth=1.2)
    axins.tick_params(axis='both', direction='in', length=6, width=1, colors='black', grid_alpha=0.5)

    # Set zoom limits from our settings dictionary
    axins.set_xlim(settings["x1"], settings["x2"])
    axins.set_ylim(settings["y1"], settings["y2"])
    
    axins.grid(True, linestyle=":", alpha=0.6)

    # Draw the connector lines (zoom box)
    mark_inset(ax, axins, loc1=2, loc2=4, fc="none", ec="gray", linewidth=1)

    # Save
    plt.tight_layout()
    save_path = os.path.join(output_dir, f"{column}_zoomed_plot.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {save_path}")
    
    plt.close(fig)
