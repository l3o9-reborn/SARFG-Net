"""
src/visualizeData.py
----------------------
This script loads the refined battery dataset and creates a comprehensive visualization of the key features: voltage,
current, temperature, and state of charge (SOC) over time. The plot uses multiple y-axes to clearly distinguish
between the different scales of these features, providing insights into their relationships and trends throughout the dataset.
"""

import matplotlib.pyplot as plt
import pandas as pd


df = pd.read_csv("../dataSets/battery_dataset_filtered.csv")

fig, ax1 = plt.subplots(figsize=(12, 6))

# X-axis: Time step
x = df.index

## Plot SOC on secondary y-axis
ax1 = ax1.twinx()
ax1.plot(x, df["voltage"], color="blue", label="SOC")
ax1.set_ylabel("Voltage", color="blue")
ax1.tick_params(axis='y', labelcolor="blue")

# Plot SOC on secondary y-axis
ax2 = ax1.twinx()
ax2.plot(x, df["soc"], color="green", label="SOC")
ax2.set_ylabel("State of Charge", color="green")
ax2.tick_params(axis='y', labelcolor="green")

# Plot Current on another y-axis (offset)
ax3 = ax1.twinx()
ax3.spines["right"].set_position(("axes", 1.1))  # offset the third y-axis
ax3.plot(x, df["current"], color="red", label="Current (A)")
ax3.set_ylabel("Current (A)", color="red")
ax3.tick_params(axis='y', labelcolor="red")

# Plot Current on another y-axis (offset)
ax4 = ax1.twinx()
ax4.spines["right"].set_position(("axes", 1.1))  # offset the third y-axis
ax4.plot(x, df["temperature"], color="yellow", label="Temperature (K)")
ax4.set_ylabel("Temperature (K)", color="yellow")
ax4.tick_params(axis='y', labelcolor="yellow")

# Combine legends
lines, labels = [], []
for ax in [ax1, ax2, ax3, ax4]:
    line, label = ax.get_legend_handles_labels()
    lines += line
    labels += label
ax1.legend(lines, labels, loc="upper right")

plt.title("Lead-Acid Battery: Voltage, SOC, and Current Over Time")
plt.show()

