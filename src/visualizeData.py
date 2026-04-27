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



# X-axis: Time step
x = df.index

# Create a figure and axis
plt.plot(x, df['soc'], label='State of Charge', color='Green')
plt.xlabel("Time Step")
plt.ylabel("State of Charge")
plt.title("Lead-Acid Battery: State of Charge Over Time")
plt.grid()
plt.show()

