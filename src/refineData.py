"""
src/refineData.py
----------------------
This script loads the original battery dataset, filters out rows where the SOC value exceeds 99.99%
(as these are likely erroneous or unrealistic), and saves the cleaned dataset to a new CSV file. This
refined dataset will be used for training the SOC estimation models.
"""


import pandas as pd
import os 


# Load CSV


df = pd.read_csv("../dataSets/clean_battery_dataset.csv")

# Filter : kep SOC <= 100

df_filtered = df[df["soc"] <= 100.00 ]

# Might drop some rows and columns in future for better training, but for now we will keep all the data and only filter out the unrealistic SOC values.

#Save new CSV

if not os.path.exists("../dataSets"):
    os.makedirs("../dataSets")

df_filtered.to_csv("../dataSets/refined_battery_dataset.csv", index=False)
print("Original rows:", len(df))
print("Filtered rows:", len(df_filtered))