"""
src/dataRelations.py
----------------------
This script loads the refined battery dataset and computes
the correlation between the features (voltage, current, temperature)
and the target variable (SOC). It prints out the 
correlation values sorted in descending order, providing insights
into which features are most strongly related to SOC.
This information can be useful for feature selection 
and understanding the underlying relationships in the data.   
"""
import pandas as pd

df = pd.read_csv("../dataSets/battery_dataset_filtered.csv")

corr = df[["voltage", "current", "temperature", "soc"]].corr()

print(corr["soc"].sort_values(ascending=False))