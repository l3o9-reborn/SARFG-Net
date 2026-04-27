import pybamm
import numpy as np
import os
import pandas as pd


model  = pybamm.lead_acid.Full()

parameter_values = pybamm.ParameterValues("Sulzer2019")

parameter_values.update({
    "Nominal cell capacity [A.h]": 500,
    "Upper voltage cut-off [V]": 2.42, 
    "Lower voltage cut-off [V]": 1.75,
    "Ambient temperature [K]": 294.85,
    "Initial temperature [K]": 294.85,
})

experiments = pybamm.Experiment(
    [
        "Discharge at 15 A for 1 hour",
        "Rest for 1 hour",
        "Charge at 10 A for 1 hour",
        "Discharge at 12 A for 45 minute",
        "Rest for 1 hour",
        "Charge at 10 A for 45 minute",
        "Discharge at 20 A for 13 hour",
        "Rest for 1 hour",
        "Charge at 15 A for 1 hour or until 2.42 V",
    ]
)

sim = pybamm.Simulation(model, parameter_values=parameter_values, experiment=experiments)
solution = sim.solve()

t = solution["Time [s]"].entries
v = solution["Terminal voltage [V]"].entries
c = solution["Current [A]"].entries
temp = solution["Cell temperature [K]"].entries
s = solution["State of Charge"].entries

t = np.atleast_1d(t).flatten()
v = np.atleast_1d(v).flatten()
c = np.atleast_1d(c).flatten()
temp = np.atleast_1d(temp).flatten()

min_len = min(len(t), len(v), len(c), len(temp), len(s))


data = []
for i in range(min_len):
    data.append({
        "voltage": v[i] ,  # Scale voltage by number of cells for realism
        "current": c[i],
        "temperature": temp[i],
        "soc": s[i],
    })

if not os.path.exists("../dataSets"):
        os.makedirs("../dataSets")

df = pd.DataFrame(data)

df.to_csv("../dataSets/single_cell_dataset.csv", index=False)
print("Dataset saved as single_cell_dataset.csv")