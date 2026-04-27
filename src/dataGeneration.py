"""
src/dataGeneration.py
-------------
This module handles the generation of synthetic battery cycling data using the PyBaMM library.
It defines various usage scenarios, simulates battery behavior under those scenarios,
and extracts relevant features (voltage, current, temperature, SOC) to create a dataset for
training SOC estimation models. The generated dataset is saved as a CSV file for later use
in model training and evaluation.
"""


import pybamm
import random
import numpy as np
import pandas as pd
import os

# =========================================================
# 1. SCENARIO DEFINATION
# =========================================================
def get_random_scenario():
    scenarios = [
        {"name": "light_day", "discharge_bias": 0.698, "charge_bias": 0.002, "rest_bias": 0.3, "min_current": 5, "max_current": 40},
        {"name": "heavy_day", "discharge_bias": 0.898, "charge_bias": 0.002, "rest_bias": 0.1, "min_current": 5, "max_current": 50},
        {"name": "irregular_day", "discharge_bias": 0.798, "charge_bias": 0.002, "rest_bias": 0.2, "min_current": 5, "max_current": 45}
    ]
    return random.choice(scenarios)

# =========================================================
# 1. STATE CONTROLLER
# =========================================================

def decide_action(soc, scenario):
    print(f"  SOC: {soc:.2f}")
    if soc < 0.15:
        weights = [1.0, 0, 0]  # charge, rest, discharge
    elif soc > 0.8:
        weights = [0.001, 0.2, 0.799]  # charge, rest, discharge
    else:
        weights = [
            scenario["charge_bias"],
            scenario["rest_bias"],
            scenario["discharge_bias"]
        ]

    return random.choices(
        ["charge", "rest", "discharge"],
        weights=weights
    )[0]

# =========================================================
# 1. LOAD BUILDER
# =========================================================
def build_step(action, scenario, soc, n_cells=24):
    P_PULSE = 0.25 
    
    if action == "discharge":
        # Determine a safe 'Upper Limit' based on typical Lead-Acid C-rates
        # Cap current to avoid hitting cut-off voltage in < 1 minute
        clamped_max = min(scenario["max_current"], 45) # Absolute cap at 45A
        
        if random.random() < P_PULSE:
            cycles = random.randint(4, 6) # Shorter pulse sequences for stability
            pulse_sequence = []
            for _ in range(cycles):
                c_pulse = round(random.uniform(5, 15), 2) # Reduced crawl current
                pulse_sequence.append(f"Discharge at {c_pulse} A for 1 minutes")
                pulse_sequence.append(f"Rest for 1 minutes")
            return pulse_sequence

        duration = random.randint(5, 30)
        # Scale current by SOC: lower SOC = lower allowable current
        lower_limit = scenario["min_current"]
        upper_limit = max(lower_limit, int(clamped_max * soc + 10))
        
        current = random.randint(lower_limit, upper_limit) if soc > 0.2 else 2 
        return [f"Discharge at {current} A for {duration} minutes or until 42.0 V"]
        

    elif action == "charge":
        # Standardize charging to avoid early cutoff
        duration = random.randint(240, 360) 
        current = random.randint(5,10)  # Fixed charging current for stability
        return [f"Charge at 25 A for {duration} minutes until 51.6 V"]
        

    else:
        return [f"Rest for {random.randint(2, 15)} minutes"]

# =========================================================
# 4. BUILD EXPERIMNET
# =========================================================

def generate_experiment(n_steps=25, n_cells=24):
    scenario = get_random_scenario()
    steps = []

    # 2. MANDATORY PRIMING STEP: Always start with a short discharge 
    # This prevents the "Infeasible at initial conditions" for charging
    steps.append(f"Discharge at {random.randint(8, 15)} A for {random.randint(2, 10)} minutes")

    init_soc = 1.0  # Start fully charged for consistency (for better human assumption and to avoid early cut-off issues)

    for _ in range(n_steps):
        action = decide_action(init_soc, scenario)
        step = build_step(action, scenario, init_soc, n_cells)
        # USE EXTEND TO KEEP THE LIST FLAT
        steps.extend(step)

        # simple SOC drift (approx, just for decision continuity)
        if action == "discharge":
            init_soc -= random.uniform(0.025, 0.045) 
        elif action == "charge":
            init_soc =0.99

        init_soc = max(0, min(1, init_soc))
        steps.append(f"Rest for {random.randint(1,5)} minutes")

    return pybamm.Experiment(steps)

# =========================================================
# 5. RUN SIMULATION
# =========================================================

def run_simulatioin(experiment, n_cells=24):
    model = pybamm.lead_acid.Full({"thermal": "lumped"}) # Use the full model for richer physics (but still with lumped thermal for stability)

    parameter_values = pybamm.ParameterValues("Sulzer2019") # Start with a well-known parameter set for lead-acid chemistry

    age_factor = random.uniform(0.7, 1.0)  # Simulate aging by reducing initial concentrations of the electrolyte


    parameter_values.update({
        # 1. this parameter define concentration of the electrolyte for different aging level, which will affect the voltage and capacity. 
        "Initial concentration in electrolyte [mol.m-3]": 5650.0 * age_factor,

        # 2a. Match your desired battery scale (Batteries are in series)
        "Nominal cell capacity [A.h]": 100,  # Scale capacity with number of cells 
        "Number of cells connected in series to make a battery": n_cells,
        "Number of electrodes connected in parallel to make a cell": 50,  # Scale up for more realistic currents

        # # 2b. Match your desired battery scale (Batteries are in parallel)
        # "Nominal cell capacity [A.h]": 100 * (n_cells/6),  # Scale capacity with number of cells 
        # "Number of cells connected in series to make a battery": 6, # still only 12 volt 
        # "Number of electrodes connected in parallel to make a cell": 50 * (n_cells/6),  # Scale up to (n_cells/60) times for more realistic currents
        
        # 3. those are the cut-off voltage for each lead-acid battery cell
        "Upper voltage cut-off [V]": 2.42, 
        "Lower voltage cut-off [V]": 1.75,
        
        # 4. Temperature for thermal physics , which will affect the voltage and capacity as well.
        "Ambient temperature [K]": 294.85,
        "Initial temperature [K]": 294.85,

    })


    # Use 'fast' mode solver
    solver = pybamm.CasadiSolver(mode="fast", dt_max=60)

    # Use a slightly more robust solver for random cycles
    # solver = pybamm.CasadiSolver(
    #     mode="safe", 
    #     atol=1e-3, # Relax tolerance slightly for stability
    #     rtol=1e-3, 
    #     dt_max=10  # Don't let the solver skip more than 10 seconds at once
    # )

    sim = pybamm.Simulation(
        model, 
        parameter_values=parameter_values,
        experiment=experiment,
        solver=solver
    )

    print(experiment.args)

    try:
        # Run for a short fixed time instead of using experiment API
        sol = sim.solve()
        return sol , age_factor
    except Exception as e:
        print(f"  Error: {type(e).__name__}")
        return None, None   

# =========================================================
# 6. EXTRACT DATA
# =========================================================
def extract_data(solution, n_cells, age_factor):
    # Get entries
    t = solution["Time [s]"].entries
    v = solution["Terminal voltage [V]"].entries
    c = solution["Current [A]"].entries
    temp = solution["Cell temperature [K]"].entries
    s = solution["State of Charge"].entries
    r = solution['Local ECM resistance [Ohm]'].entries

    # Flatten arrays if they're multidimensional (temperature/SOC might be 2D)
    t = np.atleast_1d(t).flatten()
    v = np.atleast_1d(v).flatten()
    c = np.atleast_1d(c).flatten()
    temp = np.atleast_1d(temp).flatten()
    s = np.atleast_1d(s).flatten()

    # find the minimum length to avoid IndexError if arrays are mismatched
    min_len = min(len(t), len(v), len(c), len(temp), len(s))
    
    # Slice everything to the same length
    t, v, c, temp, s = t[:min_len], v[:min_len], c[:min_len], temp[:min_len], s[:min_len]


    data = []
    for i in range(min_len):
        pack_voltage = v[i] * n_cells  # Scale voltage by number of cells for realism

        # add moderate noise at pack level
        pack_voltage += random.uniform(-0.05, 0.05) * n_cells  # Noise scaled with number of cells
        data.append({
            "voltage": pack_voltage,  # Scale voltage by number of cells for realism
            "current": c[i],
            "temperature": temp[i],
            "soc": s[i],
            "n_cells": n_cells,
            "age_factor": age_factor,
            "IIR": r[i]
        })

    return data

# =========================================================
# 7. DATA GENERATION
# =========================================================

def generate_dataset(n_runs=20):
    dataset = []
    successful_runs = 0

    while successful_runs < n_runs:
        print(f"Attempting simulation {successful_runs + 1}/{n_runs}...")

        n_cells = 24
        # we can use random choice but fixed cell number are better to observe  random.choice([4,6]) * 6


        experiment = generate_experiment(200,n_cells)
        solution, age_factor = run_simulatioin(experiment, n_cells)

        if solution is not None:
            try:
                data = extract_data(solution, n_cells, age_factor)
                dataset.extend(data)
                successful_runs += 1
                print(f"  Done. (Data points: {len(data)})")
            except Exception as e:
                print(f"  Extraction error: {type(e).__name__}")
        else:
            print(f"  Solver failed.")

    return pd.DataFrame(dataset)

# =========================================================
# 8. MAIN FUNCTION (START POINT)
# =========================================================
if __name__ == "__main__":
    df = generate_dataset(n_runs=20)

    if not os.path.exists("../dataSets"):
        os.makedirs("../dataSets")

    df.to_csv("../dataSets/battery_dataset_2.csv", index=False)
    print("Dataset saved as battery_dataset_2.csv")