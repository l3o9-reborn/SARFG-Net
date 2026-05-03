import subprocess
import os
import sys
from pathlib import Path

# List of all modes you want to execute
MODES = ["IDEAL", "NOISY", "LOW_DATA", "NOISY_LOW_DATA"]

def run_experiment():
    # 1. Get the path to the current Python executable (your venv)
    # This is more robust than hardcoding the venv path
    python_exe = sys.executable 
    
    # 2. Setup paths
    SCRIPT_DIR = Path(__file__).resolve().parent
    # Assuming this script is in project_root/scripts/run_all.py 
    # and the target is project_root/src/model.py
    script_path = SCRIPT_DIR.parent / "src" / "model.py"
    
    if not script_path.exists():
        print(f"Error: Could not find model.py at {script_path}")
        return

    for mode in MODES:
        print(f"\n" + "="*60)
        print(f">>> STARTING EXPERIMENT: {mode}")
        print("="*60)

        # 3. Create environment copy and inject the MODE
        env = os.environ.copy()
        env["MODE"] = mode

        # 4. Run the script: [python, script_path]
        # We pass it as a list so subprocess handles spaces in paths correctly
        result = subprocess.run([python_exe, str(script_path)], env=env)

        if result.returncode == 0:
            print(f"\n>>> SUCCESS: Completed {mode}")
        else:
            print(f"\n>>> FAILED: {mode} exited with error code {result.returncode}")

if __name__ == "__main__":
    run_experiment()
    print("\n[FINISH] All experimental runs are complete.")