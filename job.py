import os
import subprocess

from pathlib import Path

def submit_mlflow(dir, epochs='10', lr='0.0001', batch_size='4', run_name="default_run"):
    os.chdir(dir)
    my_env = os.environ.copy()
    os.makedirs(f"{Path.home()}/.mlflow/envs", exist_ok=True)
    my_env["MLFLOW_ENV_ROOT"] = f"{Path.home()}/.mlflow/envs"
    my_env["MLFLOW_TRACKING_URI"] = "http://localhost:3333"
    result = subprocess.run(['mlflow', 'run', 
                             "--experiment-name", "congestion-baseline", 
                             "--run-name", run_name,
                             "-P", f"epochs={epochs}",
                             "-P", f"lr={lr}",
                             "-P", f"batch_size={batch_size}",
                             "-P", f"run_name={run_name}",
                             "."], 
                            stdout=subprocess.PIPE,
                            env=my_env)
    return result.stdout

if __name__ == "__main__":
    submit_mlflow(os.path.join(os.getcwd(), "train", "my-first-test"), run_name="run-from-job")
