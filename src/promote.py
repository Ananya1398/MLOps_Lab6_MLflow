import os
import mlflow
from mlflow.tracking import MlflowClient

# -----------------------
# Set MLflow paths
# -----------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MLRUNS_PATH = os.path.join(BASE_DIR, "mlruns")

TRACKING_URI = f"file:{MLRUNS_PATH}"
REGISTRY_URI = f"file:{MLRUNS_PATH}"

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_registry_uri(REGISTRY_URI)

client = MlflowClient(
    tracking_uri=TRACKING_URI,
    registry_uri=REGISTRY_URI
)

# -----------------------
# CONFIG
# -----------------------
EXPERIMENT = "health-status-experiment"
MODEL_NAME = "health-dt-model"
THRESHOLD = 0.80

def promote_if_good():
    # Get experiment
    exp = client.get_experiment_by_name(EXPERIMENT)
    if exp is None:
        raise Exception(f"Experiment '{EXPERIMENT}' not found")

    # Get latest run
    runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=["start_time DESC"]
    )

    latest_run = runs.iloc[0]
    run_id = latest_run.run_id
    acc = latest_run["metrics.accuracy"]

    print(f"Latest run accuracy = {acc}")

    if acc < THRESHOLD:
        print("Accuracy below threshold. Not promoting.")
        return

    print("✔ Meets accuracy threshold. Finding model version...")

    # Find model versions linked to this run
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    version_to_promote = None
    for v in versions:
        if v.run_id == run_id:
            version_to_promote = v.version
            break

    if version_to_promote is None:
        raise Exception("Run is not linked to any registered model version.")

    print(f"Promoting model version: {version_to_promote}")

    # Remove previous Production alias
    try:
        client.delete_registered_model_alias(MODEL_NAME, "Production")
    except:
        pass

    # Add new Production alias
    client.set_registered_model_alias(
        name=MODEL_NAME,
        version=version_to_promote,
        alias="Production"
    )

    print(f"Promotion complete: {MODEL_NAME} → version {version_to_promote} is now PRODUCTION")

if __name__ == "__main__":
    promote_if_good()
