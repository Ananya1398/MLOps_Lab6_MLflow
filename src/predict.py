import mlflow
import os

# Locate the top-level project directory (folder that contains mlruns/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Path to the correct mlruns directory (NOT src/mlruns)
MLRUNS_PATH = os.path.join(BASE_DIR, "mlruns")

# Point MLflow to the correct tracking + registry URIs
mlflow.set_tracking_uri(f"file:{MLRUNS_PATH}")
mlflow.set_registry_uri(f"file:{MLRUNS_PATH}")

# Load the Production model
model = mlflow.pyfunc.load_model("models:/health-dt-model@Production")

def predict_data(X):
    """
    Predict on input data.
    X must be a list of lists, e.g.:
    [[bmi, cholesterol, blood_pressure]]
    """
    preds = model.predict(X)
    return preds
