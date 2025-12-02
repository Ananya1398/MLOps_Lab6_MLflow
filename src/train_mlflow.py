import sys, os
sys.path.append(os.path.dirname(__file__))

import mlflow
import mlflow.sklearn
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from data import load_data, split_data
import numpy as np

EXPERIMENT_NAME = "health-status-experiment"
MODEL_NAME = "health-dt-model"

mlflow.set_experiment(EXPERIMENT_NAME)

X, y, names = load_data()
X_train, X_test, y_train, y_test = split_data(X, y)

with mlflow.start_run() as run:
    run_id = run.info.run_id

    max_depth = 3
    mlflow.log_param("max_depth", max_depth)

    model = DecisionTreeClassifier(max_depth=max_depth, random_state=12)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    mlflow.log_metric("accuracy", acc)

    model_info = mlflow.sklearn.log_model(
        sk_model=model,
        registered_model_name=MODEL_NAME,
        input_example=X_train[:2],
        artifact_path="model"
    )

print(f"Trained and registered model version: {model_info.registered_model_version}")
