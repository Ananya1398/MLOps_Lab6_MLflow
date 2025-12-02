## Changes made to this lab
1. Using a new heath dataset that has BMI, Cholestrol, Blood pressure as parameters to predict chances of having a certain disease.
2. Added a new API that displays the name of the status (At Risk, Healthy, Diseased).
3. Integrated MLflow tracking into the training workflow (train_mlflow.py). 
4. Added a proper model registry with automatic promotion via promote.py. 
5. FastAPI now loads the Production model from MLflow, not a local pickle file.
---

## Overview

In this lab, we will:
- Train a Decision Tree Classifier on the health dataset. 
- Track experiments using MLflow Tracking. 
- Register models inside the MLflow Model Registry. 
- Promote models to Production using aliases. 
- Serve the Production model in a FastAPI inference service. 
- Interact with the MLflow UI to inspect runs, metrics, parameters, and registered models.

## Setting up the lab

1. Create a virtual environment(e.g. **mlflow_lab**).
2. Activate the environment and install the required packages using `pip install -r requirements.txt`.

### Project structure

```
data/
    health_data.csv
mlruns/
    auto-generated MLflow experiment + registry files
src/
    train_mlflow.py
    predict.py
    data.py
    promote.py
    main.py
requirements.txt
README.md

```
mlruns/ is created automatically when training a model for the first time.

## Running the Lab

### 1. Set Up the Project
- Clone the repository and navigate into the MLFlow folder.
- Create and activate a Python virtual environment.
- Install all required Python dependencies
    ```bash
    pip install -r requirements.txt
    ```

### 2. Train a Model using MLFlow
    ```bash
    python src/train_mlflow.py
    ```
- This will:
- - Load data/health_data.csv
- - Train a Decision Tree classifier
- - Log metrics/params/artifacts to MLflow
- - Register a new model version under: mlruns/models/health-dt-model/version-X/

### 3. Start the MLFlow UI
    ```bash 
    mlflow ui --backend-store-uri mlruns
    ```
- Open MLFlow UI at: http://127.0.0.1:5000
- You can now see:
- - All runs under “health-status-experiment”
- - Accuracy/params/artifacts
- - Registered models (Model Registry tab)
![img_2.png](img_2.png)
![img_4.png](img_4.png)
![img_3.png](img_3.png)

### 4. Promote the latest model to Production
- Promotion is automatic and metric based 
    ```bash 
    python src/promote.py
    ```
- This script:
- - Fetches the most recent run 
- - Reads its accuracy 
- - If accuracy ≥ 0.80: assigns the alias Production to that model version 
- - Replaces any previous Production alias
![img_1.png](img_1.png)

### 5. Start the FastAPI Service
- Start uvicorn:
    ```bash
    uvicorn main:app --reload
    ```
- This loads the model: models:/health-dt-model@Production
- Send a sample curl command to call an API endpoint
  ``` bash
  curl -X POST "http://127.0.0.1:8000/predict_name" \
     -H "Content-Type: application/json" \
     -d '{"bmi": 22, "cholesterol": 180, "blood_pressure": 120}'
    ```
- Expected response
  ``` bash
    {
      "status": "Healthy"
    }
    ```
- The prediction comes from the Production model in MLflow, not from a local file.
![img.png](img.png)


