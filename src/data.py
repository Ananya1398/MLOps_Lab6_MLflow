import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def load_data():
    """
    Load health CSV independent of where script is executed.
    """

    # Build absolute path relative to THIS file's location
    base_dir = os.path.dirname(os.path.abspath(__file__))   # src/
    csv_path = os.path.join(base_dir, "..", "data", "health_data.csv")

    df = pd.read_csv(csv_path)

    feature_cols = ["bmi", "cholesterol", "blood_pressure"]
    X = df[feature_cols].values

    le = LabelEncoder()
    y = le.fit_transform(df["status"])
    target_names = list(le.classes_)

    return X, y, target_names


def split_data(X, y):
    return train_test_split(X, y, test_size=0.3, random_state=12)
