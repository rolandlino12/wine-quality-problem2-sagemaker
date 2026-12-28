
import os
import time
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# SageMaker container directories
input_dir = Path(
    os.environ.get(
        "SM_CHANNEL_TRAINING",
        "/opt/ml/input/data/training"
    )
)

model_dir = Path(
    os.environ.get(
        "SM_MODEL_DIR",
        "/opt/ml/model"
    )
)

output_dir = Path("/opt/ml/output/data")

model_dir.mkdir(parents=True, exist_ok=True)
output_dir.mkdir(parents=True, exist_ok=True)

print("Container-based Linear Regression training")
print("Scikit-learn version:", sklearn.__version__)
print("NumPy version:", np.__version__)
print("Pandas version:", pd.__version__)

# Load dataset
dataset_path = input_dir / "winequality-red.csv"

df = pd.read_csv(dataset_path, sep=";")

print("Dataset shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())

# Separate features and target
X = df.drop(columns=["quality"])
y = df["quality"]

# Use the same split as Part A
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Train model
model = LinearRegression()

start_time = time.perf_counter()

model.fit(X_train, y_train)

training_time = time.perf_counter() - start_time

# Generate predictions
y_pred = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

# Predict the same sample used in Part A
sample_wine = pd.DataFrame(
    [[7.4, 0.70, 0.00, 1.9, 0.076,
      11, 34, 0.9978, 3.51, 0.56, 9.4]],
    columns=X.columns
)

sample_prediction = model.predict(sample_wine)[0]

# Store evaluation results
results = {
    "Experiment": "With Custom Container",
    "MAE": float(mae),
    "MSE": float(mse),
    "RMSE": float(rmse),
    "R2": float(r2),
    "Training Time (seconds)": float(training_time),
    "Training Samples": len(X_train),
    "Testing Samples": len(X_test),
    "Sample Prediction": float(sample_prediction)
}

print("\nPart B - Model Evaluation")
print("-" * 45)

for key, value in results.items():
    print(f"{key}: {value}")

# Save trained model
model_path = model_dir / "model_b.pkl"

with open(model_path, "wb") as file:
    pickle.dump(model, file)

# Reload and verify the saved model
with open(model_path, "rb") as file:
    loaded_model = pickle.load(file)

np.testing.assert_allclose(
    loaded_model.predict(X_test),
    y_pred
)

print("\nModel verification passed.")

# Save evaluation results
with open(output_dir / "evaluation_results_b.json", "w") as file:
    json.dump(results, file, indent=4)

pd.DataFrame([results]).to_csv(
    output_dir / "evaluation_results_b.csv",
    index=False
)

# Save predictions
pd.DataFrame({
    "Actual Quality": y_test.to_numpy(),
    "Predicted Quality": y_pred,
    "Residual": y_test.to_numpy() - y_pred
}).to_csv(
    output_dir / "predictions_b.csv",
    index=False
)

# Save model coefficients
pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
}).to_csv(
    output_dir / "coefficients_b.csv",
    index=False
)

print("\nModel and evaluation artifacts saved successfully.")
print("Container training completed successfully.")
