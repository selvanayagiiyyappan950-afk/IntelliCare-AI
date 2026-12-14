
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("Loading dataset...")

df = pd.read_csv("cleaned_train.csv")

# Separate features and target
drop_columns = [
    "patient_id",
    "site_id",
    "triage_nurse_id",
    "disposition",
    "ed_los_hours",
    "triage_acuity"
]

X = df.drop(columns=drop_columns)
y = df["triage_acuity"]

# Split: 60% training, 20% calibration, 20% testing
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.4,
    random_state=42,
    stratify=y
)

X_cal, X_test, y_cal, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.5,
    random_state=42,
    stratify=y_temp
)

print("Training records:", len(X_train))
print("Calibration records:", len(X_cal))
print("Testing records:", len(X_test))

# Identify column types
numeric_cols = X_train.select_dtypes(include=["number"]).columns
categorical_cols = X_train.select_dtypes(
    include=["object", "str", "category"]
).columns

# Preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_cols),
    ("cat", categorical_transformer, categorical_cols)
])

# Base model
base_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

print("\nTraining base model...")
base_model.fit(X_train, y_train)

# Probability calibration
print("\nCalibrating model...")

calibrated_model = CalibratedClassifierCV(
    estimator=FrozenEstimator(base_model),
    method="sigmoid"
)

calibrated_model.fit(X_cal, y_cal)

# Evaluate on untouched test data
predictions = calibrated_model.predict(X_test)
probabilities = calibrated_model.predict_proba(X_test)

print("\n===== CALIBRATED MODEL RESULTS =====")
print("Accuracy:", accuracy_score(y_test, predictions))
print("Macro F1:", f1_score(y_test, predictions, average="macro"))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Multiclass Brier Score
classes = calibrated_model.classes_

y_test_onehot = (
    y_test.to_numpy()[:, None] == classes[None, :]
).astype(int)

brier_score = np.mean(
    np.sum((probabilities - y_test_onehot) ** 2, axis=1)
)

print("\nMulticlass Brier Score:", brier_score)

# One-vs-rest reliability diagram
plt.figure(figsize=(9, 7))

for i, cls in enumerate(classes):
    actual_class = (y_test == cls).astype(int)

    prob_true, prob_pred = calibration_curve(
        actual_class,
        probabilities[:, i],
        n_bins=10,
        strategy="quantile"
    )

    plt.plot(
        prob_pred,
        prob_true,
        marker="o",
        label=f"Class {cls}"
    )

plt.plot([0, 1], [0, 1], "--", label="Perfect Calibration")

plt.xlabel("Predicted Probability")
plt.ylabel("Actual Frequency")
plt.title("Medical Triage Model - Calibration")
plt.legend()
plt.grid(True)

plt.savefig("calibration_plot.png")
plt.show()

# Save calibrated model
joblib.dump(calibrated_model, "triage_calibrated_model.pkl")

print("\nCalibrated model saved successfully!")
print("Calibration graph saved as calibration_plot.png")
