
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split

print("Loading dataset and calibrated model...")

df = pd.read_csv("cleaned_train.csv")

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

# Recreate the same 60/20/20 split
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

# Load calibrated model
model = joblib.load("triage_calibrated_model.pkl")

# Get probabilities
probabilities = model.predict_proba(X_test)

predictions = model.classes_[np.argmax(probabilities, axis=1)]

# Calculate uncertainty measurements
confidence = np.max(probabilities, axis=1)

sorted_probabilities = np.sort(probabilities, axis=1)

margin = sorted_probabilities[:, -1] - sorted_probabilities[:, -2]

entropy = -np.sum(
    probabilities * np.log(probabilities + 1e-10),
    axis=1
)

# Create results table
results = pd.DataFrame({
    "Actual_Class": y_test.to_numpy(),
    "Predicted_Class": predictions,
    "Confidence": confidence,
    "Probability_Margin": margin,
    "Uncertainty_Entropy": entropy
}, index=X_test.index)

print("\n===== UNCERTAINTY ANALYSIS =====")

print("\nAverage Confidence:", round(confidence.mean(), 4))
print("Average Probability Margin:", round(margin.mean(), 4))
print("Average Entropy:", round(entropy.mean(), 4))

print("\nConfidence Distribution:")

print(
    pd.cut(
        confidence,
        bins=[0, 0.50, 0.70, 0.90, 1.00],
        labels=["Low", "Medium", "High", "Very High"],
        include_lowest=True
    ).value_counts().sort_index()
)

results.to_csv("uncertainty_results.csv", index=False)

print("\nResults saved as uncertainty_results.csv")
print("\nUncertainty analysis completed!")
