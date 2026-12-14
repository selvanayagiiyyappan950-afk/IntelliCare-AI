
import pandas as pd
import numpy as np
import joblib

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

print("Loading dataset...")

df = pd.read_csv("cleaned_train.csv")

drop_columns = [
    "patient_id",
    "site_id",
    "triage_nurse_id",
    "disposition",
    "ed_los_hours"
]

X = df.drop(columns=drop_columns + ["triage_acuity"])
y = df["triage_acuity"]

# Recreate exact 60/10/10/20 split

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.4,
    random_state=42,
    stratify=y
)

X_cal, X_rest, y_cal, y_rest = train_test_split(
    X_temp, y_temp,
    test_size=0.75,
    random_state=42,
    stratify=y_temp
)

X_val, X_test, y_val, y_test = train_test_split(
    X_rest, y_rest,
    test_size=2/3,
    random_state=42,
    stratify=y_rest
)

print("Loading calibrated model...")

model = joblib.load("triage_calibrated_model.pkl")

# Final test predictions
probabilities = model.predict_proba(X_test)

predictions = model.classes_[
    np.argmax(probabilities, axis=1)
]

# Performance metrics
accuracy = accuracy_score(y_test, predictions)

macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro"
)

print("\n===== SAFETY EVALUATION =====")

print("\nTest Accuracy:", round(accuracy, 4))
print("Macro F1 Score:", round(macro_f1, 4))

print("\nClassification Report:")

print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

# Confusion Matrix
cm = confusion_matrix(
    y_test,
    predictions,
    labels=model.classes_
)

print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=model.classes_,
    yticklabels=model.classes_
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("Medical Triage AI - Safety Evaluation")

plt.tight_layout()

plt.savefig("safety_confusion_matrix.png")

plt.show()

# Save test predictions
results = pd.DataFrame({
    "Actual_Class": y_test.to_numpy(),
    "Predicted_Class": predictions,
    "Confidence": np.max(probabilities, axis=1)
})

results.to_csv(
    "safety_evaluation_results.csv",
    index=False
)

print("\nConfusion matrix saved!")
print("Results saved: safety_evaluation_results.csv")

print("\nSafety evaluation completed!")
