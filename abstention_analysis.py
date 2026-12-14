
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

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

# Recreate the exact 60/10/10/20 split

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

print("\nLoading calibrated model...")

model = joblib.load("triage_calibrated_model.pkl")

# Validation predictions only
val_probabilities = model.predict_proba(X_val)

val_predictions = model.classes_[
    np.argmax(val_probabilities, axis=1)
]

val_confidence = np.max(val_probabilities, axis=1)

# Threshold analysis
thresholds = [0.50, 0.60, 0.70, 0.80, 0.90]

results = []

print("\n===== ABSTENTION ANALYSIS =====")

for threshold in thresholds:

    accepted = val_confidence >= threshold

    accepted_count = accepted.sum()
    referred_count = len(X_val) - accepted_count

    coverage = accepted_count / len(X_val)

    if accepted_count > 0:
        selective_accuracy = accuracy_score(
            y_val.to_numpy()[accepted],
            val_predictions[accepted]
        )
    else:
        selective_accuracy = 0

    results.append({
        "Threshold": threshold,
        "Coverage_Percentage": round(coverage * 100, 2),
        "Accepted": accepted_count,
        "Referred": referred_count,
        "Selective_Accuracy": round(
            selective_accuracy * 100, 2
        )
    })

    print("\nThreshold:", threshold)
    print("Coverage:", round(coverage * 100, 2), "%")
    print("Accepted:", accepted_count)
    print("Referred:", referred_count)
    print(
        "Selective Accuracy:",
        round(selective_accuracy * 100, 2), "%"
    )

# Save validation results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "abstention_validation_results.csv",
    index=False
)

print("\nResults saved: abstention_validation_results.csv")
print("\nAbstention analysis completed!")
