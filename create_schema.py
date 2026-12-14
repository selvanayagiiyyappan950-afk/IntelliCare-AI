
import pandas as pd
import json

df = pd.read_csv("cleaned_train.csv")

excluded = [
    "patient_id",
    "site_id",
    "triage_nurse_id",
    "disposition",
    "ed_los_hours",
    "triage_acuity"
]

features = df.drop(columns=excluded)

schema = {}

for column in features.columns:
    if pd.api.types.is_numeric_dtype(features[column]):
        median = features[column].median()
        schema[column] = {
            "type": "numeric",
            "default": float(median) if pd.notna(median) else 0.0
        }
    else:
        values = sorted(
            features[column].dropna().astype(str).unique().tolist()
        )
        schema[column] = {
            "type": "categorical",
            "options": values if values else ["Unknown"]
        }

with open("feature_schema.json", "w") as file:
    json.dump(schema, file, indent=4)

print("Feature schema created successfully!")
print("Total features:", len(schema))

