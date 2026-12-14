
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

# ==========================================
# 1. LOAD DATASET
# ==========================================

print("Loading dataset...")

df = pd.read_csv("cleaned_train.csv")

print("Dataset shape:", df.shape)

# ==========================================
# 2. SEPARATE FEATURES AND TARGET
# ==========================================

drop_columns = [
    "patient_id",
    "site_id",
    "triage_nurse_id",
    "disposition",
    "ed_los_hours"
]

X = df.drop(columns=drop_columns + ["triage_acuity"])
y = df["triage_acuity"]

# ==========================================
# 3. SPLIT DATA
# 60% Training
# 10% Calibration
# 10% Validation
# 20% Testing
# ==========================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.4,
    random_state=42,
    stratify=y
)

# 10% Calibration + 30% remaining
X_cal, X_rest, y_cal, y_rest = train_test_split(
    X_temp,
    y_temp,
    test_size=0.75,
    random_state=42,
    stratify=y_temp
)

# 10% Validation + 20% Testing
X_val, X_test, y_val, y_test = train_test_split(
    X_rest,
    y_rest,
    test_size=2/3,
    random_state=42,
    stratify=y_rest
)

print("\n===== DATA SPLIT RESULTS =====")

print("Training records:", len(X_train))
print("Calibration records:", len(X_cal))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

# ==========================================
# 4. IDENTIFY COLUMN TYPES
# ==========================================

numeric_cols = X_train.select_dtypes(
    include=["number"]
).columns

categorical_cols = X_train.select_dtypes(
    include=["object", "category", "bool", "str"]
).columns

print("\nNumeric columns:", len(numeric_cols))
print("Categorical columns:", len(categorical_cols))

# ==========================================
# 5. DATA PREPROCESSING
# ==========================================

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols)
    ]
)

# ==========================================
# 6. BUILD RANDOM FOREST MODEL
# ==========================================

base_model = Pipeline(steps=[
    ("preprocessor", preprocessor),

    ("classifier", RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

# ==========================================
# 7. TRAIN MODEL
# ==========================================

print("\nTraining model...")

base_model.fit(X_train, y_train)

print("Model training completed!")

# ==========================================
# 8. PROBABILITY CALIBRATION
# ==========================================

print("\nCalibrating model...")

calibrated_model = CalibratedClassifierCV(
    estimator=FrozenEstimator(base_model),
    method="sigmoid"
)

calibrated_model.fit(X_cal, y_cal)

print("Calibration completed!")

# ==========================================
# 9. SAVE CALIBRATED MODEL
# ==========================================

joblib.dump(
    calibrated_model,
    "triage_calibrated_model.pkl"
)

print("\nCalibrated model saved successfully!")

# ==========================================
# 10. FINAL SUMMARY
# ==========================================

print("\n===== FINAL SUMMARY =====")

print("Training:", len(X_train))
print("Calibration:", len(X_cal))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

print("\nModel file: triage_calibrated_model.pkl")

print("\nData splitting, training and calibration completed!")
