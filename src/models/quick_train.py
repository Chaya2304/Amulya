"""
Quick Model Training - Trains a simple Random Forest model quickly
"""

import pandas as pd
import numpy as np
import pickle
from datetime import datetime
from pathlib import Path

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

import warnings
warnings.filterwarnings('ignore')

# Create results directory
results_dir = Path("results")
results_dir.mkdir(exist_ok=True)

print("="*60)
print("QUICK MODEL TRAINING")
print("="*60)

# Load data
print("\n[1/4] Loading Data...")
train_data = pd.read_csv("data/raw/KDDTrain+.csv")
test_data = pd.read_csv("data/raw/KDDTest+.csv")

train_data.columns = train_data.columns.str.replace("'", "")
test_data.columns = test_data.columns.str.replace("'", "")

print(f"  Training samples: {len(train_data)}")
print(f"  Test samples: {len(test_data)}")

# Convert class to binary
train_data['class'] = (train_data['class'] != 'normal').astype(int)
test_data['class'] = (test_data['class'] != 'normal').astype(int)

# Encode categorical columns
print("\n[2/4] Encoding Features...")
categorical_cols = ["protocol_type", "service", "flag"]
label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    train_data[col] = le.fit_transform(train_data[col].astype(str))
    test_data[col] = le.transform(test_data[col].astype(str))
    label_encoders[col] = le

# Separate features and target
X_train = train_data.drop("class", axis=1)
y_train = train_data["class"]
X_test = test_data.drop("class", axis=1)
y_test = test_data["class"]

# Scale features
print("\n[3/4] Scaling Features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
print("\n[4/4] Training Random Forest...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train_scaled, y_train)

# Evaluate
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"\n  Accuracy:  {accuracy:.4f}")
print(f"  Precision: {precision:.4f}")
print(f"  Recall:    {recall:.4f}")
print(f"  F1-Score:  {f1:.4f}")

# Save artifacts
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

print("\n" + "="*60)
print("SAVING ARTIFACTS")
print("="*60)

model_path = results_dir / f"best_model_RandomForest_{timestamp}.pkl"
with open(model_path, 'wb') as f:
    pickle.dump(model, f)
print(f"✓ Model saved: {model_path.name}")

scaler_path = results_dir / f"scaler_{timestamp}.pkl"
with open(scaler_path, 'wb') as f:
    pickle.dump(scaler, f)
print(f"✓ Scaler saved: {scaler_path.name}")

encoders_path = results_dir / f"label_encoders_{timestamp}.pkl"
with open(encoders_path, 'wb') as f:
    pickle.dump(label_encoders, f)
print(f"✓ Label encoders saved: {encoders_path.name}")

features_file = results_dir / f"feature_names_{timestamp}.txt"
with open(features_file, 'w') as f:
    f.write('\n'.join(X_train.columns.tolist()))
print(f"✓ Feature names saved: {features_file.name}")

print("\n" + "="*60)
print("✓ TRAINING COMPLETE!")
print("="*60)
