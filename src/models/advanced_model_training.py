"""
Advanced IDS Model Training with Multiple Algorithms
- Implements class balancing (SMOTE)
- Feature scaling & normalization
- Multiple model comparison (RandomForest, XGBoost, SVM, Neural Networks, GradientBoosting)
- Hyperparameter tuning
- Comprehensive evaluation metrics
"""

import pandas as pd
import numpy as np
import warnings
import pickle
from datetime import datetime
from pathlib import Path

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve, auc
)
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

# Create results directory
results_dir = Path("results")
results_dir.mkdir(exist_ok=True)

print("="*80)
print("ADVANCED IDS MODEL TRAINING")
print("="*80)

# ============================================================================
# 1. LOAD AND PREPARE DATA
# ============================================================================
print("\n[1/6] Loading and Preparing Data...")
train_data = pd.read_csv("data/raw/KDDTrain+.csv")
test_data = pd.read_csv("data/raw/KDDTest+.csv")

# Clean column names
train_data.columns = train_data.columns.str.replace("'", "")
test_data.columns = test_data.columns.str.replace("'", "")

print(f"  Training samples: {len(train_data)}")
print(f"  Test samples: {len(test_data)}")
print(f"  Features: {len(train_data.columns) - 1}")

# Convert class to binary (0=normal, 1=anomaly)
train_data['class'] = (train_data['class'] != 'normal').astype(int)
test_data['class'] = (test_data['class'] != 'normal').astype(int)

print(f"  Class distribution (Train): {train_data['class'].value_counts().to_dict()}")
print(f"  Class distribution (Test): {test_data['class'].value_counts().to_dict()}")

# ============================================================================
# 2. FEATURE ENGINEERING & ENCODING
# ============================================================================
print("\n[2/6] Feature Engineering & Encoding...")

# Encode categorical columns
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

print(f"  Features: {X_train.columns.tolist()}")

# ============================================================================
# 3. FEATURE SCALING
# ============================================================================
print("\n[3/6] Scaling Features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("  StandardScaler applied")

# ============================================================================
# 4. CLASS BALANCING WITH SMOTE
# ============================================================================
print("\n[4/6] Applying SMOTE for Class Balancing...")
smote = SMOTE(random_state=42, k_neighbors=5)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)

print(f"  Before SMOTE: {np.bincount(y_train)}")
print(f"  After SMOTE: {np.bincount(y_train_balanced)}")

# ============================================================================
# 5. TRAIN MULTIPLE MODELS
# ============================================================================
print("\n[5/6] Training Multiple Models...")

models = {}
results = {}

# 5.1 Random Forest
print("  - Training Random Forest...")
rf_params = {
    'n_estimators': [100, 200],
    'max_depth': [15, 20, None],
    'min_samples_split': [2, 5]
}
rf_grid = GridSearchCV(RandomForestClassifier(random_state=42, n_jobs=-1), 
                       rf_params, cv=3, scoring='f1', n_jobs=-1)
rf_grid.fit(X_train_balanced, y_train_balanced)
models['RandomForest'] = rf_grid.best_estimator_
print(f"    Best params: {rf_grid.best_params_}")

# 5.2 Gradient Boosting
print("  - Training Gradient Boosting...")
gb_params = {
    'n_estimators': [100, 150],
    'learning_rate': [0.05, 0.1],
    'max_depth': [5, 7]
}
gb_grid = GridSearchCV(GradientBoostingClassifier(random_state=42, validation_fraction=0.1),
                       gb_params, cv=3, scoring='f1', n_jobs=-1)
gb_grid.fit(X_train_balanced, y_train_balanced)
models['GradientBoosting'] = gb_grid.best_estimator_
print(f"    Best params: {gb_grid.best_params_}")

# 5.3 SVM
print("  - Training SVM...")
svm_params = {
    'C': [0.1, 1, 10],
    'kernel': ['rbf', 'linear'],
    'gamma': ['scale', 'auto']
}
svm_grid = GridSearchCV(SVC(probability=True, random_state=42),
                        svm_params, cv=3, scoring='f1', n_jobs=-1)
svm_grid.fit(X_train_balanced, y_train_balanced)
models['SVM'] = svm_grid.best_estimator_
print(f"    Best params: {svm_grid.best_params_}")

# 5.4 Neural Network
print("  - Training Neural Network...")
nn_params = {
    'hidden_layer_sizes': [(100, 50), (200, 100), (256, 128, 64)],
    'learning_rate_init': [0.001, 0.01],
    'alpha': [0.0001, 0.001]
}
nn_grid = GridSearchCV(MLPClassifier(max_iter=500, random_state=42, early_stopping=True),
                       nn_params, cv=3, scoring='f1', n_jobs=-1)
nn_grid.fit(X_train_balanced, y_train_balanced)
models['NeuralNetwork'] = nn_grid.best_estimator_
print(f"    Best params: {nn_grid.best_params_}")

# ============================================================================
# 6. EVALUATE MODELS
# ============================================================================
print("\n[6/6] Evaluating Models...\n")

evaluation_results = {}

for model_name, model in models.items():
    print(f"\n{'='*60}")
    print(f"Model: {model_name}")
    print(f"{'='*60}")
    
    # Predictions
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    evaluation_results[model_name] = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc
    }
    
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Anomaly']))
    
    print(f"Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)

# ============================================================================
# COMPARISON TABLE
# ============================================================================
print("\n" + "="*80)
print("MODEL COMPARISON")
print("="*80)

comparison_df = pd.DataFrame(evaluation_results).T
comparison_df = comparison_df.round(4)
print(comparison_df)

# Find best model
best_model_name = comparison_df['f1'].idxmax()
best_model = models[best_model_name]
print(f"\n✓ Best Model: {best_model_name} (F1-Score: {comparison_df.loc[best_model_name, 'f1']:.4f})")

# ============================================================================
# SAVE BEST MODEL & ARTIFACTS
# ============================================================================
print("\n" + "="*80)
print("SAVING ARTIFACTS")
print("="*80)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# Save best model
model_path = results_dir / f"best_model_{best_model_name}_{timestamp}.pkl"
with open(model_path, 'wb') as f:
    pickle.dump(best_model, f)
print(f"✓ Model saved: {model_path}")

# Save scaler
scaler_path = results_dir / f"scaler_{timestamp}.pkl"
with open(scaler_path, 'wb') as f:
    pickle.dump(scaler, f)
print(f"✓ Scaler saved: {scaler_path}")

# Save label encoders
encoders_path = results_dir / f"label_encoders_{timestamp}.pkl"
with open(encoders_path, 'wb') as f:
    pickle.dump(label_encoders, f)
print(f"✓ Label encoders saved: {encoders_path}")

# Save evaluation results
results_file = results_dir / f"model_evaluation_{timestamp}.csv"
comparison_df.to_csv(results_file)
print(f"✓ Evaluation results saved: {results_file}")

# Save feature names
features_file = results_dir / f"feature_names_{timestamp}.txt"
with open(features_file, 'w') as f:
    f.write('\n'.join(X_train.columns.tolist()))
print(f"✓ Feature names saved: {features_file}")

# ============================================================================
# VISUALIZATION
# ============================================================================
print("\n" + "="*80)
print("GENERATING VISUALIZATIONS")
print("="*80)

# 1. Model Comparison
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

ax = axes[0, 0]
comparison_df[['accuracy', 'precision', 'recall', 'f1']].plot(kind='bar', ax=ax)
ax.set_title('Model Comparison - Main Metrics', fontsize=12, fontweight='bold')
ax.set_ylabel('Score')
ax.legend(loc='lower right')
ax.grid(alpha=0.3)

ax = axes[0, 1]
comparison_df['roc_auc'].plot(kind='bar', ax=ax, color='orange')
ax.set_title('ROC-AUC Score Comparison', fontsize=12, fontweight='bold')
ax.set_ylabel('ROC-AUC')
ax.grid(alpha=0.3)

# 2. Best Model Confusion Matrix
ax = axes[1, 0]
y_pred_best = best_model.predict(X_test_scaled)
cm_best = confusion_matrix(y_test, y_pred_best)
sns.heatmap(cm_best, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False)
ax.set_title(f'Best Model ({best_model_name}) - Confusion Matrix', fontsize=12, fontweight='bold')
ax.set_ylabel('True Label')
ax.set_xlabel('Predicted Label')

# 3. Class Distribution
ax = axes[1, 1]
class_dist = pd.Series({'Normal (Test)': (y_test == 0).sum(), 
                         'Anomaly (Test)': (y_test == 1).sum()})
class_dist.plot(kind='bar', ax=ax, color=['green', 'red'])
ax.set_title('Test Set Class Distribution', fontsize=12, fontweight='bold')
ax.set_ylabel('Count')
ax.grid(alpha=0.3)

plt.tight_layout()
viz_path = results_dir / f"model_comparison_{timestamp}.png"
plt.savefig(viz_path, dpi=300, bbox_inches='tight')
print(f"✓ Visualization saved: {viz_path}")
plt.close()

print("\n" + "="*80)
print("✓ TRAINING COMPLETE!")
print("="*80)
print(f"\nBest Model: {best_model_name}")
print(f"F1-Score: {evaluation_results[best_model_name]['f1']:.4f}")
print(f"Accuracy: {evaluation_results[best_model_name]['accuracy']:.4f}")
print(f"ROC-AUC: {evaluation_results[best_model_name]['roc_auc']:.4f}")
