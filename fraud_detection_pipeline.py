"""
FRAUD DETECTION ON BANKING TRANSACTIONS - COMPLETE DATA SCIENCE PIPELINE
=========================================================================
This script implements a comprehensive fraud detection system with:
1. Data Loading & Exploration (EDA)
2. Data Cleaning & Preprocessing
3. Feature Engineering
4. Model Training (Logistic Regression, Random Forest, XGBoost, LightGBM)
5. Model Evaluation & Comparison
6. Results Visualization
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score, 
                              roc_curve, precision_recall_curve, f1_score, recall_score, 
                              precision_score, auc)
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("FRAUD DETECTION ON BANKING TRANSACTIONS - COMPLETE PIPELINE")
print("=" * 80)

# ============================================================================
# 1. DATA LOADING & EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================
print("\n[STAGE 1] LOADING & EXPLORING DATA...")
print("-" * 80)

df = pd.read_csv('banking_transactions.csv')

print(f"\nDataset Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"\nData Types:\n{df.dtypes}")
print(f"\nMissing Values:\n{df.isnull().sum()}")
print(f"\nFirst 5 Rows:\n{df.head()}")
print(f"\nBasic Statistics:\n{df.describe()}")

# Identify fraud column
fraud_columns = [col for col in df.columns if 'fraud' in col.lower() or 'label' in col.lower()]
if not fraud_columns:
    print("\nWarning: Could not identify fraud column. Using last column as target.")
    fraud_col = df.columns[-1]
else:
    fraud_col = fraud_columns[0]

print(f"\nTarget Column: '{fraud_col}'")
print(f"Class Distribution:\n{df[fraud_col].value_counts()}")
print(f"Fraud Rate: {(df[fraud_col].sum() / len(df) * 100):.2f}%")

# ============================================================================
# 2. DATA CLEANING & PREPROCESSING
# ============================================================================
print("\n[STAGE 2] DATA CLEANING & PREPROCESSING...")
print("-" * 80)

# Create a copy for processing
data = df.copy()

# Handle missing values
if data.isnull().sum().sum() > 0:
    print("\nHandling missing values...")
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if data[col].isnull().sum() > 0:
            data[col].fillna(data[col].median(), inplace=True)
    
    categorical_cols = data.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if data[col].isnull().sum() > 0:
            data[col].fillna(data[col].mode()[0], inplace=True)

# Identify feature columns
feature_cols = [col for col in data.columns if col != fraud_col]

# Encode categorical variables
categorical_features = data[feature_cols].select_dtypes(include=['object']).columns
le_dict = {}
for col in categorical_features:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col].astype(str))
    le_dict[col] = le

print(f"Encoded {len(categorical_features)} categorical features")
print(f"Feature columns: {len(feature_cols)}")

# Prepare X and y
X = data[feature_cols]
y = data[fraud_col]

print(f"\nX shape: {X.shape}")
print(f"y shape: {y.shape}")

# ============================================================================
# 3. FEATURE ENGINEERING
# ============================================================================
print("\n[STAGE 3] FEATURE ENGINEERING...")
print("-" * 80)

# Create additional features if possible
feature_engineering_log = []

# Statistical features per transaction
for col in X.select_dtypes(include=[np.number]).columns:
    if X[col].nunique() > 10:
        # Add rolling statistics if feasible
        X[f'{col}_zscore'] = np.abs((X[col] - X[col].mean()) / X[col].std())
        feature_engineering_log.append(f'{col}_zscore')

print(f"Created {len(feature_engineering_log)} engineered features")
print(f"New features: {feature_engineering_log[:5]}{'...' if len(feature_engineering_log) > 5 else ''}")
print(f"Total features after engineering: {X.shape[1]}")

# ============================================================================
# 4. TRAIN-TEST SPLIT & SCALING
# ============================================================================
print("\n[STAGE 4] TRAIN-TEST SPLIT & SCALING...")
print("-" * 80)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set size: {X_train.shape[0]} ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"Test set size: {X_test.shape[0]} ({X_test.shape[0]/len(X)*100:.1f}%)")
print(f"Train fraud rate: {(y_train.sum() / len(y_train) * 100):.2f}%")
print(f"Test fraud rate: {(y_test.sum() / len(y_test) * 100):.2f}%")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeatures scaled using StandardScaler")

# ============================================================================
# 5. HANDLING CLASS IMBALANCE
# ============================================================================
print("\n[STAGE 5] HANDLING CLASS IMBALANCE...")
print("-" * 80)

# Apply SMOTE + Under-sampling
pipeline = ImbPipeline([
    ('under', RandomUnderSampler(random_state=42)),
    ('over', SMOTE(random_state=42))
])

X_train_balanced, y_train_balanced = pipeline.fit_resample(X_train_scaled, y_train)
print(f"Training set after balancing: {X_train_balanced.shape[0]}")
print(f"Balanced class distribution:\n{pd.Series(y_train_balanced).value_counts()}")

# ============================================================================
# 6. MODEL TRAINING
# ============================================================================
print("\n[STAGE 6] TRAINING MODELS...")
print("-" * 80)

models = {}
results = {}

# Logistic Regression
print("\n[1/4] Training Logistic Regression...")
lr = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
lr.fit(X_train_balanced, y_train_balanced)
models['Logistic Regression'] = lr
y_pred_lr = lr.predict(X_test_scaled)
y_pred_proba_lr = lr.predict_proba(X_test_scaled)[:, 1]
results['Logistic Regression'] = {
    'y_pred': y_pred_lr,
    'y_pred_proba': y_pred_proba_lr
}
print("✓ Logistic Regression trained")

# Random Forest
print("[2/4] Training Random Forest...")
rf = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, 
                            class_weight='balanced', n_jobs=-1)
rf.fit(X_train_balanced, y_train_balanced)
models['Random Forest'] = rf
y_pred_rf = rf.predict(X_test_scaled)
y_pred_proba_rf = rf.predict_proba(X_test_scaled)[:, 1]
results['Random Forest'] = {
    'y_pred': y_pred_rf,
    'y_pred_proba': y_pred_proba_rf
}
print("✓ Random Forest trained")

# XGBoost
print("[3/4] Training XGBoost...")
xgb_model = xgb.XGBClassifier(n_estimators=100, max_depth=8, learning_rate=0.1,
                               random_state=42, scale_pos_weight=len(y_train) / y_train.sum())
xgb_model.fit(X_train_balanced, y_train_balanced, verbose=0)
models['XGBoost'] = xgb_model
y_pred_xgb = xgb_model.predict(X_test_scaled)
y_pred_proba_xgb = xgb_model.predict_proba(X_test_scaled)[:, 1]
results['XGBoost'] = {
    'y_pred': y_pred_xgb,
    'y_pred_proba': y_pred_proba_xgb
}
print("✓ XGBoost trained")

# LightGBM
print("[4/4] Training LightGBM...")
lgb_model = lgb.LGBMClassifier(verbose=-1,n_estimators=100, max_depth=8, learning_rate=0.1,
                                random_state=42, scale_pos_weight=len(y_train) / y_train.sum())
lgb_model.fit(X_train_balanced, y_train_balanced)
models['LightGBM'] = lgb_model
y_pred_lgb = lgb_model.predict(X_test_scaled)
y_pred_proba_lgb = lgb_model.predict_proba(X_test_scaled)[:, 1]
results['LightGBM'] = {
    'y_pred': y_pred_lgb,
    'y_pred_proba': y_pred_proba_lgb
}
print("✓ LightGBM trained")

# ============================================================================
# 7. MODEL EVALUATION
# ============================================================================
print("\n[STAGE 7] MODEL EVALUATION...")
print("-" * 80)

evaluation_metrics = {}

for model_name, predictions in results.items():
    y_pred = predictions['y_pred']
    y_pred_proba = predictions['y_pred_proba']
    
    accuracy = (y_pred == y_test).mean()
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    evaluation_metrics[model_name] = {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'ROC-AUC': roc_auc
    }
    
    print(f"\n{model_name}:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  ROC-AUC:   {roc_auc:.4f}")

# Create comparison dataframe
comparison_df = pd.DataFrame(evaluation_metrics).T
print("\n" + "=" * 80)
print("MODEL COMPARISON")
print("=" * 80)
print(comparison_df.to_string())

# ============================================================================
# 8. DETAILED ANALYSIS - BEST MODEL
# ============================================================================
print("\n[STAGE 8] DETAILED ANALYSIS OF BEST MODEL...")
print("-" * 80)

best_model_name = comparison_df['ROC-AUC'].idxmax()
best_predictions = results[best_model_name]
y_pred_best = best_predictions['y_pred']
y_pred_proba_best = best_predictions['y_pred_proba']

print(f"\nBest Model: {best_model_name}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_best, 
                           target_names=['Non-Fraud', 'Fraud']))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred_best)
print(cm)
print(f"  True Negatives:  {cm[0,0]}")
print(f"  False Positives: {cm[0,1]}")
print(f"  False Negatives: {cm[1,0]}")
print(f"  True Positives:  {cm[1,1]}")

# ============================================================================
# 9. FEATURE IMPORTANCE (for tree-based models)
# ============================================================================
print("\n[STAGE 9] FEATURE IMPORTANCE ANALYSIS...")
print("-" * 80)

if best_model_name in ['Random Forest', 'XGBoost', 'LightGBM']:
    best_model = models[best_model_name]
    feature_importance = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': best_model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    print(f"\nTop 15 Important Features ({best_model_name}):")
    print(feature_importance.head(15).to_string(index=False))

# ============================================================================
# 10. VISUALIZATION
# ============================================================================
print("\n[STAGE 10] GENERATING VISUALIZATIONS...")
print("-" * 80)

plt.style.use('seaborn-v0_8-darkgrid')
fig = plt.figure(figsize=(20, 12))

# 1. Model Comparison
ax1 = plt.subplot(2, 3, 1)
comparison_df[['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']].plot(kind='bar', ax=ax1)
ax1.set_title('Model Performance Comparison', fontsize=12, fontweight='bold')
ax1.set_ylabel('Score')
ax1.set_xlabel('Model')
ax1.legend(loc='lower right', fontsize=9)
ax1.grid(True, alpha=0.3)

# 2. ROC Curves
ax2 = plt.subplot(2, 3, 2)
for model_name, predictions in results.items():
    y_pred_proba = predictions['y_pred_proba']
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    ax2.plot(fpr, tpr, label=f'{model_name} (AUC={roc_auc:.3f})', linewidth=2)
ax2.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)
ax2.set_title('ROC Curves', fontsize=12, fontweight='bold')
ax2.set_xlabel('False Positive Rate')
ax2.set_ylabel('True Positive Rate')
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)

# 3. Confusion Matrix - Best Model
ax3 = plt.subplot(2, 3, 3)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax3, cbar=False,
            xticklabels=['Non-Fraud', 'Fraud'], yticklabels=['Non-Fraud', 'Fraud'])
ax3.set_title(f'Confusion Matrix - {best_model_name}', fontsize=12, fontweight='bold')
ax3.set_ylabel('True Label')
ax3.set_xlabel('Predicted Label')

# 4. Class Distribution
ax4 = plt.subplot(2, 3, 4)
class_dist = df['fraud_flag'].astype(int).value_counts().sort_index()
colors = ['#2ecc71', '#e74c3c']
ax4.bar(['Non-Fraud', 'Fraud'], [class_dist.iloc[0], class_dist.iloc[1]], color=colors)
ax4.set_title('Class Distribution (Imbalanced Dataset)', fontsize=12, fontweight='bold')
ax4.set_ylabel('Count')
for i, v in enumerate([class_dist.iloc[0], class_dist.iloc[1]]):
    ax4.text(i, v, str(v), ha='center', va='bottom', fontweight='bold')

# 5. Precision-Recall Curve
ax5 = plt.subplot(2, 3, 5)
precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_pred_proba_best)
pr_auc = auc(recall_vals, precision_vals)
ax5.plot(recall_vals, precision_vals, label=f'PR Curve (AUC={pr_auc:.3f})', linewidth=2, color='#3498db')
ax5.set_title(f'Precision-Recall Curve - {best_model_name}', fontsize=12, fontweight='bold')
ax5.set_xlabel('Recall')
ax5.set_ylabel('Precision')
ax5.legend(fontsize=9)
ax5.grid(True, alpha=0.3)

# 6. Feature Importance
ax6 = plt.subplot(2, 3, 6)
if best_model_name in ['Random Forest', 'XGBoost', 'LightGBM']:
    top_features = feature_importance.head(10)
    ax6.barh(range(len(top_features)), top_features['Importance'].values, color='#9b59b6')
    ax6.set_yticks(range(len(top_features)))
    ax6.set_yticklabels(top_features['Feature'].values, fontsize=9)
    ax6.set_xlabel('Importance')
    ax6.set_title(f'Top 10 Features - {best_model_name}', fontsize=12, fontweight='bold')
    ax6.invert_yaxis()
else:
    ax6.text(0.5, 0.5, 'Feature Importance\nNot Available\nfor Logistic Regression',
             ha='center', va='center', fontsize=12, transform=ax6.transAxes)
    ax6.set_title('Feature Importance', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('fraud_detection_results.png', dpi=300, bbox_inches='tight')
print("✓ Saved: fraud_detection_results.png")
plt.show()

# ============================================================================
# SUMMARY & RECOMMENDATIONS
# ============================================================================
print("\n" + "=" * 80)
print("SUMMARY & RECOMMENDATIONS")
print("=" * 80)
print(f"\n✓ Best Model: {best_model_name}")
print(f"✓ ROC-AUC Score: {evaluation_metrics[best_model_name]['ROC-AUC']:.4f}")
print(f"✓ Precision: {evaluation_metrics[best_model_name]['Precision']:.4f}")
print(f"✓ Recall: {evaluation_metrics[best_model_name]['Recall']:.4f}")
print(f"✓ F1-Score: {evaluation_metrics[best_model_name]['F1-Score']:.4f}")

print("\nKey Insights:")
print(f"  • Dataset contains {len(df):,} transactions")
print(f"  • Fraud rate: {(y.sum() / len(y) * 100):.2f}%")
print(f"  • Class imbalance addressed using SMOTE")
print(f"  • {len(feature_cols)} features used for training")
print(f"  • All 4 models trained and compared")
print(f"  • {best_model_name} achieved best ROC-AUC score")

print("\nRecommendations:")
print("  1. Deploy the best model to production with regular monitoring")
print("  2. Set up alerts for transactions flagged as fraudulent")
print("  3. Implement retraining pipeline to handle model drift")
print("  4. Monitor false positive rate to minimize customer friction")
print("  5. Consider ensemble methods for even better performance")

print("\n" + "=" * 80)
print("FRAUD DETECTION PIPELINE COMPLETED SUCCESSFULLY!")
print("=" * 80)
