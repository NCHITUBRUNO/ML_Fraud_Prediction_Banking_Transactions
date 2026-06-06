"""
Fraud Detection — ML Pipeline → Excel Output
=============================================
Requirements:
    pip install pandas scikit-learn openpyxl

Usage:
    1. Place this script in the same folder as bank_transactions.xlsx
    2. Run: python fraud_detection_to_excel.py
    3. Output: model_results.xlsx (same folder)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    confusion_matrix, roc_auc_score, roc_curve,
    accuracy_score, precision_score, recall_score, f1_score
)
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import warnings
warnings.filterwarnings('ignore')

# ── CONFIG ────────────────────────────────────────────────────────────────────
INPUT_FILE  = "banking_transactions.csv"   # change path if needed
OUTPUT_FILE = "model_results.xlsx"

# ── LOAD & PREPROCESS ─────────────────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv(INPUT_FILE)

le_ch = LabelEncoder()
le_au = LabelEncoder()
df['payment_channel_enc'] = le_ch.fit_transform(df['payment_channel'])
df['auth_type_enc']       = le_au.fit_transform(df['authentication_type'])

features = [
    'transaction_amount', 'login_attempts', 'device_risk_score',
    'transfer_frequency', 'anomaly_score', 'account_age_days',
    'transaction_time_hour', 'failed_transactions_last_30d',
    'avg_monthly_balance', 'daily_transaction_count', 'geo_distance_km',
    'session_duration_minutes', 'transaction_velocity_score',
    'payment_channel_enc', 'auth_type_enc',
    'card_present_flag', 'international_transaction_flag', 'suspicious_ip_flag'
]

X = df[features]
y = df['fraud_flag'].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

scaler    = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ── TRAIN MODELS ──────────────────────────────────────────────────────────────
print("Training models...")

rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:, 1]
rf_auc  = roc_auc_score(y_test, rf_prob)

gb = GradientBoostingClassifier(n_estimators=100, random_state=42)
gb.fit(X_train, y_train)
gb_pred = gb.predict(X_test)
gb_prob = gb.predict_proba(X_test)[:, 1]
gb_auc  = roc_auc_score(y_test, gb_prob)

lr = LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000)
lr.fit(X_train_s, y_train)
lr_pred = lr.predict(X_test_s)
lr_prob = lr.predict_proba(X_test_s)[:, 1]
lr_auc  = roc_auc_score(y_test, lr_prob)

# Feature importances (top 10)
fi = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)

# ROC curve points
rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_prob)
gb_fpr, gb_tpr, _ = roc_curve(y_test, gb_prob)
lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_prob)

# Confusion matrices
rf_cm = confusion_matrix(y_test, rf_pred).tolist()
gb_cm = confusion_matrix(y_test, gb_pred).tolist()
lr_cm = confusion_matrix(y_test, lr_pred).tolist()

fraud_count = int(y.sum())
total       = len(y)
fraud_rate  = round(y.mean(), 4)

# Predictions on full dataset using best model (Gradient Boosting)
print("Generating predictions on full dataset...")
gb_prob_full = gb.predict_proba(X)[:, 1]
gb_pred_full = gb.predict(X)

pred_df = df.drop(columns=['payment_channel_enc', 'auth_type_enc'], errors='ignore').copy()
pred_df['predicted_fraud']       = gb_pred_full
pred_df['fraud_probability_%']   = (gb_prob_full * 100).round(2)
pred_df['risk_level']            = pd.cut(
    gb_prob_full, bins=[0, 0.3, 0.6, 1.0], labels=['Low', 'Medium', 'High']
)
pred_df['predicted_fraud_label'] = pred_df['predicted_fraud'].map({1: 'Fraud', 0: 'Legitimate'})
pred_df['actual_fraud_label']    = df['fraud_flag'].map({True: 'Fraud', False: 'Legitimate'})
pred_df['correct_prediction']    = (df['fraud_flag'].astype(int) == gb_pred_full)

# ── STYLES ────────────────────────────────────────────────────────────────────
DARK_BLUE  = "1F3864"
MID_BLUE   = "2E75B6"
WHITE      = "FFFFFF"
LIGHT_GRAY = "F2F2F2"

def thin_border():
    s = Side(style='thin', color='AAAAAA')
    return Border(left=s, right=s, top=s, bottom=s)

def style_header(cell, bg=DARK_BLUE, fg=WHITE, sz=11):
    cell.font      = Font(name='Arial', bold=True, color=fg, size=sz)
    cell.fill      = PatternFill('solid', start_color=bg)
    cell.alignment = Alignment(horizontal='center', vertical='center')
    cell.border    = thin_border()

def style_body(cell, bg=None, bold=False, sz=10, center=True, color="000000"):
    cell.font      = Font(name='Arial', size=sz, bold=bold, color=color)
    cell.alignment = Alignment(
        horizontal='center' if center else 'left', vertical='center'
    )
    if bg:
        cell.fill = PatternFill('solid', start_color=bg)
    cell.border = thin_border()

def set_col_width(ws, col, width):
    ws.column_dimensions[get_column_letter(col)].width = width

# ── BUILD WORKBOOK ────────────────────────────────────────────────────────────
print("Writing Excel file...")
wb = Workbook()
wb.remove(wb.active)


# ════════════════════════════════════════════════════════
# SHEET 1 — AUC Scores
# ════════════════════════════════════════════════════════
ws1 = wb.create_sheet("AUC Scores")
ws1.merge_cells('A1:B1')
ws1['A1'].value = "Model AUC-ROC Scores"
style_header(ws1['A1'], sz=13)
ws1.row_dimensions[1].height = 28

for ci, col in enumerate(['Model', 'AUC-ROC'], 1):
    style_header(ws1.cell(row=2, column=ci, value=col))
    set_col_width(ws1, ci, 28)

for ri, (model, auc) in enumerate([
    ('Random Forest',       round(rf_auc, 4)),
    ('Gradient Boosting',   round(gb_auc, 4)),
    ('Logistic Regression', round(lr_auc, 4)),
], 3):
    bg = LIGHT_GRAY if ri % 2 == 0 else WHITE
    style_body(ws1.cell(row=ri, column=1, value=model), bg=bg, center=False)
    style_body(ws1.cell(row=ri, column=2, value=auc),   bg=bg)


# ════════════════════════════════════════════════════════
# SHEET 2 — Confusion Matrices
# ════════════════════════════════════════════════════════
ws2 = wb.create_sheet("Confusion Matrices")
ws2.merge_cells('A1:E1')
ws2['A1'].value = "Confusion Matrices (TN / FP / FN / TP)"
style_header(ws2['A1'], sz=13)
ws2.row_dimensions[1].height = 28

for ci, col in enumerate(['Model', 'TN', 'FP', 'FN', 'TP'], 1):
    style_header(ws2.cell(row=2, column=ci, value=col))
    set_col_width(ws2, ci, 24)

for ri, (model, cm) in enumerate([
    ('Random Forest',       rf_cm),
    ('Gradient Boosting',   gb_cm),
    ('Logistic Regression', lr_cm),
], 3):
    bg = LIGHT_GRAY if ri % 2 == 0 else WHITE
    row_vals = [model, cm[0][0], cm[0][1], cm[1][0], cm[1][1]]
    for ci, val in enumerate(row_vals, 1):
        style_body(ws2.cell(row=ri, column=ci, value=val), bg=bg)


# ════════════════════════════════════════════════════════
# SHEET 3 — Feature Importances
# ════════════════════════════════════════════════════════
ws3 = wb.create_sheet("Feature Importances")
ws3.merge_cells('A1:B1')
ws3['A1'].value = "Top 10 Feature Importances (Random Forest)"
style_header(ws3['A1'], sz=13)
ws3.row_dimensions[1].height = 28

for ci, col in enumerate(['Feature', 'Importance'], 1):
    style_header(ws3.cell(row=2, column=ci, value=col))
    set_col_width(ws3, ci, 32)

for ri, (feat, imp) in enumerate(fi.head(10).items(), 3):
    bg = LIGHT_GRAY if ri % 2 == 0 else WHITE
    style_body(ws3.cell(row=ri, column=1, value=feat),         bg=bg, center=False)
    style_body(ws3.cell(row=ri, column=2, value=round(imp,4)), bg=bg)


# ════════════════════════════════════════════════════════
# SHEET 4 — ROC Curve Data
# ════════════════════════════════════════════════════════
ws4 = wb.create_sheet("ROC Curve Data")
ws4.merge_cells('A1:F1')
ws4['A1'].value = "ROC Curve Data — FPR / TPR per Model"
style_header(ws4['A1'], sz=13)
ws4.row_dimensions[1].height = 28

for ci, col in enumerate(['RF_FPR','RF_TPR','GB_FPR','GB_TPR','LR_FPR','LR_TPR'], 1):
    style_header(ws4.cell(row=2, column=ci, value=col), bg=MID_BLUE)
    set_col_width(ws4, ci, 14)

def pad(lst, length):
    return list(lst) + [None] * (length - len(lst))

max_len = max(len(rf_fpr), len(gb_fpr), len(lr_fpr))
all_cols = [
    pad(rf_fpr, max_len), pad(rf_tpr, max_len),
    pad(gb_fpr, max_len), pad(gb_tpr, max_len),
    pad(lr_fpr, max_len), pad(lr_tpr, max_len),
]

for ri in range(max_len):
    bg = LIGHT_GRAY if (ri + 3) % 2 == 0 else WHITE
    for ci, col_data in enumerate(all_cols, 1):
        val = round(col_data[ri], 6) if col_data[ri] is not None else None
        style_body(ws4.cell(row=ri + 3, column=ci, value=val), bg=bg)


# ════════════════════════════════════════════════════════
# SHEET 5 — Dataset Summary
# ════════════════════════════════════════════════════════
ws5 = wb.create_sheet("Dataset Summary")
ws5.merge_cells('A1:B1')
ws5['A1'].value = "Dataset Overview"
style_header(ws5['A1'], sz=13)
ws5.row_dimensions[1].height = 28

for ci, col in enumerate(['Metric', 'Value'], 1):
    style_header(ws5.cell(row=2, column=ci, value=col))
    set_col_width(ws5, ci, 30)

summary_rows = [
    ('Total Transactions',    total),
    ('Fraud Count',           fraud_count),
    ('Legitimate Count',      total - fraud_count),
    ('Fraud Rate',            fraud_rate),
    ('Training Set Size',     len(X_train)),
    ('Test Set Size',         len(X_test)),
]
for ri, (metric, val) in enumerate(summary_rows, 3):
    bg = LIGHT_GRAY if ri % 2 == 0 else WHITE
    style_body(ws5.cell(row=ri, column=1, value=metric), bg=bg, center=False)
    style_body(ws5.cell(row=ri, column=2, value=val),    bg=bg)


# ════════════════════════════════════════════════════════
# SHEET 6 — Predictions (full dataset)
# ════════════════════════════════════════════════════════
ws6 = wb.create_sheet("Predictions")
ws6.freeze_panes = "A2"

pred_cols = list(pred_df.columns)
for ci, col in enumerate(pred_cols, 1):
    style_header(ws6.cell(row=1, column=ci, value=col), bg=MID_BLUE)
    set_col_width(ws6, ci, 24)

for ri, (_, row) in enumerate(pred_df.iterrows(), 2):
    bg = LIGHT_GRAY if ri % 2 == 0 else WHITE
    for ci, (col, val) in enumerate(row.items(), 1):
        cell = ws6.cell(row=ri, column=ci, value=val)
        if col == 'predicted_fraud_label' and val == 'Fraud':
            style_body(cell, bg='FFE0E0', bold=True, color='C00000')
        elif col == 'risk_level' and val == 'High':
            style_body(cell, bg='FFE0E0', bold=True, color='C00000')
        elif col == 'risk_level' and val == 'Medium':
            style_body(cell, bg='FFF2CC', bold=True, color='7F6000')
        elif col == 'correct_prediction' and val == False:
            style_body(cell, bg='FFE0E0', color='C00000')
        else:
            style_body(cell, bg=bg)


# ── SAVE ──────────────────────────────────────────────────────────────────────
wb.save(OUTPUT_FILE)
print(f"\n✅ Done! Saved to: {OUTPUT_FILE}")
print(f"   Sheets: {wb.sheetnames}")