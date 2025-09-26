import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    f1_score,
    roc_curve
)
import matplotlib.pyplot as plt


RANDOM_STATE = 42
print("--- 1. DATA LOADING AND PREPROCESSING (STEP 2) ---")
cancer = load_breast_cancer()
X = pd.DataFrame(cancer.data, columns=cancer.feature_names)
y = cancer.target

print(f"Dataset shape: {X.shape}")
print(f"Target distribution (Benign=0, Malignant=1): {pd.Series(y).value_counts(normalize=True).round(3)}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train) # Fit on training data
X_test_scaled = scaler.transform(X_test)      # Transform test data using the fitted scaler

print("Data successfully split (70/30) and standardized.")

print("\n--- 2. MODEL FITTING (STEP 3) & DEFAULT EVALUATION (STEP 4) ---")

logreg = LogisticRegression(random_state=RANDOM_STATE)
logreg.fit(X_train_scaled, y_train)

y_pred_default = logreg.predict(X_test_scaled)

y_prob = logreg.predict_proba(X_test_scaled)[:, 1] 


print("Evaluation (Default Threshold = 0.5):")

cm = confusion_matrix(y_test, y_pred_default)
print("\nConfusion Matrix (Test Data):")
print(f"[[TN, FP]\n [FN, TP]]\n {cm}")


precision = precision_score(y_test, y_pred_default)
recall = recall_score(y_test, y_pred_default)
f1 = f1_score(y_test, y_pred_default)
roc_auc = roc_auc_score(y_test, y_prob)

print(f"\nPrecision: {precision:.4f}")
print(f"Recall (Sensitivity): {recall:.4f}")
print(f"F1-Score: {f1:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")


fpr, tpr, thresholds = roc_curve(y_test, y_prob)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate (Recall)')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.show()


print("\n--- 3. SIGMOID EXPLANATION & THRESHOLD TUNING (STEP 5) ---")


print("Sigmoid Function Explanation:")
print("The **Sigmoid function**, $\sigma(z) = 1 / (1 + e^{-z})$, converts the linear output (z) of the model into a probability (p) between 0 and 1.")
print("This S-shaped curve is essential for binary classification.") 
new_threshold = 0.3
y_pred_tuned = (y_prob >= new_threshold).astype(int)

tuned_cm = confusion_matrix(y_test, y_pred_tuned)
tuned_precision = precision_score(y_test, y_pred_tuned)
tuned_recall = recall_score(y_test, y_pred_tuned)

print(f"\nDecision: Lowering threshold to {new_threshold} to maximize Recall.")
print(f"\nEvaluation (Tuned Threshold = {new_threshold}):")
print("\nConfusion Matrix:")
print(f"[[TN, FP]\n [FN, TP]]\n {tuned_cm}")
print(f"New Precision: {tuned_precision:.4f}")
print(f"New Recall: {tuned_recall:.4f}")