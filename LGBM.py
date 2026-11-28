# pip install lightgbm scikit-learn imbalanced-learn shap

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split


def train_lgbm_classifier(file_path, target_column):
    # 1. Load the cleaned dataset
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Could not find the file at: {file_path}")

    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)

 if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found in the dataset."
        )

X = df.drop(columns=[target_column])
y = df[target_column]
    feature_names = X.columns.tolist()

X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.25,
        random_state=42,
        stratify=y_train_full,
    )

model = lgb.LGBMClassifier(
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=63,
    max_depth=-1,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,        # L1 — handles irrelevant features
    reg_lambda=1.0,       # L2 — prevents overfitting
    class_weight="balanced",  # critical: pathogenic variants are rare
    n_jobs=-1,
    random_state=42,
)

  print("Training model...")
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, verbose=True),
            lgb.log_evaluation(period=50),
        ],
    )


int(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)

    # 2. Separate features (X) and target (y)
    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found in the dataset."
        ) 

model.fit( X_train, y_train,evaluation=[(X_val, y_val)])

y_pred = model.predict(X_test)
y_pred_prb = model.predict_proba(X_test)[:, 1]
# Use StratifiedKFold — class imbalance is severe in germline data
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

auc_score = roc_auc_score(y_test, y_pred_prob)
    print(f"\nTest ROC-AUC Score: {auc_score:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))


f __name__ == "__main__":
    # --- CONFIGURATION ---
    INPUT_FILE_PATH = "path/to/your/cleaned_data.csv"
    TARGET_COL = "target"
    # ---------------------
