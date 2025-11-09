import os
import json
import argparse
import pandas as pd
import numpy as np
from xgboost import XGBRegressor, XGBClassifier
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, roc_auc_score, precision_recall_fscore_support


def load_arrays(results_dir):
    X_train = pd.read_csv(os.path.join(results_dir, 'features', 'X_train_selected.csv'))
    X_val = pd.read_csv(os.path.join(results_dir, 'features', 'X_val_selected.csv'))
    # Try without header; fallback to header=0 if shape mismatch
    try:
        y_train = pd.read_csv(os.path.join(results_dir, 'features', 'y_train.csv'), header=None).squeeze("columns")
        y_val = pd.read_csv(os.path.join(results_dir, 'features', 'y_val.csv'), header=None).squeeze("columns")
    except Exception:
        y_train = pd.read_csv(os.path.join(results_dir, 'features', 'y_train.csv')).squeeze("columns")
        y_val = pd.read_csv(os.path.join(results_dir, 'features', 'y_val.csv')).squeeze("columns")

    # Normalize if appears to be 16-bit scaled (common pattern seen earlier)
    if y_train.max() > 1000:  # heuristic
        y_train = y_train / 65535.0
        y_val = y_val / 65535.0
    return X_train, X_val, y_train.values, y_val.values


def infer_task(y):
    unique = np.unique(y)
    if len(unique) <= 10 and set(unique).issubset({0,1}):
        return 'classification'
    return 'regression'


def train_and_eval(X_train, X_val, y_train, y_val, task):
    print(f"[INFO] Training task={task} | X_train shape={X_train.shape} | X_val shape={X_val.shape}")
    if task == 'classification':
        model = XGBClassifier(objective='binary:logistic', eval_metric='auc', n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, random_state=42)
        print("[INFO] Fitting XGBClassifier...")
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        y_pred_prob = model.predict_proba(X_val)[:,1]
        y_pred = (y_pred_prob >= 0.5).astype(int)
        acc = accuracy_score(y_val, y_pred)
        auc = roc_auc_score(y_val, y_pred_prob)
        precision, recall, f1, _ = precision_recall_fscore_support(y_val, y_pred, average='binary', zero_division=0)
        metrics = {
            'task':'classification',
            'accuracy':acc,
            'auc':auc,
            'precision':precision,
            'recall':recall,
            'f1':f1
        }
    else:
        model = XGBRegressor(objective='reg:squarederror', eval_metric='rmse', n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=42)
        print("[INFO] Fitting XGBRegressor...")
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        y_pred = model.predict(X_val)
        rmse = mean_squared_error(y_val, y_pred, squared=False)
        r2 = r2_score(y_val, y_pred)
        metrics = {
            'task':'regression',
            'rmse':rmse,
            'r2':r2
        }
    return model, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', default='results', help='Path to results dir containing features/')
    parser.add_argument('--out', default='results/models/selected_eval.json')
    args = parser.parse_args()

    print('[INFO] Loading arrays...')
    X_train, X_val, y_train, y_val = load_arrays(args.results_dir)
    print(f"[INFO] Loaded X_train={X_train.shape} X_val={X_val.shape} y_train={y_train.shape} y_val={y_val.shape}")
    task = infer_task(y_train)
    print(f"[INFO] Inferred task: {task}")
    model, metrics = train_and_eval(X_train, X_val, y_train, y_val, task)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(metrics, f, indent=2)
    print('[INFO] Metrics:')
    print(json.dumps(metrics, indent=2))

    # save model
    model_path = os.path.join(args.results_dir, 'models', f'selected_only_{task}_model.json')
    model.save_model(model_path)

if __name__ == '__main__':
    main()
