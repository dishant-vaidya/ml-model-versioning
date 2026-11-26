"""train.py - trains a fraud classifier and writes the model and the metrics."""
import argparse
import hashlib
import json
import time

import joblib
import pandas as pd
import yaml
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def file_md5(path, chunk_size=1024 * 1024):
    """Fingerprint of a file. If even one byte changes, the fingerprint changes."""
    md5 = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            md5.update(block)
    return md5.hexdigest()


def main():
    # Paths are given on the command line, so the script works for any data version
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="path to the CSV file")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--model-out", default="models/model.joblib")
    parser.add_argument("--metrics-out", default="metrics.json")
    args = parser.parse_args()

    with open(args.params) as f:
        params = yaml.safe_load(f)
    seed = params["train"]["random_state"]

    # 1. Load the data
    df = pd.read_csv(args.data)

    # 2. Separate target and features.
    #    Every column that is not the target and not an ID becomes a feature,
    #    so new columns added in a later data version are picked up automatically.
    target = params["data"]["target"]
    drop_cols = [c for c in params["data"]["drop_columns"] if c in df.columns]
    y = df[target]
    X = df.drop(columns=[target] + drop_cols)

    # 3. Text columns (here: "type") become 0/1 columns (one-hot encoding)
    X = pd.get_dummies(X, dtype="float32")

    # 4. Stratified split: fraud share stays the same in train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=params["data"]["test_size"], stratify=y, random_state=seed)

    # 5. Train and time the model
    model = DecisionTreeClassifier(
        max_depth=params["train"]["max_depth"],
        min_samples_leaf=params["train"]["min_samples_leaf"],
        random_state=seed)
    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_seconds = time.perf_counter() - start

    # 6. Evaluate on the test set. Positive class = 1 = fraud
    y_pred = model.predict(X_test)
    y_score = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "auc": roc_auc_score(y_test, y_score),
        "n_rows": int(len(df)),
        "n_features": int(X.shape[1]),
        "data_md5": file_md5(args.data),   # proves WHICH data version was used
        "train_seconds": round(train_seconds, 2),
    }

    # 7. Save the model and the metrics
    joblib.dump(model, args.model_out)
    with open(args.metrics_out, "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
