"""
Score held-out test rows against the @champion model, either over REST or in-process.

Start the server first (in another terminal, from this directory):
    MLFLOW_TRACKING_URI=sqlite:///mlflow.db \
        mlflow models serve -m "models:/breast-cancer-classifier@champion" \
        -h 127.0.0.1 -p 5001 --env-manager local

Usage:
    python predict_client.py              # POST to http://127.0.0.1:5001/invocations
    python predict_client.py --local      # load models:/...@champion with pyfunc instead
    python predict_client.py -n 10 --url http://127.0.0.1:5001/invocations
"""

import argparse
import os

import mlflow
import requests

from train import CHAMPION_ALIAS, DEFAULT_TRACKING_URI, REGISTERED_MODEL_NAME, load_splits


def predict_rest(url, X):
    # MLflow 2+/3 scoring protocol: pandas "split" orientation under "dataframe_split".
    payload = {"dataframe_split": X.to_dict(orient="split")}
    response = requests.post(url, json=payload, timeout=30)
    response.raise_for_status()
    return response.json()["predictions"]


def predict_local(X):
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    model = mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL_NAME}@{CHAMPION_ALIAS}")
    return model.predict(X).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:5001/invocations")
    parser.add_argument("--local", action="store_true", help="skip the server, load the model in-process")
    parser.add_argument("-n", type=int, default=8, help="number of test rows to score")
    args = parser.parse_args()

    *_, X_test, _, _, y_test, target_names = load_splits()
    X, y = X_test.head(args.n), y_test.head(args.n)

    preds = predict_local(X) if args.local else predict_rest(args.url, X)

    print(f"{'row':>5}  {'predicted':<10} {'actual':<10}")
    for idx, pred, actual in zip(X.index, preds, y):
        mark = "" if pred == actual else "  <-- miss"
        print(f"{idx:>5}  {target_names[pred]:<10} {target_names[actual]:<10}{mark}")
    print(f"\n{sum(p == a for p, a in zip(preds, y))}/{len(y)} correct")


if __name__ == "__main__":
    main()
