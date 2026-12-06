"""
Model-selection sweep on the sklearn Breast Cancer dataset, tracked with MLflow.

- One parent run per sweep, with a nested child run per (model, hyperparameter) config.
- Each child is fit on the train split and scored on a validation split.
- The best config (by validation ROC AUC) is refit on train+val, scored once on the
  held-out test split, logged as a model, registered, and given the "champion" alias.

Usage:
    python train.py
    MLFLOW_TRACKING_URI=http://127.0.0.1:5000 python train.py   # log to a tracking server
"""

import itertools
import os
import tempfile
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
EXPERIMENT_NAME = "breast-cancer-model-selection"
REGISTERED_MODEL_NAME = "breast-cancer-classifier"
CHAMPION_ALIAS = "champion"
SELECTION_METRIC = "roc_auc"

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TRACKING_URI = f"sqlite:///{os.path.join(LAB_DIR, 'mlflow.db')}"

# model family -> (estimator class, fixed kwargs, hyperparameter grid)
CANDIDATES = {
    "logistic_regression": (
        LogisticRegression,
        {"max_iter": 5000},
        {"C": [0.01, 0.1, 1.0, 10.0]},
    ),
    "random_forest": (
        RandomForestClassifier,
        {"random_state": SEED, "n_jobs": -1},
        {"n_estimators": [100, 300], "max_depth": [None, 5]},
    ),
    "gradient_boosting": (
        GradientBoostingClassifier,
        {"random_state": SEED},
        {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1]},
    ),
}


def load_splits():
    """60/20/20 stratified train/val/test split, as DataFrames so column names are kept."""
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.25, stratify=y_trainval, random_state=SEED
    )
    return X_train, X_val, X_test, y_train, y_val, y_test, list(data.target_names)


def iter_configs():
    for family, (cls, fixed, grid) in CANDIDATES.items():
        keys = list(grid)
        for values in itertools.product(*(grid[k] for k in keys)):
            yield family, cls, fixed, dict(zip(keys, values))


def build_pipeline(cls, fixed, params):
    return Pipeline([("scaler", StandardScaler()), ("clf", cls(**fixed, **params))])


def evaluate(model, X, y):
    proba = model.predict_proba(X)[:, 1]
    pred = model.predict(X)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
        "log_loss": log_loss(y, proba),
    }


def log_eval_plots(model, X, y, target_names, prefix):
    """Log a confusion matrix and ROC curve for (X, y) as run artifacts under plots/."""
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(model, X, y, display_labels=target_names, ax=ax)
    ax.set_title(f"Confusion matrix ({prefix})")
    mlflow.log_figure(fig, f"plots/{prefix}_confusion_matrix.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_estimator(model, X, y, ax=ax)
    ax.set_title(f"ROC curve ({prefix})")
    mlflow.log_figure(fig, f"plots/{prefix}_roc_curve.png")
    plt.close(fig)


def main():
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    mlflow.set_experiment(EXPERIMENT_NAME)

    X_train, X_val, X_test, y_train, y_val, y_test, target_names = load_splits()
    X_trainval = pd.concat([X_train, X_val])
    y_trainval = pd.concat([y_train, y_val])

    sweep_name = f"sweep-{datetime.now():%Y%m%d-%H%M%S}"
    with mlflow.start_run(run_name=sweep_name) as parent:
        mlflow.set_tags({"stage": "model_selection", "dataset": "sklearn.breast_cancer"})
        mlflow.log_params(
            {
                "seed": SEED,
                "selection_metric": f"val_{SELECTION_METRIC}",
                "n_train": len(X_train),
                "n_val": len(X_val),
                "n_test": len(X_test),
            }
        )
        mlflow.log_input(
            mlflow.data.from_pandas(X_train.assign(target=y_train), targets="target", name="train"),
            context="training",
        )

        results = []
        for family, cls, fixed, params in iter_configs():
            run_name = family + "-" + "-".join(f"{k}={v}" for k, v in params.items())
            with mlflow.start_run(run_name=run_name, nested=True) as child:
                mlflow.set_tag("model_family", family)
                mlflow.log_params({"model_family": family, **params})

                model = build_pipeline(cls, fixed, params)
                model.fit(X_train, y_train)
                metrics = evaluate(model, X_val, y_val)
                mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()})

                results.append(
                    {"run_id": child.info.run_id, "run_name": run_name, "family": family,
                     "params": params, **{f"val_{k}": v for k, v in metrics.items()}}
                )
                print(f"{run_name:<55} val_roc_auc={metrics['roc_auc']:.4f} val_f1={metrics['f1']:.4f}")

        # Highest val ROC AUC wins; ties broken by val F1, then lower val log loss.
        results_df = pd.DataFrame(results).sort_values(
            [f"val_{SELECTION_METRIC}", "val_f1", "val_log_loss"], ascending=[False, False, True]
        )
        best = results_df.iloc[0]
        print(f"\nBest config: {best['run_name']} (val_{SELECTION_METRIC}={best[f'val_{SELECTION_METRIC}']:.4f})")

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sweep_results.csv")
            results_df.drop(columns="params").to_csv(path, index=False)
            mlflow.log_artifact(path)

        # Refit the winner on train+val and score it once on the untouched test split.
        cls, fixed, _ = CANDIDATES[best["family"]]
        final_model = build_pipeline(cls, fixed, best["params"])
        final_model.fit(X_trainval, y_trainval)
        test_metrics = evaluate(final_model, X_test, y_test)

        mlflow.set_tags({"best_child_run_id": best["run_id"], "best_model_family": best["family"]})
        mlflow.log_params({f"best_{k}": v for k, v in {"model_family": best["family"], **best["params"]}.items()})
        mlflow.log_metric(f"best_val_{SELECTION_METRIC}", best[f"val_{SELECTION_METRIC}"])
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        log_eval_plots(final_model, X_test, y_test, target_names, prefix="test")

        signature = infer_signature(X_test, final_model.predict(X_test))
        model_info = mlflow.sklearn.log_model(
            final_model,
            name="model",
            signature=signature,
            input_example=X_test.head(3),
            registered_model_name=REGISTERED_MODEL_NAME,
        )

    client = MlflowClient()
    version = model_info.registered_model_version
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS, version)
    client.update_model_version(
        REGISTERED_MODEL_NAME,
        version,
        description=(
            f"{best['run_name']} refit on train+val. "
            f"val_{SELECTION_METRIC}={best[f'val_{SELECTION_METRIC}']:.4f}, "
            f"test_roc_auc={test_metrics['roc_auc']:.4f}, test_f1={test_metrics['f1']:.4f}."
        ),
    )

    print("\nTest metrics (champion):")
    for k, v in test_metrics.items():
        print(f"  {k:<10} {v:.4f}")
    print(f"\nParent run: {parent.info.run_id}")
    print(f"Registered {REGISTERED_MODEL_NAME} v{version} with alias @{CHAMPION_ALIAS}")


if __name__ == "__main__":
    main()
