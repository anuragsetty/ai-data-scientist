from __future__ import annotations

from typing import Any

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def evaluate_model(model_bundle: dict[str, Any], task_type: str | None) -> dict[str, Any]:
    X_test = model_bundle["X_test"]
    y_test = model_bundle["y_test"]
    models = model_bundle["models"]
    inferred_task = task_type or model_bundle.get("task_type", "classification")

    all_metrics: dict[str, dict[str, float | None]] = {}
    for name, model in models.items():
        y_pred = model.predict(X_test)
        if inferred_task == "classification":
            metric_set: dict[str, float | None] = {
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "f1_weighted": float(f1_score(y_test, y_pred, average="weighted")),
            }
            try:
                if len(set(y_test)) == 2 and hasattr(model, "predict_proba"):
                    y_prob = model.predict_proba(X_test)[:, 1]
                    metric_set["roc_auc"] = float(roc_auc_score(y_test, y_prob))
                else:
                    metric_set["roc_auc"] = None
            except Exception:
                metric_set["roc_auc"] = None
        else:
            metric_set = {
                "rmse": float(mean_squared_error(y_test, y_pred, squared=False)),
                "mae": float(mean_absolute_error(y_test, y_pred)),
                "r2": float(r2_score(y_test, y_pred)),
            }
        all_metrics[name] = metric_set

    # Pick best by accuracy (classification) or lowest RMSE (regression)
    if inferred_task == "classification":
        best_model = max(all_metrics.items(), key=lambda x: x[1].get("accuracy", 0.0))[0]
    else:
        best_model = min(all_metrics.items(), key=lambda x: x[1].get("rmse", 1e9))[0]

    return {"task_type": inferred_task, "all_metrics": all_metrics, "best_model": best_model}
