from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.inspection import permutation_importance


def _extract_feature_names(model, X: pd.DataFrame) -> list[str]:
    preprocessor = model.named_steps.get("preprocessor")
    if preprocessor is None:
        return list(X.columns)
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        return [f"feature_{i}" for i in range(model[:-1].transform(X).shape[1])]


def explain_model(model_bundle: dict[str, Any], task_type: str | None) -> dict[str, Any]:
    model = model_bundle["selected_model"]
    X_test = model_bundle["X_test"]
    y_test = model_bundle["y_test"]

    perm = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=42)
    feature_names = _extract_feature_names(model, X_test)
    importances = sorted(
        zip(feature_names, perm.importances_mean, strict=False),
        key=lambda x: x[1],
        reverse=True,
    )
    response: dict[str, Any] = {
        "task_type": task_type or model_bundle.get("task_type"),
        "permutation_importance": [{"feature": f, "importance": float(v)} for f, v in importances[:20]],
        "shap": None,
    }

    try:
        import shap  # type: ignore

        estimator = model.named_steps["model"]
        X_transformed = model.named_steps["preprocessor"].transform(X_test)
        explainer = shap.Explainer(estimator, X_transformed)
        shap_values = explainer(X_transformed[: min(50, X_transformed.shape[0])])
        response["shap"] = {
            "enabled": True,
            "sample_size": int(shap_values.values.shape[0]),
            "message": "SHAP values computed for transformed features.",
        }
    except Exception:
        response["shap"] = {"enabled": False, "message": "Install shap for SHAP explainability."}

    return response
