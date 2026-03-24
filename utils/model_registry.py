import os
import json
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path

REGISTRY_DIR = "saved_models"
REGISTRY_FILE = os.path.join(REGISTRY_DIR, "registry.json")


def _ensure_dirs():
    Path(REGISTRY_DIR).mkdir(parents=True, exist_ok=True)


def _load_registry() -> dict:
    _ensure_dirs()
    if os.path.exists(REGISTRY_FILE):
        with open(REGISTRY_FILE, "r") as f:
            return json.load(f)
    return {"models": [], "active_version": None}


def _save_registry(registry: dict):
    _ensure_dirs()
    with open(REGISTRY_FILE, "w") as f:
        json.dump(registry, f, indent=2, default=str)


def save_model(model, scaler, feature_names, target_name, metrics,
               model_type: str, data_info: dict, notes: str = "",
               extra: dict = None,
               training_source: str = "web_train") -> str:
    """
    Save a trained model to disk with metadata and return the version string.
    extra: optional dict of additional objects to store (e.g. promo_forecaster).
    training_source: "web_train" | "web_tune" | "admin_upload"
    """
    _ensure_dirs()
    registry = _load_registry()

    version_num = len(registry["models"]) + 1
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    version = f"v{version_num}_{timestamp}"

    model_path = os.path.join(REGISTRY_DIR, f"model_{version}.joblib")

    payload = {
        "model": model,
        "scaler": scaler,
        "feature_names": feature_names,
        "target_name": target_name,
    }
    if extra:
        payload.update(extra)
    joblib.dump(payload, model_path)

    entry = {
        "version": version,
        "version_num": version_num,
        "model_type": model_type,
        "trained_at": datetime.now().isoformat(),
        "model_path": model_path,
        "metrics": metrics,
        "data_info": data_info,
        "notes": notes,
        "is_active": True,
        "training_source": training_source,
    }

    # Deactivate previous active
    for m in registry["models"]:
        m["is_active"] = False

    registry["models"].append(entry)
    registry["active_version"] = version
    _save_registry(registry)

    return version


def register_uploaded_model(file_bytes: bytes, notes: str = "",
                             uploaded_by: str = "admin") -> str:
    """
    Register an admin-uploaded .joblib model file into the registry.
    The file must contain a dict with a 'promo_forecaster' key,
    OR be a PromoForecaster instance directly.
    Returns the version string.
    Raises ValueError if the payload is invalid.
    """
    import io
    from utils.ml_models import PromoForecaster

    buf = io.BytesIO(file_bytes)
    try:
        payload = joblib.load(buf)
    except Exception as exc:
        raise ValueError(f"Không thể đọc file: {exc}")

    # Normalise: accept raw PromoForecaster or dict containing one
    if isinstance(payload, PromoForecaster):
        forecaster = payload
        payload = {
            "promo_forecaster": forecaster,
            "model": forecaster.reg_model,
            "scaler": forecaster.reg_scaler,
            "feature_names": forecaster.feature_cols,
            "target_name": "units_sold",
        }
    elif isinstance(payload, dict) and "promo_forecaster" in payload:
        forecaster = payload["promo_forecaster"]
        if not isinstance(forecaster, PromoForecaster):
            raise ValueError("'promo_forecaster' trong file không phải PromoForecaster.")
    else:
        raise ValueError(
            "File không hợp lệ. Cần dict với key 'promo_forecaster' "
            "hoặc một PromoForecaster object."
        )

    # Validate forecaster has required attributes
    for attr in ("cls_model", "reg_model", "feature_cols"):
        if not hasattr(forecaster, attr) or getattr(forecaster, attr) is None:
            raise ValueError(f"PromoForecaster thiếu attribute '{attr}'.")

    _ensure_dirs()
    registry = _load_registry()

    version_num = len(registry["models"]) + 1
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    version = f"v{version_num}_{timestamp}"
    model_path = os.path.join(REGISTRY_DIR, f"model_{version}.joblib")

    joblib.dump(payload, model_path)

    # Extract metrics from forecaster if available
    metrics = {}
    if hasattr(forecaster, "cls_metrics") and forecaster.cls_metrics:
        metrics.update({f"cls_{k}": v for k, v in forecaster.cls_metrics.items()})
    if hasattr(forecaster, "reg_metrics") and forecaster.reg_metrics:
        metrics.update({f"reg_{k}": v for k, v in forecaster.reg_metrics.items()})
        metrics["test_r2"] = forecaster.reg_metrics.get("r2", 0)
        metrics["test_mae"] = forecaster.reg_metrics.get("mae", 0)
        metrics["test_rmse"] = forecaster.reg_metrics.get("rmse", 0)

    entry = {
        "version": version,
        "version_num": version_num,
        "model_type": f"Upload: {forecaster.cls_algorithm} + {forecaster.reg_algorithm}",
        "trained_at": datetime.now().isoformat(),
        "model_path": model_path,
        "metrics": metrics,
        "data_info": {
            "n_features": len(forecaster.feature_cols),
            "uploaded_by": uploaded_by,
        },
        "notes": notes,
        "is_active": True,
        "training_source": "admin_upload",
    }

    for m in registry["models"]:
        m["is_active"] = False

    registry["models"].append(entry)
    registry["active_version"] = version
    _save_registry(registry)

    return version


def load_model(version: str) -> dict:
    """
    Load a saved model by version string.
    Returns dict with keys: model, scaler, feature_names, target_name, metadata
    """
    registry = _load_registry()
    entry = next((m for m in registry["models"] if m["version"] == version), None)
    if entry is None:
        raise ValueError(f"Model version '{version}' not found in registry.")

    payload = joblib.load(entry["model_path"])
    payload["metadata"] = entry
    return payload


def list_models() -> list:
    """Return list of all model metadata entries, newest first."""
    registry = _load_registry()
    return list(reversed(registry["models"]))


def get_active_version() -> str | None:
    registry = _load_registry()
    return registry.get("active_version")


def set_active_version(version: str):
    """Promote a specific version to active."""
    registry = _load_registry()
    found = False
    for m in registry["models"]:
        if m["version"] == version:
            m["is_active"] = True
            found = True
        else:
            m["is_active"] = False
    if not found:
        raise ValueError(f"Version '{version}' not found.")
    registry["active_version"] = version
    _save_registry(registry)


def delete_model(version: str):
    """Delete a model version from disk and registry."""
    registry = _load_registry()
    entry = next((m for m in registry["models"] if m["version"] == version), None)
    if entry is None:
        raise ValueError(f"Version '{version}' not found.")

    model_path = entry["model_path"]
    if os.path.exists(model_path):
        os.remove(model_path)

    registry["models"] = [m for m in registry["models"] if m["version"] != version]

    if registry["active_version"] == version:
        registry["active_version"] = registry["models"][-1]["version"] if registry["models"] else None
        for m in registry["models"]:
            m["is_active"] = m["version"] == registry["active_version"]

    _save_registry(registry)


def get_metrics_history() -> pd.DataFrame:
    """Return a DataFrame of all model metrics for comparison."""
    models = list_models()
    if not models:
        return pd.DataFrame()

    rows = []
    for m in reversed(models):
        row = {
            "Version": m["version"],
            "Version #": m["version_num"],
            "Model Type": m["model_type"],
            "Trained At": m["trained_at"],
            "Is Active": m["is_active"],
            "Notes": m.get("notes", ""),
        }
        metrics = m.get("metrics", {})
        row["Test R²"] = round(metrics.get("test_r2", 0), 4)
        row["Test MAE"] = round(metrics.get("test_mae", 0), 2)
        row["Test RMSE"] = round(metrics.get("test_rmse", 0), 2)
        row["CV Score"] = round(metrics.get("cv_mean", 0), 4)
        row["Cls F1"] = round(metrics.get("cls_f1", 0), 4)
        row["Cls AUC"] = round(metrics.get("cls_auc", 0), 4)
        row["Reg MAPE"] = round(metrics.get("reg_mape", 0), 2)
        data_info = m.get("data_info", {})
        row["Training Rows"] = data_info.get("n_rows", "—")
        row["Data Range"] = data_info.get("date_range", "—")
        src = m.get("training_source", "")
        row["Source"] = {"admin_upload": "🔼 Upload", "web_train": "🖥️ Train",
                         "web_tune": "🎯 Tune"}.get(src, src or "—")
        rows.append(row)

    return pd.DataFrame(rows)


def compare_two_versions(v1: str, v2: str) -> dict:
    """Return a side-by-side comparison dict of two model versions."""
    registry = _load_registry()
    m1 = next((m for m in registry["models"] if m["version"] == v1), None)
    m2 = next((m for m in registry["models"] if m["version"] == v2), None)
    if m1 is None or m2 is None:
        raise ValueError("One or both versions not found.")

    keys = ["test_r2", "test_mae", "test_rmse", "cv_mean", "train_r2"]
    comparison = {}
    for k in keys:
        val1 = m1["metrics"].get(k, 0)
        val2 = m2["metrics"].get(k, 0)
        comparison[k] = {"v1": val1, "v2": val2, "delta": val2 - val1}

    return comparison
