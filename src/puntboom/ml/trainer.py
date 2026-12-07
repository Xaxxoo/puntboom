"""Model training with hyperparameter tuning, TimeSeriesSplit CV, holdout evaluation, and persistence."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, mean_absolute_error
from sklearn.model_selection import ParameterSampler, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

try:
    from xgboost import XGBClassifier, XGBRegressor
except Exception:
    XGBClassifier = None
    XGBRegressor = None

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
except Exception:
    LGBMClassifier = None
    LGBMRegressor = None

from puntboom.config import settings
from puntboom.ml.evaluation import evaluate_model

logger = logging.getLogger(__name__)


SPORT_CONFIGS = {
    "football": {"n_classes": 3, "labels": ["H", "D", "A"]},
    "basketball": {"n_classes": 2, "labels": ["H", "A"]},
    "hockey": {"n_classes": 2, "labels": ["H", "A"]},
    "tennis": {"n_classes": 2, "labels": ["1", "2"]},
}

# Number of random hyperparameter combinations to try per algorithm
N_HP_ITER = 8


# ---------------------------------------------------------------------------
# Hyperparameter grids
# ---------------------------------------------------------------------------

def _classifier_param_grid(n_classes: int) -> dict:
    """Return {model_name: (ModelClass, param_distributions)} for classifiers."""
    grids = {}

    # Logistic regression
    lr_params = {
        "C": [0.01, 0.1, 1.0, 10.0],
        "max_iter": [1000],
    }
    if n_classes > 2:
        lr_params["class_weight"] = ["balanced"]
    grids["logistic"] = (LogisticRegression, lr_params)

    # XGBoost
    if XGBClassifier is not None:
        xgb_params = {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 5, 8],
            "learning_rate": [0.05, 0.1],
            "objective": ["multi:softprob" if n_classes > 2 else "binary:logistic"],
            "eval_metric": ["mlogloss" if n_classes > 2 else "logloss"],
            "verbosity": [0],
        }
        grids["xgboost"] = (XGBClassifier, xgb_params)

    # LightGBM
    if LGBMClassifier is not None:
        lgbm_params = {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 5, 8],
            "learning_rate": [0.05, 0.1],
            "objective": ["multiclass" if n_classes > 2 else "binary"],
            "verbose": [-1],
        }
        if n_classes > 2:
            lgbm_params["class_weight"] = ["balanced"]
        grids["lightgbm"] = (LGBMClassifier, lgbm_params)

    return grids


def _regression_param_grid() -> dict:
    """Return {model_name: (ModelClass, param_distributions)} for regressors."""
    grids = {
        "ridge": (Ridge, {"alpha": [0.1, 1.0, 10.0]}),
    }
    if XGBRegressor is not None:
        grids["xgboost"] = (XGBRegressor, {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 5, 8],
            "learning_rate": [0.05, 0.1],
            "objective": ["reg:squarederror"],
            "verbosity": [0],
        })
    if LGBMRegressor is not None:
        grids["lightgbm"] = (LGBMRegressor, {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 5, 8],
            "learning_rate": [0.05, 0.1],
            "objective": ["regression"],
            "verbose": [-1],
        })
    return grids


def _ou_classifier_param_grid(over_rate: float) -> dict:
    """Return {model_name: (ModelClass, param_distributions)} for O/U classifiers."""
    grids = {
        "logistic": (LogisticRegression, {
            "C": [0.01, 0.1, 1.0, 10.0],
            "max_iter": [1000],
            "class_weight": ["balanced"],
        }),
    }
    if XGBClassifier is not None:
        spw = (1 - over_rate) / max(over_rate, 0.01)
        grids["xgboost"] = (XGBClassifier, {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 5, 8],
            "learning_rate": [0.05, 0.1],
            "objective": ["binary:logistic"],
            "eval_metric": ["logloss"],
            "scale_pos_weight": [spw],
            "verbosity": [0],
        })
    if LGBMClassifier is not None:
        grids["lightgbm"] = (LGBMClassifier, {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 5, 8],
            "learning_rate": [0.05, 0.1],
            "objective": ["binary"],
            "is_unbalance": [True],
            "verbose": [-1],
        })
    return grids


def _tune_hyperparameters(
    model_class,
    param_dist: dict,
    X_train: np.ndarray,
    y_train: pd.Series,
    tscv: TimeSeriesSplit,
    scorer: str,
    n_classes: int = 2,
    class_labels: list[str] | None = None,
    n_iter: int = N_HP_ITER,
) -> tuple:
    """Sample hyperparameter combos and return (best_model, best_score, best_params).

    scorer: "brier" for classifiers, "mae" for regressors.
    class_labels: label names for multi-class brier scoring (e.g. ["H","D","A"]).
    """
    sampled_params = list(ParameterSampler(param_dist, n_iter=n_iter, random_state=42))
    best_model = None
    best_score = float("inf")
    best_params = None

    for params in sampled_params:
        try:
            model = model_class(**params)
            fold_scores = []

            for train_idx, val_idx in tscv.split(X_train):
                fit_kwargs = {}
                # Compute sample weights for XGBoost in 3-class setting
                if n_classes > 2 and model_class is XGBClassifier:
                    fit_kwargs["sample_weight"] = compute_sample_weight(
                        "balanced", y_train.iloc[train_idx]
                    )

                model.fit(X_train[train_idx], y_train.iloc[train_idx], **fit_kwargs)

                if scorer == "brier":
                    probs = model.predict_proba(X_train[val_idx])
                    if n_classes > 2 and class_labels:
                        metrics = evaluate_model(
                            y_train.iloc[val_idx].values, probs, class_labels
                        )
                        fold_scores.append(metrics["brier_score"])
                    else:
                        bs = brier_score_loss(y_train.iloc[val_idx], probs[:, 1])
                        fold_scores.append(bs)
                elif scorer == "mae":
                    preds = model.predict(X_train[val_idx])
                    fold_scores.append(mean_absolute_error(y_train.iloc[val_idx], preds))

            avg = np.mean(fold_scores)
            if avg < best_score:
                best_score = avg
                best_model = model
                best_params = params
        except Exception:
            continue

    return best_model, best_score, best_params


# ---------------------------------------------------------------------------
# Holdout split helper
# ---------------------------------------------------------------------------

def _temporal_holdout_split(
    X: pd.DataFrame, y: pd.Series, holdout_frac: float = 0.2
) -> tuple:
    """Split into train (first 80%) and holdout (last 20%) preserving time order."""
    n = len(X)
    split_idx = int(n * (1 - holdout_frac))
    X_train, X_holdout = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_holdout = y.iloc[:split_idx], y.iloc[split_idx:]
    return X_train, X_holdout, y_train, y_holdout


# ---------------------------------------------------------------------------
# Sport model training
# ---------------------------------------------------------------------------

def train_sport_model(
    sport: str,
    features_df: pd.DataFrame,
    labels: pd.Series,
) -> dict:
    """Train models for a sport, select best via hyperparameter tuning, calibrate, and save.

    Returns dict with model metadata and metrics.
    """
    config = SPORT_CONFIGS[sport]
    n_classes = config["n_classes"]
    model_dir = settings.model_dir / sport
    model_dir.mkdir(parents=True, exist_ok=True)

    # Encode labels
    label_map = {label: i for i, label in enumerate(config["labels"])}
    y = labels.map(label_map).dropna().astype(int)
    X = features_df.loc[y.index]

    if len(X) < 20:
        logger.warning(f"Not enough data for {sport}: {len(X)} samples")
        return {"sport": sport, "error": "insufficient_data", "samples": len(X)}

    # Fill NaN features with 0
    X = X.fillna(0)

    # --- Temporal holdout split (80/20) ---
    X_train_df, X_holdout_df, y_train, y_holdout = _temporal_holdout_split(X, y)

    # Scale features (fit on train only)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_df)
    X_holdout_scaled = scaler.transform(X_holdout_df)

    # Time series cross-validation on training portion
    n_splits = min(5, max(2, len(X_train_df) // 20))
    tscv = TimeSeriesSplit(n_splits=n_splits)

    param_grids = _classifier_param_grid(n_classes)
    best_name = None
    best_score = float("inf")
    best_model = None
    best_params = None
    results = {}

    for name, (model_class, param_dist) in param_grids.items():
        try:
            model, score, params = _tune_hyperparameters(
                model_class, param_dist,
                X_train_scaled, y_train, tscv,
                scorer="brier", n_classes=n_classes,
                class_labels=config["labels"],
            )
            if model is None:
                continue

            results[name] = {"avg_brier": float(score), "best_params": params}
            logger.info(f"{sport}/{name}: avg Brier={score:.4f} params={params}")

            if score < best_score:
                best_score = score
                best_name = name
                best_model = model
                best_params = params
        except Exception:
            logger.exception(f"Failed to train {sport}/{name}")

    if best_model is None:
        return {"sport": sport, "error": "all_models_failed"}

    # --- Holdout evaluation (honest metrics) ---
    best_model.fit(X_train_scaled, y_train)
    holdout_probs = best_model.predict_proba(X_holdout_scaled)
    holdout_metrics = evaluate_model(y_holdout.values, holdout_probs, config["labels"])
    holdout_preds = np.argmax(holdout_probs, axis=1)
    holdout_acc = accuracy_score(y_holdout, holdout_preds)
    logger.info(
        f"{sport} holdout: Brier={holdout_metrics['brier_score']:.4f}, "
        f"accuracy={holdout_acc:.4f} ({len(X_holdout_df)} samples)"
    )

    # --- Retrain on ALL data for production model ---
    X_all_scaled = scaler.fit_transform(X)  # re-fit scaler on full data
    best_model.fit(X_all_scaled, y)

    # Calibrate probabilities
    calibrated = CalibratedClassifierCV(best_model, cv=3, method="isotonic")
    try:
        calibrated.fit(X_all_scaled, y)
        final_model = calibrated
    except Exception:
        logger.warning(f"Calibration failed for {sport}, using uncalibrated model")
        final_model = best_model

    # Save artifacts
    version = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    joblib.dump(final_model, model_dir / f"model_{version}.joblib")
    joblib.dump(scaler, model_dir / f"scaler_{version}.joblib")
    joblib.dump(
        {"labels": config["labels"], "feature_names": list(features_df.columns)},
        model_dir / f"meta_{version}.joblib",
    )

    # Also save as "latest"
    joblib.dump(final_model, model_dir / "model_latest.joblib")
    joblib.dump(scaler, model_dir / "scaler_latest.joblib")
    joblib.dump(
        {"labels": config["labels"], "feature_names": list(features_df.columns)},
        model_dir / "meta_latest.joblib",
    )

    # Final evaluation on full dataset
    final_probs = final_model.predict_proba(X_all_scaled)
    final_metrics = evaluate_model(y.values, final_probs, config["labels"])

    return {
        "sport": sport,
        "best_model": best_name,
        "best_params": best_params,
        "version": version,
        "samples": len(X),
        "metrics": final_metrics,
        "holdout_metrics": {
            "brier_score": holdout_metrics["brier_score"],
            "accuracy": holdout_acc,
            "holdout_size": len(X_holdout_df),
        },
        "cv_results": {k: {"avg_brier": v["avg_brier"]} for k, v in results.items()},
    }


# ---------------------------------------------------------------------------
# Totals regression model training
# ---------------------------------------------------------------------------

def train_totals_model(
    sport: str,
    features_df: pd.DataFrame,
    labels: pd.Series,
) -> dict:
    """Train a regression model to predict total goals/points.

    Labels should be numeric (e.g. home_score + away_score).
    Returns dict with model metadata and metrics.
    """
    model_dir = settings.model_dir / sport
    model_dir.mkdir(parents=True, exist_ok=True)

    y = labels.dropna().astype(float)
    X = features_df.loc[y.index]

    if len(X) < 20:
        logger.warning(f"Not enough totals data for {sport}: {len(X)} samples")
        return {"sport": sport, "error": "insufficient_data", "samples": len(X)}

    X = X.fillna(0)

    # --- Temporal holdout split (80/20) ---
    X_train_df, X_holdout_df, y_train, y_holdout = _temporal_holdout_split(X, y)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_df)
    X_holdout_scaled = scaler.transform(X_holdout_df)

    n_splits = min(5, max(2, len(X_train_df) // 20))
    tscv = TimeSeriesSplit(n_splits=n_splits)

    param_grids = _regression_param_grid()
    best_name = None
    best_mae = float("inf")
    best_model = None
    best_params = None
    results = {}

    for name, (model_class, param_dist) in param_grids.items():
        try:
            model, score, params = _tune_hyperparameters(
                model_class, param_dist,
                X_train_scaled, y_train, tscv,
                scorer="mae",
            )
            if model is None:
                continue

            results[name] = {"avg_mae": float(score), "best_params": params}
            logger.info(f"{sport}_totals/{name}: avg MAE={score:.4f} params={params}")

            if score < best_mae:
                best_mae = score
                best_name = name
                best_model = model
                best_params = params
        except Exception:
            logger.exception(f"Failed to train {sport}_totals/{name}")

    if best_model is None:
        return {"sport": sport, "error": "all_models_failed"}

    # --- Holdout evaluation ---
    best_model.fit(X_train_scaled, y_train)
    holdout_preds = best_model.predict(X_holdout_scaled)
    holdout_mae = mean_absolute_error(y_holdout, holdout_preds)
    logger.info(
        f"{sport}_totals holdout: MAE={holdout_mae:.4f} ({len(X_holdout_df)} samples)"
    )

    # --- Retrain on ALL data ---
    X_all_scaled = scaler.fit_transform(X)
    best_model.fit(X_all_scaled, y)

    # Save artifacts
    version = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    joblib.dump(best_model, model_dir / f"totals_model_{version}.joblib")
    joblib.dump(scaler, model_dir / f"totals_scaler_{version}.joblib")
    joblib.dump(
        {"feature_names": list(features_df.columns)},
        model_dir / f"totals_meta_{version}.joblib",
    )

    # Also save as "latest"
    joblib.dump(best_model, model_dir / "totals_model_latest.joblib")
    joblib.dump(scaler, model_dir / "totals_scaler_latest.joblib")
    joblib.dump(
        {"feature_names": list(features_df.columns)},
        model_dir / "totals_meta_latest.joblib",
    )

    # Final evaluation
    final_preds = best_model.predict(X_all_scaled)
    final_mae = mean_absolute_error(y, final_preds)
    avg_total = float(y.mean())
    std_total = float(y.std())

    return {
        "sport": sport,
        "model_type": "totals",
        "best_model": best_name,
        "best_params": best_params,
        "version": version,
        "samples": len(X),
        "metrics": {
            "mae": float(final_mae),
            "avg_total_goals": avg_total,
            "std_total_goals": std_total,
        },
        "holdout_metrics": {
            "mae": float(holdout_mae),
            "holdout_size": len(X_holdout_df),
        },
        "cv_results": {k: {"avg_mae": v["avg_mae"]} for k, v in results.items()},
    }


# ---------------------------------------------------------------------------
# O/U classifier training
# ---------------------------------------------------------------------------

def train_totals_classifier(
    sport: str,
    features_df: pd.DataFrame,
    labels: pd.Series,
    line: float,
) -> dict:
    """Train a binary classifier on Over/Under labels.

    Args:
        sport: Sport name (e.g. "football", "hockey").
        features_df: Feature DataFrame (same as regression).
        labels: Numeric total goals (home_score + away_score).
        line: The O/U line (e.g. 2.5 for football, 5.5 for hockey).

    Returns dict with model metadata and metrics.
    """
    model_dir = settings.model_dir / sport
    model_dir.mkdir(parents=True, exist_ok=True)

    # Convert numeric totals to binary labels: 1 = Over, 0 = Under
    y_raw = labels.dropna().astype(float)
    y = (y_raw > line).astype(int)
    X = features_df.loc[y.index]

    if len(X) < 20:
        logger.warning(f"Not enough O/U classifier data for {sport}: {len(X)} samples")
        return {"sport": sport, "error": "insufficient_data", "samples": len(X)}

    X = X.fillna(0)
    over_rate = float(y.mean())

    # --- Temporal holdout split (80/20) ---
    X_train_df, X_holdout_df, y_train, y_holdout = _temporal_holdout_split(X, y)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_df)
    X_holdout_scaled = scaler.transform(X_holdout_df)

    n_splits = min(5, max(2, len(X_train_df) // 20))
    tscv = TimeSeriesSplit(n_splits=n_splits)

    param_grids = _ou_classifier_param_grid(over_rate)
    best_name = None
    best_score = float("inf")
    best_model = None
    best_params = None
    results = {}

    for name, (model_class, param_dist) in param_grids.items():
        try:
            model, score, params = _tune_hyperparameters(
                model_class, param_dist,
                X_train_scaled, y_train, tscv,
                scorer="brier",
            )
            if model is None:
                continue

            results[name] = {"avg_brier": float(score), "best_params": params}
            logger.info(f"{sport}_totals_cls/{name}: avg Brier={score:.4f} params={params}")

            if score < best_score:
                best_score = score
                best_name = name
                best_model = model
                best_params = params
        except Exception:
            logger.exception(f"Failed to train {sport}_totals_cls/{name}")

    if best_model is None:
        return {"sport": sport, "error": "all_models_failed"}

    # Collect out-of-fold predictions from the best model for threshold tuning
    oof_proba = np.full(len(X_train_scaled), np.nan)
    for train_idx, val_idx in tscv.split(X_train_scaled):
        best_model.fit(X_train_scaled[train_idx], y_train.iloc[train_idx])
        oof_proba[val_idx] = best_model.predict_proba(X_train_scaled[val_idx])[:, 1]
    oof_mask = ~np.isnan(oof_proba)

    # Find accuracy-maximizing threshold by sweeping 0.30-0.70
    best_threshold = 0.5
    best_threshold_acc = 0.0
    for t in np.arange(0.30, 0.71, 0.01):
        preds = (oof_proba[oof_mask] >= t).astype(int)
        acc = accuracy_score(y_train.values[oof_mask], preds)
        if acc > best_threshold_acc:
            best_threshold_acc = acc
            best_threshold = round(float(t), 2)

    # Measure stats at the chosen threshold
    oof_preds = (oof_proba[oof_mask] >= best_threshold).astype(int)
    pred_rate = float(oof_preds.mean())
    logger.info(
        f"{sport}_totals_cls: threshold={best_threshold:.3f} "
        f"(OOF accuracy={best_threshold_acc:.4f}, pred_over={pred_rate:.3f}, "
        f"actual_over={over_rate:.3f})"
    )

    # --- Holdout evaluation ---
    best_model.fit(X_train_scaled, y_train)
    holdout_proba = best_model.predict_proba(X_holdout_scaled)[:, 1]
    holdout_preds = (holdout_proba >= best_threshold).astype(int)
    holdout_acc = accuracy_score(y_holdout, holdout_preds)
    holdout_brier = brier_score_loss(y_holdout, holdout_proba)
    logger.info(
        f"{sport}_totals_cls holdout: accuracy={holdout_acc:.4f}, "
        f"Brier={holdout_brier:.4f} ({len(X_holdout_df)} samples)"
    )

    # --- Retrain on ALL data ---
    X_all_scaled = scaler.fit_transform(X)
    best_model.fit(X_all_scaled, y)

    # Skip probability calibration for the O/U classifier.
    # With balanced class weights the raw model spreads probabilities
    # across a useful range.  Calibration compresses them back toward
    # the base rate, destroying discrimination.  We rely on the
    # optimised decision threshold instead.
    final_model = best_model

    # Save artifacts (include threshold in meta)
    meta = {
        "feature_names": list(features_df.columns),
        "line": line,
        "threshold": best_threshold,
    }
    version = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    joblib.dump(final_model, model_dir / f"totals_cls_model_{version}.joblib")
    joblib.dump(scaler, model_dir / f"totals_cls_scaler_{version}.joblib")
    joblib.dump(meta, model_dir / f"totals_cls_meta_{version}.joblib")

    # Also save as "latest"
    joblib.dump(final_model, model_dir / "totals_cls_model_latest.joblib")
    joblib.dump(scaler, model_dir / "totals_cls_scaler_latest.joblib")
    joblib.dump(meta, model_dir / "totals_cls_meta_latest.joblib")

    # Final evaluation using optimal threshold
    final_proba = final_model.predict_proba(X_all_scaled)[:, 1]
    final_preds = (final_proba >= best_threshold).astype(int)
    final_brier = brier_score_loss(y, final_proba)
    final_acc = accuracy_score(y, final_preds)
    pred_over_rate = float(final_preds.mean())

    return {
        "sport": sport,
        "model_type": "totals_classifier",
        "best_model": best_name,
        "best_params": best_params,
        "version": version,
        "samples": len(X),
        "line": line,
        "metrics": {
            "brier_score": float(final_brier),
            "accuracy": float(final_acc),
            "over_rate": over_rate,
            "pred_over_rate": pred_over_rate,
            "threshold": best_threshold,
        },
        "holdout_metrics": {
            "brier_score": float(holdout_brier),
            "accuracy": float(holdout_acc),
            "holdout_size": len(X_holdout_df),
        },
        "cv_results": {k: {"avg_brier": v["avg_brier"]} for k, v in results.items()},
    }
