"""
Evaluación, selección de modelo y prueba final.     RESPONSABLE: Integrante C

Contrato (no cambiar la firma sin avisar al equipo):

    results = run_experiment(X, y, folds, models)
    best_name, best_params = select_best(results)
    test_metrics = evaluate_on_test(model, X_final, y_final, X_test, y_test)

- X, y: features y target del periodo de desarrollo (todo excepto el bloque de prueba),
        ordenados por fecha; `folds` son índices posicionales sobre ellos.
- folds: salida de make_temporal_folds (src/temporal_split.py).
- models: salida de get_models() (src/models.py).
- results: pd.DataFrame, una fila por (modelo, configuración, corte) con columnas:
        model | params | fold | accuracy | precision | recall | f1 | roc_auc | fit_seconds
  `params` es un JSON con las claves de la rejilla (p. ej. {"model__C": 0.1}).
- La selección se hace con PRIMARY_METRIC (F1) promediado sobre los cortes.
- evaluate_on_test: reentrena con X_final/y_final (desarrollo cuya etiqueta ya se conocía al
  inicio de la prueba, ver get_final_train_idx), evalúa UNA vez en el bloque reservado y
  devuelve métricas + matriz de confusión.

Archivos de salida (contrato con Streamlit, rutas en config.py):
    METRICS_BY_FOLD_FILE, TEST_METRICS_FILE, CONFUSION_MATRIX_FILE, BEST_MODEL_FILE
    (FOLDS_FILE lo escribe train.py)
"""

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import ParameterGrid

from src.config import (PRIMARY_METRIC, RESULTS_DIR, METRICS_BY_FOLD_FILE, TEST_METRICS_FILE,
                        CONFUSION_MATRIX_FILE, BEST_MODEL_FILE)


def _scores(model, X) -> np.ndarray:
    """Puntaje de la clase 1 para ROC AUC: probabilidad si existe, si no decision_function (LinearSVC)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def _metrics(y_true, y_pred, scores) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, scores) if len(np.unique(y_true)) == 2 else np.nan,
    }


def _params_key(params: dict) -> str:
    return json.dumps(params, sort_keys=True)


def run_experiment(X: pd.DataFrame, y: pd.Series, folds: list, models: dict) -> pd.DataFrame:
    """Evalúa cada modelo y cada configuración en los MISMOS cortes temporales."""
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    n_total = sum(len(ParameterGrid(grid)) for _, grid in models.values()) * len(folds)

    rows, done, start = [], 0, time.time()
    for name, (pipeline, grid) in models.items():
        for params in ParameterGrid(grid):
            for k, (train_idx, valid_idx) in enumerate(folds, start=1):
                model = clone(pipeline).set_params(**params)
                t0 = time.time()
                model.fit(X.iloc[train_idx], y.iloc[train_idx])
                X_valid, y_valid = X.iloc[valid_idx], y.iloc[valid_idx]
                row = {"model": name, "params": _params_key(params), "fold": k,
                       **_metrics(y_valid, model.predict(X_valid), _scores(model, X_valid)),
                       "fit_seconds": round(time.time() - t0, 2)}
                rows.append(row)
                done += 1
                print(f"[{done}/{n_total}] {name} {row['params']} corte {k}: "
                      f"{PRIMARY_METRIC}={row[PRIMARY_METRIC]:.4f} ({row['fit_seconds']} s, "
                      f"total {time.time() - start:.0f} s)", flush=True)

    results = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(METRICS_BY_FOLD_FILE, index=False)
    return results


def select_best(results: pd.DataFrame, metric: str = PRIMARY_METRIC) -> tuple[str, dict]:
    """Elige el modelo y configuración con mayor `metric` promedio entre cortes."""
    summary = (results.groupby(["model", "params"])[metric].mean()
               .sort_values(ascending=False))
    print(f"\nTop 10 por {metric} promedio en los cortes:")
    print(summary.head(10).round(4).to_string())
    best_name, best_params = summary.index[0]
    return best_name, json.loads(best_params)


def evaluate_on_test(model, X_final, y_final, X_test, y_test) -> dict:
    """
    Reentrena con el desarrollo cuya etiqueta ya se conocía al inicio de la prueba
    (X_final, y_final) y evalúa UNA vez en el bloque final reservado.
    Guarda métricas, matriz de confusión y el pipeline reentrenado.
    """
    model.fit(X_final, y_final)
    y_pred = model.predict(X_test)
    metrics = _metrics(y_test, y_pred, _scores(model, X_test))

    # Filas = real, columnas = predicho, orden 0, 1
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    pd.DataFrame(cm, index=pd.Index([0, 1], name="real"),
                 columns=["pred_0", "pred_1"]).to_csv(CONFUSION_MATRIX_FILE)

    estimator = model.named_steps["model"]
    output = {
        "model": type(estimator).__name__,
        "params": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                   for k, v in estimator.get_params().items()},
        "n_train": int(len(y_final)), "n_test": int(len(y_test)),
        "metrics": {k: float(v) for k, v in metrics.items()},
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    TEST_METRICS_FILE.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    joblib.dump(model, BEST_MODEL_FILE)

    return {**output["metrics"], "confusion_matrix": cm.tolist()}
