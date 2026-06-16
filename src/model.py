"""Hito 4 — Entrenamiento y validación del modelo.

XGBoost con 5-fold CV estratificado (sin leakage) y
Leave-One-Session-Out (LOSO) para medir generalización.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.preprocessing import StandardScaler

from .config import (
    GESTO_NAMES,
    RANDOM,
    TEST_SIZE,
    XGB_PARAMS,
)


def entrenar_y_evaluar(
    X: np.ndarray,
    y: np.ndarray,
    y_sesion: np.ndarray,
) -> tuple:
    """Entrena XGBoost y evalúa con 5-fold CV + LOSO + 70/30 split.

    Returns:
        Tuple[modelo, scaler, metricas]: modelo entrenado, scaler,
        y diccionario con todas las métricas.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ── Crear modelo ──
    try:
        import xgboost as xgb
        modelo = xgb.XGBClassifier(**XGB_PARAMS)
        nombre_modelo = "XGBoost"
    except ImportError:
        from sklearn.ensemble import RandomForestClassifier
        modelo = RandomForestClassifier(
            n_estimators=500, max_depth=25, min_samples_split=5,
            min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced", random_state=RANDOM, n_jobs=-1,
        )
        nombre_modelo = "Random Forest"

    # ── 5-Fold CV ──
    skf = StratifiedKFold(5, shuffle=True, random_state=RANDOM)
    acc_cv = cross_val_score(modelo, X_scaled, y, cv=skf, scoring="accuracy")
    f1_cv = cross_val_score(modelo, X_scaled, y, cv=skf, scoring="f1_macro")

    # ── 70/30 Split ──
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_scaled, y, test_size=TEST_SIZE,
        random_state=RANDOM, stratify=y,
    )
    modelo.fit(X_tr, y_tr)
    y_pred = modelo.predict(X_te)

    acc_test = accuracy_score(y_te, y_pred)
    f1_test = f1_score(y_te, y_pred, average="macro")

    # ── LOSO ──
    acc_loso, f1_loso = _evaluar_loso(modelo, X_scaled, y, y_sesion)

    return modelo, scaler, {
        "modelo": nombre_modelo,
        # CV
        "acc_cv_mean": float(acc_cv.mean()),
        "acc_cv_std": float(acc_cv.std()),
        "f1_cv_mean": float(f1_cv.mean()),
        "f1_cv_std": float(f1_cv.std()),
        # 70/30
        "acc_test": float(acc_test),
        "f1_test": float(f1_test),
        "precision": float(precision_score(y_te, y_pred, average="macro")),
        "recall": float(recall_score(y_te, y_pred, average="macro")),
        # LOSO
        "acc_loso_mean": float(acc_loso),
        "f1_loso_mean": float(f1_loso),
        # Para reportes y gráficos
        "y_test": y_te,
        "y_pred": y_pred,
        "report": classification_report(
            y_te, y_pred, target_names=GESTO_NAMES,
        ),
    }


def _evaluar_loso(
    modelo, X: np.ndarray, y: np.ndarray, y_sesion: np.ndarray,
) -> tuple[float, float]:
    """Leave-One-Session-Out: entrena con 4 sesiones, evalúa con la 5ª."""
    sesiones = sorted(np.unique(y_sesion))
    accs, f1s = [], []

    for s_test in sesiones:
        tm = y_sesion != s_test
        em = y_sesion == s_test
        m_ses = modelo.__class__(**modelo.get_params())
        m_ses.fit(X[tm], y[tm])
        pred = m_ses.predict(X[em])
        accs.append(accuracy_score(y[em], pred))
        f1s.append(f1_score(y[em], pred, average="macro"))

    return float(np.mean(accs)), float(np.mean(f1s))


def reentrenar_final(
    modelo, scaler, X: np.ndarray, y: np.ndarray,
) -> tuple:
    """Re-entrena el modelo en TODOS los datos para exportación."""
    X_s = scaler.fit_transform(X)
    modelo.fit(X_s, y)
    return modelo, scaler
