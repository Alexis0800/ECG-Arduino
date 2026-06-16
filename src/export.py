"""Hito 5 — Exportación del modelo, scaler e informe final."""

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .config import (
    FEATURE_NAMES,
    FS,
    GESTO_NAMES,
    OUTPUT_DIR,
    STEP_MS,
    WINDOW_MS,
)
from .features import construir_dataset


def exportar(
    modelo,
    scaler: StandardScaler,
    metricas: dict,
    datos: pd.DataFrame,
) -> None:
    """Guarda modelo, scaler e informe final en resultados/.

    Re-entrena el modelo en todos los datos antes de exportar.
    """
    # Re-entrenar en todos los datos
    X_all, y_all, _ = construir_dataset(datos)
    X_all_s = scaler.fit_transform(X_all)
    modelo.fit(X_all_s, y_all)

    # Guardar modelo y scaler
    joblib.dump(modelo, OUTPUT_DIR / "modelo_emg.pkl")
    joblib.dump(scaler, OUTPUT_DIR / "scaler.pkl")
    print(f"  Modelo: {OUTPUT_DIR / 'modelo_emg.pkl'}")
    print(f"  Scaler: {OUTPUT_DIR / 'scaler.pkl'}")

    # Informe de texto
    _escribir_informe(metricas, modelo, len(X_all))
    print(f"  Informe: {OUTPUT_DIR / 'informe_final.txt'}")


def _escribir_informe(metricas: dict, modelo, n_ventanas: int) -> None:
    """Escribe el informe final en resultados/informe_final.txt."""
    ruta = OUTPUT_DIR / "informe_final.txt"
    with open(ruta, "w", encoding="utf-8") as f:
        f.write("INFORME FINAL — CLASIFICACIÓN DE GESTOS EMG\n")
        f.write("=" * 55 + "\n\n")

        f.write("CONFIGURACIÓN\n")
        f.write(f"  Sensor: EMG comercial + Arduino Uno (ADC 10 bits)\n")
        f.write(f"  Muestreo: {FS:.0f} Hz\n")
        f.write(
            f"  Ventana: {WINDOW_MS} ms | Paso: {STEP_MS} ms (75% overlap)\n")
        f.write(f"  Features: {len(FEATURE_NAMES)}\n")
        f.write(f"  Preprocesamiento: Normalización z-score por sesión\n")
        f.write(f"  Modelo: {metricas['modelo']}\n")
        f.write(f"  Total ventanas: {n_ventanas:,}\n\n")

        f.write("RESULTADOS (5-Fold CV Estratificado)\n")
        f.write(f"  Accuracy:  {metricas['acc_cv_mean']:.4f} ± "
                f"{metricas['acc_cv_std']:.4f}\n")
        f.write(f"  F1-score:  {metricas['f1_cv_mean']:.4f} ± "
                f"{metricas['f1_cv_std']:.4f}\n\n")

        f.write("RESULTADOS (70/30 Split)\n")
        f.write(f"  Accuracy:  {metricas['acc_test']:.4f}\n")
        f.write(f"  Precision: {metricas['precision']:.4f}\n")
        f.write(f"  Recall:    {metricas['recall']:.4f}\n")
        f.write(f"  F1-score:  {metricas['f1_test']:.4f}\n\n")

        f.write("RESULTADOS (Leave-One-Session-Out)\n")
        f.write(f"  Accuracy:  {metricas['acc_loso_mean']:.4f}\n")
        f.write(f"  F1-score:  {metricas['f1_loso_mean']:.4f}\n\n")

        f.write(metricas["report"])

        if hasattr(modelo, "feature_importances_"):
            imp = modelo.feature_importances_
            idx = np.argsort(imp)[::-1][:10]
            f.write("\nTOP 10 FEATURES\n")
            for rank, i in enumerate(idx):
                f.write(f"  {rank + 1}. {FEATURE_NAMES[i]}: {imp[i]:.4f}\n")
