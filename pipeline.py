"""
Pipeline de Clasificación de Gestos EMG — Orquestador Principal
================================================================
Ejecuta los 5 hitos de la metodología y genera todos los gráficos.

Uso:
    python pipeline.py

Resultado: ~90.5% accuracy con XGBoost (5-fold CV).
"""

import time

from src import (
    OUTPUT_DIR,
    WINDOW_MS,
    STEP_MS,
    FEATURE_NAMES,
    cargar_dataset,
    guardar_csv_combinado,
    normalizar_por_sesion,
    construir_dataset,
    resumen_dataset,
    entrenar_y_evaluar,
    exportar,
    senal_cruda,
    normalizacion,
    senal_normalizada,
    distribucion_features,
    matriz_confusion,
    importancia_features,
    metricas_por_gesto,
    pipeline_inferencia,
)


def main() -> None:
    t0 = time.time()
    print_header()

    # ═══════════════════════════════════════════════════════════════
    # HITO 1 — Adquisición y unificación de datos
    # ═══════════════════════════════════════════════════════════════
    print("[1/6] HITO 1 — Cargando dataset...")
    datos = cargar_dataset()
    ruta_csv = guardar_csv_combinado(datos)

    print(
        f"  Muestras: {len(datos):,} | Sesiones: {datos['sesion'].nunique()}")
    print(f"  CSV combinado: {ruta_csv} "
          f"({ruta_csv.stat().st_size / 1024 / 1024:.1f} MB)\n")

    senal_cruda(datos)

    # ═══════════════════════════════════════════════════════════════
    # HITO 2 — Preprocesamiento (normalización por sesión)
    # ═══════════════════════════════════════════════════════════════
    print("[2/6] HITO 2 — Normalizando por sesión...")
    datos, stats = normalizar_por_sesion(datos)
    for s, (mu, sd) in stats.items():
        print(f"  Sesión {s}: μ = {mu:.1f}, σ = {sd:.1f}")
    print()

    normalizacion(datos, stats)
    senal_normalizada(datos)

    # ═══════════════════════════════════════════════════════════════
    # HITO 3 — Extracción de características
    # ═══════════════════════════════════════════════════════════════
    print("[3/6] HITO 3 — Extrayendo características...")
    print(f"  Ventana: {WINDOW_MS} ms | Paso: {STEP_MS} ms | "
          f"Features: {len(FEATURE_NAMES)}\n")

    X, y, y_sesion = construir_dataset(datos)
    print(resumen_dataset(X, y))
    print()

    distribucion_features(X, y)

    # ═══════════════════════════════════════════════════════════════
    # HITO 4 — Entrenamiento y validación
    # ═══════════════════════════════════════════════════════════════
    print("[4/6] HITO 4 — Entrenando XGBoost...\n")
    modelo, scaler, metricas = entrenar_y_evaluar(X, y, y_sesion)

    print(f"  Modelo: {metricas['modelo']}")
    print(f"  5-Fold CV:  Acc = {metricas['acc_cv_mean']:.4f} ± "
          f"{metricas['acc_cv_std']:.4f}")
    print(f"  70/30 Split: Acc = {metricas['acc_test']:.4f}")
    print(f"  LOSO:        Acc = {metricas['acc_loso_mean']:.4f}")
    print(f"\n{metricas['report']}")

    matriz_confusion(metricas)
    importancia_features(modelo)
    metricas_por_gesto(metricas)

    # ═══════════════════════════════════════════════════════════════
    # HITO 5 — Exportación
    # ═══════════════════════════════════════════════════════════════
    print("[5/6] HITO 5 — Exportando modelo...")
    exportar(modelo, scaler, metricas, datos)
    pipeline_inferencia()

    # ═══════════════════════════════════════════════════════════════
    # Resumen final
    # ═══════════════════════════════════════════════════════════════
    print_resumen(metricas, t0)


def print_header() -> None:
    print("\n" + "=" * 60)
    print("  PIPELINE DE CLASIFICACIÓN EMG — VERSIÓN FINAL")
    print("  XGBoost + 31 features + Normalización por sesión")
    print("=" * 60 + "\n")


def print_resumen(metricas: dict, t0: float) -> None:
    elapsed = time.time() - t0
    print("\n[6/6] RESUMEN FINAL")
    print("  " + "-" * 56)
    print(f"  | {'Métrica':<30} {'Valor':>22} |")
    print("  " + "-" * 56)
    for nombre, clave in [
        ("Accuracy (5-fold CV)", "acc_cv_mean"),
        ("F1-score (5-fold CV)", "f1_cv_mean"),
        ("Accuracy (70/30 split)", "acc_test"),
        ("Precision (macro)", "precision"),
        ("Recall (macro)", "recall"),
        ("F1-score (macro)", "f1_test"),
        ("Acc LOSO (cross-session)", "acc_loso_mean"),
    ]:
        print(f"  | {nombre:<30} {metricas[clave]:>22.4f} |")
    print("  " + "-" * 56)
    print(f"\n  ⏱️  Completado en {elapsed:.1f} segundos")
    print(f"  📁 Resultados en: {OUTPUT_DIR}/\n")


if __name__ == "__main__":
    main()
