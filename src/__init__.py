"""Módulos del pipeline de clasificación EMG."""

from .config import (
    BASE_DIR,
    DATASET_DIR,
    FEATURE_NAMES,
    FS,
    GESTO_COLORS,
    GESTO_MAP,
    GESTO_NAMES,
    OUTPUT_DIR,
    RANDOM,
    STEP_MS,
    STEP_SIZE,
    WINDOW_MS,
    WINDOW_SIZE,
    XGB_PARAMS,
)
from .data_loader import (
    cargar_dataset,
    guardar_csv_combinado,
)
from .export import exportar
from .features import (
    construir_dataset,
    extraer_features,
    resumen_dataset,
    ventanas,
)
from .model import (
    entrenar_y_evaluar,
    reentrenar_final,
)
from .preprocessing import normalizar_por_sesion
from .visualization import (
    distribucion_features,
    importancia_features,
    matriz_confusion,
    metricas_por_gesto,
    normalizacion,
    pipeline_inferencia,
    senal_cruda,
    senal_normalizada,
)

__all__ = [
    # config
    "BASE_DIR", "DATASET_DIR", "OUTPUT_DIR",
    "FS", "WINDOW_MS", "STEP_MS", "WINDOW_SIZE", "STEP_SIZE",
    "RANDOM", "GESTO_MAP", "GESTO_NAMES", "GESTO_COLORS",
    "FEATURE_NAMES", "XGB_PARAMS",
    # data_loader
    "cargar_dataset", "guardar_csv_combinado",
    # preprocessing
    "normalizar_por_sesion",
    # features
    "ventanas", "extraer_features", "construir_dataset", "resumen_dataset",
    # model
    "entrenar_y_evaluar", "reentrenar_final",
    # visualization
    "senal_cruda", "normalizacion", "senal_normalizada",
    "distribucion_features", "matriz_confusion",
    "importancia_features", "metricas_por_gesto",
    "pipeline_inferencia",
    # export
    "exportar",
]
