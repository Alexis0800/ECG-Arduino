"""Hito 1 — Adquisición y unificación de datos.

Carga los 60 archivos CSV del dataset y los consolida en un solo
DataFrame con columnas: sesion, ronda, gesto, t_ms, EMG.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATASET_DIR, GESTO_MAP

# Re-exportar para mantener compatibilidad
__all__ = ["cargar_dataset", "DATASET_DIR"]


def cargar_dataset(base_dir: Path | None = None) -> pd.DataFrame:
    """Carga todos los CSVs en un solo DataFrame unificado.

    Returns:
        DataFrame con columnas: t_ms, EMG, sesion, ronda, gesto.
    """
    if base_dir is None:
        base_dir = DATASET_DIR

    registros: list[pd.DataFrame] = []

    for sesion_dir in sorted(base_dir.iterdir()):
        if not sesion_dir.is_dir() or not sesion_dir.name.startswith("sesion"):
            continue
        sesion = int(sesion_dir.name.split("_")[1])

        for ronda_dir in sorted(sesion_dir.iterdir()):
            if not ronda_dir.is_dir() or not ronda_dir.name.startswith("ronda"):
                continue
            ronda = int(ronda_dir.name.split("_")[1])

            for csv_file in ronda_dir.glob("*.csv"):
                gesto = csv_file.stem
                if gesto not in GESTO_MAP:
                    continue

                df = _leer_csv_robusto(csv_file)
                df["sesion"] = sesion
                df["ronda"] = ronda
                df["gesto"] = gesto
                registros.append(df)

    if not registros:
        raise FileNotFoundError(
            f"No se encontraron CSVs en {base_dir}"
        )

    datos = pd.concat(registros, ignore_index=True)
    datos.sort_values(["sesion", "ronda", "gesto", "t_ms"], inplace=True)
    datos.reset_index(drop=True, inplace=True)

    return datos


def _leer_csv_robusto(ruta: Path) -> pd.DataFrame:
    """Lee un CSV limpiando filas corruptas y normalizando columnas."""
    df = pd.read_csv(ruta)

    # Unificar nombre de columna EMG
    if "EMG" not in df.columns:
        for col in df.columns:
            if col.lower() in ("emg", "emg_raw"):
                df.rename(columns={col: "EMG"}, inplace=True)
                break

    # Forzar tipos numéricos
    df["EMG"] = pd.to_numeric(df["EMG"], errors="coerce")
    df.dropna(subset=["EMG"], inplace=True)
    df["t_ms"] = pd.to_numeric(df["t_ms"], errors="coerce")
    df.dropna(subset=["t_ms"], inplace=True)

    df["EMG"] = df["EMG"].astype(np.float32)
    df["t_ms"] = df["t_ms"].astype(np.int32)

    return df


def guardar_csv_combinado(datos: pd.DataFrame, base_dir: Path | None = None) -> Path:
    """Guarda el DataFrame unificado en un solo CSV."""
    if base_dir is None:
        base_dir = DATASET_DIR
    ruta = base_dir / "dataset_combinado.csv"
    datos.to_csv(ruta, index=False)
    return ruta
