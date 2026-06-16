"""Hito 2 — Acondicionamiento y filtrado de la señal.

Estrategia: Normalización z-score por SESIÓN (preserva diferencias
de amplitud entre gestos). Sin filtro digital — el sensor EMG
comercial ya entrega la señal filtrada y rectificada.
"""

import numpy as np
import pandas as pd

from .config import WINDOW_SIZE


def normalizar_por_sesion(datos: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Aplica normalización z-score independiente por cada sesión.

    Args:
        datos: DataFrame con columnas 'EMG' y 'sesion'.

    Returns:
        Tuple[DataFrame, dict]: DataFrame con columna 'EMG_norm' añadida,
        y diccionario {sesion: (media, std)} con las estadísticas.
    """
    datos = datos.copy()
    datos["EMG_norm"] = np.nan
    stats: dict[int, tuple[float, float]] = {}

    for s in sorted(datos["sesion"].unique()):
        mask = datos["sesion"] == s
        vals = datos.loc[mask, "EMG"].values.astype(np.float64)
        mu = float(np.mean(vals))
        sd = float(np.std(vals))
        stats[s] = (mu, sd)

        if sd > 0:
            datos.loc[mask, "EMG_norm"] = (vals - mu) / sd
        else:
            datos.loc[mask, "EMG_norm"] = vals - mu

    return datos, stats


def validar_datos(datos: pd.DataFrame) -> bool:
    """Verifica que los datos normalizados sean válidos para extraer features."""
    for (s, r, g), grupo in datos.groupby(["sesion", "ronda", "gesto"]):
        sig = grupo["EMG_norm"].dropna().values
        if len(sig) >= WINDOW_SIZE:
            return True
    return False
