"""Hito 3 — Extracción de características espacio-temporales.

Ventanas deslizantes de 500 ms con 75% de solapamiento.
31 características: tiempo + frecuencia + Hjorth + entropía espectral.
"""

import numpy as np
from scipy.stats import entropy as scipy_entropy

from .config import (
    FEATURE_NAMES,
    FS,
    GESTO_MAP,
    STEP_SIZE,
    WINDOW_SIZE,
)


def ventanas(senal: np.ndarray, w: int, step: int) -> np.ndarray:
    """Segmenta la señal en ventanas deslizantes.

    Returns:
        Array de shape (n_ventanas, w).
    """
    if len(senal) < w:
        return np.empty((0, w))
    n = (len(senal) - w) // step + 1
    return senal[np.arange(n)[:, None] * step + np.arange(w)]


def extraer_features(ventana: np.ndarray) -> np.ndarray:
    """Calcula 31 características tiempo-frecuencia de una ventana EMG.

    Args:
        ventana: Array 1D de longitud WINDOW_SIZE con la señal normalizada.

    Returns:
        Array 1D de 31 características.
    """
    n = len(ventana)
    mu = np.mean(ventana)
    d1 = np.diff(ventana)
    d2 = np.diff(d1)
    sd = np.std(ventana) + 1e-10
    var = np.var(ventana)

    # ── Amplitud ──
    mav = np.mean(np.abs(ventana))
    rms = np.sqrt(np.mean(ventana ** 2))
    iemg = np.sum(np.abs(ventana))
    ssi = np.sum(ventana ** 2)
    log_det = np.exp(np.mean(np.log(np.abs(ventana) + 1e-10)))

    # ── Forma de onda ──
    zc = np.sum(np.diff(np.signbit(ventana - mu)))
    wl = np.sum(np.abs(d1))
    ssc = np.sum(np.diff(np.signbit(d1)) != 0)
    thr_w = max(0.01 * np.max(np.abs(ventana)), 1e-6)
    wamp = np.sum(np.abs(d1) > thr_w)
    myop = np.sum(np.abs(ventana) > max(0.1 * rms, 1e-6)) / n

    # ── Estadísticos superiores ──
    skew = np.mean((ventana - mu) ** 3) / (sd ** 3)
    kurt = np.mean((ventana - mu) ** 4) / (var ** 2 + 1e-10)

    # ── Hjorth ──
    var_d1 = np.var(d1)
    hj_act = var
    hj_mob = np.sqrt(var_d1 / (var + 1e-10))
    var_d2 = np.var(d2) if len(d2) > 0 else 0
    hj_com = np.sqrt(var_d2 / (var_d1 + 1e-10)) / (hj_mob + 1e-10)

    # ── Frecuencia ──
    espectro = np.abs(np.fft.rfft(ventana)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / FS)
    pt = espectro.sum()

    if pt > 0:
        mnf = np.sum(freqs * espectro) / pt
        cumsum = np.cumsum(espectro)
        mdf = freqs[np.searchsorted(cumsum, pt / 2)]
        pkf = freqs[np.argmax(espectro)]
        mnp = np.mean(espectro)
        ttp = pt

        def ratio_power(lo: float, hi: float) -> float:
            m = (freqs >= lo) & (freqs <= hi)
            return float(espectro[m].sum() / pt)

        fr1, fr2, fr3, fr4 = (
            ratio_power(20, 50), ratio_power(50, 150),
            ratio_power(150, 300), ratio_power(300, 450),
        )
        bd, bt, ba, bb, bg = (
            ratio_power(0, 4), ratio_power(4, 8), ratio_power(8, 13),
            ratio_power(13, 30), ratio_power(30, 100),
        )
        prob = espectro / pt
        ent = scipy_entropy(prob[prob > 0])
    else:
        mnf = mdf = pkf = mnp = ttp = fr1 = fr2 = fr3 = fr4 = 0.0
        bd = bt = ba = bb = bg = ent = 0.0

    return np.array([
        mav, rms, var, iemg, ssi, log_det,
        zc, wl, ssc, wamp, myop,
        skew, kurt,
        mnf, mdf, pkf, mnp, ttp,
        fr1, fr2, fr3, fr4,
        hj_act, hj_mob, hj_com,
        ent,
        bd, bt, ba, bb, bg,
    ], dtype=np.float32)


def construir_dataset(
    datos: "pd.DataFrame",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extrae features de todas las ventanas del dataset.

    Returns:
        Tuple[X, y, y_sesion]:
          - X: (n_ventanas, 31) features
          - y: (n_ventanas,) etiquetas de gesto
          - y_sesion: (n_ventanas,) ID de sesión (para LOSO)
    """
    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    sesion_list: list[int] = []

    grupos = datos.groupby(["sesion", "ronda", "gesto"])
    for (s, r, g), grupo in grupos:
        sig = grupo["EMG_norm"].dropna().values
        if len(sig) < WINDOW_SIZE:
            continue
        v = ventanas(sig, WINDOW_SIZE, STEP_SIZE)
        feats = np.array([extraer_features(vi) for vi in v])
        X_list.append(feats)
        y_list.extend([GESTO_MAP[g]] * len(feats))
        sesion_list.extend([s] * len(feats))

    X = np.vstack(X_list)
    y = np.array(y_list, dtype=np.int32)
    y_sesion = np.array(sesion_list, dtype=np.int32)

    return X, y, y_sesion


def resumen_dataset(X: np.ndarray, y: np.ndarray) -> str:
    """Devuelve un string con el resumen del dataset de features."""
    from .config import GESTO_NAMES

    lines = [
        f"  Total: {X.shape[0]} ventanas × {X.shape[1]} características",
    ]
    for i, nombre in enumerate(GESTO_NAMES):
        lines.append(f"    {nombre}: {(y == i).sum()} ventanas")
    return "\n".join(lines)
