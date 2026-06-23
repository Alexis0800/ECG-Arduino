"""
Demo de inferencia EMG en tiempo real.

Requiere el Arduino con arduino/arduino.ino ya cargado y conectado.

Uso normal (modelo del pipeline):
    python demo/demo_tiempo_real.py --port COM4

Modo adaptación de sesión (recomendado):
    python demo/demo_tiempo_real.py --port COM4 --adaptar

  Con --adaptar el script graba ~5 s de cada gesto en vivo, entrena un
  k-NN sobre esos datos y lo usa para inferencia. Esto resuelve el
  problema de generalización entre sesiones (LOSO 44%).
"""

import argparse
import sys
import time
from collections import Counter, deque
from pathlib import Path

import joblib
import numpy as np
import serial
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import FS, GESTO_NAMES, STEP_SIZE, WINDOW_SIZE
from src.features import extraer_features, ventanas

MODELO_PATH = ROOT / "resultados" / "modelo_emg.pkl"
SCALER_PATH = ROOT / "resultados" / "scaler.pkl"
BAUD = 115200
VOTOS = 11
UMBRAL = 0.50


# ─────────────────────────────────────────────
# Utilidades de lectura serial
# ─────────────────────────────────────────────

def _leer_muestra(linea: str) -> float | None:
    partes = linea.strip().split(",")
    if len(partes) != 2:
        return None
    try:
        return float(partes[1])
    except ValueError:
        return None


def _recoger_muestras(ser: serial.Serial, segundos: float, mu: float, sd: float) -> np.ndarray:
    """Lee `segundos` s de señal normalizada del puerto serial."""
    n = int(FS * segundos)
    buf: list[float] = []
    while len(buf) < n:
        raw = _leer_muestra(ser.readline().decode("ascii", errors="ignore"))
        if raw is not None:
            buf.append((raw - mu) / sd)
    return np.array(buf, dtype=np.float32)


# ─────────────────────────────────────────────
# Fase 1 — Calibración de señal (μ, σ del ADC)
# ─────────────────────────────────────────────

def calibrar(ser: serial.Serial, segundos: int) -> tuple[float, float]:
    """Estima μ y σ del ADC con el brazo en reposo."""
    n_objetivo = int(FS * segundos)
    muestras: list[float] = []

    print(f"\n[CALIBRACIÓN] Mantén el brazo en reposo durante {segundos} s...")
    ser.readline()  # descarta encabezado "t_ms,emg_raw"

    while len(muestras) < n_objetivo:
        v = _leer_muestra(ser.readline().decode("ascii", errors="ignore"))
        if v is not None:
            muestras.append(v)
        print(f"\r  {(n_objetivo - len(muestras)) / FS:.1f} s restantes  ", end="", flush=True)

    mu = float(np.mean(muestras))
    sd = float(np.std(muestras)) or 1.0
    print(f"\r  μ = {mu:.1f}, σ = {sd:.2f}          \n")
    return mu, sd


# ─────────────────────────────────────────────
# Fase 2 (opcional) — Adaptación de sesión
# ─────────────────────────────────────────────

def adaptar_sesion(
    ser: serial.Serial,
    mu: float,
    sd: float,
    segundos_por_gesto: int = 5,
) -> tuple[SVC, StandardScaler]:
    """
    Graba muestras de cada gesto, entrena un SVM RBF de sesión y su scaler.

    Devuelve (modelo_sesion, scaler_sesion) listos para inferencia.
    """
    print("[ADAPTACIÓN] Grabará ~{} s de cada gesto.".format(segundos_por_gesto))
    print("  Mantén el gesto firme y sin moverte hasta que diga 'OK'.\n")

    X_partes: list[np.ndarray] = []
    y_partes: list[np.ndarray] = []

    for idx, nombre in enumerate(GESTO_NAMES):
        input(f"  → Prepárate para: {nombre.upper()}   [Enter para empezar]")
        print(f"  Grabando {nombre}...", end="", flush=True)

        senal = _recoger_muestras(ser, segundos_por_gesto, mu, sd)
        wins = ventanas(senal, WINDOW_SIZE, STEP_SIZE)
        if len(wins) == 0:
            print(" sin ventanas — saltando")
            continue

        feats = np.array([extraer_features(w) for w in wins], dtype=np.float32)
        X_partes.append(feats)
        y_partes.append(np.full(len(feats), idx, dtype=np.int32))
        print(f" {len(feats)} ventanas OK")

    X = np.vstack(X_partes)
    y = np.concatenate(y_partes)

    scaler_sesion = StandardScaler()
    X_s = scaler_sesion.fit_transform(X)

    # Validación cruzada para verificar calidad de la calibración
    svm_base = SVC(kernel="rbf", C=10, gamma="scale", probability=True)
    scores = cross_val_score(svm_base, X_s, y, cv=4, scoring="accuracy")
    print(f"\n  Calidad de calibración (CV-4): {scores.mean():.0%} ± {scores.std():.0%}")
    if scores.mean() < 0.75:
        print("  AVISO: calidad baja — repite la calibración con gestos más definidos")
        print("         y considera usar --seg-gesto 10 para más muestras.\n")
    else:
        print("  Calibración OK.\n")

    modelo_sesion = SVC(kernel="rbf", C=10, gamma="scale", probability=True)
    modelo_sesion.fit(X_s, y)

    print(f"  Modelo de sesión listo ({len(y)} ventanas, {len(np.unique(y))} gestos).\n")
    return modelo_sesion, scaler_sesion


# ─────────────────────────────────────────────
# Fase 3 — Inferencia en tiempo real
# ─────────────────────────────────────────────

def inferir(
    ser: serial.Serial,
    modelo,
    scaler,
    mu: float,
    sd: float,
    n_votos: int = VOTOS,
    umbral: float = UMBRAL,
    tiene_proba: bool = True,
) -> None:
    """Bucle principal de inferencia con voto mayoritario."""
    buffer: deque[float] = deque(maxlen=WINDOW_SIZE)
    votos: deque[int] = deque(maxlen=n_votos)
    contador = 0
    gesto_anterior: str | None = None

    print("[INFERENCIA] Realiza gestos con la mano. Ctrl+C para detener.\n")

    while True:
        raw = _leer_muestra(ser.readline().decode("ascii", errors="ignore"))
        if raw is None:
            continue

        buffer.append((raw - mu) / sd)
        contador += 1

        if len(buffer) < WINDOW_SIZE or contador % STEP_SIZE != 0:
            continue

        ventana = np.array(buffer, dtype=np.float32)
        feats = extraer_features(ventana).reshape(1, -1)
        feats_s = scaler.transform(feats)

        if tiene_proba:
            proba = modelo.predict_proba(feats_s)[0]
            confianza = float(proba.max())
            pred = int(proba.argmax())
            if confianza < umbral:
                continue
        else:
            pred = int(modelo.predict(feats_s)[0])
            confianza = 1.0

        votos.append(pred)

        if len(votos) == n_votos:
            gesto = GESTO_NAMES[Counter(votos).most_common(1)[0][0]]
            if gesto != gesto_anterior:
                ts = time.strftime("%H:%M:%S")
                sufijo = f"  ({confianza:.0%})" if tiene_proba else ""
                print(f"  [{ts}]  {gesto}{sufijo}")
                gesto_anterior = gesto


# ─────────────────────────────────────────────
# Entrada principal
# ─────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inferencia EMG en tiempo real con Arduino"
    )
    parser.add_argument("--port", required=True,
                        help="Puerto serial (ej: COM4, /dev/ttyUSB0)")
    parser.add_argument("--cal", type=int, default=5, metavar="S",
                        help="Segundos de calibración en reposo (default: 5)")
    parser.add_argument("--adaptar", action="store_true",
                        help="Graba cada gesto en vivo y entrena un k-NN de sesión")
    parser.add_argument("--seg-gesto", type=int, default=5, metavar="S",
                        help="Segundos por gesto en modo --adaptar (default: 5)")
    parser.add_argument("--votos", type=int, default=VOTOS,
                        help=f"Ventanas para voto mayoritario (default: {VOTOS})")
    parser.add_argument("--umbral", type=float, default=UMBRAL,
                        help=f"Confianza mínima 0–1, solo sin --adaptar (default: {UMBRAL})")
    args = parser.parse_args()

    if not args.adaptar:
        print("Cargando modelo XGBoost...")
        if not MODELO_PATH.exists() or not SCALER_PATH.exists():
            print("Error: falta modelo_emg.pkl / scaler.pkl en resultados/")
            print("  Ejecuta pipeline.py primero.")
            sys.exit(1)
        modelo = joblib.load(MODELO_PATH)
        scaler = joblib.load(SCALER_PATH)
        print(f"  {MODELO_PATH.name} cargado")
        tiene_proba = True
    else:
        modelo = scaler = None
        tiene_proba = True  # KNeighborsClassifier tiene predict_proba

    print(f"  Gestos: {', '.join(GESTO_NAMES)}")
    print(f"\nConectando a {args.port} @ {BAUD} baud...")

    try:
        with serial.Serial(args.port, BAUD, timeout=2) as ser:
            time.sleep(2)
            mu, sd = calibrar(ser, args.cal)

            if args.adaptar:
                modelo, scaler = adaptar_sesion(ser, mu, sd, args.seg_gesto)

            try:
                inferir(ser, modelo, scaler, mu, sd,
                        n_votos=args.votos,
                        umbral=args.umbral,
                        tiene_proba=tiene_proba)
            except KeyboardInterrupt:
                print("\n\nDetenido.")
    except serial.SerialException as e:
        print(f"\nError de puerto serial: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
