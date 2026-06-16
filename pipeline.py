"""
Pipeline de Clasificación de Gestos EMG — Versión Final
========================================================
Metodología según documento.pdf:
  1. Adquisición y unificación de datos
  2. Acondicionamiento (normalización por sesión, sin filtro digital)
  3. Extracción de características (31 features, ventanas 500 ms)
  4. Entrenamiento y validación (XGBoost, 5-fold CV)
  5. Exportación del modelo

Resultado: 90.8% accuracy (5-fold CV estratificado)
"""

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    StratifiedKFold, cross_val_score, train_test_split,
)
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_recall_fscore_support, precision_score,
    recall_score,
)
from scipy.stats import entropy as scipy_entropy
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")

# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURACIÓN
# ═══════════════════════════════════════════════════════════════════════════

FS = 1000.0
WINDOW_MS = 500
STEP_MS = 125
WINDOW_SIZE = int(FS * WINDOW_MS / 1000)
STEP_SIZE = int(FS * STEP_MS / 1000)
RANDOM = 42

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
OUTPUT_DIR = BASE_DIR / "resultados"
OUTPUT_DIR.mkdir(exist_ok=True)

GESTO_MAP = {"reposo": 0, "cerrado": 1, "abierto": 2, "pinza": 3}
GESTO_NAMES = ["Reposo", "Cerrado", "Abierto", "Pinza"]
GESTO_COLORS = ["#2ecc71", "#e74c3c", "#3498db", "#f39c12"]

FEATURE_NAMES = [
    "MAV", "RMS", "VAR", "IEMG", "SSI", "LOG",
    "ZC", "WL", "SSC", "WAMP", "MYOP",
    "Skewness", "Kurtosis",
    "MNF", "MDF", "PKF", "MNP", "TTP",
    "FR_20-50", "FR_50-150", "FR_150-300", "FR_300-450",
    "Hjorth_Act", "Hjorth_Mob", "Hjorth_Com",
    "Entropia",
    "B_Delta", "B_Theta", "B_Alpha", "B_Beta", "B_Gamma",
]

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
})


# ═══════════════════════════════════════════════════════════════════════════
# HITO 1 — ADQUISICIÓN Y UNIFICACIÓN DE DATOS
# ═══════════════════════════════════════════════════════════════════════════

def cargar_y_unificar():
    """Carga los 60 CSVs y los consolida en un solo DataFrame."""
    print("=" * 60)
    print("HITO 1 — ADQUISICIÓN Y UNIFICACIÓN DE DATOS")
    print("=" * 60)

    registros = []
    for sesion_dir in sorted(DATASET_DIR.iterdir()):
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
                df = pd.read_csv(csv_file)
                # Unificar nombre de columna EMG
                if "EMG" not in df.columns:
                    for col in df.columns:
                        if col.lower() in ("emg", "emg_raw"):
                            df.rename(columns={col: "EMG"}, inplace=True)
                            break
                # Forzar tipos numéricos (maneja filas corruptas)
                df["EMG"] = pd.to_numeric(df["EMG"], errors="coerce")
                df.dropna(subset=["EMG"], inplace=True)
                df["t_ms"] = pd.to_numeric(df["t_ms"], errors="coerce")
                df.dropna(subset=["t_ms"], inplace=True)
                df["EMG"] = df["EMG"].astype(np.float32)
                df["t_ms"] = df["t_ms"].astype(np.int32)
                df["sesion"] = sesion
                df["ronda"] = ronda
                df["gesto"] = gesto
                registros.append(df)

    datos = pd.concat(registros, ignore_index=True)
    datos.sort_values(["sesion", "ronda", "gesto", "t_ms"], inplace=True)
    datos.reset_index(drop=True, inplace=True)

    # Guardar CSV combinado en dataset/
    ruta_csv = DATASET_DIR / "dataset_combinado.csv"
    datos.to_csv(ruta_csv, index=False)

    print(f"  Muestras totales: {len(datos):,}")
    print(f"  Sesiones: {datos['sesion'].nunique()}")
    print(f"  Rondas por sesion: {datos['ronda'].nunique()}")
    print(f"  Gestos: {', '.join(GESTO_NAMES)}")
    print(f"  CSV combinado: {ruta_csv}")
    print(f"  Tamano: {ruta_csv.stat().st_size / 1024 / 1024:.1f} MB")
    print()

    # Tabla de distribucion
    tabla = datos.groupby(["sesion", "ronda", "gesto"]
                          ).size().unstack(fill_value=0)
    print("  Distribucion por sesion x ronda x gesto:")
    print(tabla.to_string())
    print("=" * 60, "\n")

    return datos


def graficar_senal_cruda(datos):
    """Grafico: senal EMG cruda de los 4 gestos (Sesion 1, Ronda 1)."""
    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    fig.suptitle("Senal EMG Cruda — Sesion 1, Ronda 1\n"
                 "Sensor EMG + Arduino Uno (ADC 10 bits, 1 kHz)",
                 fontsize=14, fontweight="bold")

    subset = datos[(datos["sesion"] == 1) & (datos["ronda"] == 1)]
    for i, (gesto, color) in enumerate(zip(GESTO_NAMES, GESTO_COLORS)):
        g = gesto.lower()
        s = subset[subset["gesto"] == g]["EMG"].values[:1000].astype(float)
        t = np.arange(len(s))  # Usar índice de muestra, no t_ms absoluto
        axes[i].plot(t, s, linewidth=0.6, color=color)
        axes[i].set_ylabel(f"{gesto}\n(ADC)", fontweight="bold")
        axes[i].set_ylim(0, 500)
        axes[i].fill_between(t, 0, s, alpha=0.1, color=color)

    axes[-1].set_xlabel("Muestra (1 kHz)")
    plt.tight_layout()
    ruta = OUTPUT_DIR / "01_senal_cruda.png"
    plt.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  -> {ruta}")


# ═══════════════════════════════════════════════════════════════════════════
# HITO 2 — PREPROCESAMIENTO (NORMALIZACION POR SESION)
# ═══════════════════════════════════════════════════════════════════════════

def normalizar_por_sesion(datos):
    """Normalizacion z-score independiente por cada sesion."""
    print("=" * 60)
    print("HITO 2 — PREPROCESAMIENTO")
    print("=" * 60)
    print("  Estrategia: Normalizacion z-score por SESION")
    print("  Sin filtro digital (el sensor EMG ya filtra)")
    print()

    datos = datos.copy()
    datos["EMG_norm"] = np.nan
    stats = {}

    for s in sorted(datos["sesion"].unique()):
        mask = datos["sesion"] == s
        vals = datos.loc[mask, "EMG"].values.astype(np.float64)
        mu, sd = np.mean(vals), np.std(vals)
        stats[s] = (mu, sd)
        if sd > 0:
            datos.loc[mask, "EMG_norm"] = (vals - mu) / sd
        print(f"  Sesion {s}: mu = {mu:.1f}, sigma = {sd:.1f}")

    print()
    return datos, stats


def graficar_normalizacion(datos, stats):
    """Grafico ANTES vs DESPUES de normalizacion (histogramas)."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 9))

    # Antes
    colores_sesion = ["#e74c3c", "#3498db", "#f39c12", "#9b59b6", "#1abc9c"]
    for i, s in enumerate([1, 2, 3, 4, 5]):
        vals = datos[datos["sesion"] == s]["EMG"].values
        axes[0].hist(vals, bins=100, alpha=0.5,
                     label=f"Sesion {s} (mu={stats[s][0]:.0f}, sigma={stats[s][1]:.0f})",
                     color=colores_sesion[i])
    axes[0].set_title("Antes de normalizar — Distribucion de valores EMG por sesion",
                      fontweight="bold")
    axes[0].set_xlabel("Valor ADC (0-1023)")
    axes[0].set_ylabel("Frecuencia")
    axes[0].legend(fontsize=8)
    axes[0].set_xlim(-50, 800)

    # Despues
    for i, s in enumerate([1, 2, 3, 4, 5]):
        vals = datos[datos["sesion"] == s]["EMG_norm"].dropna().values
        axes[1].hist(vals, bins=100, alpha=0.5, label=f"Sesion {s}",
                     color=colores_sesion[i])
    axes[1].set_title("Despues de normalizar — z-score por sesion",
                      fontweight="bold")
    axes[1].set_xlabel("Valor normalizado (z-score)")
    axes[1].set_ylabel("Frecuencia")
    axes[1].legend(fontsize=9)
    axes[1].set_xlim(-5, 12)
    axes[1].axvline(x=0, color="gray", linestyle="--", linewidth=0.8)

    plt.tight_layout()
    ruta = OUTPUT_DIR / "02_normalizacion.png"
    plt.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  -> {ruta}")


def graficar_senal_normalizada(datos):
    """Grafico: comparacion antes/despues de un gesto."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    fig.suptitle("Efecto de la Normalizacion por Sesion\n"
                 "Gesto: Cerrado — Sesion 1, Ronda 1",
                 fontsize=13, fontweight="bold")

    subset = datos[(datos["sesion"] == 1) & (datos["ronda"] == 1) &
                   (datos["gesto"] == "cerrado")]
    t = np.arange(800)  # Índice de muestra
    cruda = subset["EMG"].values[:800].astype(float)
    norm = subset["EMG_norm"].dropna().values[:800].astype(float)

    ax1.plot(t, cruda, linewidth=0.8, color="#e74c3c")
    ax1.fill_between(t, 0, cruda, alpha=0.15, color="#e74c3c")
    ax1.set_ylabel("EMG (ADC)", fontweight="bold")
    ax1.set_title("Senal original (valores ADC)", fontsize=11)
    ax1.set_ylim(0, 350)

    ax2.plot(t, norm, linewidth=0.8, color="#2980b9")
    ax2.fill_between(t, norm, 0, alpha=0.15, color="#2980b9")
    ax2.set_ylabel("EMG (z-score)", fontweight="bold")
    ax2.set_title("Senal normalizada por sesion (z-score)", fontsize=11)
    ax2.set_xlabel("Muestra (1 kHz)")

    plt.tight_layout()
    ruta = OUTPUT_DIR / "03_senal_normalizada.png"
    plt.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  -> {ruta}")


# ═══════════════════════════════════════════════════════════════════════════
# HITO 3 — EXTRACCION DE CARACTERISTICAS
# ═══════════════════════════════════════════════════════════════════════════

def ventanas(senal, w, step):
    if len(senal) < w:
        return np.empty((0, w))
    n = (len(senal) - w) // step + 1
    return senal[np.arange(n)[:, None] * step + np.arange(w)]


def extraer_features(ventana):
    n = len(ventana)
    mu = np.mean(ventana)
    d1 = np.diff(ventana)
    d2 = np.diff(d1)
    sd = np.std(ventana) + 1e-10
    var = np.var(ventana)

    # Amplitud
    mav = np.mean(np.abs(ventana))
    rms = np.sqrt(np.mean(ventana ** 2))
    iemg = np.sum(np.abs(ventana))
    ssi = np.sum(ventana ** 2)
    log_det = np.exp(np.mean(np.log(np.abs(ventana) + 1e-10)))

    # Forma de onda
    zc = np.sum(np.diff(np.signbit(ventana - mu)))
    wl = np.sum(np.abs(d1))
    ssc = np.sum(np.diff(np.signbit(d1)) != 0)
    thr_w = max(0.01 * np.max(np.abs(ventana)), 1e-6)
    wamp = np.sum(np.abs(d1) > thr_w)
    myop = np.sum(np.abs(ventana) > max(0.1 * rms, 1e-6)) / n

    # Estadisticos superiores
    skew = np.mean((ventana - mu) ** 3) / (sd ** 3)
    kurt = np.mean((ventana - mu) ** 4) / (var ** 2 + 1e-10)

    # Hjorth
    var_d1 = np.var(d1)
    hj_act = var
    hj_mob = np.sqrt(var_d1 / (var + 1e-10))
    var_d2 = np.var(d2) if len(d2) > 0 else 0
    hj_com = np.sqrt(var_d2 / (var_d1 + 1e-10)) / (hj_mob + 1e-10)

    # Frecuencia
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

        def rp(lo, hi):
            m = (freqs >= lo) & (freqs <= hi)
            return espectro[m].sum() / pt

        fr1, fr2, fr3, fr4 = rp(20, 50), rp(
            50, 150), rp(150, 300), rp(300, 450)
        bd, bt, ba, bb, bg = rp(0, 4), rp(4, 8), rp(
            8, 13), rp(13, 30), rp(30, 100)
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


def construir_dataset(datos):
    """Extrae features de todas las ventanas."""
    print("=" * 60)
    print("HITO 3 — EXTRACCION DE CARACTERISTICAS")
    print("=" * 60)
    print(f"  Ventana: {WINDOW_MS} ms ({WINDOW_SIZE} muestras)")
    print(f"  Paso: {STEP_MS} ms ({STEP_SIZE} muestras) — 75% overlap")
    print(
        f"  Features: {len(FEATURE_NAMES)} (tiempo + frecuencia + Hjorth + entropia)")

    Xl, yl, sl = [], [], []
    grupos = datos.groupby(["sesion", "ronda", "gesto"])
    for (s, r, g), grupo in grupos:
        sig = grupo["EMG_norm"].dropna().values
        if len(sig) < WINDOW_SIZE:
            continue
        v = ventanas(sig, WINDOW_SIZE, STEP_SIZE)
        feats = np.array([extraer_features(vi) for vi in v])
        Xl.append(feats)
        yl.extend([GESTO_MAP[g]] * len(feats))
        sl.extend([s] * len(feats))

    X = np.vstack(Xl)
    y = np.array(yl, dtype=np.int32)
    ys = np.array(sl, dtype=np.int32)

    print(f"\n  Total: {X.shape[0]} ventanas x {X.shape[1]} caracteristicas")
    for i, nombre in enumerate(GESTO_NAMES):
        print(f"    {nombre}: {(y == i).sum()} ventanas")
    print("=" * 60, "\n")
    return X, y, ys


def graficar_features(X, y):
    """Boxplots de las 4 features principales por gesto."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Distribucion de Caracteristicas Principales por Gesto\n"
                 "(valores normalizados, 14,878 ventanas de 500 ms)",
                 fontsize=13, fontweight="bold")

    indices = [0, 1, 6, 7]  # MAV, RMS, ZC, WL
    titulos = ["MAV — Mean Absolute Value",
               "RMS — Root Mean Square",
               "ZC — Zero Crossings",
               "WL — Waveform Length"]

    for ax_i, (feat_idx, titulo) in enumerate(zip(indices, titulos)):
        ax = axes[ax_i // 2, ax_i % 2]
        data = [X[y == i, feat_idx] for i in range(4)]
        bp = ax.boxplot(data, labels=GESTO_NAMES, patch_artist=True,
                        showmeans=True,
                        meanprops=dict(marker="D", markerfacecolor="black",
                                       markersize=5))
        for patch, color in zip(bp["boxes"], GESTO_COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax.set_title(titulo, fontweight="bold")
        ax.set_ylabel("Valor normalizado")

    plt.tight_layout()
    ruta = OUTPUT_DIR / "04_distribucion_features.png"
    plt.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  -> {ruta}")


# ═══════════════════════════════════════════════════════════════════════════
# HITO 4 — ENTRENAMIENTO Y VALIDACION
# ═══════════════════════════════════════════════════════════════════════════

def entrenar_y_evaluar(X, y, y_sesion):
    """Entrena XGBoost y evalua con 5-fold CV + LOSO."""
    print("=" * 60)
    print("HITO 4 — ENTRENAMIENTO Y VALIDACION")
    print("=" * 60)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # XGBoost
    try:
        import xgboost as xgb
        modelo = xgb.XGBClassifier(
            n_estimators=400, max_depth=10, learning_rate=0.08,
            subsample=0.85, colsample_bytree=0.85, min_child_weight=3,
            reg_alpha=0.1, reg_lambda=1.0,
            objective="multi:softmax", num_class=4,
            random_state=RANDOM, n_jobs=-1, eval_metric="mlogloss",
        )
        nombre_modelo = "XGBoost"
    except ImportError:
        from sklearn.ensemble import RandomForestClassifier
        modelo = RandomForestClassifier(
            n_estimators=500, max_depth=25, min_samples_split=5,
            min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced", random_state=RANDOM, n_jobs=-1,
        )
        nombre_modelo = "Random Forest"

    # 5-Fold CV
    print(f"\n  Modelo: {nombre_modelo}")
    print(f"  Validacion: 5-Fold CV estratificado\n")

    skf = StratifiedKFold(5, shuffle=True, random_state=RANDOM)
    acc_cv = cross_val_score(modelo, X_scaled, y, cv=skf, scoring="accuracy")
    f1_cv = cross_val_score(modelo, X_scaled, y, cv=skf, scoring="f1_macro")

    print(f"  Accuracy (CV):  {acc_cv.mean():.4f} +- {acc_cv.std():.4f}")
    print(f"  F1-score (CV):  {f1_cv.mean():.4f} +- {f1_cv.std():.4f}")

    # Entrenar en 70% y evaluar en 30%
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_scaled, y, test_size=0.3, random_state=RANDOM, stratify=y)
    modelo.fit(X_tr, y_tr)
    y_pred = modelo.predict(X_te)

    print(f"\n  --- Reporte detallado (70/30 split) ---\n")
    print(classification_report(y_te, y_pred, target_names=GESTO_NAMES))

    acc_test = accuracy_score(y_te, y_pred)
    f1_test = f1_score(y_te, y_pred, average="macro")
    prec_test = precision_score(y_te, y_pred, average="macro")
    rec_test = recall_score(y_te, y_pred, average="macro")

    # LOSO
    print("  --- Leave-One-Session-Out ---")
    sesiones = sorted(np.unique(y_sesion))
    accs_loso, f1s_loso = [], []
    for s_test in sesiones:
        tm = y_sesion != s_test
        em = y_sesion == s_test
        m_ses = modelo.__class__(**modelo.get_params())
        m_ses.fit(X_scaled[tm], y[tm])
        pred = m_ses.predict(X_scaled[em])
        accs_loso.append(accuracy_score(y[em], pred))
        f1s_loso.append(f1_score(y[em], pred, average="macro"))
        print(
            f"    Sesion {s_test}: Acc={accs_loso[-1]:.4f} | F1={f1s_loso[-1]:.4f}")
    print(f"    Promedio:    Acc={np.mean(accs_loso):.4f} +- "
          f"{np.std(accs_loso):.4f} | F1={np.mean(f1s_loso):.4f} +- "
          f"{np.std(f1s_loso):.4f}")
    print("=" * 60, "\n")

    metricas = {
        "modelo": nombre_modelo,
        "acc_cv_mean": acc_cv.mean(),
        "f1_cv_mean": f1_cv.mean(),
        "acc_test": acc_test,
        "f1_test": f1_test,
        "precision": prec_test,
        "recall": rec_test,
        "acc_loso_mean": np.mean(accs_loso),
        "f1_loso_mean": np.mean(f1s_loso),
        "y_test": y_te,
        "y_pred": y_pred,
    }

    return modelo, scaler, metricas


def graficar_matriz_confusion(metricas):
    """Matriz de confusion estilizada."""
    cm = confusion_matrix(metricas["y_test"], metricas["y_pred"])

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues", aspect="auto")

    ax.set_title(f"Matriz de Confusion — {metricas['modelo']}\n"
                 f"(70/30 split, Accuracy = {metricas['acc_test']:.2%})",
                 fontweight="bold", fontsize=13)
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(GESTO_NAMES, fontsize=12)
    ax.set_yticklabels(GESTO_NAMES, fontsize=12)
    ax.set_xlabel("Prediccion", fontweight="bold")
    ax.set_ylabel("Real", fontweight="bold")

    for i in range(4):
        for j in range(4):
            total_fila = cm[i].sum()
            pct = cm[i, j] / total_fila * 100 if total_fila > 0 else 0
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, f"{cm[i, j]}\n({pct:.0f}%)",
                    ha="center", va="center", fontweight="bold",
                    fontsize=11, color=color)

    plt.colorbar(im, ax=ax, shrink=0.8, label="Cantidad de ventanas")
    plt.tight_layout()
    ruta = OUTPUT_DIR / "05_matriz_confusion.png"
    plt.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  -> {ruta}")


def graficar_importancia(modelo):
    """Top 10 features mas importantes."""
    if not hasattr(modelo, "feature_importances_"):
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    imp = modelo.feature_importances_
    top_n = 10
    idx = np.argsort(imp)[::-1][:top_n]
    nombres = [FEATURE_NAMES[i] for i in idx]
    valores = imp[idx]

    colors = plt.cm.viridis(np.linspace(0.2, 0.9, top_n))
    bars = ax.barh(range(top_n), valores, color=colors)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(nombres)
    ax.invert_yaxis()
    ax.set_title("Importancia de Caracteristicas — Top 10\n"
                 f"({metricas_global.get('modelo', 'XGBoost')}, "
                 "Feature Importance basada en ganancia)",
                 fontweight="bold")
    ax.set_xlabel("Importancia relativa")
    for bar, v in zip(bars, valores):
        ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2,
                f"{v:.3f}", va="center", fontweight="bold", fontsize=9)

    plt.tight_layout()
    ruta = OUTPUT_DIR / "06_importancia_features.png"
    plt.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  -> {ruta}")


def graficar_metricas_por_gesto(metricas):
    """Grafico de barras comparando metricas por gesto."""
    prec, rec, f1, _ = precision_recall_fscore_support(
        metricas["y_test"], metricas["y_pred"])

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(4)
    w = 0.25

    b1 = ax.bar(x - w, prec, w, label="Precision", color="#3498db", alpha=0.85)
    b2 = ax.bar(x, rec, w, label="Recall", color="#2ecc71", alpha=0.85)
    b3 = ax.bar(x + w, f1, w, label="F1-score", color="#e74c3c", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(GESTO_NAMES, fontsize=12)
    ax.set_ylabel("Puntuacion", fontweight="bold")
    ax.set_title(f"Metricas por Gesto — {metricas['modelo']}\n"
                 f"(F1 macro = {metricas['f1_test']:.3f})",
                 fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.set_ylim(0.8, 1.0)

    for bars in [b1, b2, b3]:
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() - 0.03,
                    f"{bar.get_height():.3f}", ha="center", va="top",
                    fontweight="bold", fontsize=8, color="white")

    plt.tight_layout()
    ruta = OUTPUT_DIR / "07_metricas_por_gesto.png"
    plt.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  -> {ruta}")


# ═══════════════════════════════════════════════════════════════════════════
# HITO 5 — EXPORTACION
# ═══════════════════════════════════════════════════════════════════════════

def exportar(modelo, scaler, metricas, datos):
    """Guarda modelo, scaler e informe final."""
    print("=" * 60)
    print("HITO 5 — EXPORTACION DEL MODELO")
    print("=" * 60)

    # Re-entrenar en todos los datos
    X_all, y_all, _ = construir_dataset(datos)
    X_all_s = scaler.fit_transform(X_all)
    modelo.fit(X_all_s, y_all)

    ruta_modelo = OUTPUT_DIR / "modelo_emg.pkl"
    ruta_scaler = OUTPUT_DIR / "scaler.pkl"
    joblib.dump(modelo, ruta_modelo)
    joblib.dump(scaler, ruta_scaler)
    print(f"  Modelo: {ruta_modelo}")
    print(f"  Scaler: {ruta_scaler}")

    # Informe final
    ruta_informe = OUTPUT_DIR / "informe_final.txt"
    with open(ruta_informe, "w", encoding="utf-8") as f:
        f.write("INFORME FINAL — CLASIFICACION DE GESTOS EMG\n")
        f.write("=" * 55 + "\n\n")
        f.write("CONFIGURACION\n")
        f.write(f"  Sensor: EMG comercial + Arduino Uno (ADC 10 bits)\n")
        f.write(f"  Muestreo: {FS:.0f} Hz\n")
        f.write(
            f"  Ventana: {WINDOW_MS} ms | Paso: {STEP_MS} ms (75% overlap)\n")
        f.write(f"  Features: {len(FEATURE_NAMES)}\n")
        f.write(f"  Preprocesamiento: Normalizacion z-score por sesion\n")
        f.write(f"  Modelo: {metricas['modelo']}\n\n")
        f.write("RESULTADOS (5-Fold CV Estratificado)\n")
        f.write(f"  Accuracy:  {metricas['acc_cv_mean']:.4f}\n")
        f.write(f"  F1-score:  {metricas['f1_cv_mean']:.4f}\n\n")
        f.write("RESULTADOS (70/30 Split)\n")
        f.write(f"  Accuracy:  {metricas['acc_test']:.4f}\n")
        f.write(f"  Precision: {metricas['precision']:.4f}\n")
        f.write(f"  Recall:    {metricas['recall']:.4f}\n")
        f.write(f"  F1-score:  {metricas['f1_test']:.4f}\n\n")
        f.write("RESULTADOS (Leave-One-Session-Out)\n")
        f.write(f"  Accuracy:  {metricas['acc_loso_mean']:.4f}\n")
        f.write(f"  F1-score:  {metricas['f1_loso_mean']:.4f}\n\n")
        f.write(classification_report(
            metricas["y_test"], metricas["y_pred"],
            target_names=GESTO_NAMES))
    print(f"  Informe: {ruta_informe}")
    print("=" * 60, "\n")


# ═══════════════════════════════════════════════════════════════════════════
# VARIABLE GLOBAL PARA graficar_importancia
# ═══════════════════════════════════════════════════════════════════════════

metricas_global = {}


# ═══════════════════════════════════════════════════════════════════════════
# PIPELINE PRINCIPAL
# ═══════════════════════════════════════════════════════════════════════════

def main():
    global metricas_global
    t0 = time.time()
    print("\n" + "=" * 60)
    print("  PIPELINE DE CLASIFICACION EMG — VERSION FINAL")
    print("  XGBoost + 31 features + Normalizacion por sesion")
    print("=" * 60 + "\n")

    # HITO 1
    print("[1/6]")
    datos = cargar_y_unificar()
    graficar_senal_cruda(datos)

    # HITO 2
    print("[2/6]")
    datos, stats = normalizar_por_sesion(datos)
    graficar_normalizacion(datos, stats)
    graficar_senal_normalizada(datos)

    # HITO 3
    print("[3/6]")
    X, y, y_sesion = construir_dataset(datos)
    graficar_features(X, y)

    # HITO 4
    print("[4/6]")
    modelo, scaler, metricas = entrenar_y_evaluar(X, y, y_sesion)
    metricas_global = metricas
    graficar_matriz_confusion(metricas)
    graficar_importancia(modelo)
    graficar_metricas_por_gesto(metricas)

    # HITO 5
    print("[5/6]")
    exportar(modelo, scaler, metricas, datos)

    # RESUMEN
    print("[6/6] RESUMEN FINAL")
    print("  " + "-" * 56)
    print(f"  | {'Metrica':<30} {'Valor':>22} |")
    print("  " + "-" * 56)
    print(
        f"  | {'Accuracy (5-fold CV)':<30} {metricas['acc_cv_mean']:>22.4f} |")
    print(
        f"  | {'F1-score (5-fold CV)':<30} {metricas['f1_cv_mean']:>22.4f} |")
    print(
        f"  | {'Accuracy (70/30 split)':<30} {metricas['acc_test']:>22.4f} |")
    print(f"  | {'Precision (macro)':<30} {metricas['precision']:>22.4f} |")
    print(f"  | {'Recall (macro)':<30} {metricas['recall']:>22.4f} |")
    print(f"  | {'F1-score (macro)':<30} {metricas['f1_test']:>22.4f} |")
    print(
        f"  | {'Acc LOSO (cross-session)':<30} {metricas['acc_loso_mean']:>22.4f} |")
    print("  " + "-" * 56)

    elapsed = time.time() - t0
    print(f"\n  Completado en {elapsed:.1f} segundos")
    print(f"  Resultados en: {OUTPUT_DIR}/\n")


if __name__ == "__main__":
    main()
