"""Gráficos para el informe — todos en alta resolución (200 DPI)."""

from .config import (
    FEATURE_NAMES,
    GESTO_COLORS,
    GESTO_NAMES,
    OUTPUT_DIR,
    WINDOW_MS,
)
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")


# Estilo global
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
})


def senal_cruda(datos: pd.DataFrame) -> None:
    """01 — Señal EMG cruda de los 4 gestos (Sesión 1, Ronda 1)."""
    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    fig.suptitle(
        "Señal EMG Cruda — Sesión 1, Ronda 1\n"
        "Sensor EMG + Arduino Uno (ADC 10 bits, 1 kHz)",
        fontsize=14, fontweight="bold",
    )

    subset = datos[(datos["sesion"] == 1) & (datos["ronda"] == 1)]
    for i, (gesto, color) in enumerate(zip(GESTO_NAMES, GESTO_COLORS)):
        g = gesto.lower()
        s = subset[subset["gesto"] == g]["EMG"].values[:1000].astype(float)
        t = np.arange(len(s))
        axes[i].plot(t, s, linewidth=0.6, color=color)
        axes[i].set_ylabel(f"{gesto}\n(ADC)", fontweight="bold")
        axes[i].set_ylim(0, 500)
        axes[i].fill_between(t, 0, s, alpha=0.1, color=color)

    axes[-1].set_xlabel("Muestra (1 kHz)")
    plt.tight_layout()
    _guardar("01_senal_cruda.png")


def normalizacion(datos: pd.DataFrame, stats: dict) -> None:
    """02 — Histogramas ANTES vs DESPUÉS de normalización."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 9))
    colores_sesion = ["#e74c3c", "#3498db", "#f39c12", "#9b59b6", "#1abc9c"]

    # ── Antes ──
    for i, s in enumerate([1, 2, 3, 4, 5]):
        vals = datos[datos["sesion"] == s]["EMG"].values
        mu_s, sd_s = stats[s]
        axes[0].hist(vals, bins=100, alpha=0.5, color=colores_sesion[i],
                     label=f"Sesión {s} (μ={mu_s:.0f}, σ={sd_s:.0f})")
    axes[0].set_title(
        "Antes de normalizar — Distribución de valores EMG por sesión",
        fontweight="bold",
    )
    axes[0].set_xlabel("Valor ADC (0–1023)")
    axes[0].set_ylabel("Frecuencia")
    axes[0].legend(fontsize=8)
    axes[0].set_xlim(-50, 800)

    # ── Después ──
    for i, s in enumerate([1, 2, 3, 4, 5]):
        vals = datos[datos["sesion"] == s]["EMG_norm"].dropna().values
        axes[1].hist(vals, bins=100, alpha=0.5,
                     label=f"Sesión {s}", color=colores_sesion[i])
    axes[1].set_title(
        "Después de normalizar — z-score por sesión",
        fontweight="bold",
    )
    axes[1].set_xlabel("Valor normalizado (z-score)")
    axes[1].set_ylabel("Frecuencia")
    axes[1].legend(fontsize=9)
    axes[1].set_xlim(-5, 12)
    axes[1].axvline(x=0, color="gray", linestyle="--", linewidth=0.8)

    plt.tight_layout()
    _guardar("02_normalizacion.png")


def senal_normalizada(datos: pd.DataFrame) -> None:
    """03 — Comparación antes/después de un gesto (Cerrado, Sesión 1)."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    fig.suptitle(
        "Efecto de la Normalización por Sesión\n"
        "Gesto: Cerrado — Sesión 1, Ronda 1",
        fontsize=13, fontweight="bold",
    )

    subset = datos[
        (datos["sesion"] == 1) & (datos["ronda"] == 1) &
        (datos["gesto"] == "cerrado")
    ]
    t = np.arange(800)
    cruda = subset["EMG"].values[:800].astype(float)
    norm = subset["EMG_norm"].dropna().values[:800].astype(float)

    ax1.plot(t, cruda, linewidth=0.8, color="#e74c3c")
    ax1.fill_between(t, 0, cruda, alpha=0.15, color="#e74c3c")
    ax1.set_ylabel("EMG (ADC)", fontweight="bold")
    ax1.set_title("Señal original (valores ADC)", fontsize=11)
    ax1.set_ylim(0, 350)

    ax2.plot(t, norm, linewidth=0.8, color="#2980b9")
    ax2.fill_between(t, norm, 0, alpha=0.15, color="#2980b9")
    ax2.set_ylabel("EMG (z-score)", fontweight="bold")
    ax2.set_title("Señal normalizada por sesión (z-score)", fontsize=11)
    ax2.set_xlabel("Muestra (1 kHz)")

    plt.tight_layout()
    _guardar("03_senal_normalizada.png")


def distribucion_features(X: np.ndarray, y: np.ndarray) -> None:
    """04 — Boxplots de las 4 features principales por gesto."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(
        "Distribución de Características Principales por Gesto\n"
        f"(valores normalizados, {len(y):,} ventanas de {WINDOW_MS} ms)",
        fontsize=13, fontweight="bold",
    )

    indices = [0, 1, 6, 7]  # MAV, RMS, ZC, WL
    titulos = [
        "MAV — Mean Absolute Value",
        "RMS — Root Mean Square",
        "ZC — Zero Crossings",
        "WL — Waveform Length",
    ]

    for ax_i, (feat_idx, titulo) in enumerate(zip(indices, titulos)):
        ax = axes[ax_i // 2, ax_i % 2]
        data = [X[y == i, feat_idx] for i in range(4)]
        bp = ax.boxplot(
            data, tick_labels=GESTO_NAMES, patch_artist=True,
            showmeans=True,
            meanprops={"marker": "D",
                       "markerfacecolor": "black", "markersize": 5},
        )
        for patch, color in zip(bp["boxes"], GESTO_COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax.set_title(titulo, fontweight="bold")
        ax.set_ylabel("Valor normalizado")

    plt.tight_layout()
    _guardar("04_distribucion_features.png")


def matriz_confusion(metricas: dict) -> None:
    """05 — Matriz de confusión con porcentajes."""
    cm = confusion_matrix(metricas["y_test"], metricas["y_pred"])

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.set_title(
        f"Matriz de Confusión — {metricas['modelo']}\n"
        f"(70/30 split, Accuracy = {metricas['acc_test']:.2%})",
        fontweight="bold", fontsize=13,
    )
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(GESTO_NAMES, fontsize=12)
    ax.set_yticklabels(GESTO_NAMES, fontsize=12)
    ax.set_xlabel("Predicción", fontweight="bold")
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
    _guardar("05_matriz_confusion.png")


def importancia_features(modelo) -> None:
    """06 — Top 10 características más importantes."""
    if not hasattr(modelo, "feature_importances_"):
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    imp = modelo.feature_importances_
    top_n = min(10, len(imp))
    idx = np.argsort(imp)[::-1][:top_n]
    nombres = [FEATURE_NAMES[i] for i in idx]
    valores = imp[idx]

    colors = plt.cm.viridis(np.linspace(0.2, 0.9, top_n))
    bars = ax.barh(range(top_n), valores, color=colors)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(nombres)
    ax.invert_yaxis()
    ax.set_title(
        "Importancia de Características — Top 10\n"
        "(XGBoost, Feature Importance basada en ganancia)",
        fontweight="bold",
    )
    ax.set_xlabel("Importancia relativa")
    for bar, v in zip(bars, valores):
        ax.text(bar.get_width() + 0.003,
                bar.get_y() + bar.get_height() / 2,
                f"{v:.3f}", va="center", fontweight="bold", fontsize=9)

    plt.tight_layout()
    _guardar("06_importancia_features.png")


def metricas_por_gesto(metricas: dict) -> None:
    """07 — Barras de Precision, Recall y F1 por gesto."""
    prec, rec, f1, _ = precision_recall_fscore_support(
        metricas["y_test"], metricas["y_pred"],
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(4)
    w = 0.25

    b1 = ax.bar(x - w, prec, w, label="Precision",
                color="#3498db", alpha=0.85)
    b2 = ax.bar(x, rec, w, label="Recall",
                color="#2ecc71", alpha=0.85)
    b3 = ax.bar(x + w, f1, w, label="F1-score",
                color="#e74c3c", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(GESTO_NAMES, fontsize=12)
    ax.set_ylabel("Puntuación", fontweight="bold")
    ax.set_title(
        f"Métricas por Gesto — {metricas['modelo']}\n"
        f"(F1 macro = {metricas['f1_test']:.3f})",
        fontweight="bold",
    )
    ax.legend(loc="lower right", fontsize=10)
    ax.set_ylim(0.8, 1.0)

    for bars in [b1, b2, b3]:
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() - 0.03,
                    f"{bar.get_height():.3f}",
                    ha="center", va="top", fontweight="bold",
                    fontsize=8, color="white")

    plt.tight_layout()
    _guardar("07_metricas_por_gesto.png")


def pipeline_inferencia() -> None:
    """08 — Dashboard de artefactos exportados en el Hito 5."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")
    fig.patch.set_facecolor("#f8f9fa")
    ax.set_facecolor("#f8f9fa")

    ax.text(6, 5.5, "Artefactos exportados  —  resultados/", ha="center",
            fontsize=14, fontweight="bold", color="#2c3e50")

    # ── 3 Tarjetas de artefactos ──
    tarjetas = [
        (1.0, 2.0, 3.0, 3.0, "modelo_emg.pkl",
         "XGBoost Classifier", "400 estimadores\nmax_depth=10\nlearning_rate=0.08",
         "#e74c3c"),
        (4.5, 2.0, 3.0, 3.0, "scaler.pkl",
         "StandardScaler", "31 features\nz-score fit\nsobre 100% datos",
         "#f39c12"),
        (8.0, 2.0, 3.0, 3.0, "informe_final.txt",
         "Reporte de metricas", "Accuracy CV: 90.5%\nF1-score: 90.5%\nLOSO: 44.6%",
         "#3498db"),
    ]

    for x, y, w, h, nombre, tipo, detalles, color in tarjetas:
        # Sombra
        shadow = FancyBboxPatch(
            (x + 0.08, y - 0.08), w, h,
            boxstyle="round,pad=0.15",
            facecolor="#d5d8dc", edgecolor="none", alpha=0.5,
        )
        ax.add_patch(shadow)

        # Tarjeta
        card = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.15",
            facecolor="white", edgecolor="#bdc3c7", linewidth=1.5,
        )
        ax.add_patch(card)

        # Barra superior de color
        bar = FancyBboxPatch(
            (x + 0.15, y + h - 0.55), w - 0.3, 0.4,
            boxstyle="round,pad=0.08",
            facecolor=color, edgecolor="none", alpha=0.85,
        )
        ax.add_patch(bar)

        # Nombre del archivo
        ax.text(x + w / 2, y + h - 0.35, nombre, ha="center", va="center",
                fontsize=11, fontweight="bold", color="white")

        # Tipo
        ax.text(x + w / 2, y + h - 0.95, tipo, ha="center", va="center",
                fontsize=9, fontweight="bold", color="#2c3e50")

        # Detalles
        ax.text(x + w / 2, y + h - 2.1, detalles, ha="center", va="top",
                fontsize=8, color="#555555", linespacing=1.5)

    # ── Barra inferior de resumen ──
    summary_box = FancyBboxPatch(
        (1.0, 0.25), 10.0, 1.5,
        boxstyle="round,pad=0.15",
        facecolor="#2c3e50", edgecolor="none", alpha=0.9,
    )
    ax.add_patch(summary_box)

    ax.text(6, 1.45, "Resultados Clave", ha="center", va="center",
            fontsize=12, fontweight="bold", color="white")

    metricas_txt = [
        ("5-Fold CV", "90.53% +/- 0.35%"),
        ("70/30 Split", "90.84%"),
        ("LOSO", "44.63%"),
        ("Total ventanas", "14,878"),
    ]
    for i, (etiqueta, valor) in enumerate(metricas_txt):
        x_pos = 2.2 + i * 2.55
        ax.text(x_pos, 0.9, valor, ha="center", va="center",
                fontsize=12, fontweight="bold", color="#2ecc71")
        ax.text(x_pos, 0.45, etiqueta, ha="center", va="center",
                fontsize=7.5, color="#bdc3c7")

    plt.tight_layout(pad=0.5)
    _guardar("08_pipeline_inferencia.png")


def _guardar(nombre: str) -> None:
    """Guarda la figura actual en OUTPUT_DIR a 200 DPI."""
    ruta = OUTPUT_DIR / nombre
    OUTPUT_DIR.mkdir(exist_ok=True)
    plt.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  → {ruta}")
