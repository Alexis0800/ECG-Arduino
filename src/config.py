"""Configuración global del pipeline EMG."""

from pathlib import Path

# Rutas
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATASET_DIR: Path = BASE_DIR / "dataset"
OUTPUT_DIR: Path = BASE_DIR / "resultados"

# Muestreo
FS: float = 1000.0

# Ventanas
WINDOW_MS: int = 500
STEP_MS: int = 125
WINDOW_SIZE: int = int(FS * WINDOW_MS / 1000)  # 500 muestras
STEP_SIZE: int = int(FS * STEP_MS / 1000)  # 125 muestras

# Aleatoriedad
RANDOM: int = 42

# Gestos
GESTO_MAP: dict[str, int] = {
    "reposo": 0, "cerrado": 1, "abierto": 2, "pinza": 3,
}
GESTO_NAMES: list[str] = ["Reposo", "Cerrado", "Abierto", "Pinza"]
GESTO_COLORS: list[str] = ["#2ecc71", "#e74c3c", "#3498db", "#f39c12"]

# Nombres de las 31 características
FEATURE_NAMES: list[str] = [
    "MAV", "RMS", "VAR", "IEMG", "SSI", "LOG",
    "ZC", "WL", "SSC", "WAMP", "MYOP",
    "Skewness", "Kurtosis",
    "MNF", "MDF", "PKF", "MNP", "TTP",
    "FR_20-50", "FR_50-150", "FR_150-300", "FR_300-450",
    "Hjorth_Act", "Hjorth_Mob", "Hjorth_Com",
    "Entropia",
    "B_Delta", "B_Theta", "B_Alpha", "B_Beta", "B_Gamma",
]

# Modelo XGBoost
XGB_PARAMS: dict = {
    "n_estimators": 400,
    "max_depth": 10,
    "learning_rate": 0.08,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "min_child_weight": 3,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "objective": "multi:softmax",
    "num_class": 4,
    "random_state": RANDOM,
    "n_jobs": -1,
    "eval_metric": "mlogloss",
}

# Split train/test
TEST_SIZE: float = 0.3
