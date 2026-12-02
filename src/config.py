"""Constantes del proyecto. Todo lo que define el modelo vive aquí para que notebooks, run_all.py y tests usen lo mismo."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DATA_PROC = RAIZ / "data" / "processed"
MODELOS = RAIZ / "models"
REPORTES = RAIZ / "reports"
FIGURAS = RAIZ / "figs"
ARCHIVO_MASTER = DATA_PROC / "df_master_pre_modelado.csv"
ARCHIVO_FICHA = REPORTES / "ficha_variables_candidatas.csv"   # exportada por el notebook 03-eda
ARCHIVO_MODELO = MODELOS / "modelo_final.joblib"

SEMILLA = 42
OBJETIVO = "emisiones_agregadas_toneladas"
CONTAMINANTE = "Dióxido de carbono (CO2)"
CLAVES = ["año", "comuna_norm", "grupo_vehiculo"]

# Variables que la ficha (sección 5.3) deja entrar al modelo: 8 en total.
FEATURES_CONTEO = ["registros_permiso"]
FEATURES_NUM = [
    "proporcion_combustible_bencina", "proporcion_combustible_diesel",
    "proporcion_combustible_electrico", "proporcion_combustible_gas",
    "tasa_no_cataliticos",
]
FEATURES_CAT = ["comuna_norm", "grupo_vehiculo"]
FEATURES = FEATURES_CONTEO + FEATURES_NUM + FEATURES_CAT
# Variables que la ficha deja fuera y que no pueden aparecer en el modelo (fuga o alcance).
EXCLUIDAS = ["año", "registros_ruea", "tiene_registro_permiso", OBJETIVO]

GRID_RF = {
    "modelo__n_estimators": [100, 300],
    "modelo__max_depth": [2, 4, None],
    "modelo__min_samples_leaf": [2, 4],
}
GRID_RIDGE = {"modelo__alpha": [0.01, 0.1, 1, 10, 100, 1000]}

# Cifras de la sección 6 del informe (versión 3+4 corregida), para declarar diferencias si cambian.
REFERENCIA_INFORME = {
    "Baseline mediana": {"MAE": 11.08, "sd": 3.20},
    "Ridge (alpha buscado, anidado)": {"MAE": 9.85, "sd": 1.37},
    "Random Forest (búsqueda anidada)": {"MAE": 6.44, "sd": 1.18},
    "test_modelo_elegido_MAE": 8.36,
    "test_baseline_MAE": 13.35,
}
FUENTE_PIE = "Fuente: RETC (RUEA 2022-2023) e INE (permisos de circulación 2022-2023)."
