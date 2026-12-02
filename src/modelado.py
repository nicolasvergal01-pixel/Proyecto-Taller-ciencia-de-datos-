"""Un solo Pipeline (ColumnTransformer + modelo) usado en CV, búsqueda de hiperparámetros y test."""
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .config import ARCHIVO_MODELO, FEATURES_CAT, FEATURES_CONTEO, FEATURES_NUM, SEMILLA


def construir_preprocesador() -> ColumnTransformer:
    """Pasos que aprenden de los datos: imputación, log1p + escalado de conteos, escalado, one-hot."""
    return ColumnTransformer([
        ("conteos", Pipeline([
            ("imputar", SimpleImputer(strategy="median")),
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("escalar", StandardScaler()),
        ]), FEATURES_CONTEO),
        ("numericas", Pipeline([
            ("imputar", SimpleImputer(strategy="median")),
            ("escalar", StandardScaler()),
        ]), FEATURES_NUM),
        ("categoricas", Pipeline([
            ("imputar", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), FEATURES_CAT),
    ])


def construir_pipeline(modelo) -> Pipeline:
    """Preprocesamiento + modelo en un único objeto (se ajusta solo con el entrenamiento de cada pliegue)."""
    return Pipeline([("preparar", construir_preprocesador()), ("modelo", modelo)])


def modelos_base() -> dict:
    """Baseline y los dos modelos comparados en la sección 6."""
    return {
        "Baseline mediana": construir_pipeline(DummyRegressor(strategy="median")),
        "Ridge": construir_pipeline(Ridge(alpha=1.0)),
        "Random Forest": construir_pipeline(RandomForestRegressor(
            n_estimators=200, max_depth=None, min_samples_leaf=2,
            criterion="absolute_error", random_state=SEMILLA, n_jobs=-1)),
    }


def partir_por_comuna(X, y, grupos, test_size=0.20):
    """Separa el test con comunas completas (GroupShuffleSplit 80/20, semilla fija)."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=SEMILLA)
    return next(gss.split(X, y, groups=grupos))


def particiones_cv(X_train, y_train, g_train, n_splits=4):
    """Particiones externas GroupKFold: cada pliegue valida con comunas no vistas."""
    cv = GroupKFold(n_splits=min(n_splits, g_train.nunique()))
    return list(cv.split(X_train, y_train, groups=g_train))


def metricas(y_real, y_pred) -> dict:
    """MAE y RMSE en toneladas, y R² (inestable con pocas filas)."""
    y_real = np.asarray(y_real, float)
    return {
        "MAE": float(mean_absolute_error(y_real, y_pred)),
        "RMSE": float(mean_squared_error(y_real, y_pred) ** 0.5),
        "R2": float(r2_score(y_real, y_pred)) if len(y_real) > 1 else np.nan,
    }


def perfil_error(y_real, y_pred) -> dict:
    """Mide el error costoso: subestimar (error > 0 significa que el modelo se quedó corto)."""
    e = np.asarray(y_real, float) - np.asarray(y_pred, float)
    return {
        "sesgo_medio_t": float(e.mean()),
        "subestimacion_media_t": float(np.clip(e, 0, None).mean()),
        "sobreestimacion_media_t": float(np.clip(-e, 0, None).mean()),
        "pct_filas_subestimadas": float((e > 0).mean() * 100),
    }


def resumir_pliegues(filas: list) -> dict:
    """Media y desviación muestral (ddof=1) de las métricas por pliegue."""
    d = pd.DataFrame(filas)
    out = {}
    for m in ("MAE", "RMSE", "R2"):
        out[m] = float(d[m].mean())
        out[m + "_sd"] = float(d[m].std(ddof=1))
    return out


def validar_cv(modelo, X, y, particiones) -> tuple:
    """CV externa de un modelo sin búsqueda. Devuelve (resumen, filas por pliegue)."""
    filas = []
    for tr, va in particiones:
        m = clone(modelo).fit(X.iloc[tr], y.iloc[tr])
        filas.append(metricas(y.iloc[va], m.predict(X.iloc[va])))
    return resumir_pliegues(filas), filas


def busqueda_anidada(modelo, grid, X, y, grupos, particiones) -> tuple:
    """CV anidada: en cada pliegue externo, GridSearchCV usa solo su subentrenamiento (GroupKFold interno)."""
    filas = []
    for fold, (tr, va) in enumerate(particiones, start=1):
        g_tr = grupos.iloc[tr]
        interno = GroupKFold(n_splits=min(3, g_tr.nunique()))
        gs = GridSearchCV(clone(modelo), grid, scoring="neg_mean_absolute_error",
                          cv=interno, n_jobs=-1, refit=True)
        gs.fit(X.iloc[tr], y.iloc[tr], groups=g_tr)
        fila = metricas(y.iloc[va], gs.predict(X.iloc[va]))
        fila.update(pliegue=fold, mejores_parametros=gs.best_params_)
        filas.append(fila)
    return resumir_pliegues(filas), filas


def busqueda_final(modelo, grid, X_train, y_train, g_train) -> GridSearchCV:
    """Búsqueda de hiperparámetros con todo el entrenamiento (nunca con el test)."""
    gs = GridSearchCV(clone(modelo), grid, scoring="neg_mean_absolute_error",
                      cv=GroupKFold(n_splits=min(4, g_train.nunique())), n_jobs=-1, refit=True)
    return gs.fit(X_train, y_train, groups=g_train)


def elegir_modelo(resumen: dict, simple="Ridge (alpha buscado, anidado)",
                  complejo="Random Forest (búsqueda anidada)", base="Baseline mediana") -> dict:
    """Regla de elección de la sección 6.4.

    1) Si la diferencia de MAE entre candidatos es menor que la desviación entre pliegues -> empate práctico y
       gana el más simple. 2) Si no, gana el de menor MAE. 3) Se declara si el elegido supera al baseline por
       más que la desviación del baseline.
    """
    a, b, base_r = resumen[simple], resumen[complejo], resumen[base]
    empate = abs(a["MAE"] - b["MAE"]) < max(a["MAE_sd"], b["MAE_sd"])
    elegido = simple if (empate or a["MAE"] <= b["MAE"]) else complejo
    mejora = base_r["MAE"] - resumen[elegido]["MAE"]
    return {"elegido": elegido, "empate": bool(empate), "mejora_vs_baseline": float(mejora),
            "supera_baseline": bool(mejora > base_r["MAE_sd"])}


def guardar_modelo(pipeline, ruta=ARCHIVO_MODELO) -> None:
    """Guarda el Pipeline completo (preprocesamiento + modelo) con joblib."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, ruta)


def cargar_modelo(ruta=ARCHIVO_MODELO):
    """Carga el Pipeline guardado; sirve para predecir sobre el test o sobre un ejemplo nuevo."""
    if not ruta.exists():
        raise FileNotFoundError(f"No existe {ruta}. Ejecuta `python run_all.py` para generarlo.")
    return joblib.load(ruta)


def prediccion_ejemplo(modelo, fila: dict) -> float:
    """Predice toneladas de CO2 para una combinación comuna-grupo nueva (diccionario con las FEATURES)."""
    return float(modelo.predict(pd.DataFrame([fila]))[0])
