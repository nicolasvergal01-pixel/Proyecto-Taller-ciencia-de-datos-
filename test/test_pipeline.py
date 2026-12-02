"""Pruebas del pipeline. Ejecutar con:  pytest -q   (desde la raíz del repositorio)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as C                                          # noqa: E402
from src.datos import agregar_variables_derivadas, asegurar_sin_excluidas, preparar_dataset, separar_xy  # noqa: E402
from src.modelado import (construir_pipeline, construir_preprocesador, modelos_base,  # noqa: E402
                          particiones_cv, partir_por_comuna, validar_cv)

try:
    import pytest
except ImportError:                                                   # permite correr los tests sin pytest
    pytest = None


def _saltar(motivo):
    if pytest is not None:
        pytest.skip(motivo)
    raise AssertionError("SKIP: " + motivo)


def _dataset():
    if not C.ARCHIVO_MASTER.exists():
        _saltar(f"No está {C.ARCHIVO_MASTER}")
    return preparar_dataset()


def _sintetico(n=40, seed=0):
    """Dataset mínimo con el esquema del maestro, para pruebas que no dependen de los datos reales."""
    rng = np.random.default_rng(seed)
    comunas = [f"c{i}" for i in range(8)]
    df = pd.DataFrame({
        "comuna_norm": rng.choice(comunas, n), "grupo_vehiculo": rng.choice(["A", "B", "C"], n),
        "registros_permiso": rng.integers(2, 5000, n).astype(float),
    })
    for c in C.FEATURES_NUM:
        df[c] = rng.random(n)
    df[C.OBJETIVO] = df["registros_permiso"] * 0.01 + rng.normal(0, 1, n)
    return df


# 1. Esquema de los datos procesados
def test_esquema_de_datos_procesados():
    df = _dataset()
    assert {"año", "comuna_norm", "grupo_vehiculo", C.OBJETIVO}.issubset(df.columns)
    assert not df.duplicated(C.CLAVES).any(), "la clave año-comuna-grupo debe ser única"
    assert pd.api.types.is_numeric_dtype(df[C.OBJETIVO]) and df[C.OBJETIVO].notna().all()
    assert (df[C.OBJETIVO] >= 0).all()
    assert df["comuna_norm"].nunique() == 10, "se esperan las 10 comunas del Gran Concepción"


# 2. El pipeline no falla con un valor faltante (ni con una categoría nunca vista)
def test_pipeline_tolera_valores_faltantes_y_categorias_nuevas():
    df = _sintetico()
    df.loc[3, "registros_permiso"] = np.nan
    df.loc[5, "tasa_no_cataliticos"] = np.nan
    df.loc[7, "grupo_vehiculo"] = np.nan
    modelo = construir_pipeline(modelos_base()["Ridge"].named_steps["modelo"])
    modelo.fit(df[C.FEATURES], df[C.OBJETIVO])
    nuevo = df[C.FEATURES].head(3).copy()
    nuevo.loc[nuevo.index[0], "comuna_norm"] = "comuna_nunca_vista"
    nuevo.loc[nuevo.index[1], "registros_permiso"] = np.nan
    pred = modelo.predict(nuevo)
    assert len(pred) == 3 and np.isfinite(pred).all()


# 3. El modelo supera al baseline (MAE de validación cruzada por comuna)
def test_modelo_supera_al_baseline():
    df = _dataset()
    X, y, g = separar_xy(df)
    i_tr, _ = partir_por_comuna(X, y, g)
    X_tr, y_tr, g_tr = X.iloc[i_tr], y.iloc[i_tr], g.iloc[i_tr]
    parts = particiones_cv(X_tr, y_tr, g_tr)
    mb = modelos_base()
    mae_base = validar_cv(mb["Baseline mediana"], X_tr, y_tr, parts)[0]["MAE"]
    mae_rf = validar_cv(mb["Random Forest"], X_tr, y_tr, parts)[0]["MAE"]
    assert mae_rf < mae_base, f"RF ({mae_rf:.2f}) no supera al baseline ({mae_base:.2f})"


# 4. Dos ejecuciones con la misma semilla dan el mismo resultado
def test_reproducibilidad_con_semilla():
    df = _sintetico(n=60)
    rf = modelos_base()["Random Forest"]
    p1 = rf.fit(df[C.FEATURES], df[C.OBJETIVO]).predict(df[C.FEATURES])
    p2 = modelos_base()["Random Forest"].fit(df[C.FEATURES], df[C.OBJETIVO]).predict(df[C.FEATURES])
    assert np.array_equal(p1, p2)
    X, y, g = df[C.FEATURES], df[C.OBJETIVO], df["comuna_norm"]
    assert all(np.array_equal(a, b) for a, b in zip(partir_por_comuna(X, y, g), partir_por_comuna(X, y, g)))


# 5. Sin fuga: el preprocesamiento aprende solo del entrenamiento
def test_preprocesamiento_se_ajusta_solo_con_entrenamiento():
    df = _sintetico(n=80)
    X_tr, X_te = df[C.FEATURES].iloc[:60], df[C.FEATURES].iloc[60:]
    pre = construir_preprocesador().fit(X_tr)
    escalador = pre.named_transformers_["numericas"].named_steps["escalar"]
    assert np.allclose(escalador.mean_, X_tr[C.FEATURES_NUM].mean().values)
    assert not np.allclose(escalador.mean_, df[C.FEATURES_NUM].mean().values)
    assert pre.transform(X_te).shape[0] == len(X_te)


# 6. Las variables del modelo son las que la ficha deja entrar (y ninguna de las excluidas)
def test_variables_del_modelo_coinciden_con_la_ficha():
    asegurar_sin_excluidas(C.FEATURES)
    assert "registros_ruea" not in C.FEATURES and "año" not in C.FEATURES
    if not C.ARCHIVO_FICHA.exists():
        _saltar(f"No está {C.ARCHIVO_FICHA}")
    ficha = pd.read_csv(C.ARCHIVO_FICHA)
    entran = set(ficha.loc[ficha["decisión"].isin(["entra", "entra transformada"]), "variable"])
    assert set(C.FEATURES) == entran, f"modelo={sorted(C.FEATURES)} vs ficha={sorted(entran)}"


# 7. Las variables derivadas se calculan como dice la ficha
def test_variables_derivadas():
    df = pd.DataFrame({"registros_permiso": [100.0, 0.0], "permisos_combustible_bencina": [60.0, 0.0],
                       "permisos_combustible_diesel": [40.0, 0.0], "permisos_no_cataliticos": [10.0, 0.0],
                       "registros_catalitico": [90.0, 0.0]})
    out = agregar_variables_derivadas(df)
    assert out.loc[0, "proporcion_combustible_bencina"] == 0.6
    assert abs(out.loc[0, "tasa_no_cataliticos"] - 10 / 90) < 1e-12
    assert np.isnan(out.loc[1, "proporcion_combustible_diesel"]), "división por 0 debe quedar como faltante"
