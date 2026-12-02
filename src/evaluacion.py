"""Desempeño por subgrupo con intervalos de confianza (pregunta 4 de ética) y predicciones fuera de muestra."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

from .config import SEMILLA


def ic_bootstrap_mae(errores_abs, n_boot=2000, nivel=0.95, semilla=SEMILLA):
    """IC percentil por bootstrap del MAE. Con n pequeño el intervalo es ancho, y eso es parte del resultado."""
    e = np.asarray(errores_abs, float)
    rng = np.random.default_rng(semilla)
    medias = rng.choice(e, size=(n_boot, len(e)), replace=True).mean(axis=1)
    a = (1 - nivel) / 2
    return float(np.quantile(medias, a)), float(np.quantile(medias, 1 - a))


def predicciones_fuera_de_muestra(modelo, X, y, grupos, n_splits=5) -> pd.DataFrame:
    """Predicción de cada fila con un modelo que NO la vio ni vio su comuna (GroupKFold sobre todas las comunas).

    Cubre las 10 comunas, no solo las 2 del test, así que permite medir el error por subgrupo con más datos.
    """
    pred = pd.Series(index=y.index, dtype=float)
    for tr, va in GroupKFold(n_splits=min(n_splits, grupos.nunique())).split(X, y, groups=grupos):
        pred.iloc[va] = clone(modelo).fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[va])
    return pd.DataFrame({"y_real": y, "y_pred": pred, "comuna_norm": grupos, "grupo_vehiculo": X["grupo_vehiculo"]})


def desempeno_por_subgrupo(df_pred: pd.DataFrame, columna: str, df_pred_base: pd.DataFrame = None) -> pd.DataFrame:
    """MAE, IC 95 %, sesgo y % de filas subestimadas por subgrupo (con su n). Opcional: MAE del baseline."""
    filas = []
    for valor, g in df_pred.groupby(columna):
        e = g["y_real"] - g["y_pred"]
        lo, hi = ic_bootstrap_mae(e.abs())
        fila = {columna: valor, "n": len(g), "MAE_t": e.abs().mean(), "IC95_inf": lo, "IC95_sup": hi,
                "sesgo_medio_t": e.mean(), "pct_subestimadas": float((e > 0).mean() * 100)}
        if df_pred_base is not None:
            fila["MAE_baseline_t"] = (df_pred_base.loc[g.index, "y_real"] - df_pred_base.loc[g.index, "y_pred"]).abs().mean()
        filas.append(fila)
    return pd.DataFrame(filas).sort_values("MAE_t", ascending=False).reset_index(drop=True)
