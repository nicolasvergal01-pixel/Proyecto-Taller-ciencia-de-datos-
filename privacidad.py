"""Riesgo de reidentificación: tamaño de las celdas de las tablas que se publican."""
import pandas as pd

from .config import CLAVES


def celdas_pequenas(df: pd.DataFrame, columna_conteo: str = "registros_permiso", umbrales=(5, 10, 30, 100)) -> pd.DataFrame:
    """Cuántas celdas año-comuna-grupo agrupan menos de k vehículos (k-anonimato sobre los cuasi-identificadores)."""
    n = pd.to_numeric(df[columna_conteo], errors="coerce")
    filas = [{"umbral_k": k, "celdas_bajo_k": int((n < k).sum()), "celdas_validas": int(n.notna().sum())} for k in umbrales]
    return pd.DataFrame(filas)


def celda_minima(df: pd.DataFrame, columna_conteo: str = "registros_permiso") -> pd.DataFrame:
    """Las 5 celdas con menos vehículos (candidatas a suprimir o agrupar si se publicaran por separado)."""
    return df.nsmallest(5, columna_conteo)[CLAVES + [columna_conteo]].reset_index(drop=True)
