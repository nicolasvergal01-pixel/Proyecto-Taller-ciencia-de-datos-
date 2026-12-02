"""Carga, validación y variables derivadas del dataset maestro (año-comuna-grupo vehicular)."""
import numpy as np
import pandas as pd

from .config import ARCHIVO_MASTER, CLAVES, CONTAMINANTE, EXCLUIDAS, FEATURES, OBJETIVO


def cargar_master(ruta=ARCHIVO_MASTER) -> pd.DataFrame:
    """Lee df_master_pre_modelado.csv y limpia los nombres de columna.

    Falla con un mensaje claro si el archivo no está (el README explica cómo generarlo).
    """
    if not ruta.exists():
        raise FileNotFoundError(
            f"No existe {ruta}. Está versionado en data/processed/; si lo borraste, "
            "regénéralo con src/generar_df_master.py (ver README)."
        )
    df = pd.read_csv(ruta)
    df.columns = df.columns.str.strip()
    return df


def filtrar_contaminante(df: pd.DataFrame, contaminante: str = CONTAMINANTE) -> pd.DataFrame:
    """Deja un solo contaminante: sumar sustancias distintas no tiene sentido físico."""
    col = next((c for c in df.columns if "contamin" in c), None)
    if col is None:
        return df.copy()
    return df[df[col].astype(str) == contaminante].copy()


def agregar_variables_derivadas(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula las proporciones de combustible y la tasa de vehículos sin convertidor catalítico.

    proporcion_combustible_X = permisos_combustible_X / registros_permiso
    tasa_no_cataliticos      = permisos_no_cataliticos / registros_catalitico
    (misma definición que la ficha de la sección 5.3).
    """
    df = df.copy()
    total = pd.to_numeric(df["registros_permiso"], errors="coerce").replace(0, np.nan)
    for col in [c for c in df.columns if c.startswith("permisos_combustible_")]:
        nombre = "proporcion_" + col.replace("permisos_combustible_", "combustible_")
        df[nombre] = pd.to_numeric(df[col], errors="coerce") / total
    cat = pd.to_numeric(df["registros_catalitico"], errors="coerce").replace(0, np.nan)
    df["tasa_no_cataliticos"] = pd.to_numeric(df["permisos_no_cataliticos"], errors="coerce") / cat
    return df


def validar_esquema(df: pd.DataFrame) -> pd.DataFrame:
    """Comprueba el esquema esperado y devuelve el dataset listo para modelar.

    Reglas: columnas de la clave y del objetivo presentes, clave sin duplicados,
    objetivo numérico sin nulos y sin escala absurda (el CSV anterior a la corrección
    de cantidad_toneladas tenía un máximo ~1e8 veces la mediana).
    """
    requeridas = CLAVES + [OBJETIVO] + [c for c in FEATURES if c not in CLAVES]
    faltan = [c for c in requeridas if c not in df.columns]
    if faltan:
        raise ValueError(f"Faltan columnas en el dataset: {faltan}")
    if df.duplicated(CLAVES).any():
        raise ValueError("Hay duplicados año-comuna-grupo; revisa la agregación.")
    y = pd.to_numeric(df[OBJETIVO], errors="coerce")
    df = df.assign(**{OBJETIVO: y}).dropna(subset=[OBJETIVO, "comuna_norm", "grupo_vehiculo"]).copy()
    if len(df) == 0:
        raise ValueError("El dataset quedó vacío tras filtrar por contaminante y objetivo.")
    y = df[OBJETIVO]
    if y.max() > 1e4 * max(y.median(), 1e-9):
        raise ValueError("El objetivo tiene una escala absurda: parece el CSV anterior a la corrección de cantidad_toneladas.")
    return df


def preparar_dataset(ruta=ARCHIVO_MASTER) -> pd.DataFrame:
    """Pipeline de datos completo: cargar -> filtrar CO2 -> variables derivadas -> validar."""
    return validar_esquema(agregar_variables_derivadas(filtrar_contaminante(cargar_master(ruta))))


def asegurar_sin_excluidas(columnas) -> None:
    """Falla si alguna variable que la ficha deja fuera aparece entre los predictores."""
    malas = sorted(set(columnas) & set(EXCLUIDAS))
    if malas:
        raise ValueError(f"Variables excluidas por la ficha aparecen en el modelo: {malas}")


def separar_xy(df: pd.DataFrame):
    """Devuelve X (solo las variables que la ficha deja entrar), y y los grupos (comuna)."""
    asegurar_sin_excluidas(FEATURES)
    return df[FEATURES], df[OBJETIVO], df["comuna_norm"]
